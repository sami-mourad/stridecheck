"""Recount the published M3 evidence, inspect a study or fit all four arms afresh."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def training_plan(run, gpu, seed, smoke):
    """Use the same teacher and scorer commands as the main study."""
    from study import commands

    jobs = []
    for stage in ("prior", "full", "critic-only", "blind", "amp"):
        for script, *args in commands(run, stage, gpu):
            if script == "run_m2":
                args.extend(["--seed", str(seed)])
                if smoke:
                    args.extend(["--points", "2"])
            jobs.append([sys.executable, str(ROOT / "scripts" / f"{script}.py"), *map(str, args)])
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="Fresh directory, or existing results for --verify")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Check an existing M3 output read-only")
    mode.add_argument("--study", type=Path, help="Existing trusted four-arm study directory")
    mode.add_argument("--train", action="store_true", help="Train the matched study in OUTPUT/fits")
    p.add_argument("--seed", type=int, help="Common training seed for --train, default 0")
    p.add_argument("--smoke", action="store_true", help="Only two updates per fresh arm")
    p.add_argument("--gpu", action="store_true", help="Require verified GPU training in the study")
    p.add_argument("--execute", action="store_true", help="Without this flag only preview the work")
    args = p.parse_args()
    if (args.seed is not None or args.smoke) and not args.train:
        p.error("--seed and --smoke require --train")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        p.error("Seed must fit an unsigned 32-bit integer")
    out = args.output.resolve()
    if args.verify:
        if args.execute or args.gpu:
            p.error("--verify is read-only")
        from stridecheck.accountability.core import verify_output

        result = verify_output(out)
        print("Verified", result["paired_rows"], "M3 paired rows")
        return
    study = out / "fits" if args.train else (args.study.resolve() if args.study else None)
    if args.study and out.is_relative_to(study):
        p.error("Keep the output outside the source study")
    if args.gpu and not study:
        p.error("GPU verification requires a study or fresh training")
    if args.train:
        jobs = training_plan(study, args.gpu, args.seed or 0, args.smoke)
        print("Four matched fits,", 768 if args.smoke else 196608, "transitions each")
        for cmd in jobs:
            print(*cmd)
    elif study:
        print("Recompute access and history interventions from", study)
    else:
        print("Recount the public M3 extract. No training or model execution.")
    if not args.execute:
        print("Plan only. Add --execute to write", out)
        return
    from stridecheck.accountability.core import published, save, write_report

    out.mkdir(parents=True, exist_ok=False)
    if args.train:
        study.mkdir()
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        save(out / "commands.json", jobs)
        for i, cmd in enumerate(jobs):
            print(f"[{i + 1}/{len(jobs)}]", cmd[1], flush=True)
            with (out / f"stage-{i + 1:02}.log").open("x") as stream:
                subprocess.run(
                    cmd, check=True, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT
                )
    if study:
        # The checkpoint evaluator always runs on CPU, including for GPU-trained teachers.
        os.environ["JAX_PLATFORMS"] = "cpu"
        from stridecheck.accountability.probes import measure

        inputs = measure(study, args.gpu)
        mode = "train" if args.train else "study"
    else:
        inputs = published(ROOT)
        mode = "recount"
    write_report(out, inputs, mode)
    from stridecheck.accountability.core import verify_output

    verify_output(out)
    print(out / "report.json")


if __name__ == "__main__":
    main()

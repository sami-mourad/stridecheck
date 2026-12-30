"""Render a matched M4 teacher and both public students after exact native replay."""

import argparse
import os
from pathlib import Path


def render(root, output, seed, delay_ms):
    from stridecheck.analysis import read
    from stridecheck.cli import digest
    from stridecheck.delay.evaluate import episode, prior
    from stridecheck.film import _encode
    from stridecheck.gait import HORIZON
    from stridecheck.walking import student, study, transfer

    if output.exists():
        raise FileExistsError(output)
    if seed not in study.STARTS or delay_ms not in (0, 20, 40):
        raise ValueError("Use a recorded walking start and delay")
    manifest = root / "manifest.json"
    identity = digest(manifest)
    tables = study.checked(root)
    if read(manifest)["kind"] != "full":
        raise ValueError("Use private walking results with the two fitted student arrays")
    plan = read(root / "plan.json")
    teacher = plan["teacher"]
    fits = read(root / "training.json")["fits"]
    models = {
        fit["seed"]: student.load(root / f"student_{fit['seed']}.npz", fit["model_sha256"])
        for fit in fits
    }
    checkpoints = {"teacher": teacher["actor_sha256"]}
    checkpoints.update({f"student_{f['seed']}": f["model_sha256"] for f in fits})
    factories = transfer.factories(prior(teacher["seed"]), models)
    recorded = {
        r["arm"]: r for r in tables["transfer"] if r["seed"] == seed and r["delay_ms"] == delay_ms
    }
    lag = delay_ms // 20
    start, clips = None, []
    for arm, checkpoint in checkpoints.items():
        actor = factories[arm](lag)
        row, initial, poses = episode(actor, seed, lag, 0, film=True)
        selected = None if arm == "teacher" else actor.controller.head * 20
        if recorded[arm] != dict(arm=arm, selected_ms=selected, **row):
            raise ValueError(f"Recorded walking trajectory changed for {arm}")
        if start is not None and initial != start:
            raise ValueError("Matched panels require the same starting state")
        start = initial
        panel = dict(
            name=arm.replace("_", " ").title(),
            checkpoint=checkpoint,
            episode=recorded[arm],
            matched_saved_probe=True,
        )
        clips.append((panel, poses))
    if digest(manifest) != identity:
        raise ValueError("Walking manifest changed during replay")
    config = dict(protocol=plan["protocol"], teacher=teacher, manifest_sha256=identity)
    return _encode(clips, output, seed, HORIZON, start, config, "M4 / Walking transfer", lag, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Private output of run_walking.py")
    parser.add_argument("output", type=Path, help="Fresh directory for film, preview and receipt")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--delay-ms", type=int, choices=(0, 20, 40), default=40)
    args = parser.parse_args()
    os.environ.update(
        JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    report = render(**vars(args))
    for panel in report["checkpoints"]:
        row = panel["episode"]
        print(panel["name"], row["steps"], row["walking"], row["trace_sha256"])
    print(args.output / "progression.mp4")


if __name__ == "__main__":
    main()

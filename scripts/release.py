"""Rehearse a local release. This command never publishes or opens the sealed evaluation."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPU_ENV = dict(
    JAX_PLATFORMS="cpu",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    OMP_WAIT_POLICY="PASSIVE",
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
)


def plan(dest, *, full=False, check_only=False, workers=2):
    """One inspectable sequence. All outputs are scoped to a new run."""
    if full and check_only or not 1 <= workers <= 8:
        raise ValueError("Invalid rehearsal settings")
    jobs = []

    def add(name, *args):
        jobs.append((name, list(map(str, args))))

    def script(name, program, *args):
        add(name, f"scripts/{program}.py", *args)

    for stage, program in (
        ("m1", "m1/check_horizons"),
        ("earlier", "research/check"),
        ("phase", "phase/check"),
        ("m3", "accountability/check"),
        ("delay", "delay/check"),
    ):
        add("recount-" + stage, "-I", "-S", f"results/{program}.py")
    add("lint", "-m", "ruff", "check", ".")
    add("format", "-m", "ruff", "format", "--check", ".")
    add("tests", "-m", "unittest", "discover", "-s", "tests", "-v")
    script("m3-recount", "run_m3", dest / "m3", "--execute")
    script("m3-verify", "run_m3", dest / "m3", "--verify")
    if check_only:
        return jobs

    script("forecast-demo", "run_delay", "demo", dest / "demo")
    gate = dest / "parity"
    script("mjx-physics", "check_delay_mjx", gate)
    matrix = dest / "delay"

    def delay(backend, mode, seed):
        key = f"{backend}-{mode}-{seed}"
        fit = matrix / key
        score = matrix / (key + "-score")
        opts = ["--parity", gate] if backend == "mjx" else []
        script(
            "fit-" + key,
            "run_delay",
            "fit",
            fit,
            "--threads",
            4,
            "--mode",
            mode,
            "--backend",
            backend,
            "--seed",
            seed,
            *opts,
            "--execute",
        )
        script("score-" + key, "run_delay", "score", fit, score, "--workers", workers)
        script("diff-" + key, "compare_delay", key, score)
        if backend == "mjx":
            script("compare-backends", "compare_delay", "native-calibrated-0", score)
        if key == "native-calibrated-0":
            script("learn-film", "run_delay", "film", fit, score, dest / "learning40")
            script(
                "control-film",
                "run_delay",
                "film",
                fit,
                score,
                dest / "control40",
                "--seed",
                1001,
                "--controls",
            )

    def match(backend, seed):
        # Both fits share the same physical backend. Reuse its mixed benchmark.
        key = str(seed) if backend == "native" else f"mjx-{seed}"
        folder = f"seed-{seed}" if backend == "native" else f"mjx-seed-{seed}"
        clean = matrix / f"{backend}-clean-{seed}"
        pair = dest / "paired" / folder
        opts = ["--parity", gate] if backend == "mjx" else []
        script(
            f"clean-{key}",
            "run_delay",
            "fit",
            clean,
            "--threads",
            4,
            "--regime",
            "clean",
            "--seed",
            seed,
            "--backend",
            backend,
            *opts,
            "--execute",
        )
        script(
            f"pair-{key}",
            "pair_ppo",
            pair,
            "--clean",
            clean,
            "--mixed",
            matrix / f"{backend}-calibrated-{seed}",
            "--workers",
            workers,
            "--execute",
        )
        script(
            f"pair-diff-{key}",
            "pair_ppo",
            pair,
            "--verify",
            "--reference",
            f"results/paired/{folder}",
        )

    delay("native", "calibrated", 0)
    if full:
        for seed in range(3):
            if seed:
                delay("native", "calibrated", seed)
            delay("native", "unaware", seed)
            match("native", seed)
        script(
            "retain-clean",
            "run_delay",
            "retention",
            dest / "retention",
            *[matrix / f"native-calibrated-{s}" for s in range(3)],
            "--workers",
            workers,
        )
        delay("mjx", "calibrated", 0)
        for seed in range(3):
            if seed:
                script(
                    f"mixed-mjx-{seed}",
                    "run_delay",
                    "fit",
                    matrix / f"mjx-calibrated-{seed}",
                    "--threads",
                    4,
                    "--backend",
                    "mjx",
                    "--parity",
                    gate,
                    "--seed",
                    seed,
                    "--execute",
                )
            match("mjx", seed)
            script(
                f"cross-plant-{seed}",
                "pair_ppo",
                dest / "paired" / f"mjx-seed-{seed}",
                "--verify",
                "--reference",
                dest / "paired" / f"seed-{seed}",
            )
        probe = dest / "probe"
        script("prefix", "probe_backends", probe, "--parity", gate, "--execute")
        script(
            "solver-sweep",
            "sweep_solver",
            probe / "prefix.json",
            probe / "solver.json",
            "--execute",
        )
        script("longer-search", "probe_linesearch", probe / "longer.json", "--execute")
        audit = dest / "paired" / "backends"
        script(
            "backend-audit",
            "audit_backends",
            audit,
            "--matrix",
            matrix,
            "--probe",
            probe,
            "--parity",
            gate,
            "--execute",
        )
        script("backend-check", "audit_backends", audit, "--verify")
        for arm in ("tracking", "task"):
            for seed in range(3):
                label = f"{arm}-s{seed}"
                fit = dest / "phase" / label
                score = dest / "phase" / (label + "-score")
                script(
                    "phase-" + label, "run_phase", fit, "--arm", arm, "--seed", seed, "--execute"
                )
                script("probe-" + label, "score_phase", fit, score, "--stress")
                script("diff-" + label, "diff_phase", label, score)
        # Separate frozen-actor experiment, independent of the four new teacher fits.
        script("walking", "run_walking", dest / "walking", "--execute")
        script(
            "walking-replay",
            "run_walking",
            dest / "walking",
            "--verify",
            "--replay",
            "--reference",
            "results/walking",
        )
        # Keep the original M2 → M4 → M5 graph intact. It consumes its own teacher.
        from scripts.study import ORDER

        for stage in ORDER:
            script("study-" + stage, "study", dest / "study", stage, "--execute")
            if stage == "stress":
                students = dest / "study" / "students"
                script(
                    "controlled",
                    "run_recovery",
                    dest / "recovery",
                    "--students",
                    students,
                    "--execute",
                )
                script(
                    "controlled-diff",
                    "run_recovery",
                    dest / "recovery",
                    "--students",
                    students,
                    "--verify",
                    "--reference",
                    "results/recovery",
                )
            if stage == "access":
                script(
                    "m3-remeasure",
                    "run_m3",
                    dest / "m3-fresh",
                    "--study",
                    dest / "study",
                    "--execute",
                )
                script("m3-check", "run_m3", dest / "m3-fresh", "--verify")
    return jobs


def numerical_identity():
    """Record worker dispatch inputs without host names, serials or toolchain paths."""
    cpu = dict(system=platform.system(), machine=platform.machine())
    if cpu["system"] == "Linux":
        try:
            first = Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0]
        except OSError:
            first = ""
        fields = {
            k.strip(): v.strip() for k, _, v in (s.partition(":") for s in first.splitlines())
        }
        for key in ("vendor_id", "cpu family", "model", "stepping"):
            if re.fullmatch(r"[A-Za-z0-9_]{1,24}", fields.get(key, "")):
                cpu[key] = fields[key]
        flags = fields.get("flags", "").split()
        cpu["simd"] = sorted({"avx", "avx2", "fma", "avx512f"}.intersection(flags))
    try:
        gcc = subprocess.check_output(
            ["gcc", "-dumpfullversion", "-dumpversion"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        gcc = ""
    inherited = ("OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES", "NPY_ENABLE_CPU_FEATURES")
    return dict(
        cpu=cpu,
        gcc=gcc if re.fullmatch(r"[0-9]+(?:\.[0-9]+){0,3}", gcc) else None,
        settings=CPU_ENV | {key: os.environ.get(key) for key in inherited},
    )


def identity():
    from importlib.metadata import version

    paths = [ROOT / "pyproject.toml", ROOT / ".gitattributes"]
    for folder in ("src", "scripts", "tests", "results", "notebooks", "docs", ".github"):
        paths.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and not set(p.parts) & {"__pycache__", ".ipynb_checkpoints", ".ruff_cache"}
            and not p.name.endswith(".pyc")
        )
    return dict(
        protocol="release-rehearsal-v1",
        python=sys.version.split()[0],
        numerical=numerical_identity(),
        versions={p: version(p) for p in ("numpy", "jax", "mujoco", "mujoco-mjx", "torch", "ruff")},
        source={
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)
        },
    )


def tree(path):
    return {
        f.relative_to(path).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(path.rglob("*"))
        if f.is_file() and f.name != "rehearsal.json"
    }


def execute(dest, jobs, resume=False):
    from stridecheck.cli import save

    ledger = dest / "rehearsal.json"
    common = dict(**identity(), jobs=dict(jobs))
    if resume:
        record = json.loads(ledger.read_bytes())
        if any(record.get(k) != v for k, v in common.items()) or record["files"] != tree(dest):
            raise ValueError(
                "Source, plan, numerical environment, software or run files changed. "
                "Use a new directory."
            )
        if record["status"] == "failed" or record["status"] == "running":
            raise ValueError(
                "Partial stage detected. Preserve its diagnostics and choose a fresh slot."
            )
    else:
        dest.mkdir(exist_ok=False, parents=True)
        (dest / "events").mkdir()
        record = dict(
            **common,
            completed=[],
            status="ready",
            files={},
            capability="development only",
            published=False,
        )
        save(ledger, record)
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src") + os.pathsep + str(ROOT),
        PYTHONDONTWRITEBYTECODE="1",
        **CPU_ENV,
        MPLBACKEND="Agg",
    )
    for idx, (name, args) in enumerate(jobs):
        if idx < len(record["completed"]):
            if record["completed"][idx]["stage"] != name:
                raise ValueError("Out of order receipt")
            continue
        log = dest / "events" / f"{idx:02d}-{name}.log"
        print(f"[{idx + 1}/{len(jobs)}] {name}  {log}", flush=True)
        record.update(status="running", stage=name)
        save(ledger, record)
        start = time.perf_counter()
        with log.open("xb") as stream:
            proc = subprocess.run(
                [sys.executable, *args], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT
            )
        event = dict(
            stage=name,
            exit=proc.returncode,
            elapsed_s=time.perf_counter() - start,
            utc=datetime.now(UTC).isoformat(),
        )
        if proc.returncode:
            record.update(status="failed", failure=event)
            save(ledger, record)
            print(log.read_text(errors="replace")[-2000:])
            proc.check_returncode()
        record["completed"].append(event)
        record.update(status="ready", files=tree(dest))
        save(ledger, record)
    record.update(status="complete")
    save(ledger, record)
    print("Rehearsal complete. Review diff logs and scientific limitations before sharing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--check-only", action="store_true", help="Recount stored results and run tests"
    )
    group.add_argument(
        "--full", action="store_true", help="Also retrain the full development study on CPU"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument(
        "--execute", action="store_true", help="Without this flag only print the plan"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue a verified receipt between completed stages"
    )
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.is_relative_to(ROOT) and not dest.is_relative_to(ROOT / "runs"):
        parser.error("Choose a runs/ slot or an output outside the source tree")
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    jobs = plan(dest, full=args.full, check_only=args.check_only, workers=args.workers)
    if not args.execute:
        print(json.dumps(dict(jobs), indent=2))
        return
    execute(dest, jobs, args.resume)


if __name__ == "__main__":
    main()

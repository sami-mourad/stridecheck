"""Run one predeclared development stage. Save commands and failures independently."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from stridecheck.analysis import read
from stridecheck.cli import _versions, digest, save

ORDER = (
    "m0",
    "m1",
    "restart",
    "size",
    "prior",
    "walk",
    "challenge",
    "walk-stress",
    "full",
    "amp",
    "critic-only",
    "blind",
    "access",
    "students",
    "stress",
    "films",
    "receipt",
)
ARMS = ("full", "amp", "critic-only", "blind")
ROOT = Path(__file__).resolve().parents[1]


def commands(root, stage, gpu=False, resume=False):
    accel = ["--gpu"] if gpu else []
    check = ["--require-gpu"] if gpu else []
    teacher = root / "full/fit/u000512"
    students = root / "students"
    if stage in ARMS:
        flags = {
            "amp": ["--motion", root / "prior/motion.npz"],
            "critic-only": ["--critic-only"],
            "blind": ["--blind"],
            "full": [],
        }
        return [
            (
                "run_m2",
                root / stage,
                *flags[stage],
                *accel,
                "--execute",
                *(["--resume"] if resume else []),
            ),
            ("score_m2", "--fit", root / stage / "fit", "--output", root / (stage + "-eval")),
        ]
    return {
        "m0": [("trace_m0", root / "m0"), ("trace_m0", root / "m0-repeat")],
        "m1": [
            ("run_m1", root / "ubuntu", "--plots", *accel),
            ("run_m1", root / "ubuntu", "--plots", "--stage", "smoke", *accel),
            (
                "audit_m1",
                root / "ubuntu",
                "--self-test",
                "--require-current",
                *check,
                "--output",
                root / "m1-ubuntu.json",
            ),
        ],
        "restart": [("calibrate", root / "restart", "--stage", "restart", "--execute", *accel)],
        "size": [
            ("calibrate", root / "size", "--stage", "size", "--batch", 16, "--execute", *accel),
            ("plot_calibration", root / "restart", root / "size", "--output", root / "calibration"),
        ],
        "prior": [("motion_prior", root / "prior")],
        "walk": [("learn_walk", root / "tracker", "--film")],
        "challenge": [
            ("challenge_walk", root / "challenge"),
            ("plot_walk", root / "tracker", root / "challenge", root / "walk-plot"),
        ],
        "walk-stress": [("stress_walk", root / "tracker", root / "walk-stress")],
        "access": [("audit_m3", root, root / "access", *check)],
        "students": [
            ("run_m4", teacher, students, "--full", "--extended", "--seed", 11),
            ("audit_m4", root / "history", "--students", students),
            ("plot_m4", students, root / "student-figures"),
        ],
        "stress": [
            ("run_m5", teacher, root / "stress", "--students", students, "--sweep"),
            ("score_m5", root / "stress-score", root / "stress"),
        ],
        "films": [
            ("film_walk", root / "challenge", root / "transfer"),
            (
                "film",
                "--teachers",
                *[root / "amp/fit" / f"u{n:06d}" for n in (2, 128, 512)],
                "--output",
                root / "prior-film",
                "--seed",
                83,
                "--straight",
            ),
            (
                "film_m4",
                teacher,
                students,
                root / "student-film",
                "--seed",
                202,
                "--delay-ms",
                40,
                "--policies",
                "temporal",
                "mlp",
                "single",
            ),
            ("film_m5", teacher, students, root / "stress", root / "adverse"),
        ],
        "receipt": [
            (
                "study_receipt",
                root,
                root / "receipt",
                *check,
                "--reference",
                "results/research/cpu.json",
            )
        ],
    }[stage]


def source():
    paths = [
        ROOT / "pyproject.toml",
        *(ROOT / "scripts").glob("*.py"),
        *(ROOT / "src/stridecheck").glob("*.py"),
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def execute(root, stage, jobs, gpu):
    if Path.cwd().resolve() != ROOT:
        raise ValueError("Use the repository root")
    root.mkdir(parents=True, exist_ok=True)
    logs = root / "events"
    logs.mkdir(exist_ok=True)
    settings = dict(
        protocol="research-pilot-v1",
        training="gpu" if gpu else "cpu",
        versions=_versions(),
        source=source(),
    )
    if (root / "study.json").exists():
        if read(root / "study.json") != settings:
            raise ValueError("Changed software, source or requested backend. Use a new run name.")
    else:
        if set(root.iterdir()) != {logs} or any(logs.iterdir()):
            raise ValueError("Choose a fresh study root")
        save(root / "study.json", settings)
        with (logs / "packages.txt").open("x") as f:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    if stage in ARMS or stage == "size":
        restart = read(root / "restart/prep.json")
        if (
            not restart["comparison"]["exact_match"]
            or restart["plan"]["backend"] != settings["training"]
        ):
            raise ValueError("Inspect the restart trial first")
        if stage in ARMS:
            size = read(root / "size/prep.json")
            if (
                size["plan"]["batch"] != 16
                or size["plan"]["backend"] != settings["training"]
                or size["rows"][0]["telemetry"]["steady_state_updates"] != 4
            ):
                raise ValueError("Calibrate the same shape and device first")
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        JAX_PLATFORMS="cpu",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        PYTHONPATH=str(ROOT / "src"),
        PYTHONNOUSERSITE="1",
        MPLBACKEND="Agg",
    )
    for name in ("PYTHONHOME", "JAX_PLATFORM_NAME"):
        env.pop(name, None)
    for i, (script, *args) in enumerate(jobs):
        if script == "film_m5" and not read(root / "stress/report.json")["adverse"]:
            print("No adverse M5 trial to replay")
            continue
        key = logs / f"{stage}-{i}-{time.time_ns()}"
        cmd = list(map(str, [sys.executable, f"scripts/{script}.py", *args]))
        event = dict(
            stage=stage,
            ordinal=i,
            command=cmd,
            started=datetime.now(UTC).isoformat(),
            exit_code=None,
        )
        save(key.with_suffix(".json"), event)
        begin = time.monotonic()
        with key.with_suffix(".log").open("x") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        event.update(
            exit_code=result.returncode,
            wall_s=time.monotonic() - begin,
            finished=datetime.now(UTC).isoformat(),
        )
        save(key.with_suffix(".json"), event)
        print(
            script,
            event["exit_code"],
            round(event["wall_s"], 2),
            "s",
            key.with_suffix(".log"),
            flush=True,
        )
        if result.returncode:
            print(key.with_suffix(".log").read_text(errors="replace")[-2400:])
            result.check_returncode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=ORDER)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.resume and a.stage not in ARMS:
        p.error("Resume only an interrupted teacher fit")
    jobs = commands(a.root.resolve(), a.stage, a.gpu, a.resume)
    print(json.dumps(jobs, default=str), flush=True)
    if a.execute:
        execute(a.root.resolve(), a.stage, jobs, a.gpu)

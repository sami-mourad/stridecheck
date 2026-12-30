"""Run small, isolated CLI stages. Never start student training without the smoke stage."""

import argparse
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from stridecheck.analysis import probe_series, read
from stridecheck.cli import save, verify


@contextmanager
def monitor(path, enabled):
    """Device-wide samples are separate from the JAX allocator peak."""
    if not enabled or not shutil.which("nvidia-smi"):
        yield
        return
    fields = "timestamp,index,name,utilization.gpu,memory.used,memory.total"
    with path.open("w", encoding="utf8") as stream:
        process = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=" + fields, "--format=csv", "-lms", "1000"],
            stdout=stream,
            stderr=subprocess.DEVNULL,
        )
        try:
            yield
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait()


def run(root, stage, gpu=False, *, plots=False, video=False):
    root = Path(root).resolve()
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    teacher = root / "teacher"
    smoke = root / "smoke"
    trace = root / "parity.json"

    def call(name, *args, accelerated=False):
        env = os.environ.copy()
        env.update(
            XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
        )
        if gpu and accelerated:
            env.pop("JAX_PLATFORMS", None)
        else:
            env["JAX_PLATFORMS"] = "cpu"
        command = list(map(str, [py, *args]))
        print("Running", name, flush=True)
        log = logs / (name + ".log")
        with log.open("a", encoding="utf8") as stream:
            print(command, file=stream, flush=True)
            with monitor(logs / f"{name}-gpu.csv", gpu and name in ("teacher", "parity")):
                result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
            print("exit", result.returncode, file=stream)
        if result.returncode or name in ("preflight", "check", "parity"):
            print(log.read_text(encoding="utf8", errors="replace")[-3500:])
        result.check_returncode()

    def cli(name, action, path, *args):
        call(name, "-m", "stridecheck", action, path, *args, accelerated=action == "teacher")

    if stage == "teacher":
        if teacher.exists():
            raise FileExistsError("Choose a fresh evidence root. Existing teachers are protected.")
        if gpu:
            call("preflight", "scripts/gpu_preflight.py", root / "gpu.json", accelerated=True)
        call("parity", "scripts/check_parity.py", trace, accelerated=True)
        if gpu and read(trace)["backend"] != "gpu":
            raise RuntimeError("GPU parity fell back to CPU")
        cli(
            "teacher",
            "teacher",
            teacher,
            "--batch",
            4,
            "--horizon",
            16,
            "--updates",
            2,
            "--seed",
            0,
        )
        if gpu and read(teacher / "teacher.json")["backend"] != "gpu":
            raise RuntimeError("GPU training fell back to CPU")
        cli("probe", "probe", teacher, "--seeds", 81, 82, 83, 84, 85, "--horizon", 250)
        cli("verify-teacher", "verify", teacher)
        points = probe_series(teacher)
        save(root / "probe_series.json", points)
        print(points)
        if plots:
            call(
                "plot-probes",
                "scripts/plot_m1.py",
                "--probe",
                teacher,
                "--parity",
                trace,
                "--output",
                root / "figures",
            )
        print("Stopped at the teacher probe. The smoke stage is optional.")
        return

    verify(teacher)
    if smoke.exists() or (root / "replay250").exists():
        raise FileExistsError("Choose a fresh root to repeat the smoke run.")
    if not read(trace)["passed"] or not probe_series(teacher)[-1]["verified_against_weights"]:
        raise ValueError("Unverified teacher or failed parity")
    shutil.copytree(teacher, smoke)
    cli(
        "student",
        "student",
        smoke,
        "--rounds",
        2,
        "--samples",
        64,
        "--epochs",
        2,
        "--device",
        "cpu",
    )
    replay = root / "replay250"
    shutil.copytree(smoke, replay)
    for directory, horizon in ((smoke, 50), (replay, 250)):
        cli(
            f"audit-{horizon}",
            "audit",
            directory,
            "--seeds",
            201,
            202,
            203,
            "--horizon",
            horizon,
            "--pushes",
            0,
            1,
        )
        if video and horizon == 250:
            cli("video", "video", directory, "--seed", 201, "--horizon", 250)
        cli(f"verify-{horizon}", "verify", directory)
        call(
            f"analysis-{horizon}",
            "scripts/analyze_audit.py",
            directory,
            "--output",
            root / f"audit_{horizon}.json",
        )
    call("check", "scripts/check_smoke.py", smoke, trace, *(["--gpu"] if gpu else []))
    call("compare", "scripts/compare_m1.py", root, "--output", root / "receipt.json")
    if plots:
        call(
            "plots",
            "scripts/plot_m1.py",
            "--probe",
            teacher,
            "--short",
            smoke,
            "--audit",
            replay,
            "--parity",
            trace,
            "--output",
            root / "figures",
        )
    print(read(root / "audit_250.json")["minimal_results"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", choices=("teacher", "smoke"), default="teacher")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    run(args.root, args.stage, args.gpu, plots=args.plots, video=args.video)

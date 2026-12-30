"""Bounded M2 preparation using the reference teacher. Prints a plan unless --execute is given."""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def write(p, value):
    with p.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def compare(left, right):
    """Compare learnable and simulator state. Ignore timing and performance metadata."""
    import numpy as np
    from flax.serialization import msgpack_restore

    a, b = [msgpack_restore(p.read_bytes()) for p in (left, right)]
    if a["config"] != b["config"]:
        raise ValueError("Checkpoint configuration mismatch")
    errors = {}

    def check(x, y, name):
        if isinstance(x, dict):
            if not isinstance(y, dict) or x.keys() != y.keys():
                raise ValueError(name)
            for k in x:
                check(x[k], y[k], name + "/" + str(k))
        elif isinstance(x, (tuple, list)):
            for i, (u, v) in enumerate(zip(x, y, strict=True)):
                check(u, v, name + "/" + str(i))
        elif x is None and y is None:
            return
        else:
            x, y = np.asarray(x), np.asarray(y)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(name)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Nonfinite " + name)
            if not np.array_equal(x, y):
                errors[name] = float(np.max(np.abs(x.astype(float) - y.astype(float))))

    for key in ("policy", "world", "key", "disc"):
        check(a[key], b[key], key)
    return {"exact_match": not errors, "differing_arrays_max_absolute_error": errors}


def build(stage, batch):
    if stage == "restart":
        if batch != 16:
            raise ValueError("Restart trial uses B=16")
        return [("split", 1, False), ("split", 2, True), ("continuous", 2, False)]
    return [("sizing", 5, False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--stage", choices=("restart", "size"), default="restart")
    ap.add_argument(
        "--batch", type=int, choices=(16, 64, 128, 256, 512, 1024, 2048, 4096), default=16
    )
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    root = a.root.resolve()
    src = Path.cwd()
    jobs = build(a.stage, a.batch)
    backend = "gpu" if a.gpu else "cpu"
    plan = {
        "stage": a.stage,
        "backend": backend,
        "batch": a.batch,
        "horizon": 24,
        "seed": 0,
        "transitions_per_update": a.batch * 24,
        "jobs": jobs,
        "prior": "disabled",
    }
    print(json.dumps(plan, indent=2), flush=True)
    if not a.execute:
        print("Plan only. No run directory created.")
        return
    import stridecheck

    if Path(stridecheck.__file__).resolve().parent != src / "src/stridecheck":
        raise RuntimeError("Start in the reference repo with its editable install")
    root.mkdir(parents=True, exist_ok=False)
    write(root / "plan.json", plan)
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for var in ("JAX_PLATFORM_NAME", "JAX_PLATFORMS", "PYTHONPATH", "PYTHONHOME"):
        env.pop(var, None)

    def call(name, args, gpu=False):
        cmd = [sys.executable, *map(str, args)]
        runtime = dict(env, PYTHONPATH=str(src / "src"), PYTHONNOUSERSITE="1")
        if not gpu:
            runtime["JAX_PLATFORMS"] = "cpu"
        print(name, flush=True)
        start = time.perf_counter()
        with (root / (name + ".log")).open("x") as log:
            print(cmd, file=log, flush=True)
            rc = subprocess.run(
                cmd, check=False, env=runtime, stdout=log, stderr=subprocess.STDOUT
            ).returncode
        elapsed = time.perf_counter() - start
        write(
            root / (name + ".status.json"),
            {"argv": cmd, "exit_code": rc, "elapsed_s": elapsed},
        )
        if rc:
            raise RuntimeError(f"See {root}/{name}.log")
        return elapsed

    if a.gpu and shutil.which("nvidia-smi"):
        for field in ["name,driver_version,memory.total,memory.free"]:
            with (root / "device.csv").open("x") as stream:
                subprocess.run(
                    ["nvidia-smi", "--query-gpu=" + field, "--format=csv"],
                    stdout=stream,
                    check=True,
                )
    if a.gpu:
        call("preflight", ["scripts/gpu_preflight.py", root / "gpu.json"], True)
    call("parity", ["scripts/check_parity.py", root / "parity.json"], a.gpu)
    parity = json.loads((root / "parity.json").read_text())
    if parity["backend"] != backend or not parity["passed"]:
        raise ValueError("Parity/backend")
    rows = []
    for folder, target, resume in jobs:
        out = root / folder
        tag = f"{folder}-{target}"
        args = [
            "-m",
            "stridecheck",
            "teacher",
            out,
            "--batch",
            a.batch,
            "--horizon",
            24,
            "--seed",
            0,
            "--updates",
            target,
        ]
        elapsed = call(tag, args + (["--resume"] if resume else []), a.gpu)
        call(tag + "-verify", ["-m", "stridecheck", "verify", out])
        t = json.loads((out / "teacher.json").read_text())
        if (t["backend"], t["steps"], t["prior"], t["updates"]) != (
            backend,
            a.batch * 24 * target,
            "disabled",
            target,
        ):
            raise ValueError("Teacher identity or budget")
        sysinfo = t["systems_telemetry"]
        if sysinfo["cold_updates"] != ([1, 2] if resume else [1]):
            raise ValueError("Unexpected restart markers")
        if not all(
            math.isfinite(x[k])
            for x in t["metrics"]
            for k in ("grad_norm", "policy_loss", "value_loss", "approx_kl")
        ):
            raise ValueError("Nonfinite metrics")
        if not resume and folder == "split":
            for n in (
                "teacher.msgpack",
                "teacher.json",
                "manifest.json",
                "checkpoint.timing",
            ):
                (root / ("before-resume-" + n)).write_bytes((out / n).read_bytes())
        rows.append(
            {
                "job": tag,
                "cumulative_transitions": t["steps"],
                "device": t["device"],
                "process_seconds": elapsed,
                "telemetry": sysinfo,
                "metrics": t["metrics"],
            }
        )
    result = {"plan": plan, "rows": rows}
    if a.stage == "restart":
        result["comparison"] = compare(
            root / "split/teacher.msgpack", root / "continuous/teacher.msgpack"
        )

        # Counter, optimizer, key and simulator state are compared above.
        # Check equal non-timing diagnostics independently.
        def scientific(metrics):
            ignored = {
                "gpu_peak_bytes",
                "checkpoint_seconds",
                "update_seconds",
                "first_update_this_process",
                "control_steps_per_second",
            }
            return [{k: v for k, v in row.items() if k not in ignored} for row in metrics]

        identical = scientific(rows[1]["metrics"]) == scientific(rows[2]["metrics"])
        result["comparison"]["metrics_match"] = identical
        result["comparison"]["exact_match"] &= identical
    write(root / "prep.json", result)
    if a.stage == "restart" and not result["comparison"]["exact_match"]:
        raise RuntimeError("Investigate state differences in prep.json before scaling")
    print(root / "prep.json")


if __name__ == "__main__":
    main()

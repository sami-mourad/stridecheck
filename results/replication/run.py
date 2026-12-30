"""Replicate native transfer on eight new development starts. Save measurements only."""

import argparse
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import mujoco
import numpy as np

from stridecheck.cli import digest
from stridecheck.delay.evaluate import prior
from stridecheck.walking import student, transfer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STARTS = tuple(range(61001, 61009))
PROTOCOL = "fbc1083a39e65c2997683dd41a484beefbeed20c14fccec1cca3eb04e68ab466"


def sources():
    package = ROOT / "src/stridecheck"
    files = [
        *package.rglob("*.py"),
        package / "phase/step.c",
        ROOT / "results/delay/previous.json",
        ROOT / "results/phase/learning.csv",
        ROOT / "results/development/steps/plan-250.csv",
        HERE / "run.py",
        HERE / "protocol.md",
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def main(out):
    settings = {
        k: os.getenv(k)
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_CORETYPE",
            "NPY_DISABLE_CPU_FEATURES",
        )
    }
    if any(v != "1" for k, v in settings.items() if k.endswith("_NUM_THREADS")):
        raise ValueError("Set OMP, OPENBLAS and MKL thread counts to 1 before starting Python")
    if Path(student.__file__).resolve() != ROOT / "src/stridecheck/walking/student.py":
        raise ValueError("Use the repository source on PYTHONPATH")
    if student.FITS != (11, 29) or any(
        set(STARTS) & set(student.reset_ids(s)) for s in student.FITS
    ):
        raise ValueError("Unexpected student grid")
    source = sources()
    if source["results/replication/protocol.md"] != PROTOCOL:
        raise ValueError("Protocol changed")
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "plan.json",
        dict(
            source=source,
            starts=STARTS,
            donors=[0, 1, 2],
            fits=student.FITS,
            arms=transfer.ARMS,
            delays_ms=[0, 20, 40],
            started_utc=datetime.now(UTC).isoformat(),
            runtime=dict(
                python=platform.python_version(),
                numpy=np.__version__,
                mujoco=mujoco.__version__,
                system=platform.system(),
                machine=platform.machine(),
                gcc=subprocess.check_output(
                    ["gcc", "-dumpfullversion", "-dumpversion"], text=True
                ).strip(),
                settings=settings,
                native_batch_threads=4,
            ),
        ),
    )
    start = time.perf_counter()
    timings = []
    teachers = json.loads((ROOT / "results/delay/previous.json").read_bytes())
    for donor in range(3):
        tick = time.perf_counter()
        weights = prior(donor)
        setup = time.perf_counter() - tick
        models, training, fit_s = {}, [], []
        for seed in student.FITS:
            tick = time.perf_counter()
            models[seed], ledger = student.fit(weights, seed)
            fit_s.append(time.perf_counter() - tick)
            training.append(ledger)
            print("donor", donor, "fit", seed, "seconds", round(fit_s[-1], 2), flush=True)
        save(
            out / f"training-{donor}.json",
            dict(donor=donor, actor_sha256=teachers[str(donor)]["actor_sha256"], fits=training),
        )
        tick = time.perf_counter()
        rows = transfer.run(transfer.factories(weights, models), STARTS)
        score_s = time.perf_counter() - tick
        passes = transfer.summarize(rows, STARTS, [], [])["passes"]
        save(out / f"episodes-{donor}.json", rows)
        timings.append(dict(donor=donor, prior_s=setup, fit_s=fit_s, score_s=score_s))
        print("donor", donor, passes, flush=True)
    if source != sources():
        raise ValueError("Source changed during replication")
    files = {p.name: digest(p) for p in sorted(out.glob("*.json"))}
    save(
        out / "receipt.json",
        dict(sha256=files, elapsed_s=time.perf_counter() - start, timings=timings),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)

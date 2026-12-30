"""Post-study retention check. A fixed clean controller and the mean of three learned schedules."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..analysis import read
from ..cli import digest, save, verify
from .control import Controller
from .evaluate import MATCHED, episode, prior
from .train import POINTS, load
from .train import PROTOCOL as MIXED_PROTOCOL

FRESH = tuple(range(1201, 1251))
PROTOCOL = "delay-retention-v1"


def combine(fits):
    """Average all three final matrices once, before amplitude and motor clipping."""
    matrices = {}
    seen = None
    for path in fits:
        plan, weights = load(path)
        common = {k: v for k, v in plan.items() if k not in ("seed", "threads", "platform")}
        if (
            plan["seed"] in matrices
            or plan["protocol"] != MIXED_PROTOCOL
            or plan["mode"] != "calibrated"
            or plan["backend"] != "native"
            or plan["points"] != list(POINTS)
            or (seen is not None and seen != common)
        ):
            raise ValueError("Expected three matched final native fits")
        seen = common
        matrices[plan["seed"]] = weights[POINTS[-1]]
    if set(matrices) != {0, 1, 2}:
        raise ValueError("Require seeds 0, 1 and 2")
    return np.mean([matrices[i] for i in range(3)], axis=0)


def controller(weights, lag, clean_seed=0):
    """Keep the prior actor at zero delay. Use the learned mean for either delayed queue."""
    return Controller(
        weights if lag else prior(clean_seed), lag, "calibrated" if lag else "unaware"
    )


def _trial(task):
    w, policy, lag, seeds = task
    if policy == "retained":
        actor = controller(w, lag)
    elif policy == "shared":
        actor = Controller(w, lag, "calibrated")
    else:
        actor = Controller(prior(0), lag, "calibrated")
    return [dict(policy=policy, **episode(actor, seed, lag, 0)[0]) for seed in seeds]


def run(fits, output, workers=2):
    if not 1 <= workers <= 8:
        raise ValueError("Expected 1–8 workers")
    w = combine(fits)
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    # 'shared' at positive lag is identical to 'retained'. Replay only once.
    tasks = [
        (w, pol, d, group[i : i + 10])
        for pol in ("retained", "prior_forecast", "shared")
        for d in range(3 if pol != "shared" else 1)
        for group in (MATCHED, FRESH)
        for i in range(0, len(group), 10)
    ]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        rows = [r for part in pool.map(_trial, tasks) for r in part]
    summary = []
    for split, seeds in (("matched", MATCHED), ("fresh", FRESH)):
        for d in range(3):
            sample = {
                p: {
                    r["seed"]: r
                    for r in rows
                    if r["seed"] in seeds and r["policy"] == p and r["lag"] == d
                }
                for p in ("retained", "prior_forecast", "shared")
            }
            a, b = sample["retained"], sample["prior_forecast"]
            if not d and any(a[s]["trace_sha256"] != b[s]["trace_sha256"] for s in seeds):
                raise ValueError("Clean trace regression")
            if any(a[s]["start_sha256"] != b[s]["start_sha256"] for s in seeds):
                raise ValueError("Start mismatch")
            passed = {s for s in seeds if a[s]["walking"]}
            baseline = {s for s in seeds if b[s]["walking"]}
            summary.append(
                dict(
                    split=split,
                    delay_ms=20 * d,
                    n=len(seeds),
                    retained=len(passed),
                    prior_forecast=len(baseline),
                    shared=len(passed)
                    if d
                    else sum(r["walking"] for r in sample["shared"].values()),
                    gained=sorted(passed - baseline),
                    lost=sorted(baseline - passed),
                )
            )
    save(output / "episodes.json", rows)
    save(
        output / "summary.json",
        dict(
            protocol=PROTOCOL,
            source=digest(__file__),
            mean=w.tolist(),
            fits={
                str(read(Path(p) / "plan.json")["seed"]): digest(Path(p) / "manifest.json")
                for p in fits
            },
            clean_seed=0,
            groups=summary,
        ),
    )
    save(
        output / "manifest.json",
        dict(
            protocol=PROTOCOL,
            sha256={p: digest(output / p) for p in ("episodes.json", "summary.json")},
        ),
    )
    verify(output)
    for r in summary:
        print(r)

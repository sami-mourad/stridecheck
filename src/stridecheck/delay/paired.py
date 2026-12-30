"""Final-checkpoint, equal-transition comparison under identical inference rules."""

import math
import multiprocessing as mp
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from ..analysis import read
from ..cli import digest, save, verify
from ..gait import STRAIGHT, _walking
from . import evaluate, train
from .control import Controller

PROTOCOL = "paired-ppo-v1"
ARMS = {"clean": train.CLEAN_PROTOCOL, "mixed": train.PROTOCOL}
MODES = ("calibrated", "nominal", "advance", "unaware")
SEEDS = evaluate.MATCHED
HASH = re.compile("[0-9a-f]{64}")
FINAL = train.POINTS[-1]
FILES = {"plan.json", "episodes.json", "report.json"}


def grid():
    # No queue means all four inference rules coincide. Run this control once.
    yield "calibrated", 0
    for delay in (20, 40):
        for mode in MODES:
            yield mode, delay


def validate_plans(plans):
    """Only the training queues and their protocol labels may differ between arms."""
    cfg = plans["clean"]
    backend = cfg["backend"]
    if (
        backend not in ("native", "mjx")
        or type(cfg["seed"]) is not int
        or cfg["seed"] not in range(3)
        or not 1 <= cfg["threads"] <= 64
        or cfg["platform"]["optimizer"] != "cpu"
        or cfg["platform"]["forecast"] != "native-cpu"
        or cfg["platform"]["plant"] not in ("cpu", "gpu")
        or not cfg["platform"]["device"]
        or (backend == "mjx" and not HASH.fullmatch(cfg["parity_sha256"] or ""))
        or (backend == "native" and (cfg["parity_sha256"] or cfg["platform"]["plant"] != "cpu"))
    ):
        raise ValueError("Invalid paired host or training seed")
    common = dict(
        points=list(train.POINTS),
        arm="tracking",
        mode="calibrated",
        batch=64,
        horizon=8,
        seed=cfg["seed"],
        threads=cfg["threads"],
        noise=0.27,
        lr=0.09,
        reference=train.PLAN,
        backend=backend,
        source=train.sources(backend),
        parity_sha256=cfg["parity_sha256"],
        delays_ms=[0, 20, 40],
        epochs=4,
        minibatch=256,
        gamma=0.98,
        gae=0.95,
        clip=0.2,
        platform=cfg["platform"],
    )
    expected = {
        arm: dict(common, protocol=protocol, lanes=train.LANES[protocol])
        for arm, protocol in ARMS.items()
    }
    if plans != expected:
        raise ValueError("Need a clean and a mixed fit with the same seed, budget, host and source")


def _budget(arm):
    return dict(
        plant_ticks=327680,
        optimizer_steps_per_network=5120,
        by_delay=[327680, 0, 0] if arm == "clean" else [81920, 81920, 163840],
        forecast_ticks=0 if arm == "clean" else 409600,
    )


def _record(root, arm):
    cfg, actors = train.load(root)
    folder = root / f"u{FINAL:06d}"
    if list(actors) != list(train.POINTS):
        raise ValueError("A two-update smoke run cannot substitute for the final checkpoint")
    metrics = read(folder / "metrics.json")
    evidence = dict(
        manifest=digest(root / "manifest.json"),
        actor=digest(folder / "actor.npz"),
        elapsed_s=metrics["elapsed_s"],
        setup_s=metrics["setup_s"],
        budget=dict(
            plant_ticks=metrics["steps"],
            optimizer_steps_per_network=metrics["optimizer_steps"],
            by_delay=metrics["train_steps_by_delay"],
            forecast_ticks=metrics["forecast_steps"],
        ),
    )
    if evidence["budget"] != _budget(arm):
        raise ValueError("Incorrect arm or budget")
    return cfg, evidence, actors[FINAL]


def _score(job):
    arm, weights, mode, delay = job
    actor = Controller(weights, delay // 20, mode)
    return [
        dict(arm=arm, mode=mode, **evaluate.episode(actor, seed, delay // 20, 0)[0])
        for seed in SEEDS
    ]


def _validate_row(r):
    n, ticks = r["steps"], r["switch_ticks"]
    if (
        not HASH.fullmatch(r["start_sha256"])
        or not HASH.fullmatch(r["trace_sha256"])
        or r["delay_ms"] != r["lag"] * 20
        or r["pulse"] != 0
        or r["pulse_ticks"] != 0
        or r["impulse_ns"] != 0
        or type(n) is not int
        or not 1 <= n <= 250
        or type(r["truncated"]) is not bool
        or type(r["terminated"]) is not bool
        or r["terminated"] == r["truncated"]
        or (r["truncated"] and n != 250)
        or len(ticks) != r["switches"]
        or any(type(t) is not int or not 4 <= t <= n - 2 for t in ticks)
        or any(b - a < 3 for a, b in zip(ticks, ticks[1:], strict=False))
        or not 0 <= r["contact"] <= 1
        or (r["slip"] is None) != (r["contact"] == 0)
        or (r["slip"] is not None and not 0 <= r["slip"] < math.inf)
        or not 0 <= r["tracking_rmse"] < math.inf
        or not all(math.isfinite(r[k]) for k in ("progress_m", "gap", "return", "reach"))
    ):
        raise ValueError("Invalid gait, pulse or episode endpoint")
    passed = _walking(
        dict(
            **r,
            support_switches=len(ticks),
            command=STRAIGHT,
            contact_fraction=r["contact"],
            slip_m_s=r["slip"],
        )
    )
    if passed is not r["walking"]:
        raise ValueError("Walking decision disagrees with contact events or endpoint")


def index(rows):
    todo = {(arm, mode, d, s) for arm in ARMS for mode, d in grid() for s in SEEDS}
    starts, by = {}, {}
    for r in rows:
        k = (r["arm"], r["mode"], r["delay_ms"], r["seed"])
        if k not in todo or starts.setdefault(k[-1], r["start_sha256"]) != r["start_sha256"]:
            raise ValueError("Unmatched initial state, duplicate, or unexpected trial")
        _validate_row(r)
        todo.remove(k)
        by[k] = r
    if todo or len(set(starts.values())) != len(SEEDS):
        raise ValueError("Missing trial or repeated reset")
    return by


def summarize(rows, plans):
    validate_plans(plans)
    by = index(rows)
    contrasts = []
    for mode, d in grid():
        pair = [(by["clean", mode, d, s], by["mixed", mode, d, s]) for s in SEEDS]
        gains = [a["seed"] for a, b in pair if b["walking"] and not a["walking"]]
        losses = [a["seed"] for a, b in pair if a["walking"] and not b["walking"]]
        contrasts.append(
            dict(
                mode=mode,
                delay_ms=d,
                n=len(pair),
                clean=sum(a["walking"] for a, _ in pair),
                mixed=sum(b["walking"] for _, b in pair),
                gains=gains,
                losses=losses,
                ties=len(pair) - len(gains) - len(losses),
                mean_tick_delta=fmean(b["steps"] - a["steps"] for a, b in pair),
                mean_progress_delta_m=fmean(b["progress_m"] - a["progress_m"] for a, b in pair),
                mean_rmse_delta=fmean(b["tracking_rmse"] - a["tracking_rmse"] for a, b in pair),
            )
        )
    cfg = plans["clean"]
    return dict(
        protocol=PROTOCOL,
        seed=cfg["seed"],
        backend=cfg["backend"],
        episodes=len(rows),
        contrasts=contrasts,
    )


def _source():
    return {k: digest(Path(__file__).with_name(k)) for k in ("paired.py", "evaluate.py")}


def run(clean, mixed, output, workers=2):
    if not 1 <= workers <= 8:
        raise ValueError("Expected 1 to 8 scoring workers")
    plans, evidence, weights = {}, {}, {}
    for arm, source in (("clean", clean), ("mixed", mixed)):
        if output.resolve().is_relative_to(source.resolve()):
            raise ValueError("Keep the output separate from the source fit")
        plans[arm], evidence[arm], weights[arm] = _record(source, arm)
    validate_plans(plans)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "plan.json", dict(plans=plans, fits=evidence, source=_source()))
    jobs = [(arm, weights[arm], mode, d) for arm in ARMS for mode, d in grid()]
    if workers == 1:
        rows = [r for job in jobs for r in _score(job)]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            rows = [r for chunk in pool.map(_score, jobs) for r in chunk]
    report = summarize(rows, plans)
    save(output / "episodes.json", rows)
    save(output / "report.json", report)
    save(
        output / "manifest.json",
        dict(protocol=PROTOCOL, sha256={f: digest(output / f) for f in sorted(FILES)}),
    )
    return checked(output)[0]


def checked(output):
    manifest = verify(output)
    plan = read(output / "plan.json")
    if (
        manifest.get("protocol") != PROTOCOL
        or set(manifest["sha256"]) != FILES
        or plan["source"] != _source()
        or set(plan["fits"]) != set(ARMS)
    ):
        raise ValueError("Wrong protocol, scorer or incomplete comparison")
    for arm, fit in plan["fits"].items():
        if (
            fit["budget"] != _budget(arm)
            or not HASH.fullmatch(fit["manifest"])
            or not HASH.fullmatch(fit["actor"])
            or not 0 < fit["elapsed_s"] < math.inf
            or not 0 <= fit["setup_s"] < math.inf
        ):
            raise ValueError("Training receipt failed")
    rows = read(output / "episodes.json")
    report = summarize(rows, plan["plans"])
    if report != read(output / "report.json"):
        raise ValueError("Stored report does not match paired outcomes")
    return report, rows


def diff(output, reference):
    result, actual = checked(output)
    baseline, expected = checked(reference)
    if result["seed"] != baseline["seed"]:
        raise ValueError("Reference belongs to a different training seed")
    obs, ref = index(actual), index(expected)
    if any(obs[k]["start_sha256"] != ref[k]["start_sha256"] for k in obs):
        raise ValueError("Reference reset mismatch")
    return dict(
        seed=result["seed"],
        reference_backend=baseline["backend"],
        backend=result["backend"],
        changed_traces=sum(obs[k]["trace_sha256"] != ref[k]["trace_sha256"] for k in obs),
        walking_flips=[
            dict(arm=arm, mode=mode, delay_ms=d, seed=s, walking=r["walking"])
            for (arm, mode, d, s), r in obs.items()
            if r["walking"] != ref[arm, mode, d, s]["walking"]
        ],
        reference=baseline["contrasts"],
        observed=result["contrasts"],
    )

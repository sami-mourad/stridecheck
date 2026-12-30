"""Measure feedback, the response detector and transfer on matched native starts."""

from functools import partial
from statistics import fmean

from ..delay.control import Controller
from ..delay.evaluate import episode
from ..delay.paired import _validate_row
from .student import FITS, PublicActor

MODES = ("student", "playback", "immediate")
ARMS = ["teacher", *(f"{mode}_{seed}" for mode in MODES for seed in FITS)]
RECOVERY_ARMS = ARMS[: 1 + len(FITS)]


def _public(model, mode, _lag):
    # This boundary intentionally discards the actual actuator delay.
    return PublicActor(model, mode)


def factories(weights, students):
    return {
        "teacher": lambda lag: Controller(weights, lag, "calibrated"),
        **{
            f"{mode}_{seed}": partial(_public, students[seed], mode)
            for mode in MODES
            for seed in FITS
        },
    }


def run(actors, seeds):
    rows = []
    for name, factory in actors.items():
        for lag in range(3):
            for seed in seeds:
                actor = factory(lag)
                row = episode(actor, seed, lag, 0)[0]
                inferred = None if name == "teacher" else actor.controller.head * 20
                rows.append(dict(arm=name, selected_ms=inferred, **row))
    return rows


def summarize(rows, seeds, information, branches):
    by = {}
    expected = {(a, s, d) for a in ARMS for s in seeds for d in (0, 20, 40)}
    for r in rows:
        key = r["arm"], r["seed"], r["delay_ms"]
        if key not in expected or type(key[1]) is not int or type(key[2]) is not int:
            raise ValueError("Unexpected or duplicate transfer episode")
        expected.remove(key)
        _validate_row(r)
        ms = r["selected_ms"]
        if key[0] == "teacher":
            if ms is not None:
                raise ValueError("Teacher cannot report a student response")
        elif (
            type(ms) is not int or ms not in (0, 20, 40) or (key[0].startswith("immediate") and ms)
        ):
            raise ValueError("Invalid response head")
        by[key] = r
    if expected:
        raise ValueError("Incomplete transfer grid")
    for r in information:
        if r["delay_ms"] == r["assumed_ms"]:
            teacher = by["teacher", r["seed"], r["delay_ms"]]
            if any(r[k] != v for k, v in teacher.items() if k not in ("arm", "selected_ms")):
                raise ValueError("Teacher changed between information and transfer")
    for r in branches:
        if r["treatment"] == "sham":
            same = by[r["arm"], r["seed"], r["delay_ms"]]
            if any(same[k] != r[k] for k in ("trace_sha256", "walking", "steps", "terminated")):
                raise ValueError("Sham differs from unloaded transfer")
    passes = {a: [] for a in ARMS}
    groups = []
    for arm in ARMS:
        for ms in (0, 20, 40):
            pairs = [(by["teacher", s, ms], by[arm, s, ms]) for s in seeds]
            if any(b["start_sha256"] != r["start_sha256"] for b, r in pairs):
                raise ValueError("Different reset from teacher")
            walking = sum(r["walking"] for _, r in pairs)
            passes[arm].append(walking)
            groups.append(
                dict(
                    arm=arm,
                    delay_ms=ms,
                    starts=len(seeds),
                    walking=walking,
                    survived=sum(r["truncated"] for _, r in pairs),
                    correct_head=None
                    if arm == "teacher"
                    else sum(r["selected_ms"] == ms for _, r in pairs),
                    gains=[r["seed"] for b, r in pairs if r["walking"] and not b["walking"]],
                    losses=[r["seed"] for b, r in pairs if b["walking"] and not r["walking"]],
                    mean_progress_m=fmean(r["progress_m"] for _, r in pairs),
                    mean_tracking_rmse=fmean(r["tracking_rmse"] for _, r in pairs),
                    mean_steps=fmean(r["steps"] for _, r in pairs),
                )
            )
    return dict(episodes=len(rows), passes=passes, groups=groups)

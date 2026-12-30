"""Intervention grid and paired, within-state summaries."""

from hashlib import sha256
from itertools import product
from statistics import fmean

import numpy as np

from ..student import History
from ..world import CPUWorld
from .protocol import (
    ACTION,
    DURATION,
    DWELL,
    PROTOCOL,
    RESPONSE,
    SCRIPT,
    STUDENTS,
    TRANSIENT,
    assignments,
    endpoint,
    fingerprint,
    fork,
    in_band,
    roll,
)


def _run_state(cell, key, actors, traces, replay):
    onset = cell["onset"]
    lag = cell["delay_ms"] // 20
    env = CPUWorld(cell["seed"], cell["friction"], lag, onset + RESPONSE, push_scale=cell["push"])
    history = History()
    if cell["cohort"] == "stance":
        env.state = env.state._replace(cmd=np.zeros(3))

    def measure(name, world, context, arm, limit, duration):
        tape = None if replay is None else replay[name]
        actor = (lambda _: SCRIPT) if arm == "script" else actors.get(arm)
        traces[name] = roll(world, context, actor, limit, duration, tape)
        return traces[name]

    pre = measure(key, env, history, cell["donor"], onset, 0)
    stamp = fingerprint(env, history)
    reached = not env.done
    eligible = reached and bool(in_band(pre[-DWELL:]).all())
    prefix = dict(
        id=key,
        **cell,
        reached=reached,
        prefix_steps=len(pre),
        eligible=eligible,
        prefix_sha256=sha256(pre.tobytes()).hexdigest(),
        **stamp,
    )
    rows = []
    if reached:
        first, loaded = {}, {}
        for arm, treatment in product(STUDENTS, DURATION):
            branch, context = fork(env, history)
            if fingerprint(branch, context) != stamp:
                raise ValueError("Branch state, history or pending actions changed")
            name = f"{key}_{arm}_{treatment}"
            trace = measure(name, branch, context, arm, RESPONSE, DURATION[treatment])
            if not np.array_equal(first.setdefault(arm, trace[0, ACTION]), trace[0, ACTION]):
                raise ValueError("Policy anticipates the intervention")
            if DURATION[treatment] and not np.array_equal(
                loaded.setdefault(arm, trace[:TRANSIENT]), trace[:TRANSIENT]
            ):
                raise ValueError("Loaded branches differ before force release")
            issued = np.vstack([pre[:, ACTION], trace[:, ACTION]])
            if not np.array_equal(trace[:, -17:], issued[onset - lag : onset - lag + len(trace)]):
                raise ValueError("FIFO diverged from the donor and issued actions")
            rows.append(
                dict(**prefix, policy=arm, treatment=treatment, **endpoint(trace, eligible))
            )
            branch.close()
    env.close()
    return prefix, rows


def pairs(rows):
    grid = {(r["id"], r["policy"], r["treatment"]): r for r in rows}
    ids = sorted({r["id"] for r in rows})
    if len(grid) != len(rows) or set(grid) != set(product(ids, STUDENTS, DURATION)):
        raise ValueError("Incomplete or duplicated recovery grid")
    for key, treatment in product(ids, ("transient", "sustained")):
        anchor = grid[key, "temporal", "control"]
        result = {
            k: anchor[k]
            for k in ("id", "cohort", "seed", "friction", "delay_ms", "push", "donor", "eligible")
        }
        result["treatment"] = treatment
        for arm in STUDENTS:
            base, treatment_row = grid[key, arm, "control"], grid[key, arm, treatment]
            for r in (base, treatment_row):
                if any(
                    r[k] != anchor[k] for k in ("state_sha256", "history_sha256", "fifo_sha256")
                ):
                    raise ValueError("Unmatched hand-load state")
            result.update(
                {
                    f"{arm}_control_steps": base["steps"],
                    f"{arm}_steps": treatment_row["steps"],
                    f"{arm}_effect_ticks": treatment_row["steps"] - base["steps"],
                    f"{arm}_control_survived": base["survived"],
                    f"{arm}_survived": treatment_row["survived"],
                    f"{arm}_control_response": base["response"],
                    f"{arm}_response": treatment_row["response"],
                }
            )
        result["difference_in_effects_ticks"] = (
            result["delay_effect_ticks"] - result["temporal_effect_ticks"]
        )
        yield result


def _contrast(group, cohort, delay_ms, treatment):
    result = dict(
        cohort=cohort,
        delay_ms=delay_ms,
        treatment=treatment,
        states=len(group),
        eligible=sum(r["eligible"] for r in group),
    )
    for arm in STUDENTS:
        for condition in ("", "control_"):
            tag = f"{arm}_{condition}"
            result[tag + "survivors"] = sum(r[tag + "survived"] for r in group)
            for label in ("maintained", "recovered"):
                result[tag + label] = sum(r[tag + "response"] == label for r in group)
        result[arm + "_mean_effect_ticks"] = (
            fmean(r[arm + "_effect_ticks"] for r in group) if group else None
        )
    result["difference_in_effects_ticks"] = (
        fmean(r["difference_in_effects_ticks"] for r in group) if group else None
    )
    return result


def measure(roster, actors, replay=None):
    traces, prefixes, episodes = {}, [], []
    for i, cell in enumerate(assignments()):
        prefix, rows = _run_state(cell, f"p{i:02d}", actors, traces, replay)
        prefixes.append(prefix)
        episodes.extend(rows)
    if replay is not None and set(traces) != set(replay):
        raise ValueError("Unexpected traces")
    report, tables = summarize(roster, prefixes, episodes)
    return report, tables, traces


def summarize(roster, prefixes, episodes):
    paired = list(pairs(episodes))
    contrasts = []
    for (cohort, delay), treatment in product(
        (("stance", 0), ("stance", 40), ("mission", 40)), ("transient", "sustained")
    ):
        group = [
            r
            for r in paired
            if (r["cohort"], r["delay_ms"], r["treatment"]) == (cohort, delay, treatment)
        ]
        contrasts.append(_contrast(group, cohort, delay, treatment))
    mission = [p for p in prefixes if p["cohort"] == "mission"]
    stance = [p for p in prefixes if p["cohort"] == "stance"]
    if not all(p["reached"] for p in stance):
        raise ValueError("Scripted posture could not be initialized")
    report = dict(
        protocol=PROTOCOL,
        models=roster["models"],
        states=sum(p["reached"] for p in prefixes),
        eligible_states=sum(p["eligible"] for p in prefixes),
        mission_attempts=len(mission),
        mission_reached=sum(p["reached"] for p in mission),
        stance_states=len(stance),
        branches=len(episodes),
        exposed=sum(r["loaded_ticks"] > 0 for r in episodes),
        contrasts=contrasts,
    )
    return report, dict(prefixes=prefixes, episodes=episodes, paired=paired)

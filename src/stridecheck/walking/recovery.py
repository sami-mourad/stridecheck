"""Within-controller walking response to a measured lateral pelvis force."""

import re
from hashlib import sha256
from itertools import product
from statistics import fmean

import numpy as np

from ..gait import HORIZON, INTERVAL, STRAIGHT, _contacts, _switches, _walking
from ..world import CPUWorld

ONSET = 125
FORCE = 45.0
WINDOW = 25
TRANSIENT = 3
DWELL = 10
DEADLINE = 50
LENGTHS = {"sham": 0, "transient": TRANSIENT, "sustained": HORIZON - ONSET}
COLUMNS = ("contact_mask", "slip_m_s", "x_m", "tracking_error", "upright", "height_m", "pelvis_y_n")


def _branch(actor, seed, lag, treatment):
    """Replay the prefix with a new actor and an empty command queue on every branch."""
    env = CPUWorld(seed, 0.8, lag, HORIZON, push_scale=0.0)
    try:
        env.state = env.state._replace(cmd=np.asarray(STRAIGHT))
        feet = {env.model.body(side + "_foot").id: bit for side, bit in (("right", 1), ("left", 2))}
        floor = env.model.geom("floor").id
        trace = sha256()
        telemetry = []
        pending = [np.zeros(17) for _ in range(lag)]
        first_issue = None
        for tick in range(HORIZON):
            action = actor(env.state)
            pending.append(np.array(action, dtype=float, copy=True))
            if tick == ONSET:
                first_issue = sha256(pending[-1].astype("<f8")).hexdigest()
            # No force label or schedule is passed to the actor. Re-arm CPUWorld's
            # existing three-tick pulse for each treated interval, then remove it.
            params = env.state.params
            if ONSET <= tick < ONSET + LENGTHS[treatment]:
                forced = params.copy()
                forced[4:7] = [0.0, FORCE, tick]
                env.state = env.state._replace(params=forced)
            _, term, trunc, info = env.step(action)
            env.state = env.state._replace(params=params)
            force = env.data.xfrc_applied[1, :2]
            if not np.array_equal(env.applied, pending[tick]) or force[0] != 0:
                raise ValueError("Unexpected delivered action or longitudinal force")
            state = env.state
            # Match delay.evaluate.episode byte for byte, including signed zeros.
            trace.update(
                np.concatenate((state.last, env.applied, force, state.q, state.v)).astype("<f8")
            )
            mask, slip = _contacts(env, feet, floor)
            telemetry.append(
                [
                    mask,
                    slip,
                    float(state.q[0]),
                    info["tracking_error"],
                    info["upright"],
                    float(state.q[2]),
                    float(force[1]),
                ]
            )
            if state.tick == ONSET or (env.done and state.tick < ONSET):
                prefix = trace.hexdigest()
            if state.tick == ONSET + TRANSIENT or (env.done and state.tick < ONSET + TRANSIENT):
                common = trace.hexdigest()
            if term or trunc:
                break
        return dict(
            telemetry=telemetry,
            terminated=term,
            trace_sha256=trace.hexdigest(),
            prefix_sha256=prefix,
            initial_sha256=common,
            first_issue_sha256=first_issue,
        )
    finally:
        env.close()


def _status(reached, eligible, band):
    if not reached:
        return "not_reached", None
    if not eligible:
        return "outside_before", None
    if len(band) < TRANSIENT:
        return "partial", None
    for end in range(TRANSIENT + DWELL, min(len(band), TRANSIENT + DEADLINE) + 1):
        if all(band[end - DWELL : end]):
            if all(band[:end]):
                return "maintained", None
            return "recovered", end - TRANSIENT
    return "unrecovered", None


def _gait(series, survived):
    masks, slip, x, error, _, _, _ = zip(*series, strict=True)
    switches = _switches(masks)
    return dict(
        truncated=survived,
        support_switches=len(switches),
        switch_ticks=switches,
        progress_m=x[-1],
        command=STRAIGHT,
        contact_fraction=sum(bool(m) for m in masks) / len(masks),
        slip_m_s=fmean(v for v in slip if v is not None) if any(masks) else None,
        tracking_rmse=float(np.sqrt(np.mean(np.square(error)))),
    )


def _metrics(series, terminated, treatment):
    n = len(series)
    if not 1 <= n <= HORIZON or type(terminated) is not bool or (n < HORIZON and not terminated):
        raise ValueError("Invalid episode ending")
    for i, (mask, slip, x, err, up, height, force) in enumerate(series):
        expected = FORCE if ONSET <= i < ONSET + LENGTHS[treatment] else 0.0
        if (
            type(mask) is not int
            or not 0 <= mask <= 3
            or bool(mask) != (slip is not None)
            or (slip is not None and slip < 0)
            or err < 0
            or abs(up) > 1.000001
            or force != expected
            or (height < 0.55 or up < 0.45) != (terminated and i == n - 1)
            or not np.isfinite([x, err, up, height, slip or 0.0]).all()
        ):
            raise ValueError("Invalid walking telemetry or measured lateral force")
    reached = n > ONSET
    eligible = False
    precheck = None
    band = []
    if reached:
        before = _gait(series[:ONSET], False)
        errors, upright = np.asarray(series, dtype=float)[:, 3:5].T

        def in_band(end):
            sl = slice(end - WINDOW, end)
            return bool(np.mean(errors[sl] ** 2) <= 0.30**2 and upright[sl].min() >= 0.90)

        recent = slice(ONSET - WINDOW, ONSET)
        precheck = dict(
            switches=before["support_switches"],
            progress_m=before["progress_m"],
            contact_fraction=before["contact_fraction"],
            slip_m_s=before["slip_m_s"],
            recent_rmse=float(np.sqrt(np.mean(errors[recent] ** 2))),
            recent_min_upright=float(upright[recent].min()),
        )
        eligible = (
            before["support_switches"] >= 2
            and before["progress_m"] >= 0.625
            and before["contact_fraction"] >= 0.90
            and before["slip_m_s"] <= 0.15
            and in_band(ONSET)
        )
        band = [in_band(t) for t in range(ONSET + 1, n + 1)]
    status, dwell = _status(reached, eligible, band)
    loaded = sum(r[-1] != 0 for r in series)
    gait = _gait(series, not terminated)
    return dict(
        steps=n,
        reached=reached,
        eligible=eligible,
        precheck=precheck,
        exposed=bool(loaded),
        force_ticks=loaded,
        impulse_ns=sum(r[-1] for r in series) * INTERVAL,
        status=status,
        return_ticks=dwell,
        survived=not terminated,
        final_band=not terminated and all(band[-DWELL:]),
        walking=_walking(gait),
        progress_m=gait["progress_m"],
        tracking_rmse=gait["tracking_rmse"],
    )


def run(factories, seeds):
    rows = []
    for (arm, factory), seed, lag, treatment in product(
        factories.items(), seeds, range(3), LENGTHS
    ):
        raw = _branch(factory(lag), seed, lag, treatment)
        metrics = _metrics(raw["telemetry"], raw["terminated"], treatment)
        rows.append(
            dict(arm=arm, seed=seed, delay_ms=20 * lag, treatment=treatment, **raw, **metrics)
        )
    return rows


def _check_branches(controls, treated):
    for sham, branch in zip(controls, treated, strict=True):
        if (
            sham["prefix_sha256"] != branch["prefix_sha256"]
            or sham["first_issue_sha256"] != branch["first_issue_sha256"]
            or sham["telemetry"][:ONSET] != branch["telemetry"][:ONSET]
            or sham["eligible"] != branch["eligible"]
        ):
            raise ValueError("Mismatched walking prefix or first issue")
        if sham["treatment"] == "transient" and (
            sham["initial_sha256"] != branch["initial_sha256"]
            or sham["telemetry"][: ONSET + TRANSIENT] != branch["telemetry"][: ONSET + TRANSIENT]
        ):
            raise ValueError("Loaded branches diverged before release")


def summarize(rows, arms, seeds):
    """Recount saved branch telemetry and compare only within matched controller prefixes."""
    arms, seeds = tuple(arms), tuple(seeds)
    if (
        not arms
        or not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or any(type(a) is not str or not a for a in arms)
        or len(arms) != len(set(arms))
        or len(seeds) != len(set(seeds))
    ):
        raise ValueError("Expected distinct walking arms and seeds")
    grid = {(r["arm"], r["seed"], r["delay_ms"], r["treatment"]): r for r in rows}
    if len(grid) != len(rows) or grid.keys() != set(product(arms, seeds, (0, 20, 40), LENGTHS)):
        raise ValueError("Incomplete or repeated walking branch")
    for r in rows:
        if type(r["seed"]) is not int or type(r["delay_ms"]) is not int:
            raise ValueError("Invalid walking assignment")
        metrics = _metrics(r["telemetry"], r["terminated"], r["treatment"])
        if any(r[k] != value or type(r[k]) is not type(value) for k, value in metrics.items()):
            raise ValueError("Invalid walking endpoint")
        for field in ("trace_sha256", "prefix_sha256", "initial_sha256", "first_issue_sha256"):
            if field == "first_issue_sha256" and not r["reached"]:
                if r[field] is not None:
                    raise ValueError("No first issue before force onset")
            elif not re.fullmatch("[a-f0-9]{64}", r[field] or ""):
                raise ValueError("Invalid walking trace identity")
        if r["steps"] <= ONSET and r["prefix_sha256"] != r["trace_sha256"]:
            raise ValueError("Incomplete prefix identity")
        if r["steps"] <= ONSET + TRANSIENT and r["initial_sha256"] != r["trace_sha256"]:
            raise ValueError("Incomplete initial identity")
    groups = []
    for arm, ms in product(arms, (0, 20, 40)):
        bundle = {k: [grid[arm, s, ms, k] for s in seeds] for k in LENGTHS}
        controls = bundle["sham"]
        _check_branches(bundle["transient"], bundle["sustained"])
        for treatment, trials in bundle.items():
            _check_branches(controls, trials)
            paired = [(c, r) for c, r in zip(controls, trials, strict=True) if c["eligible"]]
            groups.append(
                dict(
                    arm=arm,
                    delay_ms=ms,
                    treatment=treatment,
                    starts=len(seeds),
                    eligible=len(paired),
                    exposed=sum(r["exposed"] for r in trials),
                    reached=sum(r["reached"] for r in trials),
                    complete_intervals=sum(r["steps"] >= ONSET + TRANSIENT for r in trials),
                    final_band=sum(r["final_band"] for r in trials),
                    walking=sum(r["walking"] for r in trials),
                    survived=sum(r["survived"] for r in trials),
                    maintained=sum(r["status"] == "maintained" for r in trials),
                    recovered=sum(r["status"] == "recovered" for r in trials),
                    eligible_walks=sum(r["walking"] for _, r in paired),
                    lost_walks=sum(c["walking"] and not r["walking"] for c, r in paired),
                    gained_walks=sum(r["walking"] and not c["walking"] for c, r in paired),
                    mean_step_delta=fmean(r["steps"] - c["steps"] for c, r in paired)
                    if paired
                    else None,
                )
            )
    return dict(
        branches=len(rows),
        starts=len(rows) // 3,
        eligible=sum(r["eligible"] for r in rows if r["treatment"] == "sham"),
        exposed=sum(r["exposed"] for r in rows),
        groups=groups,
    )

"""Common-prefix hand-load interventions. Keep failed mission prefixes in the roster."""

from copy import copy, deepcopy
from hashlib import sha256
from itertools import product

import mujoco
import numpy as np

from ..stress import (
    DEADLINE,
    DELAYS,
    DWELL,
    FRICTIONS,
    HORIZON,
    ONSET,
    PUSHES,
    REACH,
    SECONDS,
    STARTS,
    TRACK,
    UPRIGHT,
)

PROTOCOL = "M5-controlled-v1"
STUDENTS = ("temporal", "delay")
STANCE = 20
RESPONSE = HORIZON - ONSET
TRANSIENT = 3
DURATION = {"control": 0, "transient": TRANSIENT, "sustained": RESPONSE}
FORCE = -147
SCRIPT = np.zeros(17)
SCRIPT[3] = -0.25  # right shoulder pitch
SIGNALS = (
    "hand_z_n",
    "tracking_error",
    "reach_error",
    "upright",
    "height",
    "pelvis_x_n",
    "pelvis_y_n",
)
COLUMNS = list(SIGNALS) + [f"{a}_{i}" for a in ("issued", "applied") for i in range(17)]
ACTION = slice(len(SIGNALS), len(SIGNALS) + 17)


def assignments():
    """A fixed posture control, plus every original 40 ms prefix attempted by either donor."""
    for seed, mu, delay in product(STARTS, FRICTIONS, DELAYS):
        yield dict(
            cohort="stance",
            seed=seed,
            friction=mu,
            delay_ms=delay * 20,
            push=0,
            donor="script",
            onset=STANCE,
        )
    for seed, mu, push, donor in product(STARTS, FRICTIONS, PUSHES, STUDENTS):
        yield dict(
            cohort="mission",
            seed=seed,
            friction=mu,
            delay_ms=40,
            push=push,
            donor=donor,
            onset=ONSET,
        )


def design():
    return dict(
        protocol=PROTOCOL,
        assignments=list(assignments()),
        policies=list(STUDENTS),
        seconds_per_tick=SECONDS,
        stance_command=[0, 0, 0],
        stance_action=SCRIPT.tolist(),
        response_ticks=RESPONSE,
        load_n=FORCE,
        durations=DURATION,
        columns=COLUMNS,
        dwell=DWELL,
        deadline=DEADLINE,
        track=TRACK,
        reach=REACH,
        upright=UPRIGHT,
        primary="stance at 40 ms, transient minus control restricted steps, delay minus temporal",
    )


def fork(env, history):
    """MuJoCo shallow data copy makes independent buffers sharing the read-only model."""
    branch = copy(env)
    branch.data = copy(env.data)
    branch.fifo = deepcopy(env.fifo)
    branch.applied = env.applied.copy()
    branch.state = deepcopy(env.state)
    return branch, deepcopy(history)


def fingerprint(env, history):
    """Include integration state, task metadata, outstanding motor commands and public context."""
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    raw = np.empty(mujoco.mj_stateSize(env.model, spec))
    mujoco.mj_getState(env.model, env.data, raw, spec)
    pose = np.hstack([raw, *env.state, env.applied])
    return dict(
        state_sha256=sha256(pose.astype("<f8").tobytes()).hexdigest(),
        history_sha256=sha256(history.frames.astype("<f4").tobytes()).hexdigest(),
        fifo_sha256=sha256(np.asarray(env.fifo, dtype="<f8").tobytes()).hexdigest(),
    )


def apply_load(env, force):
    """Same wrench as M5 at a branch-relative onset. Clear residual torque on release."""
    body = env.model.site("right_hand").bodyid[0]
    wrench = env.data.xfrc_applied[body]
    wrench[:] = 0
    wrench[2] = force
    wrench[3:] = np.cross(env.hand() - env.data.xipos[body], wrench[:3])
    return body


def roll(env, history, actor, limit, duration, replay=None):
    """Use either real student inference or the recorded commands. Always redo physics."""
    if replay is not None and (
        replay.ndim != 2 or replay.shape[1] != len(COLUMNS) or not 1 <= len(replay) <= limit
    ):
        raise ValueError("Invalid replay dimensions")
    samples = []
    for t in range(limit):
        if replay is not None and t >= len(replay):
            raise ValueError("Replay ended early")
        obs, _ = env.observe()
        frames = history.append(obs)
        issued = actor(frames) if actor is not None else replay[t, ACTION]
        hand = apply_load(env, FORCE if t < duration else 0)
        _, term, trunc, info = env.step(issued)
        forces = env.data.xfrc_applied
        samples.append(
            (
                forces[hand, 2],
                info["tracking_error"],
                info["reach_error"],
                info["upright"],
                env.state.q[2],
                *forces[1, :2],
                *issued,
                *env.applied,
            )
        )
        if term or trunc:
            break
    trace = np.asarray(samples, dtype="<f8")
    if replay is not None and not np.array_equal(trace, replay):
        raise ValueError("Native replay disagrees with recorded trace")
    check_trace(trace, limit, duration)
    return trace


def check_trace(trace, limit, duration):
    if trace.ndim != 2 or trace.shape[1] != len(COLUMNS) or not 1 <= len(trace) <= limit:
        raise ValueError("Invalid telemetry dimensions")
    fell = (trace[:, 3] < 0.45) | (trace[:, 4] < 0.55)
    if fell[:-1].any() or (len(trace) < limit and not fell[-1]):
        raise ValueError("Invalid response ending")
    if not np.all(np.isfinite(trace)) or not np.array_equal(
        trace[:, 0], np.where(np.arange(len(trace)) < duration, FORCE, 0)
    ):
        raise ValueError("Invalid telemetry or delivered force")


def in_band(trace):
    _, track, reach, upright, height = trace[:, :5].T
    return (track <= TRACK) & (reach <= REACH) & (upright >= UPRIGHT) & (height >= 0.55)


def classify(eligible, band):
    """Use the same time windows for sham, transient and continuing load."""
    if not eligible:
        return "outside_before", None
    if len(band) < TRANSIENT:
        return "partial", None
    for end in range(TRANSIENT + DWELL, min(len(band), TRANSIENT + DEADLINE) + 1):
        if band[end - DWELL : end].all():
            if band[:end].all():
                return "maintained", None
            return "recovered", end - TRANSIENT
    return "unrecovered", None


def endpoint(trace, eligible):
    loaded = trace[:, 0] != 0
    fallen = (trace[:, 3] < 0.45) | (trace[:, 4] < 0.55)
    band = in_band(trace)
    response, ticks = classify(eligible, band)
    return dict(
        steps=len(trace),
        survived=not fallen[-1],
        loaded_ticks=int(loaded.sum()),
        impulse_z_ns=float(trace[:, 0].sum() * SECONDS),
        response=response,
        dwell_end_after_initial_3_ticks=ticks,
        final_dwell=bool(len(trace) == RESPONSE and band[-DWELL:].all()),
        tracking_rmse=float(np.sqrt(np.mean(trace[:, 1] ** 2))),
        mean_reach_m=float(np.mean(trace[:, 2])),
        trace_sha256=sha256(trace.tobytes()).hexdigest(),
    )

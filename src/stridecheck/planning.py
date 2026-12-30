"""Finite-horizon target search. Development case with a fixed initial condition."""

import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from .cli import digest, save
from .world import CPUWorld


def initial(seed=81):
    e = CPUWorld(seed, 0.8, 0, 250, push_scale=0.0)
    e.state = e.state._replace(cmd=np.array([0.5, 0.0, 0.0]))
    return e


def reference(t):
    a = np.zeros(17)
    phase = 2 * math.pi * t / 45
    for i, sg in [(9, 1), (13, -1)]:
        sw = max(0, sg * math.sin(phase)) ** 2
        a[i] = 0.08 * sg
        a[i + 1] = sg * 0.15 * math.cos(phase) - 0.25 * sw
        a[i + 2] = 0.04 + 0.52 * sw
        a[i + 3] = -0.04 - sg * 0.17 * math.cos(phase) - 0.23 * sw
    return np.clip(min(1, t / 14) * a / 0.38, -1, 1)


def advance(args):
    s, act, idx = args
    # No warm start, clocks or action delay in the prescribed dynamics.
    global env
    if env is None:
        env = initial()
    e = env
    e.state = s
    e.done = False
    e.data.qpos[:] = s.q
    e.data.qvel[:] = s.v
    e.applied = s.last
    cost = 0.0
    for u in act:
        _, term, trunc, info = e.step(u)
        if term:
            return 1e6, e.state, idx
        t = e.state.tick
        q, v = e.state.q, e.state.v
        x, y, z = q[:3]
        com = e.data.subtree_com[1, :]
        mujoco.mj_subtreeVel(e.model, e.data)
        vx, vy = e.data.subtree_linvel[1, :2]
        mid, lat = com[:2]
        # Heuristic velocity terms augmented by centroidal angular momentum.
        pitch_speed = vx + e.data.subtree_angmom[1, 1] / (e.model.body_subtreemass[1] * com[2])
        roll_speed = vy - e.data.subtree_angmom[1, 0] / (e.model.body_subtreemass[1] * com[2])
        speed = min(t / 30, 1.0) * 0.37
        dest = ((t - 15) * 0.01 if t > 30 else t**2 / 6000) * 0.74
        ph = 2 * math.pi * t / 45
        cost += (
            1.4 * (v[0] - speed) ** 2
            + 0.9 * v[1] ** 2
            + 3 * (pitch_speed - speed + 1.4 * (mid - dest)) ** 2
            + 4 * (roll_speed + 1.4 * lat) ** 2
            + 0.4 * v[2] ** 2
            + 6 * (x - dest) ** 2
            + 10 * y * y
            + 150 * (z - 0.91) ** 2
            + 55 * (1 - info["upright"])
            + 9 * (1 - info["heading_cos"])
            + 0.018 * (v[3:6] @ v[3:6])
            + 125 * (com[0] - x) ** 2
            + 75 * (com[1] - y) ** 2
        )
        for sg, side in [(1, "right"), (-1, "left")]:
            foot = e.data.body(side + "_foot").xpos
            swing = max(0.0, sg * math.sin(ph))
            expected_x = -sg * 0.125 * math.cos(ph - 0.2) * min(1, t / 20)
            cost += (
                (45 + 100 * swing)
                * (
                    foot[0]
                    - mid
                    - expected_x
                    - 0.18 * (pitch_speed - speed)
                    - 0.01
                    - 0.08 * (mid - dest)
                )
                ** 2
                + (60 + 140 * swing)
                * (foot[1] - lat + sg * 0.04 - 0.22 * roll_speed - 0.14 * lat) ** 2
                + 800 * (foot[2] - 0.085 - 0.055 * swing) ** 2
            )
    return cost, e.state, idx


env = None


def fit(out, seed=2, beam=52, samples=11, workers=3):
    """Search 100 ms at a time. A partial result uses the reference for the tail."""
    if min(workers, beam, samples) < 1 or seed < 0:
        raise ValueError("Positive search dimensions and a nonnegative seed required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    settings = dict(search_seed=seed, reset=81, beam=beam, samples=samples, chunk_ticks=5)

    e = initial()
    states = [(0.0, e.state, [])]
    ref = np.stack([reference(t) for t in range(250)])
    scale = np.array([0.09, 0.09, 0.04] + [0.015] * 6 + [0.18, 0.19, 0.13, 0.22] * 2)
    rng = np.random.default_rng(seed)
    with ProcessPoolExecutor(workers) as pool:
        for t in range(0, 250, 5):
            samples0 = samples if t else samples * beam
            candidates = []
            for j, (_, s, _) in enumerate(states):
                for _ in range(samples0):
                    bias = s.last - ref[t - 1] if t else 0
                    offset = 0.37 * bias + rng.normal(size=17) * scale * rng.choice([0.6, 1.3, 1.8])
                    a = np.clip(ref[t : t + 5] + offset, -1, 1)
                    candidates.append((s, a, j))
            results = list(pool.map(advance, candidates, chunksize=6))
            choices = sorted(
                (loss + states[j][0] * 0.87, i, j) for i, (loss, state, j) in enumerate(results)
            )
            nxt = []
            for total, i, j in choices[:beam]:
                nxt.append((total, results[i][1], states[j][2] + list(candidates[i][1])))
            states = nxt
            score, s, tape = states[0]
            print(t + 5, round(score, 2), s.q[:3], s.v[:2], flush=True)
            if score > 1e5:
                raise RuntimeError(
                    f"All retained branches fell at interval {t}. Keep earlier files."
                )
            if t + 5 in (50, 125, 200, 250):
                file = out / f"plan-{t + 5}.csv"
                np.savetxt(
                    file, np.vstack([np.array(tape), ref[t + 5 :]]), delimiter=",", fmt="%.17g"
                )
                files[file.name] = digest(file)
                save(out / "manifest.json", dict(history=[settings], sha256=files))
    return files

"""Trace the start of the original PPO loop, keeping both solvers and policies intact."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..analysis import read
from ..cli import digest, save
from ..phase.native import Batch
from . import mjx, train

UPDATES = 8
VELOCITY_LIMIT = 1e-6


def record(folder, parity, seed, arm, backend):
    """Wrap only the training plant, leaving native queue forecasts alone."""
    module, cls = (train, Batch) if backend == "native" else (mjx, mjx.MJXBatch)
    recorded = {k: [] for k in ("x", "u", "p", "z", "reward", "adv", "done", "values")}
    gae = train.gae

    class Recorder(cls):
        def step(self, x, u, p):
            z = super().step(x, u, p)
            for name, value in (("x", x), ("u", u), ("p", p), ("z", z)):
                recorded[name].append(value.copy())
            return z

    def advantages(rew, val, done, bootstrap):
        delta = gae(rew, val, done, bootstrap)
        for name, value in (("reward", rew), ("adv", delta), ("done", done), ("values", val)):
            recorded[name].extend(value.copy())
        return delta

    # Run in a dedicated single-process CLI. Restore both bindings even after an exception.
    with patch.object(module, cls.__name__, Recorder), patch.object(train, "gae", advantages):
        train.train(
            folder,
            points=tuple(range(UPDATES + 1)),
            regime=arm,
            seed=seed,
            threads=4,
            backend=backend,
            parity=parity if backend == "mjx" else None,
        )
    _, actors = train.load(folder)
    a = {k: np.stack(v) for k, v in recorded.items()}
    a["actors"] = np.stack(list(actors.values()))[1:]
    a["metrics"] = read(folder / f"u{UPDATES:06d}/metrics.json")["metrics"]
    return a


def first(delta, limit=0.0):
    where = np.argwhere(delta > limit)
    if not len(where):
        return None
    i, j = map(int, where[0])
    return dict(tick=i + 1, update=i // 8 + 1, lane=j, value=float(delta[i, j]))


def measure(native, other, arm, seed):
    if any(not np.array_equal(native[k][0], other[k][0]) for k in ("x", "u", "p")):
        raise ValueError("Different initial state, command or dynamics")
    mirror = Batch(64, 4)
    replay = np.stack(
        [mirror.step(x, u, p) for x, u, p in zip(other["x"], other["u"], other["p"], strict=True)]
    )
    # All three inputs agree exactly in this comparison, even after policies separate.
    anchored = abs(replay - other["z"])
    av = anchored[:, :, 24:47].max(axis=2)
    unanchored = abs(native["z"] - other["z"])
    dv = unanchored[:, :, 24:47].max(axis=2)
    dr = abs(native["reward"] - other["reward"])
    dw = abs(native["actors"] - other["actors"]).max(axis=(1, 2))

    def change(key):
        return first(abs(native[key] - other[key]))

    events = dict(
        same_input_velocity=first(av, VELOCITY_LIMIT),
        trajectory_velocity=first(dv, VELOCITY_LIMIT),
        applied=first(abs(native["u"] - other["u"]).max(axis=2)),
        contact=first(unanchored[:, :, 56:58].max(axis=2)),
        reward=change("reward"),
        value=change("values"),
        advantage=change("adv"),
        endpoint=first(native["done"] != other["done"]),
    )
    example = None
    if events["same_input_velocity"]:
        hit = events["same_input_velocity"]
        i, j = hit["tick"] - 1, hit["lane"]
        example = dict(
            x=other["x"][i, j].tolist(),
            u=other["u"][i, j].tolist(),
            p=other["p"][i, j].tolist(),
            mjx=other["z"][i, j].tolist(),
            native=replay[i, j].tolist(),
        )
    rows = []
    for u in range(UPDATES):
        sl = slice(u * 8, u * 8 + 8)
        rows.append(
            dict(
                update=u + 1,
                max_same_input_dv=float(av[sl].max()),
                over_limit=int((av[sl] > VELOCITY_LIMIT).sum()),
                same_input_mask_changes=int(np.any(anchored[sl, :, 56:58] != 0, axis=2).sum()),
                max_trajectory_dv=float(dv[sl].max()),
                max_reward_gap=float(dr[sl].max()),
                reward_changes=int((dr[sl] != 0).sum()),
                max_actor_gap=float(dw[u]),
            )
        )
    return dict(
        seed=seed,
        regime=arm,
        events=events,
        updates=rows,
        example=example,
        native=native["metrics"],
        mjx=other["metrics"],
    )


def run(dest, parity):
    if read(parity / "parity.json")["backend"] != "cpu":
        raise ValueError("This probe requires a CPU MJX gate")
    dest.mkdir(parents=True, exist_ok=False)
    cases = []
    with tempfile.TemporaryDirectory() as temp:
        for seed in range(3):
            for arm in ("mixed", "clean"):
                key = f"{arm}-{seed}"
                data = [
                    record(Path(temp) / (key + "-" + b), parity, seed, arm, b)
                    for b in ("native", "mjx")
                ]
                case = measure(*data, arm, seed)
                print(key, case["events"], flush=True)
                cases.append(case)
    save(
        dest / "prefix.json",
        dict(
            protocol="paired-prefix-v1",
            source=train.sources("mjx"),
            instrument=digest(__file__),
            parity=digest(parity / "parity.json"),
            velocity_limit=VELOCITY_LIMIT,
            cases=cases,
        ),
    )
    return cases

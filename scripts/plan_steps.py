"""Optimise a fixed control tape or replay the published straight-line case."""

import argparse
import os
from pathlib import Path

import numpy as np

from stridecheck.cli import save, verify


def replay(source, output):
    os.environ["JAX_PLATFORMS"] = "cpu"
    from stridecheck.film import _trial, render_actors
    from stridecheck.gait import SEEDS, STRAIGHT, _walking

    hashes = verify(source)["sha256"]
    if set(hashes) != {f"plan-{n}.csv" for n in (50, 125, 200, 250)}:
        raise ValueError("Need all four plans")

    def actor(tape):
        commands = iter(tape)
        return lambda obs, priv: next(commands)

    clips = []
    rows = []
    for n in (50, 125, 200, 250):
        name = f"plan-{n}.csv"
        tape = np.loadtxt(source / name, delimiter=",")
        if tape.shape != (250, 17) or not np.isfinite(tape).all() or np.abs(tape).max() > 1:
            raise ValueError("Invalid target tape")
        if n != 200:
            clips.append((f"{n} ticks planned", actor(tape), hashes[name]))
        for seed in SEEDS:
            _, r, _ = _trial(actor(tape), seed, 250, straight=True)
            r.update(seed=seed, planned=n, command=STRAIGHT, progress_m=r["dx_m"])
            r["walking"] = _walking(r)
            rows.append(r)
            print(n, seed, r["steps"], r["dx_m"], r["support_switches"], r["walking"], flush=True)
    film = render_actors(
        clips, output, seed=81, straight=True, title="TRAJECTORY SEARCH  /  FIXED TARGETS"
    )
    for r, item in zip(
        [r for r in rows if r["seed"] == 81 and r["planned"] != 200],
        film["checkpoints"],
        strict=True,
    ):
        if any(r[k] != v for k, v in item["episode"].items()):
            raise RuntimeError("Film and scored trajectory differ")
    save(output / "outcomes.json", dict(sha256=hashes, episodes=rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--search", action="store_true")
    group.add_argument("--replay", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.search:
        from stridecheck.planning import fit

        fit(args.output)
    else:
        replay(args.replay, args.output)


if __name__ == "__main__":
    main()

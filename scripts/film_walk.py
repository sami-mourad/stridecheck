"""Replay the first paired transfer reset at a trained and a longer delay."""

import argparse
from pathlib import Path

import numpy as np

from stridecheck.cli import verify
from stridecheck.film import _encode
from stridecheck.tracker import roll, student


def render(root, output, seed=921):
    from stridecheck.analysis import read

    if seed not in range(921, 941):
        raise ValueError("Use a recorded additional start")
    hashes = verify(root)["sha256"]
    rows = read(root / "episodes.json")
    output.mkdir(exist_ok=False, parents=True)
    for delay in (1, 2):
        clips = []
        for arm in ("clean", "mixed"):
            with np.load(root / f"{arm}.npz", allow_pickle=False) as f:
                row, _, _, start, poses = roll(student(f), seed, film=True, delay=delay)
            matches = [
                r
                for r in rows
                if r["policy"] == arm
                and r["seed"] == seed
                and r["condition"] == f"delay{delay * 20}"
            ]
            if (
                len(matches) != 1
                or any(matches[0][k] != v for k, v in row.items() if k != "command")
                or list(row["command"]) != matches[0]["command"]
            ):
                raise ValueError("Replay differs from the source trial")
            clips.append(
                (
                    dict(
                        name=arm.capitalize() + " demonstrations",
                        checkpoint=hashes[f"{arm}.npz"],
                        episode=row,
                    ),
                    poses,
                )
            )
        _encode(
            clips,
            output / f"delay{20 * delay}",
            seed,
            250,
            start,
            dict(protocol="feedback-coverage-v1"),
            "IMITATION   /   TRANSFER",
            delay,
            True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=921)
    a = p.parse_args()
    render(a.root, a.output, a.seed)

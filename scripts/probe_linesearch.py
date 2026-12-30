"""Counterfactual training prefix. Change the native plant's line search alone."""

import argparse
import tempfile
from pathlib import Path
from unittest.mock import patch

from stridecheck.analysis import read
from stridecheck.cli import digest, save
from stridecheck.delay import train
from stridecheck.phase.native import Batch


class LongerSearch(Batch):
    def __init__(self, n, threads):
        super().__init__(n, threads)
        for model in self.models:
            if (model.opt.iterations, model.opt.ls_iterations) != (5, 5):
                raise ValueError("Unexpected solver defaults")
            model.opt.ls_iterations = 25


def run(out):
    """Do not publish these short diagnostic actors as standard native training runs."""
    if out.exists():
        raise FileExistsError(out)
    rows = []
    with tempfile.TemporaryDirectory() as folder, patch.object(train, "Batch", LongerSearch):
        for seed in range(3):
            for arm in ("clean", "mixed"):
                d = Path(folder) / f"{arm}-{seed}"
                # Native forecasts, precomputed response basis and scoring rules stay unchanged.
                train.train(d, seed=seed, regime=arm, threads=4, points=(0, 80))
                train.load(d)
                final = d / "u000080"
                rows.append(
                    dict(
                        seed=seed,
                        regime=arm,
                        actor_sha256=digest(final / "actor.npz"),
                        history=read(final / "metrics.json")["metrics"],
                    )
                )
    save(
        out,
        dict(
            source=digest(__file__),
            trainer=train.sources("native"),
            ls_iterations=25,
            iterations=5,
            updates=80,
            cases=rows,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if not args.execute:
        print("Six 80-update native control fits. No baseline or checkpoint will be replaced.")
        return
    run(args.output)


if __name__ == "__main__":
    main()

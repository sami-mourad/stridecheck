"""Recreate selected controllers on one recorded M4 development condition."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("students", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=(
            "neutral",
            "teacher",
            "bc",
            "temporal",
            "single",
            "delay",
            "mlp",
            "staged",
            "delay_bc",
        ),
        default=["teacher", "temporal", "single"],
    )
    parser.add_argument("--seed", type=int, default=201, choices=(201, 202, 203))
    parser.add_argument("--delay-ms", type=int, default=0, choices=(0, 20, 40))
    args = parser.parse_args()
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    from stridecheck.film import render_m4

    result = render_m4(**vars(args))
    for policy in result["checkpoints"]:
        print(policy["name"], policy["episode"])
    print(args.output / "progression.mp4")


if __name__ == "__main__":
    main()

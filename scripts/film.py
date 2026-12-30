"""Replay successive teacher checkpoints on one matched development start."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=81)
    parser.add_argument("--horizon", type=int, default=250)
    parser.add_argument("--straight", action="store_true", help="Request 0.5 m/s straight ahead")
    args = parser.parse_args()
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    from stridecheck.film import render

    result = render(**vars(args))
    for checkpoint in result["checkpoints"]:
        print(checkpoint["transitions"], checkpoint["episode"])
    print(args.output / "progression.mp4")


if __name__ == "__main__":
    main()

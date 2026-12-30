"""Fit and challenge a full-state, clock-conditioned walking policy."""

import argparse
from pathlib import Path

from stridecheck.tracker import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("results/development/steps"))
    parser.add_argument("--film", action="store_true")
    args = parser.parse_args()
    run(args.source, args.output, args.film)

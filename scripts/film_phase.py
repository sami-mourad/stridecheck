"""Replay scored native trials and verify the action and physics trace before encoding."""

import argparse
from pathlib import Path

from stridecheck.phase.evaluation import CONDITIONS, POLICIES, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("score", type=Path)
    parser.add_argument("output", type=Path, help="Fresh film directory")
    parser.add_argument("--seed", type=int, default=83, help="Scored reset, default 83")
    parser.add_argument("--condition", choices=CONDITIONS, default="clean")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--updates",
        nargs="+",
        type=int,
        help="PPO update numbers in order, default all scored for this reset and condition",
    )
    group.add_argument(
        "--policies", nargs="+", choices=POLICIES, help="Compare control and final policies"
    )
    args = parser.parse_args()
    render(
        args.fit,
        args.score,
        args.output,
        seed=args.seed,
        condition=args.condition,
        updates=args.updates,
        policies=args.policies,
    )


if __name__ == "__main__":
    main()

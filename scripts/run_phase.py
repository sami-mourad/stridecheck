"""Fit the phase-aligned M2 actor in a fresh directory. Defaults to a preview."""

from argparse import ArgumentParser
from pathlib import Path

from stridecheck.phase.ppo import POINTS, train


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("--arm", choices=("tracking", "task"), default="tracking")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="Two updates only, for setup")
    parser.add_argument("--execute", action="store_true", help="Run after reviewing the budget")
    args = parser.parse_args()
    points = (0, 2) if args.smoke else POINTS
    print(f"{args.arm} seed {args.seed}, native CPU, {args.fit}")
    print(f"250 reference ticks + 31,500 dynamics probes + {512 * points[-1]:,} training ticks")
    print(f"{8 * points[-1]:,} optimizer steps per network. Save at {points}", flush=True)
    if args.execute:
        train(args.fit, arm=args.arm, seed=args.seed, points=points, threads=args.threads)


if __name__ == "__main__":
    main()

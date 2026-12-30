"""Pair two final PPO fits on matched native starts and report mixed minus clean."""

import argparse
import json
from pathlib import Path

from stridecheck.delay import paired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--clean", type=Path)
    p.add_argument("--mixed", type=Path)
    p.add_argument(
        "--reference", type=Path, help="Compare with another verified pair for this seed"
    )
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.verify:
        if args.clean or args.mixed:
            p.error("--verify takes an existing comparison, optionally --reference")
        report = (
            paired.diff(args.output, args.reference)
            if args.reference
            else paired.checked(args.output)[0]
        )
    else:
        if not args.clean or not args.mixed or args.reference:
            p.error("Supply both --clean and --mixed. Use --reference only with --verify.")
        if not args.execute:
            print("Plan only. Score both final actors on 20 starts at 9 settings (360 episodes).")
            return
        report = paired.run(args.clean, args.mixed, args.output, args.workers)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

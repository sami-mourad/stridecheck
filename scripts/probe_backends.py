"""Replay the first eight real PPO updates on two CPU training plants."""

import argparse
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--parity", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if not args.execute:
        print("12 short training prefixes and 24,576 identical-input probes. Add --execute.")
        return
    os.environ["JAX_PLATFORMS"] = "cpu"
    from stridecheck.delay.prefix import run

    run(args.output, args.parity)


if __name__ == "__main__":
    main()

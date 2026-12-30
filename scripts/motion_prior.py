"""Generate PPO prior pairs by executing the reviewed trajectory in native MuJoCo."""

import argparse
from pathlib import Path

from stridecheck.motion import build

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("results/development/steps"))
    args = parser.parse_args()
    print(build(args.source, args.output))

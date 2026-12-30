"""Score all phase PPO checkpoints on native MuJoCo. No training or model selection."""

import argparse
from pathlib import Path

from stridecheck.phase.evaluation import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path, help="Fit directory containing plan.json")
    parser.add_argument("output", type=Path, help="Fresh score directory")
    parser.add_argument(
        "--transfer",
        action="store_true",
        help="Also compare initial, final and controls on resets 1001–1020",
    )
    parser.add_argument(
        "--stress",
        action="store_true",
        help="Include transfer and four final PPO perturbations on the same 20 resets",
    )
    args = parser.parse_args()
    score(args.fit, args.output, transfer=args.transfer, stress=args.stress)


if __name__ == "__main__":
    main()

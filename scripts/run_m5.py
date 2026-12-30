"""Run the M5 hand-load rehearsal on development resets only."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path, help="Verified teacher directory")
    parser.add_argument("output", type=Path, help="Fresh evidence directory")
    parser.add_argument(
        "--students", type=Path, help="Matching M4 directory with four or seven ONNX exports"
    )
    parser.add_argument("--sweep", action="store_true", help="Also evaluate delays 20, 60, 80 ms")
    args = parser.parse_args()
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    from stridecheck.stress import run

    print(json.dumps(run(args.teacher, args.output, args.students, sweep=args.sweep), indent=2))


if __name__ == "__main__":
    main()

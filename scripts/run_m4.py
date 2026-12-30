"""Compare CPU students of one fixed privileged teacher on development starts."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path, help="Teacher directory with verified manifest")
    parser.add_argument("output", type=Path, help="Unused directory for ONNX models and results")
    parser.add_argument("--seed", type=int, default=11, help="Shared student seed")
    parser.add_argument("--full", action="store_true", help="3,840 labels per arm instead of 384")
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Seven arms including MLP, staged teacher-only and delayed BC controls",
    )
    args = parser.parse_args()
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    from stridecheck.distillation import run

    report = run(args.teacher, args.output, seed=args.seed, full=args.full, extended=args.extended)
    print(json.dumps(report["paired_by_delay_ms"], indent=2))


if __name__ == "__main__":
    main()

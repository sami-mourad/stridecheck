"""M5 hand-load intervention on shared states. Preview, execute or verify a fresh run."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="Fresh directory, or existing evidence with --verify"
    )
    parser.add_argument("--students", type=Path, help="Full M4 directory, optional for replay")
    parser.add_argument("--reference", type=Path, help="Compare two verified runs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Replay recorded actions. Add --students for closed loop.",
    )
    mode.add_argument(
        "--recount", action="store_true", help="Check saved outcomes from telemetry without replay"
    )
    args = parser.parse_args()
    if args.recount and args.students:
        parser.error("--recount does not run students")
    if args.reference and not args.verify:
        parser.error("--reference requires --verify")
    if args.execute and not args.students:
        parser.error("--execute requires --students")
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    from stridecheck.recovery.evidence import comparison, recount, run, verified
    from stridecheck.recovery.protocol import design

    if args.verify:
        result = verified(args.output, args.students)
        result["verified"] = "closed_loop" if args.students else "native_action_replay"
        if args.reference:
            result["comparison"] = comparison(args.output, args.reference)
    elif args.recount:
        result = recount(args.output)
        result["verified"] = "recorded_telemetry"
    elif args.execute:
        result = run(args.output, args.students)
    else:
        result = design()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

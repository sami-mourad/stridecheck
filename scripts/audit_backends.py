"""Join the two CPU training plants, solver probes and common native evaluation grid."""

import argparse
import json
from pathlib import Path

from stridecheck.delay import backend_audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "output", type=Path, help="A new audit folder, or a complete folder with --verify"
    )
    p.add_argument(
        "--pairs", type=Path, help="Six comparison directories (default: parent of output)"
    )
    p.add_argument(
        "--matrix", type=Path, help="Full fits under the release runner's delay/ directory"
    )
    p.add_argument("--probe", type=Path, help="Early-update and solver experiment directory")
    p.add_argument("--parity", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = p.parse_args()
    base = args.pairs or args.output.parent
    sources = (args.matrix, args.probe, args.parity)
    if args.verify and any(sources):
        p.error("--verify takes the audit folder and optionally --pairs")
    if not args.verify:
        if not all(sources):
            p.error("Supply --matrix, --probe and --parity to build the audit")
        if not args.execute:
            print("Check 12 full fits, 6 score grids and the recorded solver experiments.")
            return
        backend_audit.create(base, args.output, *sources)
    report = backend_audit.checked(base, args.output)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("per_seed", "early_updates")}, indent=2
        )
    )


if __name__ == "__main__":
    main()

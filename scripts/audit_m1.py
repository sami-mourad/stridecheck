"""Verify M1 evidence and compare receipts with only the Python 3.11+ standard library."""

import argparse
import json
import sys
import zipfile
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from stridecheck.m1audit import audit, difference, read

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="Complete M1 directory or ZIP directly from Start_here"
    )
    parser.add_argument("--self-test", action="store_true", help="Reject six in-memory corruptions")
    parser.add_argument(
        "--require-current", action="store_true", help="Reject a mixed or older Python package"
    )
    parser.add_argument("--require-gpu", action="store_true", help="Reject CPU evidence")
    parser.add_argument("--output", type=Path, help="New receipt JSON outside the run")
    parser.add_argument("--reference", type=Path, help="Previous audit_m1 or handoff receipt JSON")
    args = parser.parse_args()
    try:
        receipt = audit(args.run, test=args.self_test, gpu=args.require_gpu)
        if args.require_current and not receipt["identity"]["matches_auditor_package"]:
            raise ValueError("Recorded Python package and auditor source differ")
        if args.reference:
            receipt["changes"] = difference(receipt, read(args.reference))
        text = json.dumps(receipt, indent=2, allow_nan=False)
        if args.output:
            if args.output.resolve().is_relative_to(args.run.resolve()):
                parser.error("Write outside the evidence directory")
            with args.output.open("x", encoding="utf8") as stream:
                print(text, file=stream)
        else:
            print(text)
    except (KeyError, IndexError, OSError, ValueError, TypeError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"M1 validation failed: {exc}") from exc


if __name__ == "__main__":
    main()

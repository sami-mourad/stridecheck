"""Write the complete open-loop parity trace and return a failing exit code on drift."""

import argparse
from pathlib import Path

from stridecheck.cli import save
from stridecheck.parity import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = replay()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)
    print({key: value for key, value in report.items() if not isinstance(value, list)})
    if not report["passed"]:
        raise SystemExit("Physics parity gate failed")


if __name__ == "__main__":
    main()

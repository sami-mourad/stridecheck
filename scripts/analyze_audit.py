"""Summarize audited directories without changing their manifests."""

import argparse
import json
from pathlib import Path

from stridecheck.analysis import analyze
from stridecheck.cli import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument(
        "--round1",
        type=Path,
        nargs="+",
        default=[],
        help="Matched BC folders, paired by training seed",
    )
    parser.add_argument(
        "--output", type=Path, help="Machine-readable results outside the run folders"
    )
    args = parser.parse_args()
    report = analyze(args.runs, args.round1)
    if args.output:
        if any(args.output.resolve().is_relative_to(p.resolve()) for p in args.runs + args.round1):
            parser.error("Write the analysis outside the run folders")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save(args.output, report)
    for run in report["runs"]:
        print(f"Training seed {run['train_seed']} | manifest verified = {run['manifest_verified']}")
        print("Tier 1 | nominal performance")
        for name, row in run["nominal"].items():
            print(name, json.dumps(row, allow_nan=False))
        print("Tier 2 | BC and aggregation")
        print(
            json.dumps(run["round_comparison"])
            if run["round_comparison"]
            else "Unavailable without --round1"
        )
        print("Tier 3 | unpushed sensitivity | ticks and change from nominal")
        for r in run["sensitivity"]:
            delta = r["minus_nominal"]
            print(
                r["policy"],
                r["friction"],
                r["delay_ms"],
                round(r["summary"]["mean_steps"], 2),
                round(delta["steps"], 2) if delta else "n/a",
            )
        print("Tier 4 | pulse exposure and horizon survival")
        rows = run["push_recovery"]
        print(
            f"Pre-push exclusions {sum(r['pre_push_dropped'] for r in rows)}/{sum(r['assigned'] for r in rows)}"
        )
        for r in rows:
            print(
                r["policy"],
                r["delay_ms"],
                f"scale {r['push_scale']}",
                f"exposed {r['exposed']}",
                f"survivors {r['horizon_survivors']}",
                f"paired controls {r['paired_controls']}",
            )
        print("Export and budgets", json.dumps(run["export"]))
    print(report["minimal_results"])


if __name__ == "__main__":
    main()

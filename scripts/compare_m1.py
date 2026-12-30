"""Audit trusted M1 directories or notebook ZIPs and compare them with the first run."""

import argparse
import json
from pathlib import Path

from stridecheck.reproduction import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reports = [report(p) for p in args.runs]
    for path, r in zip(args.runs, reports, strict=True):
        r["name"] = path.name
        r["same_teacher_source_as_first"] = r["source"] == reports[0]["source"]
        print(
            path.name,
            r["backend"],
            r["device"],
            "probe teacher minus neutral",
            r["probe_teacher_minus_neutral"],
        )
        for d in ["smoke", "replay250"]:
            x = r["audits"][d]
            print(
                d,
                "survived",
                x["at_cap"],
                "/",
                x["episodes"],
                "exposed",
                x["exposed"],
                "/",
                x["scheduled"],
                "ticks by policy",
                {k: v["mean_ticks"] for k, v in x["by_policy"].items()},
            )
    if args.output:
        with args.output.open("x") as f:
            json.dump(reports, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

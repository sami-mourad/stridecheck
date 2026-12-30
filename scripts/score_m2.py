"""Evaluate every requested checkpoint on CPU, including any failures."""

import argparse
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"

from stridecheck.analysis import read
from stridecheck.cli import digest, save, verify
from stridecheck.gait import evaluate, qualify


def score(fit, output):
    plan = read(fit / "plan.json")
    output.mkdir(exist_ok=False, parents=True)
    results = []
    for update in plan["points"]:
        checkpoint = fit / f"u{update:06d}"
        receipt = verify(checkpoint)
        if receipt["history"] != [dict(plan=plan, updates=update)]:
            raise ValueError("Mixed training schedule")
        result = evaluate(checkpoint)
        if (
            result["training_seed"] != plan["seed"]
            or result["steps"] != update * plan["batch"] * plan["horizon"]
            or result["training"]["blind"] != plan["blind"]
        ):
            raise ValueError("Unexpected checkpoint identity")
        report = output / (checkpoint.name + ".json")
        save(report, result)
        row = {k: v for k, v in result.items() if k != "episodes"}
        row["report_sha256"] = digest(report)
        results.append(row)
        print(
            row["steps"],
            row["nominal"]["teacher"]["steps"],
            "ticks, walking on",
            row["straight"]["teacher"]["walking_count"],
            "/5 straight trials",
            flush=True,
        )
    save(output / "series.json", dict(plan=plan, points=results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--fit", type=Path, help="Directory with plan.json and uNNNNNN subdirectories"
    )
    group.add_argument("--qualify", nargs=3, type=Path, help="Per-checkpoint JSON for seeds 0,1,2")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.fit:
        score(args.fit, args.output)
    else:
        report = qualify([read(f) for f in args.qualify])
        args.output.mkdir(exist_ok=False, parents=True)
        save(args.output / "decision.json", report)
        print(report)


if __name__ == "__main__":
    main()

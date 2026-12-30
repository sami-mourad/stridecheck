"""Compare one verified phase score with a named fit in episodes.csv and sibling plans.json."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

from stridecheck.analysis import read
from stridecheck.cli import verify
from stridecheck.phase.evaluation import PROTOCOL, summarize

KEY = ("split", "policy", "update", "condition", "seed")
FIXED = (
    "arm",
    "mode",
    "fit_seed",
    "train_steps",
    "optimizer_steps",
    "start_sha256",
    "friction",
    "delay_ms",
    "pulse",
    "pulse_start_tick",
)
FLAGS = ("walking", "terminated", "truncated")
HASHES = ("trace_sha256", "checkpoint_sha256", "start_sha256")
METRICS = (
    "steps",
    "return",
    "tracking_rmse",
    "progress_m",
    "dx_m",
    "dy_m",
    "support_switches",
    "contact_fraction",
    "slip_m_s",
    "mean_reach_error",
    "mean_heading_cos",
    "mean_action_gap",
    "impulse_ns",
    "pulse_ticks",
)
FIELDS = set(KEY + FIXED + FLAGS + HASHES + METRICS)


def _index(path, fit=None):
    result = {}
    expected = FIELDS if fit is None else FIELDS | {"fit"}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != expected or len(reader.fieldnames) != len(expected):
            raise ValueError(f"Unexpected CSV columns in {path}")
        for r in reader:
            if fit is not None and r.pop("fit") != fit:
                continue
            key = tuple(r[k] for k in KEY)
            if key in result or None in r or None in r.values():
                raise ValueError(f"Duplicate or incomplete episode {key}")
            if (
                any(r[k] not in ("True", "False") for k in FLAGS)
                or any(not re.fullmatch("[a-f0-9]{64}", r[k]) for k in HASHES)
                or any(not math.isfinite(float(r[k])) for k in METRICS if k != "slip_m_s" or r[k])
            ):
                raise ValueError(f"Invalid measurement for {key}")
            result[key] = r
    if not result:
        raise ValueError(f"No episodes for {fit}")
    return result


def _settings(plan):
    return {k: v for k, v in plan.items() if k not in ("threads", "platform")}


def compare(fit, score, reference):
    manifest = verify(score)
    required = {"episodes.csv", "episodes.json", "summary.json", "progression.png"}
    if manifest.get("protocol") != PROTOCOL or not required <= manifest["sha256"].keys():
        raise ValueError("Incomplete or incompatible phase score")
    summary = read(score / "summary.json")
    plan = summary["plan"]
    plans = read(reference.with_name("plans.json"))
    if fit not in plans or _settings(plan) != _settings(plans[fit]):
        raise ValueError("Fit label or training settings differ")
    rows = read(score / "episodes.json")
    if summarize(rows, plan, transfer=summary["transfer"], stress=summary["stress"]) != summary:
        raise ValueError("Inconsistent score summary")
    original = _index(reference, fit)
    current = _index(score / "episodes.csv")
    if current.keys() != original.keys() or len(rows) != len(current):
        raise ValueError("Episode grids differ. Match the original transfer and stress flags.")
    for row in rows:
        key = tuple(str(row[k]) for k in KEY)
        if current.get(key) != {k: "" if row[k] is None else str(row[k]) for k in FIELDS}:
            raise ValueError(f"JSON and CSV disagree at {key}")

    budget = plan["batch"] * plan["horizon"] * plan.get("ticks_per_decision", 1)
    changes = Counter()
    flips = []
    largest = dict.fromkeys(METRICS, 0.0)
    missing = Counter()
    for key, r in current.items():
        base = original[key]
        u = max(0, int(r["update"]))
        if (
            (r["arm"], r["mode"], int(r["fit_seed"])) != (plan["arm"], plan["mode"], plan["seed"])
            or int(r["train_steps"]) != budget * u
            or any(r[k] != base[k] for k in FIXED)
        ):
            raise ValueError(f"Fit, budget, treatment or initial state differs at {key}")
        changes.update(k for k in FIELDS if r[k] != base[k])
        if r["walking"] != base["walking"]:
            flips.append(
                {**dict(zip(KEY, key, strict=True)), "now_walking": r["walking"] == "True"}
            )
        for k in METRICS:
            if r[k] and base[k]:
                largest[k] = max(largest[k], abs(float(r[k]) - float(base[k])))
            elif r[k] != base[k]:
                missing[k] += 1
    return dict(
        fit=fit,
        episodes=len(current),
        exact_csv_fields=not changes,
        scope="Paired episode CSV fields only. Host, worker count and training internals excluded.",
        walking_flips=flips,
        trace_differences=changes["trace_sha256"],
        changed_counts=dict(changes),
        max_abs_delta=largest,
        missing_deltas=dict(missing),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit_label")
    p.add_argument("score_dir", type=Path)
    p.add_argument("--reference", type=Path, default=Path("results/phase/episodes.csv"))
    p.add_argument(
        "--require-exact", action="store_true", help="Fail on any paired CSV field difference"
    )
    args = p.parse_args()
    try:
        report = compare(args.fit_label, args.score_dir, args.reference)
    except (KeyError, ValueError, OSError) as e:
        p.error(str(e))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if args.require_exact and not report["exact_csv_fields"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Pair a verified delay score with a published fit, including MJX/native comparisons."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

from stridecheck.analysis import read
from stridecheck.cli import digest
from stridecheck.delay import evaluate, train
from stridecheck.motion import PLAN

HASH = re.compile(r"[a-f0-9]{64}")
KEY = evaluate.KEY
SCALARS = (*evaluate.MEASURES, "pulse_ticks")
FLAGS = ("walking", "terminated", "truncated")
FIELDS = {*KEY, *SCALARS, *FLAGS, "start_sha256", "trace_sha256", "delay_ms"}


def _plan(plan):
    """The training schedule is fixed by protocol, independently of either host."""
    settings = dict(
        protocol=train.PROTOCOL,
        points=list(train.POINTS),
        arm="tracking",
        batch=64,
        horizon=8,
        lanes=[16, 16, 32],
        delays_ms=[0, 20, 40],
        reference=PLAN,
        noise=0.27,
        lr=0.09,
        epochs=4,
        minibatch=256,
        gamma=0.98,
        gae=0.95,
        clip=0.2,
    )
    backend = plan["backend"]
    platform = plan["platform"]
    parity = plan["parity_sha256"]
    if (
        set(plan)
        != set(settings)
        | {"platform", "backend", "threads", "mode", "source", "parity_sha256", "seed"}
        or any(plan[k] != v for k, v in settings.items())
        or backend not in ("mjx", "native")
        or plan["mode"] not in train.FORECASTS
        or type(plan["seed"]) is not int
        or plan["seed"] not in range(3)
        or not 1 <= plan["threads"] <= 64
        or platform["optimizer"] != "cpu"
        or platform["forecast"] != "native-cpu"
        or platform["plant"] not in ("cpu", "gpu")
        or not platform["device"]
        or (backend == "native" and (parity is not None or platform["plant"] != "cpu"))
        or (backend == "mjx" and not HASH.fullmatch(parity or ""))
        or plan["source"].keys() != train.sources(backend).keys()
        or not all(HASH.fullmatch(h) for h in plan["source"].values())
    ):
        raise ValueError("Incompatible delay training plan")
    return f"{backend}-{plan['mode']}-{plan['seed']}"


def _validate(row):
    """CSV carries the gait label but omits switch times. Check necessary conditions."""
    s = int(row["steps"])
    contact = float(row["contact"])
    slip = row["slip"]
    if (
        any(row[k] not in ("True", "False") for k in FLAGS)
        or any(not HASH.fullmatch(row[k]) for k in ("trace_sha256", "start_sha256"))
        or any(not math.isfinite(float(row[k])) for k in SCALARS if k != "slip" or slip)
        or any(float(row[k]) < 0 for k in ("tracking_rmse", "reach", "gap", "impulse_ns"))
        or (slip and float(slip) < 0)
        or not 0 <= int(row["switches"]) <= s
        or not 1 <= s <= 250
        or row["terminated"] == row["truncated"]
        or (row["truncated"] == "True" and s != 250)
        or int(row["delay_ms"]) != int(row["lag"]) * 20
        or not 0 <= int(row["pulse_ticks"]) <= 3 * int(row["pulse"])
        or not 0 <= contact <= 1
        or (contact == 0) != (slip == "")
        or (
            row["walking"] == "True"
            and (
                row["truncated"] != "True"
                or int(row["switches"]) < 4
                or float(row["progress_m"]) < 1.25
                or contact < 0.9
                or float(slip) > 0.15
                or float(row["tracking_rmse"]) > 0.3
            )
        )
    ):
        raise ValueError("Invalid scalar episode or walking label")


def _reference(path, label, roster):
    index = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if set(header) != FIELDS | {"fit"} or len(header) != len(FIELDS) + 1:
            raise ValueError("Unexpected delay CSV columns")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("Incomplete reference row")
            if row["fit"] not in roster:
                raise ValueError("Unrecognized fit label in delay CSV")
            if row.pop("fit") != label:
                continue
            key = tuple(row[k] for k in KEY)
            if key in index:
                raise ValueError(f"Duplicate reference episode {key}")
            _validate(row)
            index[key] = row
    return index


def compare(label, score, reference):
    meta, rows = evaluate.checked(score)
    plan = meta["plan"]
    actual = _plan(plan)
    plans_path = reference.with_name("plans.json")
    roster = read(plans_path)
    if label not in roster:
        raise ValueError(f"Unknown delay fit {label}")
    baseline = roster[label]
    if (
        _plan(baseline) != label
        or (plan["seed"], plan["mode"]) != (baseline["seed"], baseline["mode"])
        or not HASH.fullmatch(meta["fit_sha256"])
    ):
        raise ValueError("Training seed, mode, fit digest or label mismatch")
    original = _reference(reference, label, roster)
    if len(original) != len(rows):
        raise ValueError("Reference and score grids differ")

    changes = Counter()
    flips = []
    missing = Counter()
    delta = dict.fromkeys(SCALARS, 0.0)
    paired = {}
    for trial in rows:
        if set(trial) != FIELDS | {"switch_ticks"}:
            raise ValueError("Unexpected scored measurements")
        current = {k: "" if trial[k] is None else str(trial[k]) for k in FIELDS}
        _validate(current)
        key = tuple(current[k] for k in KEY)
        old = original.pop(key, None)
        if old is None or current["start_sha256"] != old["start_sha256"]:
            raise ValueError(f"Missing or unmatched start {key}")
        changes.update(k for k in FIELDS if current[k] != old[k])
        group = paired.setdefault(
            key[:-1],
            dict(
                **{k: trial[k] for k in KEY[:-1]},
                delay_ms=trial["delay_ms"],
                n=0,
                reference_walks=0,
                current_walks=0,
                gained=[],
                lost=[],
                trace_changes=0,
            ),
        )
        group["n"] += 1
        group["reference_walks"] += old["walking"] == "True"
        group["current_walks"] += trial["walking"]
        group["trace_changes"] += current["trace_sha256"] != old["trace_sha256"]
        if current["walking"] != old["walking"]:
            group["gained" if trial["walking"] else "lost"].append(trial["seed"])
            flips.append({**{k: trial[k] for k in KEY}, "now_walking": trial["walking"]})
        for k in SCALARS:
            if current[k] and old[k]:
                delta[k] = max(delta[k], abs(float(current[k]) - float(old[k])))
            elif current[k] != old[k]:
                missing[k] += 1

    sources = baseline["source"].keys() | plan["source"].keys()
    ticks = plan["batch"] * plan["horizon"] * plan["points"][-1]
    return dict(
        fit=label,
        score_fit=actual,
        episodes=len(rows),
        train_steps=ticks,
        optimizer_steps_per_network=ticks * plan["epochs"] // plan["minibatch"],
        reference_backend=baseline["backend"],
        score_backend=plan["backend"],
        backend_changed=baseline["backend"] != plan["backend"],
        reference_platform=baseline["platform"],
        score_platform=plan["platform"],
        changed_sources=sorted(
            k for k in sources if baseline["source"].get(k) != plan["source"].get(k)
        ),
        parity_receipt_changed=baseline["parity_sha256"] != plan["parity_sha256"],
        score_fit_sha256=meta["fit_sha256"],
        reference_csv_sha256=digest(reference),
        reference_plans_sha256=digest(plans_path),
        exact_csv_fields=not changes,
        scope="Episode scalars and trace hashes only. Switch times, backend and training internals excluded.",
        trace_differences=changes["trace_sha256"],
        changed_counts=dict(changes),
        max_abs_delta=delta,
        missing_deltas=dict(missing),
        walking_flips=flips,
        groups=list(paired.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", help="Reference fit name such as native-calibrated-0")
    parser.add_argument("score", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("results/delay/episodes.csv"))
    parser.add_argument(
        "--require-exact",
        action="store_true",
        help="Exit 1 on changed paired episode fields, including trace hashes",
    )
    args = parser.parse_args()
    try:
        report = compare(args.label, args.score, args.reference)
    except (
        ValueError,
        KeyError,
        OSError,
        TypeError,
        AttributeError,
        IndexError,
        csv.Error,
    ) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if args.require_exact and not report["exact_csv_fields"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Rebuild the development contrasts with one matched observation per training seed."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "paired"
SEEDS = (0, 1, 2)
STARTS = range(1001, 1021)
ARMS = ("clean", "mixed")
GRID = [("calibrated", 0)] + [
    (mode, delay) for delay in (20, 40) for mode in ("calibrated", "nominal", "advance", "unaware")
]


def require(ok, context):
    if not ok:
        raise ValueError(f"Invalid paired evidence: {context}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_plan(record, backend, seed, parity):
    clean, mixed = (record["plans"][arm] for arm in ARMS)
    require(mixed == dict(clean, protocol="delay-ppo-v1", lanes=[16, 16, 32]), "unmatched arms")
    require(
        clean["protocol"] == "clean-ppo-v1"
        and clean["lanes"] == [64, 0, 0]
        and clean["backend"] == backend
        and clean["seed"] == seed
        and clean["platform"]["plant"] == clean["platform"]["optimizer"] == "cpu"
        and clean["platform"]["forecast"] == "native-cpu"
        and clean["parity_sha256"] == (parity if backend == "mjx" else None)
        and clean["points"][-1] == 640
        and clean["batch"] == 64
        and clean["horizon"] == 8
        and clean["delays_ms"] == [0, 20, 40]
        and clean["mode"] == "calibrated",
        "training configuration",
    )
    for arm, plan in zip(ARMS, (clean, mixed), strict=True):
        ticks = [640 * 8 * lanes for lanes in plan["lanes"]]
        require(
            record["fits"][arm]["budget"]
            == dict(
                plant_ticks=327680,
                optimizer_steps_per_network=5120,
                by_delay=ticks,
                forecast_ticks=ticks[1] + 2 * ticks[2],
            ),
            "training budget",
        )
    common = {k: v for k, v in clean.items() if k not in ("backend", "seed", "parity_sha256")}
    common["source"] = {k: v for k, v in clean["source"].items() if k != "delay/mjx.py"}
    return common, record["source"]


def index(rows, starts):
    by = {}
    for r in rows:
        key = r["arm"], r["mode"], r["delay_ms"], r["seed"]
        require(key not in by, "duplicate trial")
        require(starts.setdefault(r["seed"], r["start_sha256"]) == r["start_sha256"], "reset")
        require(
            r["lag"] * 20 == r["delay_ms"]
            and r["pulse"] == r["pulse_ticks"] == r["impulse_ns"] == 0,
            "intervention",
        )
        switches = r["switch_ticks"]
        require(
            r["switches"] == len(switches)
            and r["truncated"] != r["terminated"]
            and 1 <= r["steps"] <= 250
            and (r["terminated"] or r["steps"] == 250),
            "endpoint",
        )
        # The published straight-command screen at 0.5 m/s over five seconds.
        walk = (
            r["truncated"]
            and len(switches) >= 4
            and switches[0] <= 125 < switches[-1]
            and r["progress_m"] >= 1.25
            and r["contact"] >= 0.9
            and r["slip"] is not None
            and r["slip"] <= 0.15
            and r["tracking_rmse"] <= 0.3
        )
        require(walk is r["walking"], "gait decision")
        by[key] = walk
    expected = {(a, m, d, s) for a in ARMS for m, d in GRID for s in STARTS}
    require(by.keys() == expected and len(set(starts.values())) == len(STARTS), "grid")
    return by


def paired(root, backend, seed, starts, parity):
    manifest = json.loads((root / "manifest.json").read_bytes())
    require(
        manifest
        == dict(
            protocol="paired-ppo-v1",
            sha256={
                name: digest(root / name) for name in ("plan.json", "report.json", "episodes.json")
            },
        ),
        root,
    )
    shared = validate_plan(json.loads((root / "plan.json").read_bytes()), backend, seed, parity)
    by = index(json.loads((root / "episodes.json").read_bytes()), starts)
    report = json.loads((root / "report.json").read_bytes())
    require(
        report["seed"] == seed and report["backend"] == backend and report["episodes"] == len(by),
        "report identity",
    )
    deltas = {}
    for (mode, delay), r in zip(GRID, report["contrasts"], strict=True):
        clean, mixed = [{s for s in STARTS if by[a, mode, delay, s]} for a in ARMS]
        expected = dict(
            mode=mode,
            delay_ms=delay,
            n=len(STARTS),
            clean=len(clean),
            mixed=len(mixed),
            gains=sorted(mixed - clean),
            losses=sorted(clean - mixed),
            ties=len(STARTS) - len(clean ^ mixed),
        )
        require(all(r[k] == v for k, v in expected.items()), "paired flips")
        deltas[mode, str(delay)] = len(mixed) - len(clean)
    for delay in ("20", "40"):
        deltas["calibrated", delay + "-0"] = deltas["calibrated", delay] - deltas["calibrated", "0"]
    return shared, deltas


def summarize(counts):
    """Convert pass differences to percentage points before summarizing across seeds."""
    require(len(counts) == len(SEEDS), "training seeds")
    pp = [100 * c / len(STARTS) for c in counts]
    omitted = [mean(pp[:i] + pp[i + 1 :]) for i in SEEDS]
    return [*counts, round(mean(pp), 4), round(stdev(pp), 4), *omitted]


def build():
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "training_plant",
            "inference",
            "delay_ms",
            "seed_0_pass_delta",
            "seed_1_pass_delta",
            "seed_2_pass_delta",
            "mean_pp",
            "sample_sd_pp",
            "omit_0_pp",
            "omit_1_pp",
            "omit_2_pp",
        ]
    )
    starts, data = {}, {}
    parity = digest(DATA / "backends" / "parity.json")
    reference = None
    for backend, prefix in (("native", ""), ("mjx", "mjx-")):
        for seed in SEEDS:
            shared, delta = paired(DATA / f"{prefix}seed-{seed}", backend, seed, starts, parity)
            if reference is None:
                reference = shared
            require(reference == shared, "inconsistent training settings or scorer")
            for key, count in delta.items():
                data.setdefault((backend, *key), []).append(count)
    for (backend, mode, delay), counts in list(data.items()):
        if backend == "mjx":
            native = data["native", mode, delay]
            data["mjx-minus-native", mode, delay] = [
                a - b for a, b in zip(counts, native, strict=True)
            ]
    for key, counts in data.items():
        writer.writerow([*key, *summarize(counts)])
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="Print the regenerated CSV")
    csv_text = build()
    if parser.parse_args().emit:
        print(csv_text, end="")
    else:
        require(
            (HERE / "sensitivity.csv").read_bytes() == csv_text.encode(), "stale sensitivity.csv"
        )
        print("Verified 2,160 development episodes, 3 paired training seeds and 33 contrasts.")

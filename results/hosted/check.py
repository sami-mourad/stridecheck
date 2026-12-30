"""Recount the public default Colab measurements without simulator dependencies."""

import csv
import itertools
import json
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
EXTRACT = runpy.run_path(str(HERE / "extract.py"))
M1 = EXTRACT["M1"]
digest = EXTRACT["digest"]
require = EXTRACT["require"]
RECEIPT = "d74158a9e7e207835488d5e04c3970d12c6cc22841f45758f8e2c9a8edbed43d"


def records(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def m0(receipt):
    ref = json.loads((RESULTS / "research/gym.json").read_bytes())
    cpu = {(r["policy"], r["seed"], r["delay"]): r["steps"] for r in ref["cells"]}
    rows = records(HERE / "m0.csv")
    policies = ("zero", "ppo", "student")
    require(set(cpu) == set(itertools.product(policies, range(101, 106), range(3))), "M0 keys")
    require(len(rows) == 90 and len(ref["cells"]) == 45, "M0 row count")
    repeats = []
    for fit, summary in zip(("m0", "m0-repeat"), receipt["m0"], strict=True):
        hosted = {
            (r["policy"], int(r["seed"]), int(r["delay_ticks"])): int(r["steps"])
            for r in rows
            if r["fit"] == fit
        }
        require(
            cpu.keys() == hosted.keys() and sum(hosted.values()) == summary["total_ticks"],
            "M0 totals",
        )
        require(summary["trace_script_sha256"] == ref["trace_script_sha256"], "Trace script")
        repeats.append(hosted)
    require(
        repeats[0] == repeats[1] and len({m["traces_sha256"] for m in receipt["m0"]}) == 1,
        "M0 repeat",
    )
    for policy in policies:
        keys = [k for k in cpu if k[0] == policy]
        a, b = (sum(data[k] for k in keys) for data in (cpu, repeats[0]))
        shorter = sum(repeats[0][k] < cpu[k] for k in keys)
        longer = sum(repeats[0][k] > cpu[k] for k in keys)
        print(f"M0 {policy} ticks: local {a}, hosted {b}, shorter {shorter}/15, longer {longer}/15")


def m1(audit):
    rows = records(HERE / "m1_pairs.csv")
    M1["verify"](rows)

    def keyed(data):
        return {tuple(r[k] for k in M1["FIELDS"][:5]): r for r in data}

    cpu = records(M1["DATA"])
    require(len(cpu) == len(rows) and keyed(cpu) == keyed(rows), "M1 paired endpoints")
    for cap, saved in audit["by_cap"].items():
        measured = dict(
            total=len(rows),
            upright_at_cap=sum(r["fell_" + cap] == "0" for r in rows),
            pulse_assigned=sum(int(r["push_scale"]) for r in rows),
            pulse_began=sum(int(r["push_ticks_" + cap]) > 0 for r in rows),
            pulse_complete=sum(int(r["push_ticks_" + cap]) == 3 for r in rows),
        )
        require(saved == measured, "M1 audit mismatch")
    require(
        all(audit["fit"]["weight_hashes"][k] != v for k, v in M1["WEIGHTS"].items()),
        "Weight comparison",
    )
    print("M1: 324/324 matched horizon endpoints, different teacher and student digests")


def gate(receipt):
    report = json.loads((HERE / "gate.json").read_bytes())
    limits = dict(q=1e-7, v=1e-6, landmarks=1e-7, contact=0.0, effort=1e-8, task=1e-7, fall=0.0)
    require(
        report["limits"] == limits and report["backend"] == "gpu" and report["passed"],
        "Gate protocol",
    )
    raw = (HERE / "gate.csv").read_text().replace("\n", "\r\n").encode()
    require(digest(raw) == receipt["raw_gate_csv_sha256"], "Raw gate CSV")
    rows = records(HERE / "gate.csv")
    keys = {(int(r["sample"]), int(r["seed"]), int(r["delay_ms"])) for r in rows}
    require(
        len(rows) == report["anchored_steps"] == 2250
        and keys == set(itertools.product(range(250), (81, 82, 83), (0, 20, 40))),
        "Gate coverage",
    )
    for key, limit in limits.items():
        errors = [float(r[key]) for r in rows]
        require(
            all(0 <= x <= limit for x in errors) and max(errors) == report["max_abs_error"][key],
            key,
        )
    require(
        max(float(r["free_dz"]) for r in rows) == report["open_loop_max_abs_height_m"], "Open loop"
    )
    require(
        sum(r["native_fall"] != r["free_fall"] for r in rows)
        == report["open_loop_fall_disagreements"],
        "Open loop falls",
    )
    require(sum(int(r["native_fall"]) for r in rows) == report["native_falls"], "Native falls")
    require(sorted({int(r["native_mask"]) for r in rows}) == report["native_masks_seen"], "Masks")
    print("MJX: 2,250 anchored steps within seven limits. Max errors", report["max_abs_error"])


def demo():
    cpu = {
        int(r["lag"]): r
        for r in records(RESULTS / "delay/retention.csv")
        if r["policy"] == "prior_forecast" and r["seed"] == "1001"
    }
    rows = json.loads((HERE / "demo.json").read_bytes())
    require([r["lag"] for r in rows] == [0, 1, 2], "Demo grid")
    for r in rows:
        ref = cpu[r["lag"]]
        require(
            all(
                str(r[key]) == ref[key]
                for key in (
                    "seed",
                    "delay_ms",
                    "pulse",
                    "steps",
                    "start_sha256",
                    "trace_sha256",
                    "walking",
                )
            ),
            "Demo reference",
        )
        ticks = r["switch_ticks"]
        passed = (
            r["steps"] == 250
            and not r["terminated"]
            and r["truncated"]
            and r["switches"] == len(ticks) >= 4
            and min(ticks) <= 125 < max(ticks)
            and r["progress_m"] >= 1.25
            and r["tracking_rmse"] <= 0.30
            and r["slip"] <= 0.15
            and r["contact"] >= 0.90
        )
        require(passed and r["walking"] and r["screen_match"] and r["exact_trace"], "Demo screen")
    print("CPU demo: 3/3 walks, matched reference start and trace digests")


def main():
    raw = (HERE / "receipt.json").read_bytes()
    require(digest(raw) == RECEIPT, "Receipt digest")
    receipt = json.loads(raw)
    for name, expected in receipt["sha256"].items():
        require(digest((HERE / name).read_bytes()) == expected, name)
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python check.py [UNPACKED_RETURN]")
    if len(sys.argv) == 2:
        for name, data in EXTRACT["extract"](Path(sys.argv[1])).items():
            require(data == (HERE / name).read_bytes(), f"Regeneration mismatch: {name}")
        print("All 101 original payload digests and regenerated extracts match.")
    m0(receipt)
    m1(receipt["m1"])
    gate(receipt)
    demo()
    seconds = sum(stage["seconds"] for stage in receipt["stages"].values())
    print(f"Recorded stages: {seconds:.2f} s")


if __name__ == "__main__":
    main()

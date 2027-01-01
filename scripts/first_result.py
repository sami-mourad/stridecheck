"""Audit the headline paired controls offline. No model is executed here."""

import csv
import hashlib
import json
from itertools import product
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed evidence in {path.name}")


def match(rows):
    """Keep only paired update-480 interventions. Each fit shares the same 20 starts."""
    policies = ("previous", "previous_predict")
    pairs = {name: {} for name in policies}
    for r in rows:
        name = r["policy"]
        if (
            name not in pairs
            or not r["fit"].startswith("native-calibrated-")
            or (r["split"], r["delay_ms"], r["pulse"]) != ("matched", "40", "0")
        ):
            continue
        key = r["fit"], int(r["seed"])
        if key in pairs[name] or r["walking"] not in ("True", "False"):
            raise ValueError("Duplicate assignment or invalid gait flag")
        pairs[name][key] = (r["start_sha256"], r["walking"] == "True")
    expected = set(product([f"native-calibrated-{i}" for i in range(3)], range(1001, 1021)))
    if any(set(group) != expected for group in pairs.values()):
        raise ValueError("Incomplete control grid")
    before, after = pairs.values()
    if any(before[k][0] != after[k][0] for k in expected):
        raise ValueError("A matched start changed")
    return sum(before[k][1] for k in expected), sum(after[k][1] for k in expected), len(expected)


def main():
    delay = RESULTS / "delay"
    table = delay / "episodes.csv"
    verify(table, json.loads((delay / "sha256.json").read_bytes())[table.name])
    with table.open(encoding="utf-8", newline="") as f:
        a, b, n = match(csv.DictReader(f))
    print(f"40 ms, frozen weights: {a}/{n} without prediction -> {b}/{n} with prediction")
    print("Three fits, 20 shared starts. The predictor has access to simulated state and delay.")
    walking = RESULTS / "walking"
    path = walking / "transfer.json"
    verify(path, json.loads((walking / "manifest.json").read_bytes())["sha256"][path.name])
    rows = json.loads(path.read_bytes())
    for name in ("teacher", "student_11", "student_29", "playback_11", "playback_29"):
        group = [r for r in rows if r["arm"] == name]
        if len(group) != 12 or {(r["seed"], r["delay_ms"]) for r in group} != set(
            product(range(51001, 51005), (0, 20, 40))
        ):
            raise ValueError("Incomplete transfer grid")
        print(f"{name:<12} {sum(row['walking'] for row in group):2}/12 gait passes")
        if name.startswith("student"):
            for row in group:
                if not row["walking"]:
                    end = "fell" if row["terminated"] else "missed gait screen"
                    print(
                        f"  reset {row['seed']}, {row['delay_ms']} ms, {end} at {row['steps'] / 50:.2f} s"
                    )
    print("Stored development data only. See docs/research/teacher-to-student.md for assumptions.")


if __name__ == "__main__":
    main()

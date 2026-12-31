"""Recount the stored decisions on matched starts without training or installing anything."""

import csv
import hashlib
import itertools
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DELAYS = (0, 20, 40)
ARMS = ("clean", "mixed")
CONDITIONS = [("calibrated", 0)] + list(
    itertools.product(("calibrated", "nominal", "advance", "unaware"), (20, 40))
)
KEYS = {
    (fit, arm, mode, lag, reset)
    for fit, arm, (mode, lag), reset in itertools.product(
        range(3), ARMS, CONDITIONS, range(1001, 1021)
    )
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_grid(rows):
    grid = {}
    for key, decision, start, trace in rows:
        require(key in KEYS and key not in grid, f"Unexpected or duplicate trial {key}")
        require(type(decision) is int and decision in (0, 1), "Invalid gait decision")
        require(all(re.fullmatch("[0-9a-f]{64}", h) for h in (start, trace)), "Invalid digest")
        grid[key] = (decision, start, trace)
    require(grid.keys() == KEYS, "Missing trials")
    return grid


def hosted():
    with (HERE / "episodes.csv").open(newline="", encoding="utf8") as f:
        return read_grid(
            (
                (int(r["fit"]), r["arm"], r["mode"], int(r["delay_ms"]), int(r["reset"])),
                int(r["walked"]),
                r["start_sha256"],
                r["trace_sha256"],
            )
            for r in csv.DictReader(f)
        )


def local(prefix):
    return read_grid(
        (
            (fit, r["arm"], r["mode"], r["delay_ms"], r["seed"]),
            int(r["walking"]),
            r["start_sha256"],
            r["trace_sha256"],
        )
        for fit in range(3)
        for r in load(HERE.parent / "paired" / f"{prefix}seed-{fit}" / "episodes.json")
    )


def calibrated(grid, fits):
    return [
        [
            sum(grid[f, a, "calibrated", ms, r][0] for f in fits for r in range(1001, 1021))
            for a in ARMS
        ]
        for ms in DELAYS
    ]


def main():
    receipt = load(HERE / "evidence.json")
    require(
        receipt["full_study_status"] == "partial" and receipt["completed_stages"] == 28,
        "The separate T4 study stopped early",
    )
    require(
        receipt["parity_exit"] == 1 and receipt["checkpoint_retry_ran"] is False,
        "The retry stopped before training",
    )
    require(receipt["episodes_sha256"] == digest(HERE / "episodes.csv"), "Changed extract")
    require(
        len(receipt["fits"]) == 6
        and {(r["seed"], r["arm"]) for r in receipt["fits"]}
        == set(itertools.product(range(3), ARMS)),
        "Missing fits",
    )
    for r in receipt["fits"]:
        require(
            (r["updates"], r["physical_steps"], r["optimizer_steps"], r["forecast_steps"])
            == (640, 327680, 5120, 409600 if r["arm"] == "mixed" else 0),
            "Budget mismatch",
        )
    t4 = hosted()
    print("Calibrated passes, clean / mixed out of 60 at 0, 20 and 40 ms")
    for name, prefix in (("native", ""), ("mjx-cpu", "mjx-")):
        cpu = local(prefix)
        require(all(t4[k][1] == cpu[k][1] for k in KEYS), "Unmatched start")
        flips = sum(t4[k][0] != cpu[k][0] for k in KEYS)
        require(flips == receipt["changed_gait"][name], "Gait differences changed")
        print(name, calibrated(cpu, range(3)), "changed decisions vs T4", flips)
    print("T4", calibrated(t4, range(3)))
    for seed in range(3):
        counts = calibrated(t4, [seed])
        base, _, delayed = counts
        change = (delayed[1] - delayed[0]) - (base[1] - base[0])
        print("T4 seed", seed, counts, "adjusted 40 ms margin", change)
    require(
        set(receipt["walking_hashes"]) == {"information", "transfer", "recovery", "report"},
        "Walking evidence incomplete",
    )
    for name, expected in receipt["walking_hashes"].items():
        require(
            digest(HERE.parent / "walking" / f"{name}.json") == expected,
            f"Changed connected walking file {name}",
        )
    print("Hosted CPU walking files match. Separate GPU study partial. No simulation executed.")


if __name__ == "__main__":
    main()

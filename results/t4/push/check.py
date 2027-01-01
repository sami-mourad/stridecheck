"""Recount a post hoc matched-push comparison from saved episode summaries."""

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("clean", "mixed")
DELAYS = (0, 20, 40)
SEEDS = range(3)
MATCHED = range(1001, 1021)
ADDITIONAL = range(1101, 1121)
HEX = re.compile("[0-9a-f]{64}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(path, digest):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Changed {path.name}")
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            yield (int(row["fit"]), row["arm"], int(row["delay_ms"]), int(row["reset"])), row


@dataclass(frozen=True)
class Trial:
    survived: bool
    other_gates: bool
    rmse: float

    def walked(self, limit=0.30):
        return self.survived and self.other_gates and self.rmse <= limit


def score(row):
    """Reconstruct the five-second straight-walk screen from saved measurements."""
    steps = int(row["steps"])
    times = list(map(int, row["switch_ticks"].split()))
    progress = float(row["progress_m"])
    contact = float(row["contact"])
    slip = float(row["slip_m_s"])
    error = float(row["tracking_rmse"])
    require(
        1 <= steps <= 250
        and row["fell"] in ("0", "1")
        and (row["fell"] == "1" or steps == 250)
        and all(4 <= t <= steps - 2 for t in times)
        and all(b - a >= 3 for a, b in zip(times, times[1:], strict=False))
        and math.isfinite(progress)
        and 0 < contact <= 1
        and 0 <= error < math.inf
        and 0 <= slip < math.inf,
        "Invalid episode measurements",
    )
    other_gates = (
        len(times) >= 4
        and times[0] <= 125 < times[-1]
        and progress >= 1.25
        and contact >= 0.9
        and slip <= 0.15
    )
    trial = Trial(row["fell"] == "0", other_gates, error)
    require(row["walked"] == str(int(trial.walked())), "Gait decision differs")
    return trial


def read():
    receipt = json.loads((HERE / "receipt.json").read_bytes())
    original = json.loads((HERE.parent / "evidence.json").read_bytes())
    plans = {(r["fit"], r["arm"]): r["plan_sha256"] for r in receipt["fits"]}
    require(
        len(plans) == len(receipt["fits"]) == 6
        and plans == {(r["seed"], r["arm"]): r["plan_sha256"] for r in original["fits"]}
        and receipt["later_return_sha256"] == original["return_sha256"]
        and receipt["control_sha256"] == original["episodes_sha256"]
        and receipt["update"] == 640
        and receipt["inference"] == "calibrated",
        "Different training comparison",
    )
    controls = {}
    starts = {}
    for key, r in records(HERE.parent / "episodes.csv", receipt["control_sha256"]):
        if r["mode"] == "calibrated":
            require(key not in controls and r["walked"] in ("0", "1"), "Invalid comparator")
            controls[key] = int(r["walked"])
            require(
                starts.setdefault(key[-1], r["start_sha256"]) == r["start_sha256"], "Start drift"
            )
    require(set(controls) == set(product(SEEDS, ARMS, DELAYS, MATCHED)), "Unpaired controls")

    forces = {}
    trials = {}
    for key, r in records(HERE / "episodes.csv", receipt["episodes_sha256"]):
        k = key[-1]
        require(key not in trials and HEX.fullmatch(r["trace_sha256"]), "Bad trial key or trace")
        require(
            HEX.fullmatch(r["start_sha256"])
            and starts.setdefault(k, r["start_sha256"]) == r["start_sha256"],
            "Unmatched initial state",
        )
        fx, fy = float(r["fx_n"]), float(r["fy_n"])
        magnitude = math.hypot(fx, fy)
        require(math.isclose(magnitude * 0.06, float(r["impulse_ns"]), abs_tol=1e-9), "Wrong dose")
        if k in MATCHED:
            tick = int(r["push_tick"])
            require(
                r["split"] == "matched"
                and r["pulse_ticks"] == "3"
                and 20 <= tick <= 79
                and tick + 3 <= int(r["steps"])
                and 0 < magnitude
                and max(abs(fx), abs(fy)) <= 65
                and forces.setdefault(k, (tick, fx, fy)) == (tick, fx, fy),
                "Inconsistent pulse",
            )
        else:
            require(
                r["split"] == "additional"
                and r["pulse_ticks"] == "0"
                and not r["push_tick"]
                and magnitude == 0,
                "Invalid additional start",
            )
        trials[key] = score(r)
    require(
        set(trials) == set(product(SEEDS, ARMS, DELAYS, (*MATCHED, *ADDITIONAL)))
        and len(set(starts.values())) == 40,
        "Missing or unexpected starts",
    )
    return controls, trials


def sensitivity(trials):
    """Change only the velocity-error limit for the same 40 ms pushed trials."""
    groups = [[trials[s, arm, 40, k] for s, k in product(SEEDS, MATCHED)] for arm in ARMS]
    require(
        all(t.other_gates for group in groups for t in group if t.survived),
        "A survivor missed a non-RMSE gate",
    )
    misses = tuple(sum(t.survived and not t.walked() for t in group) for group in groups)
    require(misses == (14, 3), "Unexpected RMSE-only misses")
    print(f"40 ms pushed, RMSE-only misses at 0.30 m/s: {misses[0]}/{misses[1]} clean/mixed")
    for limit, expected in [(0.29, (8, 26)), (0.30, (32, 48)), (0.31, (38, 50))]:
        counts = tuple(sum(t.walked(limit) for t in group) for group in groups)
        require(counts == expected, "Unexpected sensitivity counts")
        print(f"40 ms pushed, RMSE <= {limit:.2f} m/s: {counts[0]}/{counts[1]} clean/mixed passes")


def main():
    controls, trials = read()
    print("Counts per arm out of 60, clean / mixed. Last column gives paired effects per seed.")
    print("ms   no push    push    survived push    other starts    clean loss minus mixed loss")
    for ms in DELAYS:

        def counts(arm, seed, lag=ms):
            keys = [(seed, arm, lag, k) for k in MATCHED]
            return (
                sum(controls[key] for key in keys),
                sum(trials[key].walked() for key in keys),
                sum(trials[key].survived for key in keys),
                sum(trials[seed, arm, lag, k].walked() for k in ADDITIONAL),
            )

        table = [[counts(a, s) for a in ARMS] for s in SEEDS]
        totals = [tuple(sum(r[i][j] for r in table) for i in range(2)) for j in range(4)]
        effects = [(c[0] - c[1]) - (m[0] - m[1]) for c, m in table]
        print(ms, *[f"{c}/{m}" for c, m in totals], sum(effects), effects, sep="     ")
    sensitivity(trials)
    print("720 stored trials checked against 360 original controls. No fitting or replay.")


if __name__ == "__main__":
    main()

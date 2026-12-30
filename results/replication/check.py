"""Audit measured development transfer without importing the simulator or training code."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DONORS = [0, 1, 2]
FITS = [11, 29]
STARTS = list(range(61001, 61009))
DELAYS = [0, 20, 40]
ARMS = [
    "teacher",
    *(f"{mode}_{fit}" for mode in ("student", "playback", "immediate") for fit in FITS),
]
PROTOCOL = "fbc1083a39e65c2997683dd41a484beefbeed20c14fccec1cca3eb04e68ab466"


def require(ok, what):
    if not ok:
        raise ValueError(f"Invalid replication evidence: {what}")


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def provenance(folder):
    receipt = read(folder / "receipt.json")
    names = ["plan.json", *(f"{k}-{d}.json" for d in DONORS for k in ("training", "episodes"))]
    require(receipt["sha256"] == {f: digest(folder / f) for f in names}, "receipt")
    plan = read(folder / "plan.json")
    require(
        plan["donors"] == DONORS
        and plan["starts"] == STARTS
        and plan["fits"] == FITS
        and plan["arms"] == ARMS
        and plan["delays_ms"] == DELAYS,
        "protocol grid",
    )
    package = ROOT / "src/stridecheck"
    files = [
        *package.rglob("*.py"),
        package / "phase/step.c",
        ROOT / "results/delay/previous.json",
        ROOT / "results/phase/learning.csv",
        ROOT / "results/development/steps/plan-250.csv",
        HERE / "run.py",
        HERE / "protocol.md",
    ]
    require(
        digest(HERE / "protocol.md") == PROTOCOL
        and plan["source"] == {p.relative_to(ROOT).as_posix(): digest(p) for p in files},
        "source or protocol",
    )
    runtime = plan["runtime"]
    require(
        runtime["native_batch_threads"] == 4
        and all(
            runtime["settings"][k] == "1"
            for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        ),
        "threads",
    )
    seconds = []
    for donor, t in zip(DONORS, receipt["timings"], strict=True):
        require(t["donor"] == donor and len(t["fit_s"]) == 2, "timing grid")
        seconds.extend([t["prior_s"], *t["fit_s"], t["score_s"]])
    require(
        all(n > 0 for n in seconds) and sum(seconds) <= receipt["elapsed_s"] < math.inf, "timing"
    )
    return receipt


def training(folder, donor, actors):
    ledger = read(folder / f"training-{donor}.json")
    require(
        ledger["donor"] == donor and ledger["actor_sha256"] == actors[str(donor)]["actor_sha256"],
        "donor",
    )
    for seed, fit in zip(FITS, ledger["fits"], strict=True):
        require(fit["seed"] == seed and re.fullmatch("[0-9a-f]{64}", fit["model_sha256"]), "fit")
        for ms, h in zip(DELAYS, fit["heads"], strict=True):
            n = h["counts"]
            require(
                h["delay_ms"] == ms
                and len(n) == 250
                and n[0] == 256
                and n[-1] >= 2
                and all(type(k) is int for k in n)
                and n == sorted(n, reverse=True)
                and sum(n) == h["labels"]
                and 0 <= h["fit_mse"] < math.inf,
                "training counts",
            )


def index(rows, starts):
    expected = {(arm, s, ms) for arm in ARMS for s in STARTS for ms in DELAYS}
    by = {}
    for row in rows:
        arm, s, ms = key = row["arm"], row["seed"], row["delay_ms"]
        require(key in expected, "duplicate or unknown trial")
        expected.remove(key)
        require(
            all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("start_sha256", "trace_sha256")),
            "digest",
        )
        require(starts.setdefault(s, row["start_sha256"]) == row["start_sha256"], "unpaired reset")
        require(
            row["lag"] * 20 == ms and row["pulse"] == row["pulse_ticks"] == row["impulse_ns"] == 0,
            "intervention",
        )
        head = row["selected_ms"]
        require(
            (head is None if arm == "teacher" else type(head) is int and head in DELAYS)
            and (not arm.startswith("immediate_") or head == 0),
            "head",
        )
        ticks = row["switch_ticks"]
        steps = row["steps"]
        require(
            type(steps) is int
            and 1 <= steps <= 250
            and type(row["terminated"]) is bool
            and row["truncated"] is (not row["terminated"])
            and (row["terminated"] or steps == 250)
            and len(ticks) == row["switches"]
            and all(4 <= t <= steps - 2 for t in ticks)
            and all(b - a >= 3 for a, b in zip(ticks, ticks[1:], strict=False)),
            "endpoint",
        )
        slip = row["slip"]
        require(
            0 <= row["contact"] <= 1
            and (slip is None) == (row["contact"] == 0)
            and (slip is None or 0 <= slip < math.inf)
            and 0 <= row["tracking_rmse"] < math.inf
            and math.isfinite(row["progress_m"]),
            "kinematics",
        )
        walk = (
            row["truncated"]
            and len(ticks) >= 4
            and ticks[0] <= 125 < ticks[-1]
            and row["progress_m"] >= 1.25
            and row["contact"] >= 0.90
            and slip is not None
            and slip <= 0.15
            and row["tracking_rmse"] <= 0.30
        )
        require(walk is row["walking"], "gait")
        by[key] = walk
    require(not expected and len(set(starts.values())) == 8, "incomplete or repeated starts")
    return by


def contrast(donor, by):
    for ms in DELAYS:
        passes = {a: {s for s in STARTS if by[a, s, ms]} for a in ARMS}
        for control in ("teacher", "playback", "immediate"):
            gains, losses, student, other = [], [], [], []
            for fit in FITS:
                a = passes[f"student_{fit}"]
                b = passes["teacher" if control == "teacher" else f"{control}_{fit}"]
                student.append(len(a))
                other.append(len(b))
                gains.append(" ".join(map(str, sorted(a - b))))
                losses.append(" ".join(map(str, sorted(b - a))))
            change = 100 * (sum(student) - sum(other)) / (len(FITS) * len(STARTS))
            yield [donor, ms, control, *student, *other, *gains, *losses, change]


def recount(folder):
    provenance(folder)
    actors = read(ROOT / "results/delay/previous.json")
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "donor",
            "delay_ms",
            "control",
            "student_11",
            "student_29",
            "control_11",
            "control_29",
            "gain_ids_11",
            "gain_ids_29",
            "loss_ids_11",
            "loss_ids_29",
            "mean_change_pp",
        ]
    )
    starts = {}
    for donor in DONORS:
        training(folder, donor, actors)
        by = index(read(folder / f"episodes-{donor}.json"), starts)
        writer.writerows(contrast(donor, by))
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=HERE)
    parser.add_argument("--emit", action="store_true", help="Print recomputed paired CSV")
    opts = parser.parse_args()
    result = recount(opts.folder)
    if opts.emit:
        print(result, end="")
    else:
        require(result.encode() == (HERE / "paired.csv").read_bytes(), "paired outcomes differ")
        print("Verified 504 transfer episodes, 6 student fits, 3 donors and 27 paired contrasts.")
        if opts.folder.resolve() != HERE:
            baseline = provenance(HERE)["sha256"]
            fresh = provenance(opts.folder)["sha256"]
            changed = [k for k in baseline if k != "plan.json" and baseline[k] != fresh[k]]
            require(not changed, f"paired counts agree but evidence changed in {changed}")
            print("All training ledgers and episode rows also match byte for byte.")

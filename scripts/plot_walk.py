"""Recompute matched gait outcomes from the two full-state imitation experiments."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stridecheck.analysis import read
from stridecheck.cli import digest, save, verify
from stridecheck.gait import SEEDS, STRAIGHT, _walking
from stridecheck.motion import PLAN
from stridecheck.tracker import FRESH, POINTS

COVERAGE = {
    "clean": (0, 0),
    "delay20": (20, 0),
    "pulse": (0, 1),
    "both": (20, 1),
    "delay40": (40, 0),
}
LABELS = ["Nominal", "20 ms delay", "Pulse", "Pulse + 20 ms", "40 ms delay"]
FITS = tuple(f"fit-{i}" for i in POINTS)
FULL = (*reversed(FITS), "clock", "tape", "lqr")
TRACKER = {
    "development": (SEEDS, FULL, (0, 0)),
    "additional": (FRESH, FULL, (0, 0)),
    "pulse": (FRESH, ("fit-64", "clock", "lqr"), (0, 1)),
    "delay": (FRESH, ("fit-64", "clock", "lqr"), (20, 0)),
}
CHALLENGE = {k: (range(921, 941), ("mixed", "clean", "lqr"), v) for k, v in COVERAGE.items()}


def check_trial(row, assignment):
    switches = row["switch_ticks"]
    n = row["steps"]
    if (
        row["command"] != list(STRAIGHT)
        or row["friction"] != 0.8
        or (row["delay_ms"], row["pulse"]) != assignment
        or type(n) is not int
        or not 1 <= n <= 250
        or type(row["terminated"]) is not bool
        or type(row["truncated"]) is not bool
        or row["terminated"] == row["truncated"]
        or (row["truncated"] and n != 250)
        or row["progress_m"] != row["dx_m"]
        or not 0 <= row["contact_fraction"] <= 1
        or row["tracking_rmse"] < 0
        or (row["slip_m_s"] is not None and row["slip_m_s"] < 0)
        or len(switches) != row["support_switches"]
        or sorted(set(switches)) != switches
        or any(not 1 <= s <= n - 2 for s in switches)
        or row["walking"] is not _walking(row)
    ):
        raise ValueError("Inconsistent gait, assignment or episode boundary")


def training_check(training, challenge):
    seeds = range(500, 692) if challenge else range(400, 464)
    arms = ("clean", "mixed") if challenge else ("lqr",)
    keys = {(s, a) for s in seeds for a in arms}
    data = {(r["seed"], r.get("arm", "lqr")): r for r in training}
    if len(data) != len(training) or data.keys() != keys:
        raise ValueError("Training roster mismatch")
    for i, s in enumerate(seeds):
        keep = True
        for a in arms:
            row = data[s, a]
            check_trial(row, (20 * (i % 2), (i // 2) % 2) if a == "mixed" else (0, 0))
            keep &= row["truncated"] and row["tracking_rmse"] < 0.33
        if any(data[s, a]["retained"] is not keep for a in arms):
            raise ValueError("Incorrect retention decision")
    if challenge:
        kept = sum(data[s, "clean"]["retained"] for s in seeds)
        return {
            a: dict(
                queried=sum(data[s, a]["steps"] for s in seeds),
                retained=250 * kept,
                retained_starts=kept,
            )
            for a in arms
        }
    return [sum(data[s, "lqr"]["retained"] for s in seeds[:n]) for n in POINTS]


def tabulate(rows, study):
    challenge = study == "challenge"
    key = "condition" if challenge else "group"
    groups = CHALLENGE if challenge else TRACKER
    grid = {(r[key], r["policy"], r["seed"]): r for r in rows}
    if len(grid) != len(rows) or set(grid) != {
        (g, a, s) for g, (seeds, arms, _) in groups.items() for a in arms for s in seeds
    }:
        raise ValueError("Missing, duplicated or unexpected evaluation condition")
    counts, pairs, summary = [], [], {}
    for g, (seeds, arms, assignment) in groups.items():
        summary[g] = {}
        for a in arms:
            block = [grid[g, a, s] for s in seeds]
            for row in block:
                check_trial(row, assignment)
            passed = sum(r["walking"] for r in block)
            common = dict(
                upright=sum(r["truncated"] for r in block),
                **{
                    k: fmean(r[k] for r in block)
                    for k in ("steps", "tracking_rmse", "mean_reach_error")
                },
            )
            counts.append(
                dict(study=study, scenario=g, policy=a, n=len(seeds), passes=passed, **common)
            )
            summary[g][a] = (
                dict(n=len(seeds), passes=passed, **common)
                if challenge
                else dict(
                    total=len(seeds),
                    walk=passed,
                    progress_m=fmean(r["progress_m"] for r in block),
                    **common,
                )
            )
        for a, b in combinations(arms, 2):
            outcomes = [(grid[g, a, s]["walking"], grid[g, b, s]["walking"]) for s in seeds]
            wins, losses = outcomes.count((True, False)), outcomes.count((False, True))
            pairs.append(
                dict(
                    study=study,
                    scenario=g,
                    first=a,
                    second=b,
                    n=len(seeds),
                    first_only=wins,
                    second_only=losses,
                    both=outcomes.count((True, True)),
                    neither=outcomes.count((False, False)),
                    difference_pp=100 * (wins - losses) / len(seeds),
                )
            )
    return counts, pairs, summary


def checked(root, study):
    challenge = study == "challenge"
    manifest = verify(root)
    design = read(root / "design.json")
    expected = ("clean", "mixed") if challenge else FITS
    if (
        manifest["history"] != [design]
        or design["plan"] != PLAN
        or set(manifest["sha256"])
        != {
            "design.json",
            "summary.json",
            "episodes.json",
            "training.json",
            *(f"{a}.npz" for a in expected),
        }
    ):
        raise ValueError("Wrong trajectory, manifest or model roster")
    if challenge:
        valid = (
            design["protocol"] == "feedback-coverage-v1"
            and design["noise_sd"] == 0.02
            and design["train"] == list(range(500, 692))
            and design["evaluation"] == list(range(921, 941))
            and design["evaluation_conditions"] == list(COVERAGE)
            and design["mixed_conditions"] == list(COVERAGE)[:4]
        )
    else:
        valid = (
            design["protocol"] == "clocked-feedback-v1"
            and design["action_noise_sd"] == 0.02
            and design["train_seeds"] == list(range(400, 464))
            and design["development"] == list(SEEDS)
            and design["additional"] == list(FRESH)
            and design["prefixes"] == list(POINTS)
            and design["dt"] * design["substeps"] == 0.02
        )
    if not valid:
        raise ValueError("Unexpected walking protocol")
    training = read(root / "training.json")
    rows = read(root / "episodes.json")
    budget = training_check(training, challenge)
    counts, pairs, summary = tabulate(rows, study)
    actual = dict(budget=budget, evaluation=summary) if challenge else summary
    if actual != read(root / "summary.json"):
        raise ValueError("Walking summary disagrees with trials")
    return budget, dict(episodes=rows, training=training, counts=counts, paired=pairs)


def draw(tables, kept, budget, output):
    ink, muted, rule = "#172e40", "#506778", "#d7e1e7"
    teal, blue, gray, rust = "#007568", "#405bad", "#697d8b", "#ae431e"
    by = {(r["study"], r["scenario"], r["policy"]): r for r in tables["counts"]}

    def n(g, a, study="tracker"):
        return by[study, g, a]["passes"]

    fig = plt.figure(figsize=(15, 10.5))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1500), ylim=(1050, 0))
    ax.axis("off")

    def label(x, y, s, size=11, color=ink, bold=False, ha="left"):
        ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=ha,
            va="center",
        )

    def line(x1, y1, x2, y2, color=rule, lw=1):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="butt")

    def axis(x, y, end, width):
        for k in range(0, 21, 5):
            col = x + k * width / 20
            line(col, y, col, end)
            label(col, y - 18, k, 10, muted, ha="center")

    def bar(x, y, value, width, color, thickness):
        end = x + width * value / 20
        line(x, y, end, y, color, thickness)
        label(end + 9, y, value, 10, color, True)

    label(
        48, 35, "STRIDECHECK    /    SIMULATED BIPED     •     FULL-STATE IMITATION", 11, teal, True
    )
    label(48, 84, "Learning five seconds of straight walking", 25, ink, True)
    label(
        48,
        131,
        "Each bar counts gait passes on 20 matched starts. Both experiments use a 0.5 m/s command, friction 0.8 and a 250-tick cap.",
        13,
        muted,
    )
    line(48, 164, 1452, 164)
    label(48, 199, "A    Learning from demonstrations", 16, ink, True)
    label(48, 232, "Nominal trials on starts 901–920. Checkpoints share training data.", 11, muted)
    axis(277, 298, 548, 345)
    for i, (name, title, color) in enumerate(
        zip(
            (*FITS, "clock", "tape", "lqr"),
            [
                *(f"{x} attempts  /  {y} kept" for x, y in zip(POINTS, kept, strict=True)),
                "Mean action by tick",
                "Fixed action tape",
                "LQR expert",
            ],
            (blue, blue, blue, gray, gray, gray),
            strict=True,
        )
    ):
        y = 316 + i * 43
        label(48, y, title, 11)
        bar(277, y, n("additional", name), 345, color, 10)
    line(48, 423, 255, 423)
    label(48, 577, "Final fit under stress on the same starts", 11, ink, True)
    label(
        48,
        607,
        f"Pulse    {n('pulse', 'fit-64')}/20       •       20 ms delay    {n('delay', 'fit-64')}/20",
        12,
        blue,
        True,
    )
    line(695, 186, 695, 621)
    label(737, 199, "B    Adding pulses and 20 ms training delay", 16, ink, True)
    label(
        737,
        232,
        f"Starts 921–940. Each fit uses {budget['mixed']['retained']:,} labels on {budget['mixed']['retained_starts']} jointly retained starts.",
        11,
        muted,
    )
    axis(943, 298, 611, 460)
    for j, (name, title, color) in enumerate(
        zip(("clean", "mixed", "lqr"), ("Clean", "Mixed", "LQR"), (blue, teal, gray), strict=True)
    ):
        line(739, 269 + j * 17, 755, 269 + j * 17, color, 5)
        label(765, 269 + j * 17, title, 9, color, True)
        for i, g in enumerate(COVERAGE):
            y = 317 + 64 * i + 15 * j
            if j == 1:
                label(737, y, LABELS[i], 11, rust if i == 4 else ink, i == 4)
            bar(943, y, n(g, name, "challenge"), 460, color, 6)
    line(48, 639, 1452, 639)
    label(48, 672, "C    Matched gait outcomes by start", 15, ink, True)
    label(1452, 672, "Mixed minus clean   /   percentage points", 11, muted, False, "right")
    cols = [48, 399, 603, 819, 1034, 1236, 1413]
    for j, title in enumerate(
        ["Condition", "Mixed only", "Clean only", "Both pass", "Neither passes", "Pairs", "Δ pp"]
    ):
        label(cols[j], 715, title, 11, muted, True, "center" if j else "left")
    line(48, 736, 1452, 736)
    cases = [r for r in tables["paired"] if r["first"] == "mixed" and r["second"] == "clean"]
    for i, r in enumerate(cases):
        y = 755 + 32 * i
        if i == 4:
            ax.axhspan(y - 16, y + 16, xmin=0.027, xmax=0.973, color="#fff3eb")
        diff = r["difference_pp"]
        values = [
            LABELS[i],
            r["first_only"],
            r["second_only"],
            r["both"],
            r["neither"],
            r["n"],
            f"{diff:+.0f}" if diff else "0",
        ]
        for j, value in enumerate(values):
            color = rust if i == 4 else (teal if j == 6 and diff > 0 else ink)
            label(cols[j], y, value, 11, color, i == 4 or j == 6, "center" if j else "left")
    line(48, 908, 1452, 908)
    final = by["challenge", "delay40", "mixed"]
    label(
        48,
        942,
        f"40 ms delay    /    Mixed fit finished {final['upright']}/20 upright and passed the gait screen on {final['passes']}/20.",
        13,
        rust,
        True,
    )
    label(
        48,
        980,
        "A pass requires five seconds upright, ≥4 support switches spanning both halves, ≥1.25 m forward and ≥90% foot contact.",
        11,
        muted,
    )
    label(
        48,
        1009,
        "Mean slip must be ≤0.15 m/s and tracking RMSE ≤0.30 m/s. One fit per arm. The same starts recur across conditions.",
        11,
        muted,
    )
    for ext in ("png", "svg"):
        fig.savefig(output / f"walk.{ext}", dpi=160)
    plt.close(fig)


def plot(tracker, challenge, output):
    if any(output.resolve().is_relative_to(p.resolve()) for p in (tracker, challenge)):
        raise ValueError("Keep plot files outside the two evidence directories")
    kept, first = checked(tracker, "tracker")
    budget, second = checked(challenge, "challenge")
    tables = {
        k: [
            dict(row, study=s)
            for s, data in (("tracker", first), ("challenge", second))
            for row in data[k]
        ]
        for k in first
    }
    output.mkdir(exist_ok=False, parents=True)
    for table, rows in tables.items():
        names = list(dict.fromkeys(k for row in rows for k in row))
        with (output / f"{table}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=names)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()}
                )
    draw(tables, kept, budget, output)
    save(
        output / "manifest.json",
        dict(
            history=[
                dict(
                    tracker=digest(tracker / "manifest.json"),
                    challenge=digest(challenge / "manifest.json"),
                    script=digest(__file__),
                )
            ],
            sha256={p.name: digest(p) for p in sorted(output.iterdir())},
        ),
    )
    verify(output)
    print(output / "walk.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tracker", "challenge", "output"):
        parser.add_argument(key, type=Path)
    plot(**vars(parser.parse_args()))

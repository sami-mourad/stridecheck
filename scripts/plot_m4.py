"""Plot one M4 development run directly from its verified records."""

import argparse
from itertools import product
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stridecheck.analysis import paired_grid, read
from stridecheck.cli import summary, verify

INK, MUTED, LINE = "#143449", "#4d6473", "#dce6e8"
TEAL, BLUE, RUST = "#00776d", "#4058ab", "#be491f"
NAMES = {
    "neutral": "Neutral",
    "teacher": "Teacher",
    "bc": "Clone (BC)",
    "temporal": "Temporal",
    "single": "Single frame",
    "delay": "Delay trained",
}
MORE = {"mlp": "MLP (current)", "staged": "BC (staged)", "delay_bc": "BC (delay)"}
STARTS, MS = (201, 202, 203), (0, 20, 40)


def checked(root):
    manifest = verify(root)
    doc, rows = read(root / "report.json"), read(root / "episodes.json")
    names = NAMES | MORE if doc["protocol"] == "M4-development-v2" else NAMES
    arms = set(names) - {"neutral", "teacher"}
    required = {"report.json", "episodes.json"} | {f"{a}.onnx" for a in arms}
    if not required <= manifest["sha256"].keys():
        raise ValueError("Untracked M4 results or exported policy")
    if (
        doc["protocol"] not in {"M4-development-v1", "M4-development-v2"}
        or set(doc["arms"]) != arms
        or manifest["history"][0]["teacher_sha256"] != doc["teacher_sha256"]
        or doc["private_label_delay"] != 0
    ):
        raise ValueError("Incompatible M4 report or teacher identity")
    count = 3840 if doc["full"] else 384
    expected = dict(
        teacher_queries=count,
        env_steps=count,
        student_grad_steps=count * 10 // 128,
        row_presentations=count * 10,
    )
    if any(a["budgets"] != expected for a in doc["arms"].values()):
        raise ValueError("Unmatched M4 budgets")
    grid = paired_grid(rows, tuple(names))
    if (
        set(grid) != {(s, 0.8, d, 0.0) for s, d in product(STARTS, MS)}
        or any(r["horizon"] != 250 for r in rows)
        or summary(rows) != doc["means"]
    ):
        raise ValueError("Incomplete M4 conditions or inconsistent episode means")
    return doc, grid


def plot(root, output):
    doc, grid = checked(root)
    extended = doc["protocol"] == "M4-development-v2"
    names = NAMES | MORE if extended else NAMES
    height = 1012 if extended else 820
    bottom = height - 820
    output.mkdir(parents=True, exist_ok=False)
    hold = doc["shared_holdout"]
    labels = doc["arms"]["bc"]["budgets"]["teacher_queries"]
    falls = sum(r["terminated"] for cell in grid.values() for r in cell.values())
    fig = plt.figure(figsize=(14, height / 100))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1400), ylim=(height, 0))
    ax.axis("off")

    def text(x, y, s, size=11, color=INK, bold=False, ha="left"):
        ax.text(
            x,
            y,
            s,
            ha=ha,
            va="center",
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
        )

    def rule(x, x2, y, color=LINE, lw=1):
        ax.plot([x, x2], [y, y], color=color, lw=lw, solid_capstyle="butt")

    text(42, 38, "STRIDECHECK   /   M4     •     DEVELOPMENT REPLAY", 10, TEAL, True)
    text(42, 87, "Can students copy the teacher and stay upright?", 23, INK, True)
    text(
        42,
        137,
        f"One teacher fit   ·   {doc['teacher_steps']:,} PPO transitions   ·   "
        f"{labels:,} labels per student   ·   Three matched starts per delay",
        12,
        MUTED,
    )
    text(1358, 52, f"{falls} / {len(grid) * len(names)}", 21, RUST, True, "right")
    text(1358, 92, "falls by 5 seconds", 11, RUST, True, "right")

    rule(42, 1358, 171)
    text(42, 206, "Controller", 12, INK, True)
    text(42, 240, "CPU replay", 10, MUTED)
    text(193, 206, "Action MSE", 12, BLUE, True)
    text(193, 240, "Holdout  ·  lower", 10, MUTED)
    text(382, 206, "Mean duration   /   ticks out of 250", 12, TEAL, True)
    for j, d in enumerate(MS):
        text(382 + j * 145, 240, f"{d} ms", 10, MUTED)
    text(858, 206, "Tracking RMSE", 12, INK, True)
    text(858, 240, "Mean m/s  ·  lower", 10, MUTED)
    text(1112, 206, "Negative x", 12, RUST, True)
    text(1112, 240, "Trials ending at x < 0 m", 10, MUTED)
    rule(42, 1358, 265)
    velocity = {k: fmean(c[k]["tracking_rmse"] for c in grid.values()) for k in names}
    scale = max(1.0, max(velocity.values()))
    for i, (key, name) in enumerate(names.items()):
        y = 299 + 64 * i
        if i == 2:
            rule(42, 1358, y - 32, "#9eb3bb", 1.4)
        text(42, y, name, 11, INK, True)
        mse = (
            hold["zero_mse"]
            if key == "neutral"
            else doc["arms"].get(key, {}).get("holdout_action_mse")
        )
        text(193, y, "—" if mse is None else f"{mse:.4g}", 12, BLUE, True)
        negative = 0
        for j, d in enumerate(MS):
            cells = [grid[s, 0.8, d, 0.0][key] for s in STARTS]
            mean = fmean(c["steps"] for c in cells)
            x = 382 + j * 145
            text(x, y - 9, f"{mean:.1f}", 11, INK, True)
            rule(x, x + 110, y + 11, LINE, 5)
            rule(x, x + 110 * mean / 250, y + 11, TEAL, 5)
            for k, c in enumerate(cells):
                back = c["dx_m"] < 0
                negative += back
                ax.scatter(
                    1119 + j * 59 + k * 15, y, s=64, c=RUST if back else LINE, edgecolors="none"
                )
        rule(858, 972, y, LINE, 6)
        rule(858, 858 + 114 * velocity[key] / scale, y, INK, 6)
        text(1058, y, f"{velocity[key]:.3f}", 11, INK, True, "right")
        text(1354, y, f"{negative} / 9", 11, RUST if negative else MUTED, True, "right")
    rule(42, 1358, 653 + bottom)
    text(
        42,
        691 + bottom,
        f"Normalised action MSE uses {hold['teacher_queries']} shared teacher-labelled frames. "
        "Neutral predicts zero. Planar tracking averages nine episode RMSEs per controller.",
        10.5,
        MUTED,
    )
    text(
        42,
        729 + bottom,
        "Each dot group shows starts 201–203 at 0, 20 or 40 ms, from left to right. "
        "World displacement includes the fall. One tick lasts 20 ms.",
        10.5,
        MUTED,
    )
    text(
        42,
        775 + bottom,
        f"One fit per arm   ·   Teacher seed {doc['teacher_seed']}   ·   "
        f"Student seed {doc['student_seed']}   ·   Repeated starts cannot establish between-fit uncertainty.",
        11,
        INK,
        True,
    )
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        for ext in ("png", "svg"):
            fig.savefig(output / f"students.{ext}", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("students", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.students, args.output)

"""Plot fixed-start outcomes at actual cumulative sample counts, never interpolated episodes."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stridecheck.analysis import read
from stridecheck.cli import digest, save


def checked(path):
    doc = read(path / "series.json")
    plan = doc["plan"]
    for n, row in zip(plan["points"], doc["points"], strict=True):
        file = path / f"u{n:06d}.json"
        original = read(file)
        if digest(file) != row["report_sha256"] or row != {
            **{k: v for k, v in original.items() if k != "episodes"},
            "report_sha256": digest(file),
        }:
            raise ValueError("Report and series disagree")
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("privileged", type=Path)
    p.add_argument("--blind", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    doc = checked(a.privileged)
    plan = doc["plan"]
    if plan["blind"]:
        raise ValueError("Supply the privileged fit first")
    points = doc["points"]
    groups = [
        ("Neutral", "neutral", "#627387", points),
        ("Oscillator", "cpg", "#b87719", points),
        ("Privileged", "teacher", "#00766b", points),
    ]
    if a.blind:
        blind = checked(a.blind)
        if blind["plan"] != {**plan, "blind": True}:
            raise ValueError("Pair identical training seeds, schedules, systems and sources")
        groups.append(("Blind PPO", "teacher", "#8c447e", blind["points"]))
    a.output.mkdir(exist_ok=False, parents=True)
    xs = [r["steps"] for r in points]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(top=0.78, bottom=0.145, hspace=0.55, wspace=0.23)
    fig.text(
        0.08,
        0.924,
        "How did control change with training?",
        fontsize=22,
        color="#143449",
        weight="bold",
    )
    fig.text(
        0.08,
        0.876,
        f"Training seed {plan['seed']}    /    {plan['backend'].upper()}    /    five matched starts per command protocol    /    five-second cap",
        fontsize=12,
    )
    for ax, (condition, k, title) in zip(
        axes.flat,
        [
            ("nominal", "steps", "Duration · ticks out of 250"),
            ("nominal", "tracking_rmse", "Planar tracking RMSE · m/s"),
            ("nominal", "mean_reach_error", "Hand error · m"),
            ("straight", "walking_count", "Straight walking screen · passes out of 5"),
        ],
        strict=True,
    ):
        for name, who, color, series in groups:
            ax.plot(
                xs,
                [r[condition][who][k] for r in series],
                marker="o",
                lw=2,
                ms=6,
                color=color,
                label=name,
                ls="--" if who != "teacher" else "-",
            )
        ax.set_xscale("log")
        ax.set_xticks(xs, [f"{n:,}" for n in xs], rotation=15)
        ax.minorticks_off()
        ax.set_title(title, loc="left", weight="bold", color="#143449")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
        if k == "steps":
            ax.set_ylim(0, 260)
        if k == "walking_count":
            ax.set_ylim(-0.25, 5.25)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        ncol=len(groups),
        loc="upper left",
        bbox_to_anchor=(0.07, 0.864),
        frameon=False,
    )
    fig.text(
        0.5,
        0.027,
        "Cumulative PPO training transitions · log axis · lines connect evaluated checkpoints",
        ha="center",
    )
    fig.savefig(a.output / "curve.png", dpi=150)
    fig.savefig(a.output / "curve.svg")
    plt.close(fig)
    if a.blind:
        delta = [
            dict(
                steps=n,
                **{
                    k: y["nominal"]["teacher"][k] - x["nominal"]["teacher"][k]
                    for k in ("tracking_rmse", "mean_reach_error", "return")
                },
                duration_ticks=y["nominal"]["teacher"]["steps"] - x["nominal"]["teacher"]["steps"],
            )
            for n, x, y in zip(xs, points, blind["points"], strict=True)
        ]
        save(a.output / "blind_minus_privileged.json", delta)


if __name__ == "__main__":
    main()

"""Plot paired pass counts from the released scalar evidence."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure


def draw():
    data = Path(__file__).resolve().parents[1] / "results/phase"
    with (data / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    fits = [f"{a}-s{i}" for a in ("tracking", "task") for i in range(3)]
    dev = [0, 20, 40, 80, 120, 160, 240, 320, 480]
    conditions = ["clean", "pulse", "delay20", "both", "delay40"]

    def passes(fit, split, u, c):
        y = [
            r
            for r in rows
            if r["fit"] == fit
            and r["policy"] == "ppo"
            and r["split"] == split
            and r["condition"] == c
            and int(r["update"]) == u
        ]
        if len(y) != (20 if split == "transfer" else 5):
            raise ValueError("Incomplete grid")
        return sum(r["walking"] == "True" for r in y)

    fig = Figure(figsize=(12, 5), facecolor="#f7faf9")
    ink = "#112d42"
    cmap = LinearSegmentedColormap.from_list("count", ["#e8efef", "#7ed2bd", "#00695e"])
    fig.text(0.035, 0.9, "Which policies keep walking?", fontsize=20, color=ink, weight="bold")
    fig.text(
        0.035,
        0.83,
        "Each row follows one PPO fit. Counts use the same five-second gait screen and matched starting states.",
        fontsize=11,
        color=ink,
    )
    for left, width, labels, values, cap, title in [
        (
            0.148,
            0.44,
            dev,
            [[passes(k, "development", u, "clean") for u in dev] for k in fits],
            5,
            "Training progress   /   passes out of 5",
        ),
        (
            0.63,
            0.335,
            ["Clean", "Push", "20 ms", "Both", "40 ms"],
            [[passes(k, "transfer", 480, c) for c in conditions] for k in fits],
            20,
            "Final policy   /   passes out of 20",
        ),
    ]:
        ax = fig.add_axes([left, 0.245, width, 0.44])
        ax.set_title(title, loc="left", pad=13, color=ink, weight="bold", size=12)
        ax.imshow(values, aspect="auto", vmin=0, vmax=cap, cmap=cmap)
        for (i, j), v in np.ndenumerate(values):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                color="white" if v / cap > 0.7 else ink,
                weight="bold",
                fontsize=11,
            )
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(
            range(6),
            [f"{a}  {i}" for a in ["Tracking", "Task only"] for i in range(3)]
            if cap == 5
            else [""] * 6,
        )
        ax.tick_params(length=0, pad=7, labelcolor=ink)
        for j in range(1, len(labels)):
            ax.axvline(j - 0.5, lw=2, color="white")
        for i in range(1, 6):
            ax.axhline(i - 0.5, lw=4 if i == 3 else 2, color="white")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel(
            "PPO update  ·  512 transitions per update"
            if cap == 5
            else "Both = push and 20 ms delay",
            color=ink,
            labelpad=8,
        )
    fig.text(
        0.035,
        0.04,
        "M2    /    All six policies start at zero. Each can use the same motion and physics features. Only the training reward differs.",
        fontsize=10,
        color=ink,
    )
    fig.savefig(data / "phase.png", dpi=150)


if __name__ == "__main__":
    draw()

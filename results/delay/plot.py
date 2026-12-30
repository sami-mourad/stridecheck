"""Rebuild the case comparison directly from the compact measurement rows."""

import csv
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent


def plot():
    with (HERE / "episodes.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))

    def counts(label, policy):
        u = "-1" if policy.startswith("previous") else "640"
        result = []
        for lag in ["0", "1", "2"]:
            name = "previous" if lag == "0" and policy == "previous_predict" else policy
            part = [
                r
                for r in rows
                if (r["fit"], r["split"], r["policy"], r["update"], r["lag"], r["pulse"])
                == (label, "matched", name, u, lag, "0")
            ]
            if len(part) != 20:
                raise ValueError("Incomplete panel")
            result.append(sum(r["walking"] == "True" for r in part))
        return result

    fig = Figure(figsize=(12.4, 5.9), facecolor="#f4f8f8")
    ink = "#142e43"
    color = LinearSegmentedColormap.from_list("counts", ["#e6ecef", "#7fd4bd", "#03635c"])
    fig.text(0.045, 0.89, "How much does the forecast add?", fontsize=21, color=ink, weight="bold")
    fig.text(
        0.045,
        0.817,
        "Walks out of 20 matched starts. Each column adds one 20 ms interval of actuator delay.",
        fontsize=12,
        color=ink,
    )
    for ix, (title, mode, policy) in enumerate(
        [
            ("Earlier PPO", "calibrated", "previous"),
            ("Same weights + forecast", "calibrated", "previous_predict"),
            ("Mixed PPO, no forecast", "unaware", "joint"),
            ("Mixed PPO + forecast", "calibrated", "joint"),
        ]
    ):
        ax = fig.add_axes([0.092 + 0.226 * ix, 0.355, 0.212, 0.315])
        values = [counts(f"native-{mode}-{seed}", policy) for seed in range(3)]
        ax.imshow(values, cmap=color, aspect="auto", vmin=0, vmax=20)
        ax.set_xticks([0, 1, 2], ["Clean", "20 ms", "40 ms"])
        ax.set_yticks([0, 1, 2], ["Seed 0", "Seed 1", "Seed 2"] if not ix else [""] * 3)
        ax.set_title(title, pad=14, color=ink, size=11, weight="bold")
        for row, v in enumerate(values):
            for j, n in enumerate(v):
                ax.text(
                    j,
                    row,
                    str(n),
                    color="white" if n >= 15 else ink,
                    size=15,
                    va="center",
                    ha="center",
                    weight="bold",
                )
        for edge in (0.5, 1.5):
            ax.axvline(edge, color="white", lw=2)
            ax.axhline(edge, color="white", lw=2)
        ax.tick_params(length=0, pad=6, colors=ink)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.text(0.045, 0.181, "MJX training repeat", color=ink, weight="bold", size=12)
    y = counts("mjx-calibrated-0", "joint")
    fig.text(
        0.235,
        0.181,
        "Seed 0 with forecast passed "
        + ", ".join(map(str, y))
        + " of 20 on native evaluation at 0, 20 and 40 ms.",
        size=11,
        color=ink,
    )
    fig.text(
        0.045,
        0.08,
        "Forecasts use known simulator parameters. Mixed PPO trains over all three delays. Clean inputs need no forecast.",
        size=10,
        color=ink,
    )
    fig.savefig(HERE / "delay.png", dpi=144)


if __name__ == "__main__":
    plot()

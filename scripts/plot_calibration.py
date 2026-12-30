"""Plot M2 preparation measurements only, with independent cold calls identified."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
    labels = []
    for i, path in enumerate(a.runs):
        doc = json.loads((path / "prep.json").read_text())
        p = doc["plan"]
        row = doc["rows"][-1]
        metrics = row["metrics"]
        label = f"{p['stage']} · B={p['batch']} · {row['device']}"
        labels.append(label)
        x = [m["update"] for m in metrics]
        axes[0].plot(x, [m["update_seconds"] for m in metrics], "o-", label=label)
        warm = [m for m in metrics if not m["first_update_this_process"]]
        axes[1].plot(
            [m["update"] for m in warm],
            [m["control_steps_per_second"] for m in warm],
            "o-",
        )
        peak = row["telemetry"]["peak_gpu_memory_mib"]
        if peak is None:
            axes[2].text(i, 0.05, "n/a", ha="center", transform=axes[2].get_xaxis_transform())
        else:
            axes[2].bar(i, peak, color=f"C{i % 10}", width=0.6)
    axes[0].set_yscale("log")
    axes[2].set_xlim(-0.6, len(labels) - 0.4)
    axes[2].set_xticks(range(len(labels)), [str(i + 1) for i in range(len(labels))])
    for ax, title in zip(
        axes,
        [
            "Seconds per update · log scale",
            "Warm transitions / second",
            "JAX peak allocation · MiB",
        ],
        strict=True,
    ):
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Update" if ax != axes[2] else "Run number in legend")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend([f"{i + 1}. {name}" for i, name in enumerate(labels)], fontsize=8)
    fig.suptitle("StrideCheck   /   Sizing and restart controls   ·   uninterrupted runs only")
    a.output.mkdir(parents=True, exist_ok=False)
    for ext in ("png", "svg"):
        fig.savefig(a.output / ("systems." + ext), dpi=170)


if __name__ == "__main__":
    main()

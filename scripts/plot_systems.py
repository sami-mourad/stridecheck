"""Render CPU fit durations and deployment timings from two distinct studies."""

import argparse
import json
from pathlib import Path
from statistics import median

from matplotlib.patches import Rectangle
from plot_readme import INK, MUTED, RULE, RUST, TEAL, draw_header, label, save


def training(data):
    times = {}
    budgets = {}
    for backend, prefix in (("native", ""), ("mjx", "mjx-")):
        for seed in range(3):
            run = data / "paired" / f"{prefix}seed-{seed}" / "plan.json"
            record = json.loads(run.read_bytes())
            for arm in ("clean", "mixed"):
                config = record["plans"][arm]
                fit = record["fits"][arm]
                if (
                    config["backend"],
                    config["seed"],
                    config["points"][-1],
                    config["platform"]["plant"],
                ) != (backend, seed, 640, "cpu"):
                    raise ValueError(f"Unexpected training configuration in {run}")
                if budgets.setdefault(arm, fit["budget"]) != fit["budget"]:
                    raise ValueError(f"Unequal budgets within {arm}")
                times.setdefault((backend, arm), []).append(fit["elapsed_s"])
    for key in ("plant_ticks", "optimizer_steps_per_network"):
        if budgets["clean"][key] != budgets["mixed"][key]:
            raise ValueError(f"Unequal {key}")
    return {k: median(v) for k, v in times.items()}, budgets


def latency(data):
    study = json.loads((data / "research/cpu.json").read_bytes())
    if study["systems"]["backend"] != "cpu":
        raise ValueError("Expected CPU general-command study")
    # The receipt calls observation-to-command 'loop'. This excludes the physics step.
    return {
        key.split("/")[1]: (metrics["p99_inference_ms"] * 1000, metrics["p99_loop_ms"] * 1000)
        for key, metrics in study["metrics"].items()
        if key.startswith("students/")
    }


def plot(data, out):
    fits, budgets = training(data)
    p99 = latency(data)
    ax = draw_header(
        "M2  /  M4     •     SYSTEMS",
        "Training cost and controller latency",
        "Two local CPU studies measure different workloads. The left panel times training and the right times inference.",
    )
    label(ax, 30, 147, "M2   /   Walking PPO", 16, TEAL, True)
    label(ax, 30, 174, "Median fit time in seconds  ·  3 seeds per arm", 14, MUTED)
    scale = 230 / 450
    for sec in range(0, 451, 150):
        x = 155 + sec * scale
        ax.plot([x, x], [202, 370], color=RULE, lw=0.9)
        label(ax, x, 389, str(sec), 12, MUTED, align="center")
    for i, ((backend, arm), seconds) in enumerate(fits.items()):
        y = 219 + 40 * i + 12 * (i // 2)
        if i % 2 == 0:
            label(ax, 30, y + 20, {"native": "Native", "mjx": "MJX"}[backend], 14, INK, True)
        label(ax, 94, y, arm, 14, MUTED)
        ax.add_patch(
            Rectangle(
                (155, y - 10), seconds * scale, 20, color=TEAL if arm == "clean" else RUST, lw=0
            )
        )
        label(ax, 451, y, f"{seconds:.1f}", 15, INK, True, "right")
    label(ax, 30, 429, "640 updates per fit. Setup and scoring excluded.", 13.5, MUTED)
    label(ax, 501, 147, "M4   /   General-command students", 16, TEAL, True)
    label(ax, 501, 174, "99th percentile in microseconds  ·  ONNX Runtime", 14, MUTED)
    for x, k, c in ((504, "Student", MUTED), (867, "ONNX", TEAL), (966, "Obs → cmd", RUST)):
        label(ax, x, 205, k, 13, c, True, "left" if x == 504 else "right")
    for i in range(5):
        x = 607 + i * 48
        ax.plot([x, x], [222, 412], color=RULE, lw=0.9)
        label(ax, x, 429, str(i * 100), 12, MUTED, align="center")
    for i, (name, (inference, command)) in enumerate(
        sorted(p99.items(), key=lambda item: item[1][1])
    ):
        y = 234 + i * 28
        label(ax, 504, y, name, 14)
        for value, col, shade, marker in ((inference, 867, TEAL, "o"), (command, 966, RUST, "D")):
            ax.plot(607 + value * 0.48, y, marker, color=shade, ms=8)
            label(ax, col, y, f"{value:.1f}", 14, shade, True, "right")
    label(ax, 30, 494, "Training work per fit", 15, INK, True)
    label(ax, 501, 494, "Two separate timing probes", 15, INK, True)
    ticks = budgets["clean"]["plant_ticks"]
    optim = budgets["clean"]["optimizer_steps_per_network"]
    extra = budgets["mixed"]["forecast_ticks"] - budgets["clean"]["forecast_ticks"]
    for i, text in enumerate(
        (
            f"Both arms run {ticks:,} simulator ticks and",
            f"{optim:,} optimizer steps per network. Mixed PPO",
            f"adds {extra:,} forecast ticks for delayed actions.",
        )
    ):
        label(ax, 30, 527 + 26 * i, text, 14, MUTED)
    for i, text in enumerate(
        (
            "ONNX times 1,000 fixed-input calls. The second probe",
            "times 334 observations through command validation.",
            "Both skip 50 warmups, teacher queries and physics.",
        )
    ):
        label(ax, 501, 527 + 26 * i, text, 14, MUTED)
    save(ax, out / "systems-evidence.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or args.root / "docs/figures"
    out.mkdir(exist_ok=True, parents=True)
    plot(args.root / "results", out)


if __name__ == "__main__":
    main()

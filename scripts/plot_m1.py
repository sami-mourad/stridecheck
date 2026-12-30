"""Render offline research figures from verified records. Plotting is optional at training time."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stridecheck.analysis import POLICIES, analyze, probe_series, read
from stridecheck.cli import digest, save, verify

try:
    import seaborn as sns
except ImportError:
    sns = None

INK = "#152f40"
MUTED = "#4d6473"
TEAL = "#00776d"
ORANGE = "#c94c25"
BLUE = "#4058ab"
COLORS = dict(zip(POLICIES, (TEAL, ORANGE, BLUE), strict=True))


def setup():
    if sns is not None:
        sns.set_theme(style="whitegrid", font="DejaVu Sans")
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#c7d6d8",
            "axes.labelcolor": MUTED,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 10,
            "axes.grid": True,
            "grid.color": "#e0e8eb",
            "axes.axisbelow": True,
            "grid.linewidth": 0.8,
            "svg.fonttype": "none",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def export(fig, path):
    for suffix in ("png", "svg"):
        fig.savefig(path.with_suffix("." + suffix), dpi=165)
    plt.close(fig)


def line(ax, x, y, color, label):
    if sns is not None:
        sns.lineplot(
            ax=ax,
            x=x,
            y=y,
            color=color,
            label=label,
            estimator=None,
            errorbar=None,
            drawstyle="steps-post",
            linewidth=2.4,
        )
    else:
        ax.step(x, y, where="post", lw=2.4, color=color, label=label)


def plot_probes(path, output):
    points = probe_series(path)
    save(output / "probe_series.json", points)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.65))
    fig.subplots_adjust(left=0.065, right=0.978, bottom=0.28, top=0.68, wspace=0.3)
    fig.text(
        0.04, 0.89, "STRIDECHECK    /    DEVELOPMENT PROBES", color=TEAL, weight="bold", size=10
    )
    fig.text(0.04, 0.78, "Teacher minus neutral feedback", weight="bold", size=21)
    steps = np.array([p["steps"] for p in points])
    for ax, (key, name, scale, unit, positive) in zip(
        axes,
        [
            ("steps", "Duration", 1, "ticks", True),
            ("tracking_rmse", "Tracking RMSE", 1, "m/s", False),
            ("mean_reach_error", "Hand error", 1000, "mm", False),
        ],
        strict=True,
    ):
        y = [p["teacher_minus_neutral"][key] * scale for p in points]
        ax.set_title(name + "  ·  " + unit, loc="left", weight="bold", size=12)
        ax.axhline(0, c="#718b97", lw=1.2)
        ax.plot(steps, y, color=BLUE, lw=1.8, marker="o", markersize=7)
        ax.margins(y=0.35, x=0.18)
        ax.annotate(
            f"{y[-1]:+.3f}",
            (steps[-1], y[-1]),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            color=BLUE,
            weight="bold",
        )
        if len(steps) <= 6:
            ax.set_xticks(steps)
        ax.set_xlabel(
            "Teacher transitions    /    " + ("higher" if positive else "lower") + " is better",
            labelpad=9,
        )
    state = (
        "All checkpoint hashes verified"
        if all(p["verified_against_weights"] for p in points)
        else "Includes unverified historical weights"
    )
    note = (
        "Single checkpoint. No learning trend inferred."
        if len(points) == 1
        else "Repeated reset seeds within one training run."
    )
    fig.text(
        0.04,
        0.065,
        f"Training seed {points[0]['training_seed']}    ·    Prior {points[0]['prior']}    ·    {points[0]['n']} paired starts    ·    {state}.  {note}",
        color=MUTED,
        size=10,
    )
    export(fig, output / "teacher_probes")


def plot_audit(run, output, short=None):
    analysis = analyze([run])
    rows = read(run / "episodes.json")
    horizon = analysis["config"]["evaluation_horizon"][0]
    if not horizon:
        raise ValueError("Need a recorded audit horizon")
    early = None
    if short:
        verify(short)
        if any(digest(short / n) != digest(run / n) for n in ("teacher.msgpack", "student.onnx")):
            raise ValueError("Use the same frozen models for a horizon comparison")
        small = read(short / "episodes.json")
        early = analyze([short])["config"]["evaluation_horizon"][0]

        def keys(records):
            return {
                (r["policy"], r["seed"], r["friction"], r["delay_ms"], r["push_scale"]): r
                for r in records
            }

        left, right = keys(small), keys(rows)
        if left.keys() != right.keys() or not 0 < early < horizon:
            raise ValueError(
                "Horizon comparison requires the same grid and a shorter positive horizon"
            )
        for k, r in left.items():
            full = right[k]
            if r["steps"] != min(early, full["steps"]) or r["terminated"] != (
                full["terminated"] and full["steps"] <= early
            ):
                raise ValueError("The short replay does not match the full replay")
    fig = plt.figure(figsize=(13.2, 7.9))
    fig.text(
        0.052,
        0.935,
        "STRIDECHECK    /    M1     +     NATIVE REPLAY",
        color=TEAL,
        weight="bold",
        size=10,
    )
    falls = sum(r["terminated"] for r in rows)
    if short and not any(r["terminated"] for r in small) and falls == len(rows):
        title = (
            f"All {len(rows)} trials reached {early * 0.02:g} s. None reached {horizon * 0.02:g} s."
        )
    else:
        title = f"{falls} of {len(rows)} trials ended in a fall by {horizon * 0.02:g} s"
    fig.text(0.052, 0.86, title, weight="bold", size=24)
    fig.text(
        0.052,
        0.815,
        f"Training seed {analysis['runs'][0]['train_seed']}     /     {analysis['config']['steps']:,} teacher transitions     /     {len(rows) // 3} matched conditions per controller     /     20 ms per tick",
        color=MUTED,
        size=11,
    )
    ax = fig.add_axes([0.088, 0.445, 0.56, 0.29])
    ax.set_title("Fraction still upright", loc="left", weight="bold", size=13, pad=11)
    ax.set_xlim(0, horizon * 0.02)
    ax.set_ylim(-0.04, 1.065)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Simulated time (s)", labelpad=6)
    if early:
        ax.axvspan(0, 0.02 * early, color="#e4efef")
        ax.axvline(early * 0.02, color="#748e98", linestyle="--")
        ax.text(early * 0.01, 0.42, f"Short test\n{early} ticks", ha="center", size=9, color=MUTED)
    duration = fig.add_axes([0.738, 0.445, 0.22, 0.29])
    duration.set_title("Mean duration (ticks)", loc="left", weight="bold", size=13, pad=11)
    duration.set_xlim(0, 1)
    duration.set_ylim(0, 3)
    duration.axis("off")
    for i, name in enumerate(POLICIES):
        subset = [r for r in rows if r["policy"] == name]
        ticks = np.arange(horizon + 1)
        y = np.mean([(~np.asarray(r["terminated"]) | (ticks < r["steps"])) for r in subset], axis=0)
        color = COLORS[name]
        line(ax, ticks * 0.02, y, color, name.capitalize())
        mean = np.mean([r["steps"] for r in subset])
        duration.text(0, 2.56 - i, name.capitalize(), size=12, color=color, weight="bold")
        duration.text(1, 2.56 - i, f"{mean:.1f}", ha="right", size=12, color=INK, weight="bold")
        duration.barh(2.26 - i, 1, height=0.12, color="#e8eef1")
        duration.barh(2.26 - i, mean / horizon, height=0.12, color=color)
    ax.legend(frameon=False, loc="center right")
    for i, (key, name, caption) in enumerate(
        [
            ("mean_action_jerk", "Action change", "Mean applied L2 increment per tick"),
            ("lateral_drift_ratio", "Lateral drift", "|Δy| / max(|Δx|, 0.05 m)"),
            ("first_25_reach_m", "Early hand error", "First 25 ticks, mean distance (mm)"),
        ]
    ):
        sub = fig.add_axes([0.065 + i * 0.315, 0.149, 0.252, 0.138])
        sub.set_title(name, weight="bold", size=12, pad=21, loc="left")
        sub.text(0, 1.07, caption, color=MUTED, size=9, transform=sub.transAxes)
        vals = [
            [
                r[key] * (1000 if i == 2 else 1)
                for r in rows
                if r["policy"] == p and r.get(key) is not None
            ]
            for p in POLICIES
        ]
        if not all(vals):
            sub.axis("off")
            sub.text(0.02, 0.5, "Unavailable for this archive", color=MUTED)
            continue
        means = [np.mean(v) for v in vals]
        sub.set_xlim(0, max(means + [1e-10]) * 1.35)
        sub.set_ylim(-0.5, 2.5)
        sub.set_yticks([])
        sub.set_xticks([])
        for j, (value, c) in enumerate(zip(means, COLORS.values(), strict=True)):
            sub.barh(2 - j, value, color=c, height=0.45)
            sub.annotate(
                f"{value:.4f}" if i == 0 else f"{value:.3f}" if i == 1 else f"{value:.1f}",
                (value, 2 - j),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=10,
            )
    fig.text(
        0.052,
        0.062,
        "Bars follow the controller order above. Each trial gets equal weight. Conditions share one fitted teacher, so no between-seed interval is shown.",
        color=MUTED,
        size=9.5,
    )
    export(fig, output / "audit")


def plot_parity(trace, output):
    data = read(trace)
    x = np.arange(data["ticks"])
    y = np.abs(data["height_error_m"]) * 1000
    limit = data["height_limit_m"] * 1000
    fig, ax = plt.subplots(figsize=(12, 4.8))
    fig.subplots_adjust(top=0.72, left=0.10, right=0.96, bottom=0.245)
    fig.text(0.055, 0.9, "STRIDECHECK    /    PHYSICS PARITY", size=10, color=TEAL, weight="bold")
    fig.text(
        0.055,
        0.79,
        f"Native MuJoCo and MJX ({data['backend'].upper()})    /    Maximum height gap {max(y):.4g} mm",
        weight="bold",
        size=18,
    )
    ax.semilogy(x, np.where(y > 0, y, np.nan), color=TEAL, lw=1.7)
    ax.axhline(limit, color=ORANGE, linestyle="--")
    ax.text(0.98, 0.87, f"{limit:g} mm threshold", color=ORANGE, transform=ax.transAxes, ha="right")
    contact = data["first_contact_tick"]
    ax.axvline(contact, color=INK, ls=":")
    ax.set_ylabel("|Δz| in mm (log scale)")
    ax.set_xlim(0, len(x))
    ax.set_xlabel("Control tick, indexed from zero")
    end = (
        "No crossing during replay"
        if data["censored"]
        else f"First crossing at tick {data['tau_div']}"
    )
    fig.text(
        0.055,
        0.052,
        f"First contact at tick {contact}    /    {end}    /    Pre-contact position error {data['pre_contact_max']:.3g}    /    One deterministic tape",
        color=MUTED,
    )
    export(fig, output / "parity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "audit", "short", "parity"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if not (a.probe or a.audit or a.parity) or (a.short and not a.audit):
        parser.error("Specify a probe, an audit (optionally with --short) or a parity trace")
    if any(
        a.output.resolve().is_relative_to(p.resolve()) for p in [a.audit, a.probe, a.short] if p
    ):
        parser.error("Use a separate output folder")
    a.output.mkdir(parents=True, exist_ok=True)
    setup()
    if a.probe:
        plot_probes(a.probe, a.output)
    if a.audit:
        plot_audit(a.audit, a.output, a.short)
    if a.parity:
        plot_parity(a.parity, a.output)
    print("Renderer:", "Seaborn + Matplotlib" if sns else "Matplotlib fallback")


if __name__ == "__main__":
    main()

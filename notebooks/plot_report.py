"""Render a standalone report from existing JSON records."""

import argparse
import csv
import html
import json
from pathlib import Path
from statistics import median

COLORS = ("#11736b", "#a04e27", "#525dab")


def chart(title, xlabels, series, unit):
    values = [v for _, points in series for v in points if v is not None]
    if not values:
        return ""
    low, high = min(0, min(values)), max(values)
    high = high if high > low else low + 1

    def x(i):
        if len(xlabels) > 1 and isinstance(xlabels[0], (int, float)):
            return 64 + (xlabels[i] - xlabels[0]) * 482 / (xlabels[-1] - xlabels[0])
        return 64 + i * 482 / max(1, len(xlabels) - 1)

    def y(v):
        return 170 - (v - low) * 136 / (high - low)

    svg = ['<svg viewBox="0 0 580 210" role="img" aria-label="' + html.escape(title) + '">']
    for j in range(5):
        v = low + (high - low) * j / 4
        z = y(v)
        svg.append(
            f'<path d="M61 {z}H550" stroke="#dce3e5"/><text x="55" y="{z + 4}" text-anchor="end">{v:.3g}</text>'
        )
    for i, label in enumerate(xlabels):
        if len(xlabels) <= 12 or i in (0, len(xlabels) - 1):
            svg.append(
                f'<text x="{x(i)}" y="191" text-anchor="middle">{html.escape(str(label))}</text>'
            )
    for k, (name, points) in enumerate(series):
        color = COLORS[k % len(COLORS)]
        coords = [(x(i), y(v), v) for i, v in enumerate(points) if v is not None]
        svg.append(
            f'<polyline points="{" ".join(f"{a},{b}" for a, b, _ in coords)}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
        for a, b, value in coords:
            svg.append(
                f'<circle cx="{a}" cy="{b}" r="3" fill="{color}"><title>{html.escape(name)}: {value:.5g}</title></circle>'
            )
    legend = " · ".join(
        f'<span style="color:{COLORS[i % len(COLORS)]}">{html.escape(name)}</span>'
        for i, (name, _) in enumerate(series)
    )
    return f"<section><h2>{html.escape(title)}</h2><p>{html.escape(unit)}</p>{''.join(svg)}</svg><footer>{legend}</footer></section>"


def render(episodes, teacher, title, gpu_logs=()):
    cards = []
    policies = ["neutral", "teacher", "student"]
    delays = sorted({r["delay_ms"] for r in episodes})
    horizons = sorted({r["steps"] for r in episodes})
    cards.append(
        chart(
            "Episodes still running",
            horizons,
            [
                (
                    p,
                    [
                        sum(r["steps"] >= h for r in episodes if r["policy"] == p)
                        / sum(r["policy"] == p for r in episodes)
                        for h in horizons
                    ],
                )
                for p in policies
            ],
            "Fraction by control tick. Includes all matched conditions.",
        )
    )
    for field, label, unit in [
        ("steps", "Episode duration by delay", "Control ticks"),
        ("tracking_rmse", "Command tracking by delay", "Episode RMSE averaged across conditions"),
        ("mean_reach_error", "Hand target error by delay", "Metres"),
        ("mean_x_velocity", "Signed forward velocity by delay", "Metres per second"),
        ("effort", "Control effort by delay", "Mean squared normalised torque"),
        ("return", "Task return by delay", "Cumulative reward"),
    ]:
        cards.append(
            chart(
                label,
                delays,
                [
                    (
                        p,
                        [
                            median(
                                r[field]
                                for r in episodes
                                if r["policy"] == p and r["delay_ms"] == d
                            )
                            for d in delays
                        ],
                    )
                    for p in policies
                ],
                unit + ". Median across conditions at each delay in milliseconds.",
            )
        )
    frictions = sorted({r["friction"] for r in episodes})
    for push in sorted({r["push_scale"] for r in episodes}):
        cards.append(
            chart(
                f"Duration by friction, pulse scale {push}",
                frictions,
                [
                    (
                        policy,
                        [
                            median(
                                r["steps"]
                                for r in episodes
                                if r["friction"] == friction
                                and r["push_scale"] == push
                                and r["policy"] == policy
                            )
                            for friction in frictions
                        ],
                    )
                    for policy in policies
                ],
                "Control ticks. Pooled median across delays and reset seeds.",
            )
        )
    conditions = sorted(
        {(r["seed"], r["friction"], r["delay_ms"], r["push_scale"]) for r in episodes}
    )
    pairs = {
        (r["seed"], r["friction"], r["delay_ms"], r["push_scale"], r["policy"]): r for r in episodes
    }
    seeds = sorted({c[0] for c in conditions})
    cards.append(
        chart(
            "Paired duration change from neutral",
            seeds,
            [
                (
                    p,
                    [
                        median(
                            pairs[c + (p,)]["steps"] - pairs[c + ("neutral",)]["steps"]
                            for c in conditions
                            if c[0] == seed
                        )
                        for seed in seeds
                    ],
                )
                for p in policies[1:]
            ],
            "Median difference by reset seed. Shared conditions are paired.",
        )
    )
    if all("timing" in r for r in episodes):
        keys = ["observation_ms_per_tick", "actor_ms_per_tick", "env_step_ms_per_tick"]
        cards.append(
            chart(
                "CPU evaluation stages",
                ["Observe", "Actor", "Environment"],
                [
                    (
                        p,
                        [
                            median(r["timing"][k] for r in episodes if r["policy"] == p)
                            for k in keys
                        ],
                    )
                    for p in policies
                ],
                "Median episode-average ms per control tick. Actor can include first-call compilation.",
            )
        )
    history = teacher.get("metrics", [])
    ticks = [r["update"] for r in history]
    for label, keys, unit in [
        (
            "Teacher rewards",
            ["task_reward_per_step", "total_reward_per_step"],
            "Reward per control tick",
        ),
        (
            "Teacher tracking diagnostics",
            ["mean_reach_error", "mean_velocity"],
            "Metres and metres per second. Separate quantities.",
        ),
        ("Teacher episode boundaries", ["terminations", "truncations"], "Counts per update"),
        (
            "Teacher update time",
            ["update_seconds", "checkpoint_seconds"],
            "Seconds. First update in a process includes possible compilation.",
        ),
        (
            "Teacher throughput",
            ["control_steps_per_second"],
            "Control transitions per second during rollout plus update. Checkpoint time measured separately.",
        ),
    ]:
        for key in keys:
            cards.append(
                chart(
                    label + " · " + key.replace("_", " "),
                    ticks,
                    [(key, [r.get(key) for r in history])],
                    unit,
                )
            )
    for path in gpu_logs[-3:]:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, skipinitialspace=True))
        for device in sorted({row["index"] for row in rows if row.get("index")}):
            selected = [row for row in rows if row.get("index") == device]
            stride = max(1, len(selected) // 500)
            sample_indexes = list(range(0, len(selected), stride))

            def field(prefix, selected, sample_indexes):
                values = []
                for j in sample_indexes:
                    raw = next(
                        (v for k, v in selected[j].items() if k and k.startswith(prefix)), None
                    )
                    try:
                        values.append(float(raw.split()[0]))
                    except (ValueError, IndexError, AttributeError):
                        values.append(None)
                return values

            for name, prefix, unit in [
                ("Device utilisation", "utilization.gpu", "Percent"),
                ("Allocated device memory", "memory.used", "MiB"),
            ]:
                cards.append(
                    chart(
                        f"{name} · GPU {device}",
                        sample_indexes,
                        [(path.stem, field(prefix, selected, sample_indexes))],
                        unit + ". Sampled about once per second.",
                    )
                )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{background:#f3f7f7;color:#173445;margin:2rem auto;padding:0 1rem;max-width:1400px;font:16px system-ui}}main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,410px),1fr));gap:1rem}}section{{padding:1rem;background:white}}h2{{font-size:1.1em}}text{{font:11px system-ui;fill:#365264}}footer{{font-size:.82em}}</style>
<h1>{html.escape(title)}</h1><p>CPU evaluation and teacher optimisation are separate measurements. Repeated conditions within each seed do not increase the number of independent training runs.</p><main>{"".join(cards)}</main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("episodes", "teacher", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--title", default="Stridecheck research diagnostics")
    args = parser.parse_args()
    args.output.write_text(
        render(
            json.loads(args.episodes.read_text()),
            json.loads(args.teacher.read_text()),
            args.title,
            sorted(args.teacher.parent.glob("gpu-*.csv")),
        ),
        encoding="utf-8",
    )

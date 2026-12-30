"""Rebuild README diagrams from the versioned StrideCheck CPU measurements."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

INK, MUTED, RULE = "#112F43", "#425D6B", "#CEDAE0"
TEAL, MINT = "#006D63", "#D1EEE5"
RUST, PEACH = "#AC4120", "#FCE5DC"
WIDTH, HEIGHT = 1000, 617
LAGS = (0, 20, 40)


def draw_header(category, title, subtitle):
    fig = Figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=144, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")
    ax.add_patch(Rectangle((30, 22), 24, 5, color=TEAL, linewidth=0))
    label(ax, 64, 25, category, 13, TEAL, True)
    label(
        ax,
        970,
        25,
        "STRIDECHECK     /     CPU DEVELOPMENT STUDY",
        12,
        MUTED,
        True,
        "right",
    )
    label(ax, 30, 61, title, 26, INK, True)
    label(ax, 30, 93, subtitle, 15, MUTED)
    ax.axhline(118, 0.03, 0.97, color=RULE)
    ax.plot([478, 478], [139, 443], color=RULE)
    ax.add_patch(Rectangle((0, 466), WIDTH, HEIGHT - 466, color="#F2F7F8", linewidth=0))
    return ax


def label(ax, x, y, value, size=14, color=INK, bold=False, align="left"):
    ax.text(
        x,
        y,
        value,
        va="center",
        ha=align,
        fontsize=size,
        color=color,
        family="DejaVu Sans",
        weight="bold" if bold else "normal",
    )


def grid(rows, keys, axes):
    records = {tuple(row[k] for k in keys): row for row in rows}
    if len(records) != len(rows) or records.keys() != set(product(*axes)):
        raise ValueError(f"Expected a complete, unique assignment grid for {keys}")
    return records


def save(ax, path):
    fig = ax.figure
    fig.canvas.draw()
    boxes = []
    for text in ax.texts:
        box = text.get_window_extent()
        if (
            not fig.bbox.contains(*box.min)
            or not fig.bbox.contains(*box.max)
            or any(box.overlaps(other) for other in boxes)
        ):
            raise ValueError(f"Overlapping or clipped label {text.get_text()!r}")
        boxes.append(box)
    fig.savefig(path, metadata={"Software": "StrideCheck"})


def walking(data, out):
    def read(name):
        return json.loads((data / "walking" / f"{name}.json").read_bytes())

    starts = read("plan")["starts"]
    info = grid(read("information"), ("delay_ms", "assumed_ms", "seed"), (LAGS, LAGS, starts))
    arms = {
        "teacher": "Teacher",
        "student_11": "Student 11",
        "student_29": "Student 29",
        "playback_11": "Playback 11",
        "playback_29": "Playback 29",
        "immediate_11": "Locked 11",
        "immediate_29": "Locked 29",
    }
    trials = grid(read("transfer"), ("arm", "delay_ms", "seed"), (arms, LAGS, starts))
    loads = ("sham", "transient", "sustained")
    donors = tuple(arms)[:3]
    branches = grid(
        read("recovery"),
        ("treatment", "arm", "delay_ms", "seed"),
        (loads, donors, LAGS, starts),
    )
    if len(starts) != 4 or any(
        info[d, d, s]["trace_sha256"] != trials["teacher", d, s]["trace_sha256"]
        or branches["sham", a, d, s]["trace_sha256"] != trials[a, d, s]["trace_sha256"]
        for a, d, s in product(donors, LAGS, starts)
    ):
        raise ValueError("Expected four matched starts and identical reference trajectories")
    ax = draw_header(
        "STRAIGHT WALK    /    FROZEN PPO TEACHER",
        "Can public sensors replace the teacher’s forecast?",
        "Five-second gait passes on four shared starts per delay. Two student fits use a clock and joint feedback.",
    )
    label(ax, 30, 147, "M3   What if the teacher assumes the wrong delay?", 15, TEAL, True)
    label(ax, 30, 177, "Each cell counts gait passes out of four.", 14, MUTED)
    label(ax, 30, 216, "Physical", 14, MUTED, True)
    for j, d in enumerate(LAGS):
        x = 175 + j * 106
        label(ax, x, 216, f"Use {d} ms", 14, MUTED, True, "center")
        for i, lag in enumerate(LAGS):
            y = 258 + i * 54
            if j == 0:
                label(ax, 30, y, f"{lag} ms", 16, INK, True)
            n = sum(info[lag, d, s]["walking"] for s in starts)
            fill, ink = (TEAL, "white") if n == 4 else ((MINT, INK) if n else (PEACH, RUST))
            ax.add_patch(Rectangle((x - 50, y - 24), 100, 48, fc=fill))
            label(ax, x, y, f"{n}/4", 19, ink, True, "center")
    label(ax, 30, 416, "On the diagonal the teacher knows the queue.", 14, MUTED)
    label(ax, 30, 438, "Off the diagonal the physical queue stays fixed.", 14, MUTED)
    label(ax, 501, 147, "M4   Which controllers keep walking?", 15, TEAL, True)
    label(
        ax,
        501,
        177,
        "Each mark is one start, in the same order across rows.",
        14,
        MUTED,
    )
    for j, d in enumerate(LAGS):
        x = 690 + j * 112
        label(ax, x, 209, f"{d} ms", 14, MUTED, True, "center")
        for i, (a, name) in enumerate(arms.items()):
            y = 236 + i * 25 + (i >= 3) * 5 + (i >= 5) * 5
            if j == 0:
                label(ax, 501, y, name, 14, INK, i < 3)
            for k, s in enumerate(starts):
                passed = trials[a, d, s]["walking"]
                ax.scatter(
                    x + 19 * (k - 1.5),
                    y,
                    s=81,
                    marker="o" if passed else "x",
                    linewidth=0 if passed else 2.3,
                    color=TEAL if passed else RUST,
                )
    label(ax, 501, 416, "●  Pass", 14, TEAL, True)
    label(ax, 593, 416, "×  Miss", 14, RUST, True)
    label(ax, 678, 416, "Playback uses mean actions.", 14, MUTED)
    label(ax, 501, 438, "Locked uses the immediate controller at every delay.", 14, MUTED)
    label(
        ax,
        30,
        495,
        "M5   Gait after a 45 N sideways push at 2.5 seconds",
        16,
        TEAL,
        True,
    )
    for j, (load, name) in enumerate(
        zip(loads, ("No push", "60 ms pulse", "Sustained"), strict=True)
    ):
        rows = [v for k, v in branches.items() if k[0] == load]
        x = 30 + j * 325
        passed = sum(r["walking"] for r in rows)
        label(ax, x, 536, name, 15, INK, True)
        label(
            ax,
            x + 285,
            536,
            f"{passed}/{len(rows)}",
            18,
            TEAL if passed else RUST,
            True,
            "right",
        )
        ax.add_patch(Rectangle((x, 556), 285, 7, fc=PEACH))
        ax.add_patch(Rectangle((x, 556), 285 * passed / len(rows), 7, fc=TEAL))
    eligible = sum(v["eligible"] for k, v in branches.items() if k[0] == "sham")
    label(
        ax,
        30,
        588,
        f"Three controllers × four starts × three delays. Only {eligible}/36 walks qualified for analysis before the push.",
        14,
        MUTED,
    )
    save(ax, out / "walking-transfer.png")


def general(data, out):
    probes = json.loads((data / "accountability/probes.json").read_bytes())["interventions"]
    summary = json.loads((data / "research/cpu.json").read_bytes())
    with (data / "research/stress.csv").open() as stream:
        stress = list(csv.DictReader(stream))
    models = {
        "neutral": "Neutral",
        "teacher": "Teacher",
        "bc": "Cloning",
        "delay_bc": "Delayed cloning",
        "temporal": "Temporal",
        "delay": "Delayed temporal",
        "mlp": "MLP",
        "single": "Single frame",
        "staged": "Staged",
    }
    students = [
        dict(arm=a, seed=int(s), ms=int(m), **v)
        for k, v in summary["cells"].items()
        if k.startswith("students/")
        for _, a, s, m in [k.split("/")]
    ]
    rows = grid(students, ("arm", "seed", "ms"), (models, (201, 202, 203), LAGS))
    access = {
        "full": "Actor + critic",
        "amp": "Both + AMP",
        "critic-only": "Critic only",
        "blind": "Neither",
    }
    effects = grid(probes, ("arm", "update"), (access, (2, 32, 128, 512)))
    if any(not r["terminated"] for r in students) or len(stress) != summary["counts"]["stress"]:
        raise ValueError("Revisit the claim about falls and check the stress sweep")
    ax = draw_header(
        "GENERAL COMMANDS    /    ORIGINAL STUDY",
        "All 81 transfer trials ended in a fall",
        "Seven students learned from a teacher that failed gait screening. The trials include the teacher and a neutral control.",
    )
    label(ax, 30, 147, "M3   Who responds to a private delay label?", 15, TEAL, True)
    label(ax, 30, 176, "Largest change when the label goes from 0 to 40 ms", 13.5, MUTED)
    label(ax, 30, 197, "at fixed public states after 512 PPO updates.", 13.5, MUTED)
    label(ax, 30, 233, "Private access", 14, MUTED, True)
    for j, (key, title) in enumerate([("action", "Action"), ("value", "Value")]):
        x = 250 + j * 142
        label(ax, x, 233, title, 14, MUTED, True, "center")
        for i, (arm, name) in enumerate(access.items()):
            row = effects[arm, 512]
            if row["private_rows"]["actor"]["second_moment"][6] != 0:
                raise ValueError("Unexpected optimizer activity in the delay input")
            y = 266 + 34 * i
            if j == 0:
                label(ax, 30, y, name)
            val = row[key][6]
            if val:
                ax.add_patch(Rectangle((x - 67, y - 15), 134, 30, fc=MINT))
            label(ax, x, y, f"{val:.3f}", 15, TEAL if val else INK, True, "center")
    label(ax, 30, 410, "The delay input stayed zero during training.", 14, MUTED)
    label(ax, 30, 432, "A response alone cannot show learned compensation.", 13.5, MUTED)
    label(ax, 500, 147, "M4   How long did each trial last?", 15, TEAL, True)
    label(ax, 500, 175, "Three starts per delay", 13, MUTED)
    colors = (TEAL, "#506597", RUST)
    for j, ms in enumerate(LAGS):
        x = 698 + 92 * j
        ax.scatter(x, 175, s=42, fc=colors[j], lw=0)
        label(ax, x + 10, 175, f"{ms} ms", 13, MUTED)
    for k in range(6):
        x = 666 + 57 * k
        ax.plot([x, x], [222, 439], color=RULE, zorder=-1)
        label(ax, x, 205, f"{k} s", 12, MUTED, k == 5, "center")
    for i, (model, name) in enumerate(models.items()):
        y = 234 + i * 24
        label(ax, 500, y, name, 13.5, INK, model == "teacher")
        for j, d in enumerate(LAGS):
            xs = [666 + 57 * rows[model, s, d]["steps"] / 50 for s in (201, 202, 203)]
            ax.scatter(xs, [y + 6 * (j - 1)] * 3, s=28, fc=colors[j], lw=0.4, ec="white")
    loaded = [r for r in stress if float(r["load_z_n"]) != 0]
    exposed = sum(int(r["load_ticks"]) > 0 for r in loaded)
    survivors = sum(r["survived"] == "True" for r in stress)
    label(
        ax,
        30,
        495,
        "M5   How often did an assigned hand load reach the robot?",
        16,
        TEAL,
        True,
    )
    label(ax, 30, 534, f"{exposed}/{len(loaded)} loads began", 16, TEAL, True)
    label(
        ax,
        970,
        534,
        f"{len(loaded) - exposed} trials ended before the load",
        15,
        RUST,
        True,
        "right",
    )
    ax.add_patch(Rectangle((30, 553), 940, 10, fc="#EAB7A7"))
    ax.add_patch(Rectangle((30, 553), 940 * exposed / len(loaded), 10, fc=TEAL))
    label(
        ax,
        30,
        588,
        f"Five-second survival across all trials, including those without a hand load, was {survivors} out of {len(stress):,}.",
        14,
        MUTED,
    )
    save(ax, out / "general-command.png")


def paired_totals(data, backend):
    totals = []
    prefix = "" if backend == "native" else "mjx-"
    for seed in range(3):
        doc = json.loads((data / "paired" / f"{prefix}seed-{seed}" / "report.json").read_bytes())
        if (doc["seed"], doc["backend"], doc["episodes"]) != (seed, backend, 360):
            raise ValueError("Unexpected seed, backend or paired evaluation budget")
        rows = [r for r in doc["contrasts"] if r["mode"] == "calibrated"]
        totals.extend(dict(seed=seed, **r) for r in rows)
    by = grid(totals, ("seed", "delay_ms"), (range(3), LAGS))
    if any(
        v["n"] != 20 or v["mixed"] - v["clean"] != len(v["gains"]) - len(v["losses"])
        for v in totals
    ):
        raise ValueError("Unmatched starts in a training comparison")
    return [tuple(sum(by[s, d][arm] for s in range(3)) for arm in ("clean", "mixed")) for d in LAGS]


def horizon(data, out):
    with (data / "m1/m1_pairs.csv").open() as stream:
        cells = grid(
            list(csv.DictReader(stream)),
            ("policy", "seed", "friction", "delay_ms", "push_scale"),
            (
                ("neutral", "teacher", "student"),
                ("201", "202", "203"),
                ("0.4", "0.8", "1.2"),
                ("0", "20", "40"),
                ("0", "1"),
            ),
        )
    counts = [sum(int(r[f"fell_{t}"]) == 0 for r in cells.values()) for t in (50, 250)]
    push = [r for r in cells.values() if r["push_scale"] == "1"]
    pulses = [sum(int(r[f"push_ticks_{t}"]) > 0 for r in push) for t in (50, 250)]
    if counts != [len(cells), 0] or min(int(r["steps_250"]) for r in cells.values()) <= 50:
        raise ValueError("Revisit the horizon comparison")
    with (data / "delay/episodes.csv").open() as stream:
        old = [
            r
            for r in csv.DictReader(stream)
            if r["split"] == "matched"
            and r["pulse"] == "0"
            and r["fit"].startswith("native-calibrated-")
            and r["policy"] in ("previous", "previous_predict")
        ]
    starts = [str(i) for i in range(1001, 1021)]
    fits = [f"native-calibrated-{i}" for i in range(3)]
    # A zero-lag prediction is the same row as the present-state policy.
    pairs = grid(
        [dict(cell=(r["policy"], r["delay_ms"]), **r) for r in old],
        ("fit", "seed", "cell"),
        (
            fits,
            starts,
            [
                ("previous", "0"),
                *product(("previous", "previous_predict"), ("20", "40")),
            ],
        ),
    )
    for fit, seed in product(fits, starts):
        if (
            len(
                {
                    pairs[fit, seed, (mode, str(d))]["start_sha256"]
                    for mode, d in product(("previous", "previous_predict"), (20, 40))
                }
            )
            != 1
        ):
            raise ValueError("Changed reset across forecast comparisons")
    ax = draw_header(
        "EVALUATION DESIGN    /    TWO EXPERIMENTS",
        "What can a five-second trial reveal?",
        "M1 measures survival. M2 tests gait on a separate straight walk with and without actuator delay.",
    )
    label(ax, 30, 147, "M1   A short test hides every fall", 15, TEAL, True)
    label(ax, 30, 175, "Three controllers × 54 paired conditions", 14, MUTED)
    label(ax, 30, 201, "Trials still upright", 14, INK, True)
    x0, y0 = 73, 362
    ax.add_patch(Rectangle((x0, 224), 74, 138, fc="#EAF4F4"))
    for y in [0, 81, 162]:
        pos = y0 - y * 138 / 162
        ax.plot([x0, x0 + 370], [pos, pos], color=RULE)
        label(ax, 61, pos, str(y), 12, MUTED, False, "right")
    for i in range(6):
        x = x0 + i * 74
        label(ax, x, y0 + 17, f"{i} s", 12, MUTED, i in (1, 5), "center")
    ax.plot([x0 + 74] * 2, [224, y0], color=RUST, ls="--", lw=1.1)
    label(ax, x0 + 80, 252, "1 s cap", 13, RUST, True)
    ticks = list(range(251))
    alive = [sum(int(r["steps_250"]) > t for r in cells.values()) for t in ticks]
    ax.step(
        [x0 + t * 74 / 50 for t in ticks],
        [y0 - n * 138 / 162 for n in alive],
        color=TEAL,
        lw=2.6,
        where="post",
    )
    ax.scatter([x0 + 74, x0 + 370], [224, y0], c=TEAL, s=53, zorder=5)
    label(
        ax,
        30,
        412,
        f"Survival fell from {counts[0]}/162 at 1 s to {counts[1]}/162 at 5 s.",
        14,
        INK,
        True,
    )
    label(
        ax,
        30,
        436,
        f"By 1 s, only {pulses[0]} of {len(push)} assigned pushes had begun.",
        14,
        MUTED,
    )

    label(ax, 501, 147, "M2   Can prediction restore the same walk?", 15, TEAL, True)
    label(ax, 501, 175, "Three frozen PPO actors × 20 starts at update 480", 14, MUTED)
    for i, (key, color, title) in enumerate(
        [
            ("previous", RUST, "Current state"),
            ("previous_predict", TEAL, "Calibrated forecast"),
        ]
    ):
        x = 501 + i * 195
        ax.add_patch(Rectangle((x, 199), 14, 11, fc=color))
        label(ax, x + 22, 205, title, 14, color, True)
        for j, d in enumerate(LAGS):
            y = 247 + j * 58
            mode = key if d else "previous"
            n = sum(
                pairs[fit, seed, (mode, str(d))]["walking"] == "True"
                for fit, seed in product(fits, starts)
            )
            if i == 0:
                label(ax, 501, y + 9, f"{d} ms", 15, INK, True)
            top = y + 19 * i - 6
            ax.add_patch(Rectangle((576, top), 308, 12, fc="#E9EFF1"))
            ax.add_patch(Rectangle((576, top), 308 * n / 60, 12, fc=color))
            label(ax, 959, top + 6, f"{n}/60", 14, color, True, "right")
    label(ax, 501, 412, "The predictor advances the state through the queue.", 14, MUTED)
    label(ax, 501, 436, "At 0 ms both bars use the same gait trials.", 14, MUTED)
    label(ax, 30, 492, "M2   Separate retraining study at update 640", 15, TEAL, True)
    label(ax, 30, 519, "Gait passes out of 60 with prediction", 14, MUTED)
    label(ax, 30, 542, "Clean / mixed training, 327,680 transitions per fit", 14, MUTED)
    label(
        ax,
        30,
        579,
        "The 40 ms ranking flips across training simulators.",
        14,
        INK,
        True,
    )
    for x, v in [
        (501, "Training"),
        (679, "0 ms"),
        (780, "20 ms"),
        (875, "40 ms"),
        (950, "Δ40"),
    ]:
        label(ax, x, 492, v, 13, MUTED, True, "left" if x == 501 else "center")
    for i, (b, title) in enumerate((("native", "MuJoCo CPU"), ("mjx", "MJX CPU"))):
        y = 529 + i * 39
        label(ax, 501, y, title, 14, INK, True)
        for j, (clean, mixed) in enumerate(paired_totals(data, b)):
            label(
                ax,
                [679, 780, 875][j],
                y,
                f"{clean} / {mixed}",
                15,
                INK,
                j == 2,
                "center",
            )
        delta = mixed - clean
        label(ax, 950, y, f"{delta:+d}", 15, TEAL if delta > 0 else RUST, True, "center")
    label(ax, 501, 598, "Δ40 = mixed minus clean. All scores use MuJoCo CPU.", 12.5, MUTED)

    save(ax, out / "horizon-and-delay.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or args.root / "docs/figures"
    out.mkdir(exist_ok=True, parents=True)
    for chart in (horizon, walking, general):
        chart(args.root / "results", out)


if __name__ == "__main__":
    main()

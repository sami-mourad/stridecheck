"""Render the README time sequence from trace-checked, closed-loop MuJoCo replay."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from stridecheck.analysis import read
from stridecheck.delay.evaluate import episode, prior
from stridecheck.film import FPS, _label, _scene
from stridecheck.walking import student, study, transfer

TICKS = (15, 42, 75, 104, 129, 176, 222, 250)
INK, MUTED, TEAL, RUST = "#112f43", "#425d6b", "#006d63", "#ac4120"


def replay(root):
    """Reject any row that differs from either private or public evidence."""
    public = study.checked(study.ROOT / "results/walking")
    local = study.checked(root)
    fits = read(root / "training.json")["fits"]
    models = {
        f["seed"]: student.load(root / f"student_{f['seed']}.npz", f["model_sha256"]) for f in fits
    }
    factories = transfer.factories(prior(0), models)
    start = None
    for name in ("teacher", "student_11", "student_29"):
        controller = factories[name](2)
        row, initial, poses = episode(controller, 51004, 2, 0, film=True)
        if start is not None and start != initial:
            raise ValueError("Start changed between controllers")
        start = initial
        selected = None if name == "teacher" else controller.controller.head * 20
        result = dict(arm=name, selected_ms=selected, **row)
        if any(result not in data["transfer"] for data in (local, public)):
            raise ValueError(f"Replay differs from recorded transfer trial for {name}")
        if row["steps"] not in TICKS or len(poses) != row["steps"]:
            raise ValueError("The timeline must include each terminal tick")
        yield name.replace("_", " ").title(), row, poses


def render(root, output):
    sheet = Image.new("RGB", (2000, 978), "white")
    d = ImageDraw.Draw(sheet)
    _label(d, 54, 56, "STRIDECHECK     /     M4     ·     NATIVE MUJOCO REPLAY", 25, TEAL, True)
    _label(d, 54, 122, "One start, three controllers", 52, INK, True)
    _label(d, 1940, 122, "Reset 51004    /    40 ms motor delay", 32, MUTED, False, "rm")
    for i, tick in enumerate(TICKS):
        x = 312 + 205 * i
        _label(d, x + 99, 194, f"{tick / FPS:.2f} s", 29, MUTED, True, "mm")
    for j, (name, row, poses) in enumerate(replay(root)):
        y = 228 + j * 220
        end = "Fell" if row["terminated"] else "Walked" if row["walking"] else "Ended"
        color = TEAL if row["walking"] else RUST
        _label(d, 54, y + 83, name, 36, INK, True)
        _label(d, 54, y + 130, f"{end}  {len(poses) / FPS:.2f} s", 29, color, True)
        for i, tick in enumerate(TICKS):
            x = 312 + 205 * i
            if tick <= len(poses):
                sheet.paste(_scene(poses[tick - 1], 198, 210), (x, y))
                if tick == len(poses):
                    d.rectangle((x, y + 203, x + 197, y + 209), fill=color)
            else:
                d.rectangle((x, y, x + 197, y + 209), fill="#f4f7f8")
    _label(
        d,
        54,
        927,
        "Both students inferred 40 ms. Each row stops at the last measured pose.",
        30,
        INK,
    )
    _label(d, 1940, 927, "Tracking camera   /   50 Hz control", 27, MUTED, False, "rm")
    sheet.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Private run_walking.py output with student arrays")
    parser.add_argument(
        "--output", type=Path, default=study.ROOT / "docs/figures/transfer-replay.png"
    )
    render(**vars(parser.parse_args()))

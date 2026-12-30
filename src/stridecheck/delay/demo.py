"""Run the calibrated forecast with the existing PPO schedule, without fitting."""

import csv
from pathlib import Path

from ..cli import digest, save
from .control import Controller
from .evaluate import DATA, MATCHED, episode, prior
from .retention import FRESH


def run(output, seed=1001, film=False):
    output = Path(output)
    if seed not in MATCHED + FRESH:
        raise ValueError("Select a recorded start, 1001–1020 or 1201–1250")
    with (DATA / "retention.csv").open() as f:
        expected = {
            int(r["lag"]): r
            for r in csv.DictReader(f)
            if r["policy"] == "prior_forecast" and int(r["seed"]) == seed
        }
    output.mkdir(exist_ok=False, parents=True)
    w = prior(0)
    trials = []
    for lag in range(3):
        row, _, _ = episode(Controller(w, lag, "calibrated"), seed, lag, 0)
        row["exact_trace"] = row["trace_sha256"] == expected[lag]["trace_sha256"]
        if row["start_sha256"] != expected[lag]["start_sha256"]:
            raise ValueError("Start differs")
        row["screen_match"] = str(row["walking"]) == expected[lag]["walking"]
        trials.append(row)
        print(
            f"{lag * 20:2} ms   {row['steps']:3} ticks   {row['progress_m']:.3f} m   "
            f"RMSE {row['tracking_rmse']:.4f} m/s   walking={row['walking']}   trace match={row['exact_trace']}"
        )
    save(output / "report.json", trials)
    if film:
        # Keep the renderer’s lag caption accurate by filming one matched delay.
        from ..film import _encode

        clips = []
        for mode, label in (
            ("unaware", "No correction for delay"),
            ("advance", "Shift clock only"),
            ("calibrated", "Predict through queue"),
        ):
            r, start, poses = episode(Controller(w, 2, mode), seed, 2, 0, film=True)
            if mode == "calibrated" and r["trace_sha256"] != trials[-1]["trace_sha256"]:
                raise ValueError("Replay changed")
            clips.append((dict(name=label, episode=r), poses))
        _encode(
            clips,
            output / "film",
            seed,
            250,
            start,
            {"fit": "tracking-s0", "update": 480},
            "PPO / same weights",
            2,
            True,
        )
    save(
        output / "manifest.json",
        dict(
            protocol="pretrained-forecast-v1",
            sha256={"report.json": digest(output / "report.json")},
        ),
    )
    if not all(r["screen_match"] for r in trials):
        raise ValueError("Walking screen changed. Inspect report.json.")

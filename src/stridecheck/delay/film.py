"""Rebuild matched panels from the scored physical trajectory before rendering."""

from pathlib import Path

from ..cli import digest
from ..film import _encode
from .evaluate import MATCHED, POINTS, SEEDS, checked, episode, prior, select
from .train import load


def render(fit, score, output, *, seed=83, delay_ms=40, controls=False):
    if delay_ms not in (0, 20, 40):
        raise ValueError("Unsupported lag")
    lag = delay_ms // 20
    cfg, w = load(fit)
    meta, rows = checked(score)
    if cfg != meta["plan"] or meta["fit_sha256"] != digest(Path(fit) / "manifest.json"):
        raise ValueError("Wrong fit or training plan")
    if controls:
        if seed not in MATCHED or not lag or cfg["mode"] != "calibrated":
            raise ValueError("Use a calibrated fit and 1001–1020 at 20 or 40 ms")
        w[-1] = prior(cfg["seed"])
        panels = [
            ("previous", -1, "Clean PPO"),
            ("previous_predict", -1, "Clean PPO + forecast"),
            ("joint", POINTS[-1], "Joint PPO + forecast"),
        ]
    else:
        if seed not in SEEDS:
            raise ValueError("Use development reset 81–85 for progression")
        panels = [("joint", u, None) for u in (0, 160, 240, 320, 480, 640)]
    clips = []
    start = None
    for policy, u, name in panels:
        actor = select(cfg, w, policy, u, lag)
        saved = next(
            r
            for r in rows
            if (r["seed"], r["policy"], r["lag"], r["pulse"], r["update"])
            == (seed, policy, lag, 0, u)
        )
        trial, initial, poses = episode(actor, seed, lag, 0, film=True)
        if (start is not None and start != initial) or any(saved[k] != v for k, v in trial.items()):
            raise ValueError("Scored trace and video replay differ")
        start = initial
        panel = dict(
            episode=saved, matched_saved_probe=True, transitions=u * 512 if u >= 0 else 245760
        )
        if name:
            panel["name"] = name
        clips.append((panel, poses))
    return _encode(clips, Path(output), seed, 250, start, cfg, "PPO / " + cfg["mode"], lag, True)

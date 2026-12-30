"""Recreate the most adverse D versus B failure at 40 ms from a verified development run."""

import argparse
import os
from pathlib import Path


def render(teacher, students, run, output):
    import numpy as np

    from stridecheck.cli import digest
    from stridecheck.film import _encode
    from stridecheck.stress import HORIZON, ONSET, _actors, _trial, audited
    from stridecheck.world import CPUWorld

    plan, rows, report = audited(run)
    roster, actors = _actors(teacher, students)
    if plan["roster"] != roster:
        raise ValueError("Wrong teacher or student fit")
    if not report["adverse"]:
        raise ValueError("No failed delayed student trial at 40 ms")
    c = report["adverse"]["condition"]
    seed, delay = c["seed"], c["delay_ms"] // 20
    setup = seed, c["friction"], delay, c["push_scale"], c["load_z_n"]
    env = CPUWorld(*setup[:3], HORIZON, push_scale=setup[3])
    try:
        initial = {k: np.asarray(v).tolist() for k, v in env.state._asdict().items()}
    finally:
        env.close()
    clips = []
    for policy, name in (("temporal", "B   Temporal"), ("delay", "D   Delay-trained")):
        poses = []
        episode = _trial(policy, actors[policy], *setup, poses=poses)
        sha = roster["models"][policy]
        if dict(**episode, model_sha256=sha) not in rows:
            raise ValueError("Replay differs from recorded episode or trace digest")
        clips.append((dict(name=name, checkpoint=sha, episode=episode), poses))
    stress = dict(**c, pulse_tick=int(initial["params"][6]), load_start_tick=ONSET)
    source = dict(teacher=roster["teacher"], episodes_sha256=digest(run / "episodes.json"))
    return _encode(
        clips,
        output,
        seed,
        HORIZON,
        initial,
        source,
        "M5 DEVELOPMENT   /   ADVERSE CASE",
        delay,
        False,
        stress=stress,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "students", "run", "output"):
        p.add_argument(key, type=Path)
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    args = p.parse_args()
    result = render(**vars(args))
    print(result["stress"], args.output / "progression.mp4")


if __name__ == "__main__":
    main()

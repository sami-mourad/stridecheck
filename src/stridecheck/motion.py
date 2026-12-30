"""Convert the scored 5 s native walk into adjacent teacher features with provenance."""

import hashlib
from pathlib import Path

import numpy as np

from .analysis import read
from .cli import digest, save, verify
from .gait import STRAIGHT, _contacts, _switches, _walking
from .planning import initial
from .world import REST, _rot

PLAN = "601a26e72c173a2fc355a36fe5e3cae6c141bb190970de447c4aee0a24c9264b"


def features(state):
    return np.concatenate(
        [
            state.q[2:3],
            _rot(state.q, np).T @ state.v[:3],
            state.v[3:6],
            state.q[7:] - REST,
            state.v[6:],
        ]
    ).astype(np.float32)


def plan(source):
    file = Path(source) / "plan-250.csv"
    if verify(Path(source))["sha256"].get(file.name) != PLAN:
        raise ValueError("Unrecognised trajectory. Version new demonstrations separately.")
    return np.loadtxt(file, delimiter=",")


def build(source, output):
    commands = plan(source)
    e = initial()
    feet = {e.model.body(side + "_foot").id: b for side, b in (("right", 1), ("left", 2))}
    frames = [features(e.state)]
    contacts, slips, errors = [], [], []
    for t, u in enumerate(commands):
        _, term, trunc, info = e.step(u)
        if term or trunc != (t == 249):
            raise ValueError("The demonstration did not reach the cap upright")
        frames.append(features(e.state))
        mask, speed = _contacts(e, feet, e.model.geom("floor").id)
        contacts.append(mask)
        if speed is not None:
            slips.append(speed)
        errors.append(info["tracking_error"])
    switches = _switches(contacts)
    row = dict(
        command=STRAIGHT,
        steps=e.state.tick,
        progress_m=float(e.state.q[0]),
        truncated=trunc,
        tracking_rmse=float(np.sqrt(np.mean(np.square(errors)))),
        contact_fraction=len(slips) / 250,
        slip_m_s=float(np.mean(slips)) if slips else None,
        switch_ticks=switches,
        support_switches=len(switches),
    )
    e.close()
    if not _walking(row):
        raise ValueError("Native replay missed the gait screen")
    pairs = np.stack((frames[:-1], frames[1:]), axis=1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    file = output / "motion.npz"
    np.savez_compressed(file, transitions=pairs)
    report = dict(
        schema=1,
        source_sha256=PLAN,
        reset=81,
        friction=0.8,
        hz=50,
        episodes=1,
        screen=row,
        shape=list(pairs.shape),
        features_sha256=hashlib.sha256(pairs.tobytes()).hexdigest(),
    )
    save(output / "motion.json", report)
    save(
        output / "manifest.json",
        dict(
            history=[report], sha256={f: digest(output / f) for f in ("motion.json", "motion.npz")}
        ),
    )
    return validate(file)


def validate(file):
    file = Path(file)
    receipt = verify(file.parent)
    report = read(file.parent / "motion.json")
    if (
        set(receipt["sha256"]) != {"motion.npz", "motion.json"}
        or file.name != "motion.npz"
        or receipt["history"] != [report]
        or report["source_sha256"] != PLAN
        or report["reset"] != 81
        or report["episodes"] != 1
        or not _walking(report["screen"])
    ):
        raise ValueError("Prior provenance differs")
    with np.load(file, allow_pickle=False) as data:
        pairs = data["transitions"]
    if (
        pairs.shape != (250, 2, 41)
        or pairs.dtype != np.float32
        or not np.isfinite(pairs).all()
        or not np.array_equal(pairs[:-1, 1], pairs[1:, 0])
        or hashlib.sha256(pairs.tobytes()).hexdigest() != report["features_sha256"]
    ):
        raise ValueError("Discontinuous or altered motion")
    return report

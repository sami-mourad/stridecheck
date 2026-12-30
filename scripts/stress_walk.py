"""Separate straight-task stress probe for the fitted full-state tracker and clock ablation."""

import argparse
import hashlib
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np

from stridecheck import tracker
from stridecheck.cli import _versions, digest, save, verify
from stridecheck.gait import STRAIGHT, _contacts, _switches, _walking
from stridecheck.stress import (
    DELAYS,
    FRICTIONS,
    HORIZON,
    LOADS,
    ONSET,
    PUSHES,
    SIGNALS,
    STARTS,
    _hand_load,
    _metrics,
    summarize,
)
from stridecheck.world import CPUWorld


def trial(policy, actor, seed, friction, delay, push, load):
    if seed not in STARTS:
        raise ValueError("Development starts only")
    env = CPUWorld(seed, friction, delay, HORIZON, push_scale=push)
    env.state = env.state._replace(cmd=np.array(STRAIGHT))
    hand = env.model.site("right_hand").bodyid[0]
    feet = {env.model.body(side + "_foot").id: bit for side, bit in (("right", 1), ("left", 2))}
    floor = env.model.geom("floor").id
    prefix = hashlib.sha256()
    samples, masks, slips = [], [], []
    try:
        while not env.done:
            tick = env.state.tick
            action = actor(env.state)
            _hand_load(env, load)
            reward, _, trunc, info = env.step(action)
            force = env.data.xfrc_applied
            q = env.state.q
            samples.append(
                (
                    force[1, 0],
                    force[1, 1],
                    force[hand, 2],
                    info["tracking_error"],
                    info["reach_error"],
                    info["upright"],
                    q[2],
                    reward,
                    info["issued_delta"],
                    info["applied_delta"],
                    info["action_gap"],
                    q[0],
                    q[1],
                )
            )
            if tick < ONSET:
                prefix.update(q.tobytes())
                prefix.update(env.state.v.tobytes())
            mask, speed = _contacts(env, feet, floor)
            masks.append(mask)
            if speed is not None:
                slips.append(speed)
        switches = _switches(masks)
        trace = np.asarray(samples)
        row = dict(
            policy=policy,
            seed=seed,
            friction=friction,
            delay_ms=delay * 20,
            push_scale=push,
            load_z_n=load,
            command=env.state.cmd.tolist(),
            target=env.state.target.tolist(),
            params=env.state.params.tolist(),
            preload_sha256=prefix.hexdigest(),
            truncated=trunc,
            contact_fraction=len(slips) / len(masks),
            slip_m_s=fmean(slips) if slips else None,
            switch_ticks=switches,
            support_switches=len(switches),
            progress_m=float(env.state.q[0]),
            **_metrics(trace, env.state.params, push, load),
        )
        row["walking"] = _walking(row)
        return row, trace
    finally:
        env.close()


def run(root, output):
    sha = verify(root)["sha256"]["fit-64.npz"]
    with np.load(root / "fit-64.npz", allow_pickle=False) as weights:
        policies = {
            "fit-64": tracker.student(weights),
            "clock": tracker.student(weights, feedback=False),
        }
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use a new directory outside training artifacts")
    output.mkdir(parents=True, exist_ok=False)
    rows, traces = [], []
    for policy, actor in policies.items():
        for cell in product(STARTS, FRICTIONS, DELAYS, PUSHES, LOADS):
            r, t = trial(policy, actor, *cell)
            rows.append(r)
            traces.append(t)
    outcomes = summarize(rows, policies)
    for name, record in outcomes.items():
        subset = [r for r in rows if r["policy"] == name]

        def cell(r):
            return r["seed"], r["friction"], r["delay_ms"], r["push_scale"]

        control = {cell(r): r for r in subset if not r["load_z_n"]}
        exposed = [r for r in subset if r["load_ticks"]]
        record["matched_load_minus_control"] = {
            key: fmean(r[key] - control[cell(r)][key] for r in exposed) if exposed else None
            for key in ("steps", "survived", "walking", "dx_m")
        }
        record["exposed_ticks"] = sum(r["load_ticks"] for r in exposed)
        record["walking"] = sum(r["walking"] for r in subset)
        record["by_delay_and_load"] = [
            dict(
                delay_ms=d * 20,
                load_z_n=z,
                n=len(group),
                walk=sum(r["walking"] for r in group),
                upright=sum(r["survived"] for r in group),
                mean_steps=fmean(r["steps"] for r in group),
            )
            for d, z in product(DELAYS, LOADS)
            for group in [[r for r in subset if r["delay_ms"] == 20 * d and r["load_z_n"] == z]]
        ]
    if digest(root / "fit-64.npz") != sha:
        raise ValueError("Model changed")
    save(output / "episodes.json", rows)
    save(output / "summary.json", outcomes)
    np.savez_compressed(output / "traces.npz", samples=np.concatenate(traces))
    save(
        output / "manifest.json",
        dict(
            history=[
                dict(
                    protocol="straight-tracker-development-v1",
                    command=STRAIGHT,
                    model=sha,
                    script=digest(__file__),
                    versions=_versions(),
                    signals=SIGNALS,
                    source={p.name: digest(p) for p in Path(tracker.__file__).parent.glob("*.py")},
                )
            ],
            sha256={p.name: digest(p) for p in output.iterdir()},
        ),
    )
    verify(output)
    print(outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))

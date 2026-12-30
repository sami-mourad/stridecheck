"""Reproduce the 45 Humanoid-v5 cells locally and trace fresh deterministic rollouts."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean

import numpy as np

from stridecheck.cli import digest, save, verify
from stridecheck.control import rollout
from stridecheck.policy import load_student

ROOT = Path(__file__).resolve().parents[1]
ENV = "Humanoid-v5"
STARTS = range(101, 106)


class Recorder:
    """Inspect the command actually given to Gym by the existing FIFO evaluator."""

    def __init__(self, env, actor):
        self.env = env
        self.unwrapped = env.unwrapped
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self.actor = actor
        self.actions = []
        self.ticks = []

    def x(self):
        # Gym's start and end convention, using body centres and their respective masses.
        mass = self.unwrapped.model.body_mass
        return float(mass @ self.unwrapped.data.xipos[:, 0] / mass.sum())

    def reset(self, *, seed):
        initial = self.env.reset(seed=seed)
        self.start_x = self.x()
        return initial

    def command(self, obs):
        requested = np.asarray(self.actor(obs), dtype=self.action_space.dtype)
        self.actions.append(requested.copy())
        return requested

    def step(self, applied):
        obs, reward, terminal, timeout, info = self.env.step(applied)
        self.ticks.append(
            dict(
                tick=len(self.ticks),
                requested=self.actions[-1].tolist(),
                applied=applied.tolist(),
                com_x_m=self.x(),
                com_vx_m_s=float(info["x_velocity"]),
                reward=float(reward),
                terminated=bool(terminal),
                truncated=bool(timeout),
            )
        )
        return obs, reward, terminal, timeout, info


def trace(env, actor, expected):
    rec = Recorder(env, actor)
    delay = expected["delay"]
    row = rollout(rec, rec.command, seed=expected["seed"], delay=delay, max_steps=1000)
    if (
        row["dt_seconds"] != 0.015
        or row["steps"] != expected["steps"]
        or not all(row[k] == expected[k] for k in ("terminated", "truncated", "reason"))
    ):
        raise ValueError("Replayed Gym ending or control period differs")
    for k in ("return", "mean_x_velocity"):
        if not math.isclose(row[k], expected[k], abs_tol=1e-8):
            raise ValueError(f"Replayed Gym {k} differs")
    for t, r in enumerate(rec.ticks):
        wanted = rec.actions[t - delay] if t >= delay else np.zeros_like(rec.actions[0])
        np.testing.assert_array_equal(r["applied"], wanted)
    dx = rec.x() - rec.start_x
    integrated = math.fsum(r["com_vx_m_s"] for r in rec.ticks) * row["dt_seconds"]
    if not math.isclose(dx, integrated, abs_tol=1e-10):
        raise ValueError("Centre of mass displacement mismatch")
    return {
        **expected,
        "start_com_x_m": rec.start_x,
        "dx_m": dx,
        "integrated_dx_m": integrated,
        "ticks": rec.ticks,
    }


def index(rows):
    cells = {(r["policy"], r["seed"], r["delay"]): r for r in rows}
    expected = {(p, s, d) for p in ("zero", "ppo", "student") for s in STARTS for d in range(3)}
    if len(rows) != len(cells) or set(cells) != expected or any(r["env_id"] != ENV for r in rows):
        raise ValueError("Incomplete or inconsistent Gym grid")
    return cells


def reproduce(out):
    out.mkdir(parents=True, exist_ok=False)
    run = out / "baseline"
    args = [
        sys.executable,
        "-m",
        "stridecheck",
        "baseline",
        str(run),
        "--steps",
        "4096",
        "--envs",
        "2",
        "--seed",
        "0",
        "--seeds",
        *map(str, STARTS),
        "--imitate",
    ]
    with (out / "training.log").open("x") as stream:
        child = subprocess.run(
            args,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )
        print("exit", child.returncode, file=stream)
    child.check_returncode()
    manifest = verify(run)
    rows = index(json.loads((run / "baseline_episodes.json").read_bytes()))
    archived = ROOT / "results/baseline_episodes.json"
    reference = index(json.loads(archived.read_bytes()))
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    env = gym.make(ENV)
    try:
        model = PPO.load(str(run / "policy.zip"), device="cpu")
        actors = {
            "zero": lambda _: np.zeros(env.action_space.shape, dtype=env.action_space.dtype),
            "ppo": lambda x: model.predict(x, deterministic=True)[0],
            "student": load_student(run / "student.npz", env_id=ENV),
        }
        records = {key: trace(env, actors[r["policy"]], r) for key, r in rows.items()}
    finally:
        env.close()
    save(out / "traces.json", list(records.values()))
    cells = [
        {
            **{k: v for k, v in row.items() if k != "ticks"},
            "delta_ticks_vs_archive": row["steps"] - reference[key]["steps"],
            "delta_mean_vx_vs_archive": row["mean_x_velocity"] - reference[key]["mean_x_velocity"],
            "delta_return_vs_archive": row["return"] - reference[key]["return"],
        }
        for key, row in records.items()
    ]
    summary = []
    for policy in actors:
        for delay in range(3):
            group = [r for r in cells if (r["policy"], r["delay"]) == (policy, delay)]
            summary.append(
                dict(
                    policy=policy,
                    delay_ms=15 * delay,
                    mean_ticks=mean(r["steps"] for r in group),
                    mean_dx_m=mean(r["dx_m"] for r in group),
                    terminated=sum(r["terminated"] for r in group),
                )
            )
    receipt = dict(
        environment=ENV,
        training=manifest["history"][0]["versions"],
        trace_script_sha256=digest(__file__),
        baseline_manifest_sha256=digest(run / "manifest.json"),
        archive_sha256=digest(archived),
        traces_sha256=digest(out / "traces.json"),
        total_ticks=sum(r["steps"] for r in cells),
        changed_durations_vs_archive=sum(r["delta_ticks_vs_archive"] != 0 for r in cells),
        max_displacement_error_m=max(abs(r["dx_m"] - r["integrated_dx_m"]) for r in cells),
        summary=summary,
        cells=cells,
    )
    save(out / "receipt.json", receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != "cells"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("new_directory", type=Path)
    reproduce(p.parse_args().new_directory)

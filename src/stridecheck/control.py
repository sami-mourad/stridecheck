"""Run paired Gymnasium experiments. A delay is measured in control steps."""

from collections import deque
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

ENVIRONMENTS = ("Humanoid-v5", "InvertedPendulum-v5")


def _check_env(env_id: str) -> None:
    if env_id not in ENVIRONMENTS:
        raise ValueError(f"Expected one of {ENVIRONMENTS}, got {env_id!r}")


def _as_vector(value, space, label: str) -> np.ndarray:
    vector = np.asarray(value, dtype=space.dtype)
    if vector.shape != space.shape or not np.isfinite(vector).all():
        raise ValueError(f"Invalid {label}: expected a finite vector of shape {space.shape}")
    if not space.contains(vector):
        raise ValueError(f"{label} outside declared space")
    return vector


def rollout(env, act: Callable, *, seed: int, delay: int, max_steps: int) -> dict:
    """Reset before every match. A fresh FIFO starts full of neutral commands."""
    if delay < 0 or max_steps < 1 or seed < 0:
        raise ValueError("Need nonnegative delay and seed, and a positive horizon")
    obs, _ = env.reset(seed=seed)
    state = _as_vector(obs, env.observation_space, "observation")
    space = env.action_space
    fifo = deque(np.zeros(space.shape, dtype=space.dtype) for _ in range(delay))
    total = 0.0
    velocities = []
    for step in range(1, max_steps + 1):
        command = _as_vector(act(state), space, "action")
        # A policy may reuse an output array. Buffer a snapshot at issue time.
        fifo.append(command.copy())
        obs, reward, terminal, timeout, info = env.step(fifo.popleft())
        if "x_velocity" in info:
            velocities.append(float(info["x_velocity"]))
        state = _as_vector(obs, env.observation_space, "observation")
        total += float(reward)
        if not np.isfinite(total):
            raise ValueError(f"Non-finite cumulative return at step {step}")
        if terminal or timeout:
            break
    # Keep an evaluator cutoff distinct from Gymnasium's own TimeLimit.
    cutoff = not (terminal or timeout)
    reason = "terminated" if terminal else "time_limit" if timeout else "eval_limit"
    row = {
        "seed": seed,
        "delay": delay,
        "steps": step,
        "return": total,
        "terminated": bool(terminal),
        "truncated": bool(timeout or cutoff),
        "reason": reason,
    }
    dt = getattr(getattr(env, "unwrapped", env), "dt", None)
    if dt is not None:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid control period")
        row["dt_seconds"] = float(dt)
    if velocities:
        # The Humanoid environment supplies the centre-of-mass speed over
        # each control interval. Its torso qpos[0] is a different quantity.
        if len(velocities) != step or not np.isfinite(velocities).all():
            raise ValueError("Incomplete forward velocity trace")
        row["mean_x_velocity"] = float(np.mean(velocities))
    return row


def train(
    out_dir: Path,
    *,
    env_id: str = "Humanoid-v5",
    steps: int = 2048,
    seed: int = 0,
    n_envs: int = 1,
    n_steps: int = 128,
    device: str = "cpu",
) -> dict:
    """Train PPO on undelayed observations. Count complete rollout batches."""
    _check_env(env_id)
    if min(n_envs, n_steps, steps) < 1 or seed < 0 or n_envs * n_steps < 2:
        raise ValueError("Need a positive budget, seed >= 0 and at least two rollout samples")
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "policy.zip"
    if path.exists():
        raise FileExistsError(path)
    size = n_envs * n_steps
    batch = next((i for i in range(min(size, 64), 1, -1) if size % i == 0), size)
    env = make_vec_env(env_id, n_envs=n_envs, seed=seed)
    try:
        model = PPO(
            "MlpPolicy",
            env,
            seed=seed,
            device=device,
            n_steps=n_steps,
            batch_size=batch,
            verbose=0,
        )
        model.learn(total_timesteps=steps)
        model.save(str(path))
        return {
            "env_id": env_id,
            "algorithm": "PPO",
            "seed": seed,
            "requested_steps": steps,
            "actual_steps": int(model.num_timesteps),
            "n_envs": n_envs,
            "n_steps": n_steps,
            "batch_size": batch,
            "device": str(model.device),
            "model": path.name,
        }
    finally:
        env.close()


def _grid(values: Iterable[int], name: str) -> tuple[int, ...]:
    values = tuple(values)
    if (
        not values
        or len(set(values)) != len(values)
        or any(type(x) is not int or x < 0 for x in values)
    ):
        raise ValueError(f"{name} must be distinct nonnegative integers")
    return values


def evaluate(
    model_path: Path,
    *,
    env_id: str = "Humanoid-v5",
    seeds: Iterable[int] = (100, 101),
    delays: Iterable[int] = (0, 1),
    max_steps: int = 1000,
    student_path: Path | None = None,
) -> list[dict]:
    """Evaluate trusted local SB3 checkpoints with common initial states."""
    _check_env(env_id)
    seeds, delays = _grid(seeds, "seeds"), _grid(delays, "delays")
    import gymnasium as gym
    from stable_baselines3 import PPO

    env = gym.make(env_id)
    try:
        model = PPO.load(str(model_path), device="cpu")
        if (
            model.observation_space != env.observation_space
            or model.action_space != env.action_space
        ):
            raise ValueError("Policy spaces do not match requested environment")
        actions = env.action_space
        actors = {
            "zero": lambda obs: np.zeros(actions.shape, dtype=actions.dtype),
            "ppo": lambda obs: model.predict(obs, deterministic=True)[0],
        }
        if student_path is not None:
            from .policy import load_student

            actors["student"] = load_student(student_path, env_id=env_id)
        return [
            {
                "env_id": env_id,
                "policy": name,
                **rollout(env, actor, seed=seed, delay=delay, max_steps=max_steps),
            }
            for seed in seeds
            for delay in delays
            for name, actor in actors.items()
        ]
    finally:
        env.close()

"""Behavioural cloning from a PPO teacher, with a portable NumPy inference path."""

from pathlib import Path

import numpy as np

from .control import _as_vector, _check_env


def load_student(path: Path, *, env_id: str):
    """Read only named numeric arrays. No PyTorch dependency at prediction time."""
    _check_env(env_id)
    with np.load(path, allow_pickle=False) as data:
        if data["env_id"].item() != env_id or data["version"].item() != 1:
            raise ValueError("Student environment or schema mismatch")
        mean, scale, w1, b1, w2, b2, limit = (
            data[key] for key in ("mean", "scale", "w1", "b1", "w2", "b2", "limit")
        )
    if (
        mean.ndim != 1
        or scale.shape != mean.shape
        or b1.ndim != 1
        or b2.ndim != 1
        or w1.shape != (b1.size, mean.size)
        or w2.shape != (b2.size, b1.size)
        or limit.shape != b2.shape
        or (scale <= 0).any()
        or (limit <= 0).any()
        or not all(np.isfinite(x).all() for x in (mean, scale, w1, b1, w2, b2, limit))
    ):
        raise ValueError("Malformed student weights or normalization")

    def predict(obs):
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != mean.shape or not np.isfinite(obs).all():
            raise ValueError("Invalid student observation")
        hidden = np.tanh(w1 @ ((obs - mean) / scale) + b1)
        return limit * np.tanh(w2 @ hidden + b2)

    return predict


def _demonstrations(env, teacher, samples, first_seed):
    """Collect complete state/action pairs. Reset after either episode boundary."""
    observations, actions = [], []
    obs, _ = env.reset(seed=first_seed)
    for step in range(samples):
        state = _as_vector(obs, env.observation_space, "observation")
        action = _as_vector(
            teacher.predict(state, deterministic=True)[0], env.action_space, "action"
        )
        observations.append(state.copy())
        actions.append(action.copy())
        obs, _, terminal, timeout, _ = env.step(action)
        if (terminal or timeout) and step + 1 < samples:
            # Gymnasium's RNG advances across episodes after the initial seed.
            obs, _ = env.reset()
    return np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.float32)


def distill(
    model_path: Path,
    out_dir: Path,
    *,
    env_id: str = "Humanoid-v5",
    samples: int = 1024,
    epochs: int = 5,
    seed: int = 10,
) -> dict:
    """Fit a small student on teacher visits and check it on a separate rollout."""
    _check_env(env_id)
    if samples < 2 or epochs < 1 or seed < 0:
        raise ValueError("Need at least two samples, positive epochs and a nonnegative seed")
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from torch import nn

    path = Path(out_dir) / "student.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)

    teacher = PPO.load(str(model_path), device="cpu")
    env = gym.make(env_id)
    try:
        if (
            teacher.observation_space != env.observation_space
            or teacher.action_space != env.action_space
        ):
            raise ValueError("Teacher and environment spaces differ")
        limit = env.action_space.high.copy()
        if not np.allclose(env.action_space.low, -limit):
            raise ValueError("Student requires symmetric action bounds")
        x, y = _demonstrations(env, teacher, samples, seed)
        test_x, test_y = _demonstrations(env, teacher, max(1, samples // 4), seed + 1)
    finally:
        env.close()

    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-5)
    states = torch.from_numpy((x - mean) / scale)
    targets = torch.from_numpy(y / limit)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, y.shape[1]), nn.Tanh())
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    for _ in range(epochs):
        for batch in torch.randperm(samples).split(64):
            loss = nn.functional.mse_loss(net(states[batch]), targets[batch])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite cloning loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    np.savez_compressed(
        path,
        env_id=env_id,
        version=1,
        mean=mean,
        scale=scale,
        limit=limit,
        w1=net[0].weight.detach().numpy(),
        b1=net[0].bias.detach().numpy(),
        w2=net[2].weight.detach().numpy(),
        b2=net[2].bias.detach().numpy(),
    )
    student = load_student(path, env_id=env_id)
    predictions = np.stack([student(obs) for obs in test_x])
    with torch.no_grad():
        reference = net(torch.from_numpy((test_x - mean) / scale)).numpy() * limit
    np.testing.assert_allclose(predictions, reference, atol=1e-5, rtol=1e-5)
    return {
        "env_id": env_id,
        "student": path.name,
        "samples": samples,
        "epochs": epochs,
        "seed": seed,
        "holdout_seed": seed + 1,
        "holdout_samples": len(test_x),
        "action_mse": float(np.mean((predictions - test_y) ** 2)),
        "zero_action_mse": float(np.mean(test_y**2)),
    }

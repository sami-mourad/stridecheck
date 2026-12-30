"""Clocked imitation of the frozen phase teacher using only public sensor frames."""

import hashlib
from pathlib import Path

import numpy as np

from ..delay.control import forecast
from ..gait import HORIZON
from ..phase import ppo
from ..phase.native import Batch
from ..world import MASSES, REST, CPUWorld, _sensors

FITS = (11, 29)
LANES = 256
NOISE = 0.014
RIDGE = 0.0001
SCALE = np.repeat([1.0, 30.0, 20.0, 0.5, 5.0], [3, 3, 17, 17, 17])
SHAPES = dict(center=(3, 250, 57), mean=(3, 250, 17), gain=(3, 250, 57, 17), gate=(2, 18))


def public_features(x, last):
    """Batched training equivalent of public[0:6,12:63]. Skip command and hand error."""
    w, a, b, c = x[:, 3:7].T
    gravity = -np.column_stack((2 * (a * c - b * w), 2 * (b * c + a * w), 1 - 2 * (a * a + b * b)))
    f = np.column_stack((x[:, 27:30], gravity, x[:, 7:24] - REST, x[:, 30:], last))
    return f.astype(np.float32).astype(float)


def features(obs):
    if obs.shape != (63,) or not np.isfinite(obs).all():
        raise ValueError("Expected one finite public observation")
    return np.concatenate((obs[:6], obs[12:])).astype(float)


def reset_ids(seed):
    if type(seed) is not int or seed not in FITS:
        raise ValueError("Unregistered student fit")
    start = 100000 + 1000 * seed
    return range(start, start + LANES)


def initialize(seeds, lag):
    states, params = [], []
    for seed in seeds:
        env = CPUWorld(seed, 0.8, lag, HORIZON, push_scale=0.0)
        try:
            s = env.state
            states.append(np.concatenate((s.q, s.v)))
            params.append([MASSES.index(s.params[1]), *s.params[2:4]])
        finally:
            env.close()
    return np.stack(states), np.array(params)


def labels(weights, ticks, predicted):
    coeff = (ppo.reference()["basis"].astype(np.float32) * ppo.MOD).astype(float) @ weights
    return ppo.command(ticks, ppo.signals(predicted, ticks), coeff[ticks])


def collect(weights, lag, seed, threads=4):
    """Query before perturbation. Only active state-action pairs enter regression."""
    x, p = initialize(reset_ids(seed), lag)
    sim = Batch(LANES, threads)
    last = np.zeros((LANES, 17))
    pending = [last] * lag
    rng = np.random.default_rng([seed, lag])
    live = np.ones(LANES, bool)
    frames, targets, masks = [], [], []
    for t in range(HORIZON):
        frames.append(public_features(x, last))
        masks.append(live.copy())
        projected = forecast(sim, x, pending, p, "calibrated")
        u = labels(weights, np.full(LANES, min(t + lag, HORIZON - 1)), projected)
        targets.append(u)
        last = np.clip(u + rng.normal(0, NOISE, u.shape), -1, 1)
        pending.append(last)
        x = sim.step(x, pending.pop(0), p)[:, :47]
        live &= (x[:, 2] >= 0.55) & (1 - 2 * (x[:, 4] ** 2 + x[:, 5] ** 2) >= 0.45)
    return np.stack(frames), np.stack(targets), np.stack(masks)


def regress(x, y, keep):
    """One regularized affine map per tick. No inherited phase coefficients."""
    count = keep.sum(axis=1, keepdims=True)
    if not np.all(count >= 2):
        raise ValueError("Insufficient live teacher observations")
    center = (x * keep[..., None]).sum(axis=1) / count
    mean = (y * keep[..., None]).sum(axis=1) / count
    d = (x - center[:, None]) * SCALE * keep[..., None]
    dt = d.transpose(0, 2, 1)
    gain = np.linalg.solve(dt @ d + RIDGE * np.eye(len(SCALE)), dt @ (y - mean[:, None]))
    return center, mean, gain * SCALE[None, :, None]


def detector(responding, waiting):
    # Fit a binary response detector on joint speeds only, using the training
    # queues as supervision. At deployment the queue length is never supplied.
    x = np.column_stack([np.vstack([responding, waiting]), np.ones(2 * len(waiting))])
    y = np.repeat([1.0, -1.0], len(waiting))
    return np.linalg.solve(x.T @ x + 0.01 * np.eye(x.shape[1]), x.T @ y)


def fit(weights, seed):
    heads, responses, ledger = [], [], []
    for lag in range(3):
        x, y, valid = collect(weights, lag, seed)
        center, mean, gain = regress(x, y, valid)
        heads.append((center, mean, gain))
        responses.append(x[1:3, :, 23:40].copy())
        pred = np.clip(mean[:, None] + (x - center[:, None]) @ gain, -1, 1)
        ledger.append(
            dict(
                delay_ms=20 * lag,
                labels=int(valid.sum()),
                fit_mse=float(np.mean((pred[valid] - y[valid]) ** 2)),
                counts=valid.sum(axis=1).tolist(),
            )
        )
    gate = np.stack([detector(responses[j][j], responses[j + 1][j]) for j in (0, 1)])
    center, mean, gain = (np.stack(values) for values in zip(*heads, strict=True))
    model = dict(center=center, mean=mean, gain=gain, gate=gate)
    return model, dict(seed=seed, heads=ledger, model_sha256=fingerprint(model))


def fingerprint(model):
    if set(model) != set(SHAPES):
        raise ValueError("Missing or unexpected student parameters")
    h = hashlib.sha256()
    for key, shape in SHAPES.items():
        v = model[key]
        if v.shape != shape or v.dtype != np.float64 or not np.isfinite(v).all():
            raise ValueError("Invalid student array")
        h.update(np.ascontiguousarray(v, dtype="<f8"))
    return h.hexdigest()


def load(path: Path, expected):
    with np.load(path, allow_pickle=False) as archive:
        model = dict(archive)
    if fingerprint(model) != expected:
        raise ValueError("Student identity mismatch")
    return model


class Student:
    """A fresh controller starts its own clock. A decision uses one sensor vector."""

    def __init__(self, model, mode="student"):
        if mode not in ("student", "playback", "immediate"):
            raise ValueError("Invalid ablation")
        self.model = model
        self.mode = mode
        self.tick = self.head = 0

    def step(self, public):
        t = self.tick
        if t >= HORIZON:
            raise ValueError("Use a fresh student at reset")
        f = features(public)
        if self.mode != "immediate" and t in (1, 2) and self.head == t - 1:
            w = self.model["gate"][t - 1]
            if f[23:40] @ w[:-1] + w[-1] < 0:
                self.head += 1
        key = self.head, t
        cmd = self.model["mean"][key]
        if self.mode != "playback":
            cmd = cmd + (f - self.model["center"][key]) @ self.model["gain"][key]
        self.tick += 1
        return np.clip(cmd, -1, 1)


class PublicActor:
    """Simulator adapter. Only the 63 public float32 channels reach the controller."""

    def __init__(self, model, mode="student"):
        self.controller = Student(model, mode)

    def __call__(self, s):
        return self.controller.step(_sensors(s, np).astype(np.float32))

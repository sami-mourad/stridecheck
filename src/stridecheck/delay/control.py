"""Known, fixed actuator lag. Only previously issued actions enter the forecast."""

from collections import deque

import numpy as np

from ..phase import ppo
from ..phase.native import Batch
from ..world import MASSES

FORECASTS = ("nominal", "calibrated", "advance", "unaware")


def decision_tick(tick, lag, mode):
    if mode not in FORECASTS:
        raise ValueError("Unknown forecast")
    return np.minimum(tick + lag, 249) if mode != "unaware" else tick


def forecast(sim, x, queue, p, mode):
    """Project the current state through committed commands, without future disturbances."""
    if mode not in FORECASTS:
        raise ValueError("Unknown forecast")
    if mode in ("advance", "unaware"):
        return x
    params = np.ones_like(p) if mode == "nominal" else p
    for pending in queue:
        x = sim.step(x, pending, params)[:, :47]
    return x


class Lanes:
    """One shared policy. Keep lag constant for a lane across independent resets."""

    def __init__(self, n, threads, mode, delays=(0, 1, 2)):
        if n % 4 or n < 4 or mode not in FORECASTS or delays != (0, 1, 2):
            raise ValueError("Invalid lane design")
        self.mode = mode
        self.n = n
        self.lag = np.repeat([0, 1, 2], [n // 4, n // 4, n // 2])
        # First history column is the most recently issued command.
        self.pending = np.zeros((n, 2, 17))
        self.sim = Batch(n // 2, threads)
        self.quarter = Batch(n // 4, threads)

    def project(self, x, t, p):
        horizon = decision_tick(t, self.lag, self.mode)
        y = x.copy()
        for lag, sl, sim in (
            (1, slice(self.n // 4, self.n // 2), self.quarter),
            (2, slice(self.n // 2, None), self.sim),
        ):
            history = self.pending[sl, :lag][:, ::-1].transpose(1, 0, 2)
            y[sl] = forecast(sim, x[sl], history, p[sl], self.mode)
        return y, horizon

    def issue(self, actions):
        applied = actions.copy()
        for lag in (1, 2):
            rows = self.lag == lag
            applied[rows] = self.pending[rows, lag - 1]
        self.pending[:, 1] = self.pending[:, 0]
        self.pending[:, 0] = actions
        return applied

    def reset(self, done):
        self.pending[done] = 0


class Controller:
    """Independent, sequential CPUWorld replay. Construction never inspects a future state."""

    def __init__(self, weights, lag, mode, *, mute=False):
        if lag not in (0, 1, 2) or mode not in FORECASTS:
            raise ValueError("Invalid controller")
        self.lag = lag
        self.mode = mode
        self.sim = Batch(1, 1)
        self.commands = ppo.policy(weights, clock=mute)
        self.queue = deque()
        self.next_tick = 0

    def __call__(self, s):
        if s.tick == 0:
            self.queue = deque(np.zeros((self.lag, 1, 17)))
            self.next_tick = 0
        if s.tick != self.next_tick or s.params[7] != self.lag or s.tick >= 250:
            raise ValueError("Unexpected tick or misreported queue length")
        self.next_tick += 1
        p = np.ones((1, 3))
        if self.mode == "calibrated":
            p[0] = [MASSES.index(s.params[1]), *s.params[2:4]]
        x = np.concatenate([s.q, s.v])[None, :]
        y = forecast(self.sim, x, self.queue, p, self.mode)[0]
        t = int(decision_tick(s.tick, self.lag, self.mode))
        u = self.commands(s._replace(q=y[:24], v=y[24:], tick=t))
        if self.lag:
            self.queue.popleft()
            self.queue.append(u[None, :].copy())
        return u

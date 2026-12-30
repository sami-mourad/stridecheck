"""Separate the physical actuator queue from the M2 forecast's assumed delay."""

from statistics import fmean

import numpy as np

from ..delay.control import Controller, decision_tick, forecast
from ..delay.evaluate import episode
from ..delay.paired import _validate_row
from ..phase.native import Batch
from ..phase.ppo import policy
from ..world import MASSES

LAGS = (0, 1, 2)


def _label(state, lag):
    # Replace only the controller's copy. CPUWorld keeps the original physical lag.
    params = state.params.copy()
    params[7] = lag
    return state._replace(params=params)


def assumed_controller(weights, lag):
    """A closed-loop controller that knows mass and gains but receives the given lag."""
    controller = Controller(weights, lag, "calibrated")
    return lambda state: controller(_label(state, lag))


class _Audit:
    """Act with the unmodified teacher. Probe all beliefs on its factual history."""

    def __init__(self, weights, physical):
        self.teacher = Controller(weights, physical, "calibrated")
        self.commands = policy(weights)
        self.sim = Batch(1, 1)
        self.history = [np.zeros((1, 17)), np.zeros((1, 17))]
        self.deltas = {lag: [] for lag in LAGS}

    def query(self, state, lag):
        # The last d issued commands (oldest first) are pending under hypothesis d.
        # No probe may put its own counterfactual output into the next query.
        x = np.concatenate([state.q, state.v])[None, :]
        p = np.array([[MASSES.index(state.params[1]), *state.params[2:4]]])
        y = forecast(self.sim, x, self.history[2 - lag :], p, "calibrated")[0]
        t = int(decision_tick(state.tick, lag, "calibrated"))
        return self.commands(_label(state, lag)._replace(q=y[:24], v=y[24:], tick=t))

    def __call__(self, state):
        if not np.array_equal(state.last, self.history[-1][0]):
            raise ValueError("Factual action history changed")
        action = self.teacher(state)
        for lag in LAGS:
            changed = self.query(state, lag)
            if lag == self.teacher.lag and not np.array_equal(changed, action):
                raise ValueError("Factual forecast differs from the M2 teacher")
            self.deltas[lag].append(np.abs(changed - action))
        self.history = [self.history[-1], action[None, :].copy()]
        return action

    def probes(self, lag, trace):
        errors = np.stack(self.deltas[lag])
        tick, motor = np.unravel_index(errors.argmax(), errors.shape)
        return dict(
            reference_trace_sha256=trace,
            ticks=len(errors),
            mean_abs=float(errors.mean()),
            max_abs=float(errors[tick, motor]),
            peak_tick=int(tick),
            peak_motor=int(motor),
        )


def run(weights, seeds):
    """Run one native episode per reset, true lag and assumed lag, including the diagonal."""
    rows = []
    for seed in seeds:
        for physical in LAGS:
            audit = _Audit(weights, physical)
            matched = episode(audit, seed, physical, 0)[0]
            for assumed in LAGS:
                trial = matched
                if physical != assumed:
                    actor = assumed_controller(weights, assumed)
                    trial = episode(actor, seed, physical, 0)[0]
                rows.append(
                    dict(
                        **trial,
                        assumed_ms=20 * assumed,
                        probes=audit.probes(assumed, matched["trace_sha256"]),
                    )
                )
    return rows


def _index(rows, seeds):
    if (
        not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Use distinct nonnegative reset seeds")
    todo = {(s, 20 * d, 20 * a) for s in seeds for d in LAGS for a in LAGS}
    starts, by = {}, {}
    for row in rows:
        key = row["seed"], row["delay_ms"], row["assumed_ms"]
        if any(type(v) is not int for v in (*key, row["lag"])) or key not in todo:
            raise ValueError("Duplicate or unexpected delay intervention")
        _validate_row(row)
        if starts.setdefault(key[0], row["start_sha256"]) != row["start_sha256"]:
            raise ValueError("Unmatched reset")
        todo.remove(key)
        by[key] = row
    if todo or len(set(starts.values())) != len(seeds):
        raise ValueError("Missing intervention or repeated reset")
    for (seed, d, a), row in by.items():
        baseline = by[seed, d, d]
        p = row["probes"]
        if (
            p["reference_trace_sha256"] != baseline["trace_sha256"]
            or type(p["ticks"]) is not int
            or p["ticks"] != baseline["steps"]
            or type(p["peak_tick"]) is not int
            or not 0 <= p["peak_tick"] < p["ticks"]
            or type(p["peak_motor"]) is not int
            or not 0 <= p["peak_motor"] < 17
            or not 0 <= p["mean_abs"] <= p["max_abs"] <= 2
            or p["mean_abs"] * (p["ticks"] * 17) + 1e-12 < p["max_abs"]
            or (a == d and p["max_abs"] != 0)
        ):
            raise ValueError("Invalid fixed-input probe or changed reference")
    return by


def summarize(rows, seeds):
    """Compare each assumed horizon to the correct horizon on the same reset and queue."""
    by = _index(rows, seeds)
    cells = []
    for d in (20 * lag for lag in LAGS):
        for a in (20 * lag for lag in LAGS):
            matched = [(by[s, d, d], by[s, d, a]) for s in seeds]
            cells.append(
                dict(
                    delay_ms=d,
                    assumed_ms=a,
                    n=len(matched),
                    walking=sum(r["walking"] for _, r in matched),
                    gains=[r["seed"] for b, r in matched if r["walking"] and not b["walking"]],
                    losses=[r["seed"] for b, r in matched if b["walking"] and not r["walking"]],
                    mean_tick_delta=fmean(r["steps"] - b["steps"] for b, r in matched),
                    mean_abs_action_delta=fmean(r["probes"]["mean_abs"] for _, r in matched),
                    max_abs_action_delta=max(r["probes"]["max_abs"] for _, r in matched),
                )
            )
    diagonal = [r for r in rows if r["delay_ms"] == r["assumed_ms"]]
    return dict(
        episodes=len(rows),
        diagonal_trials=len(diagonal),
        diagonal_passes=sum(r["walking"] for r in diagonal),
        intervention_pairs=2 * sum(r["steps"] for r in diagonal),
        cells=cells,
    )

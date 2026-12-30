"""Shared physical task. The two solvers use the same bodies, controls and observables."""

from collections import deque
from functools import lru_cache
from typing import NamedTuple

import mujoco
import numpy as np

from .body import LIMITS, REPEAT, xml

MASSES = (0.8, 1.0, 1.2)
TARGET = np.array([0.24, -0.225, -0.10])
# Neutral elbows flex slightly. Hip, knee and ankle angles sum to zero.
REST = np.array([0.0] * 3 + [-0.12, 0.0, -0.28] * 2 + [0.0, -0.07, 0.14, -0.07] * 2)
KP = np.array([100.0] * 3 + [42.0] * 6 + [145.0, 155.0, 150.0, 100.0] * 2)
KD = 0.075 * KP


class State(NamedTuple):
    q: object
    v: object
    hand: object
    last: object
    cmd: object
    target: object
    params: object
    tick: object


@lru_cache(maxsize=3)
def _model(index):
    m = mujoco.MjModel.from_xml_string(xml(MASSES[index]))
    if (m.nq, m.nv, m.nu) != (24, 23, 17) or not np.array_equal(
        m.actuator_trnid[:, 0], np.arange(1, 18)
    ):
        raise RuntimeError("Invalid free-base joint layout")
    return m


def _rot(q, xp):
    w, x, y, z = q[3:7]
    return xp.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ]
    ).reshape(3, 3)


def _sensors(s, xp):
    R = _rot(s.q, xp)
    err = s.target - R.T @ (s.hand - s.q[:3])
    return xp.concatenate(
        (s.v[3:6], -R[2], s.cmd, err, s.q[7:] - xp.asarray(REST), s.v[6:], s.last)
    )


def _force(p, t, xp):
    return xp.where((t >= p[6]) & (t < p[6] + 3), p[4:6], xp.zeros(2))


def _observe(s, xp):
    # Physics side information is available only to the teacher. The pulse
    # is reported while active, never in advance.
    p = s.params
    return _sensors(s, xp), xp.concatenate(
        (p[:4], _force(p, s.tick, xp) / 65.0, xp.stack([p[7], s.q[2]]))
    )


def _torque(q, v, u, p, xp):
    desired = xp.asarray(REST) + 0.38 * u
    tau = xp.asarray(KP) * p[2] * (desired - q[7:]) - xp.asarray(KD) * p[3] * v[6:]
    return xp.clip(tau / xp.asarray(LIMITS), -1.0, 1.0)


REWARD_KEYS = (
    "cmd_vel_tracking",
    "yaw_tracking",
    "reach_reward",
    "action_rate",
    "ctrl_effort",
    "upright_cost",
)


def _score(s, previous, energy, xp):
    R = _rot(s.q, xp)
    local = R.T @ s.v[:3]
    velocity_err = xp.sum((local[:2] - s.cmd[:2]) ** 2)
    reach = xp.linalg.norm(s.target - R.T @ (s.hand - s.q[:3]))
    rate = xp.mean((s.last - previous) ** 2)
    # Signed contributions in the original summation order. No extra reward for survival.
    terms = (
        1.5 * xp.exp(-velocity_err / 0.25),
        0.75 * xp.exp(-((s.v[5] - s.cmd[2]) ** 2) / 0.25),
        1.25 * xp.exp(-(reach**2) / 0.10),
        -0.10 * rate,
        -0.08 * energy,
        -0.5 * (1.0 - R[2, 2]),
    )
    reward = sum(terms)
    # Heading is the pelvis x-axis projected onto the horizontal plane.
    heading = xp.cos(xp.arctan2(R[1, 0], R[0, 0]))
    fallen = (s.q[2] < 0.55) | (R[2, 2] < 0.45)
    return (
        reward,
        fallen,
        dict(
            velocity=local[0],
            reach_error=reach,
            tracking_error=xp.sqrt(velocity_err),
            effort=energy,
            upright=R[2, 2],
            heading_cos=heading,
            **dict(zip(REWARD_KEYS, terms, strict=True)),
        ),
    )


def _draw(u, xp):
    idx = xp.minimum((u[0] * 3).astype(xp.int32), 2)
    p = xp.stack(
        [
            0.55 + 0.65 * u[1],
            xp.asarray(MASSES)[idx],
            0.85 + 0.30 * u[2],
            0.85 + 0.30 * u[3],
            130 * u[4] - 65,
            130 * u[5] - 65,
            xp.floor(20 + 60 * u[6]),
            u[0] * 0,
        ]
    )
    cmd = xp.stack([0.10 + 0.7 * u[7], 0.2 * u[8] - 0.1, 0.4 * u[9] - 0.2])
    target = xp.asarray(TARGET) + 0.1 * (u[10:13] - 0.5)
    q = xp.concatenate(
        [
            xp.asarray([0.0, 0.0, 0.92, 1.0, 0.0, 0.0, 0.0]),
            xp.asarray(REST) + 0.04 * (u[13:30] - 0.5),
        ]
    )
    return p, cmd, target, q


class CPUWorld:
    """One native episode. Create a new instance to get an empty delay queue."""

    def __init__(self, seed, friction=1.0, delay=0, horizon=500, *, push_scale=1.0):
        import copy

        if not (
            0 < friction <= 3
            and 0 <= push_scale <= 3
            and type(delay) is int
            and 0 <= delay <= 10
            and horizon > 0
        ):
            raise ValueError("Invalid friction, push, delay or horizon")
        p, cmd, target, q = _draw(np.random.default_rng(seed).random(30), np)
        p[0] = friction
        p[4:6] *= push_scale
        p[7] = delay
        self.model = copy.copy(_model(MASSES.index(p[1])))
        self.model.geom_friction[:, 0] = friction
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = q
        mujoco.mj_forward(self.model, self.data)
        self.horizon = horizon
        self.done = False
        self.fifo = deque(np.zeros(17) for _ in range(delay))
        self.state = State(q, self.data.qvel.copy(), self.hand(), np.zeros(17), cmd, target, p, 0)
        self.applied = np.zeros(17)

    def hand(self):
        return self.data.site("right_hand").xpos.copy()

    def observe(self):
        obs, priv = _observe(self.state, np)
        if not (np.isfinite(obs).all() and np.isfinite(priv).all()):
            raise FloatingPointError("Invalid observation")
        return obs.astype("float32"), priv.astype("float32")

    def step(self, action):
        u = np.array(action, dtype=float, copy=True)
        if self.done:
            raise RuntimeError("Episode is over")
        if u.shape != (17,) or not np.isfinite(u).all() or np.max(np.abs(u)) > 1.00001:
            raise ValueError("Expected 17 finite normalised motor commands")
        self.fifo.append(u.copy())
        previous_applied = self.applied
        self.applied = self.fifo.popleft()
        s = self.state
        d = self.data
        d.xfrc_applied[1, :2] = _force(s.params, s.tick, np)
        effort = 0.0
        for _ in range(REPEAT):
            d.ctrl[:] = _torque(d.qpos, d.qvel, self.applied, s.params, np)
            effort += np.mean(d.ctrl**2) / REPEAT
            mujoco.mj_step(self.model, d)
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_camlight(self.model, d)
        # Recompute sites after integration, before scoring the state.
        mujoco.mj_fwdPosition(self.model, d)
        self.state = s._replace(
            q=d.qpos.copy(), v=d.qvel.copy(), hand=self.hand(), last=u, tick=s.tick + 1
        )
        r, term, info = _score(self.state, s.last, effort, np)
        info.update(
            issued_delta=np.linalg.norm(u - s.last),
            applied_delta=np.linalg.norm(self.applied - previous_applied),
            action_gap=np.linalg.norm(u - self.applied),
            in_contact=float(d.ncon > 0),
        )
        if not np.isfinite(r):
            raise FloatingPointError("Non-finite return")
        trunc = self.state.tick >= self.horizon and not term
        self.done = bool(term or trunc)
        return float(r), bool(term), bool(trunc), {k: float(v) for k, v in info.items()}

    def close(self):
        self.done = True


class MJXWorld:
    """Pure JAX reset and transition. Only the integration state enters checkpoints."""

    def __init__(self, horizon=500):
        import jax.numpy as jnp
        from mujoco import mjx

        self.horizon = horizon
        models = [mjx.put_model(_model(i)) for i in range(3)]
        self.base = models[1]
        self.empty = mjx.make_data(self.base)
        self.site = _model(1).site("right_hand").id
        # Use independently compiled inertias, including derived quantities.
        self.delta = {}
        for key in vars(self.base):
            items = [getattr(m, key) for m in models]
            if (
                hasattr(items[0], "dtype")
                and np.issubdtype(items[0].dtype, np.floating)
                and any(not np.array_equal(np.asarray(x), np.asarray(items[0])) for x in items[1:])
            ):
                self.delta[key] = jnp.stack(items)

    def model(self, p):
        import jax.numpy as jnp

        idx = jnp.argmin(jnp.abs(jnp.asarray(MASSES) - p[1]))
        return self.base.replace(
            geom_friction=self.base.geom_friction.at[:, 0].set(p[0]),
            **{k: v[idx] for k, v in self.delta.items()},
        )

    def reset(self, key):
        import jax
        import jax.numpy as jnp
        from mujoco import mjx

        p, cmd, target, q = _draw(jax.random.uniform(key, (30,)), jnp)
        d = mjx.kinematics(self.base, self.empty.replace(qpos=q))
        return State(q, d.qvel, d.site_xpos[self.site], jnp.zeros(17), cmd, target, p, jnp.int32(0))

    def observe(self, s):
        import jax.numpy as jnp

        return _observe(s, jnp)

    def features(self, s):
        import jax.numpy as jnp

        return jnp.concatenate(
            [s.q[2:3], _rot(s.q, jnp).T @ s.v[:3], s.v[3:6], s.q[7:] - jnp.asarray(REST), s.v[6:]]
        )

    def step(self, s, action):
        import jax
        import jax.numpy as jnp
        from mujoco import mjx

        model = self.model(s.params)
        force = self.empty.xfrc_applied.at[1, :2].set(_force(s.params, s.tick, jnp))
        d = self.empty.replace(qpos=s.q, qvel=s.v, xfrc_applied=force)

        def integrate(_, carry):
            d, effort = carry
            ctrl = _torque(d.qpos, d.qvel, action, s.params, jnp)
            return mjx.step(model, d.replace(ctrl=ctrl)), effort + jnp.mean(ctrl**2) / REPEAT

        d, effort = jax.lax.fori_loop(0, REPEAT, integrate, (d, jnp.float32(0.0)))
        d = mjx.kinematics(model, d)
        post = s._replace(
            q=d.qpos, v=d.qvel, hand=d.site_xpos[self.site], last=action, tick=s.tick + 1
        )
        r, term, info = _score(post, s.last, effort, jnp)
        return post, r, term, (post.tick >= self.horizon) & (~term), info

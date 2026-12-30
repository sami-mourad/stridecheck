"""Replay identical target offsets through the native and MJX feedback loops."""

import numpy as np

from .body import DT, REPEAT
from .world import REST, CPUWorld, MJXWorld, _torque

TICKS = 250
HEIGHT_LIMIT_M = 0.05
POSITION_LIMIT = 1e-4
MIN_TICKS = 25


def divergence(q_error, dz, first_contact):
    """Index the first affected control interval from zero. N means right-censored."""
    q_error, dz = np.asarray(q_error), np.asarray(dz)
    if q_error.ndim != 1 or dz.shape != q_error.shape or not np.isfinite([q_error, dz]).all():
        raise ValueError("Invalid parity trace")
    if first_contact is None or not 0 < first_contact < len(dz):
        raise ValueError("Need both free motion and observed contact")
    hits = np.flatnonzero(np.abs(dz) > HEIGHT_LIMIT_M)
    tau = int(hits[0]) if hits.size else len(dz)
    pre = float(np.max(q_error[:first_contact]))
    return dict(
        pre_contact_max=pre,
        first_contact_tick=first_contact,
        tau_div=tau,
        ticks_from_contact=tau - first_contact,
        censored=not bool(hits.size),
        passed=pre < POSITION_LIMIT and tau >= MIN_TICKS,
    )


def replay():
    """Run past a fall without resetting either system. No policy inference or random actions."""
    import jax
    import jax.numpy as jnp
    import mujoco

    cpu = CPUWorld(0, friction=0.8, delay=0, push_scale=0)
    model, d = cpu.model, cpu.data
    # Keep the seed's mass and gains. Copy the complete native start into MJX.
    d.qpos[2] += 0.05
    d.qpos[7:] = REST
    mujoco.mj_forward(model, d)
    initial = cpu.state._replace(q=d.qpos.copy(), hand=cpu.hand())
    state = jax.tree_util.tree_map(jnp.asarray, initial)
    world = MJXWorld()
    np.testing.assert_allclose(world.model(state.params).body_mass, model.body_mass, rtol=2e-6)
    phase = np.linspace(0.0, np.pi, model.nu)
    time = np.arange(TICKS)[:, None] * (DT * REPEAT)
    tape = (0.15 * np.sin(2 * np.pi * time + phase)).astype(np.float32)

    def tick(s, u):
        post = world.step(s, u)[0]
        return post, post.q

    @jax.jit
    def rollout(s, actions):
        return jax.lax.scan(tick, s, actions)[1]

    accelerated = np.asarray(rollout(state, jnp.asarray(tape)))
    native = []
    first_contact = None
    for t, action in enumerate(tape):
        for _ in range(REPEAT):
            d.ctrl[:] = _torque(d.qpos, d.qvel, action, initial.params, np)
            mujoco.mj_step(model, d)
            if d.ncon and first_contact is None:
                first_contact = t
        native.append(d.qpos.copy())
    diff = np.asarray(native) - accelerated
    q_error = np.linalg.norm(diff, axis=1)
    dz = diff[:, 2]
    return {
        **divergence(q_error, dz, first_contact),
        "backend": jax.default_backend(),
        "device": jax.devices()[0].device_kind,
        "ticks": TICKS,
        "dt_seconds": DT * REPEAT,
        "height_limit_m": HEIGHT_LIMIT_M,
        "position_limit": POSITION_LIMIT,
        "minimum_ticks": MIN_TICKS,
        "qpos_error": q_error.tolist(),
        "height_error_m": dz.tolist(),
    }

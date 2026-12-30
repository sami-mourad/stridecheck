"""Batched MJX plant for the phase experiment, with the native numpy ABI.

The caller owns its actuator FIFO. The only action accepted here is the one
applied this tick. No native solver or surrogate runs inside the transition.
"""

from functools import lru_cache

import numpy as np

from ..body import REPEAT
from ..world import MASSES, _model, _torque


@lru_cache(maxsize=1)
def _kernel():
    import jax
    import jax.numpy as jnp
    from mujoco import mjx

    # Select all compiled inertial fields, including solver scaling, per lane.
    models = [mjx.put_model(_model(i)) for i in range(len(MASSES))]
    base = models[1]
    empty = mjx.make_data(base)
    src = _model(1)
    hand = src.site("right_hand").id
    feet = jnp.array([src.body(side + "_foot").id for side in ("right", "left")])
    floor = src.geom("floor").id
    bodies = jnp.asarray(base.geom_bodyid)

    def varying(trees):
        result = {}
        for key in vars(trees[0]):
            values = [getattr(t, key) for t in trees]
            if isinstance(values[0], jax.Array) and any(
                not np.array_equal(values[0], x) for x in values[1:]
            ):
                result[key] = jnp.stack(values)
        return result

    fields = varying(models)
    stats = varying([m.stat for m in models])
    friction = base.geom_friction.at[:, 0].set(0.8)

    def transition(x, u, p):
        idx = p[0].astype(jnp.int32)
        model = base.replace(
            **{k: v[idx] for k, v in fields.items()},
            stat=base.stat.replace(**{k: v[idx] for k, v in stats.items()}),
            geom_friction=friction,
        )
        # _torque uses entries 2 and 3 of the CPUWorld physical parameters.
        gains = jnp.concatenate((jnp.zeros(2), p[1:]))

        def substep(_, carry):
            q, v, effort = carry
            ctrl = _torque(q, v, u, gains, jnp)
            # This teaching biped has no activation state and warm starts disabled.
            post = mjx.step(model, empty.replace(qpos=q, qvel=v, ctrl=ctrl))
            return post.qpos, post.qvel, effort + jnp.mean(ctrl**2) / REPEAT

        q, v, effort = jax.lax.fori_loop(0, REPEAT, substep, (x[:24], x[24:], jnp.zeros(())))
        # Recompute *after* integration, just like mj_fwdPosition in the native plant.
        d = mjx.collision(model, mjx.kinematics(model, empty.replace(qpos=q, qvel=v)))
        contact = d._impl.contact
        a, b = contact.geom.T
        active = (contact.dist < contact.includemargin) & ((a == floor) | (b == floor))
        counterpart = bodies[jnp.where(a == floor, b, a)]
        masks = jnp.any(active[:, None] & (counterpart[:, None] == feet[None, :]), axis=0)
        return jnp.concatenate((q, v, d.site_xpos[hand], d.xpos[feet].ravel(), masks, effort[None]))

    return jax.jit(jax.vmap(transition))


class MJXBatch:
    """Drop-in 50 Hz forward dynamics. The thread hint is only for native backends."""

    def __init__(self, n, threads=1, *, require_gpu=False):
        if (
            type(n) is not int
            or type(threads) is not int
            or not 1 <= n <= 4096
            or not 1 <= threads <= 64
        ):
            raise ValueError("Invalid worker shape")
        import jax

        self.n = n
        self.backend = jax.default_backend()
        self.device = jax.devices()[0].device_kind
        if require_gpu and self.backend != "gpu":
            raise RuntimeError(f"MJX GPU requested but JAX selected {self.backend}")
        with jax.experimental.enable_x64():
            self._step = _kernel()

    def step(self, x, u, p):
        """Accept q/v, applied targets and [mass index, kp scale, kd scale] per lane."""
        import jax

        if (
            x.shape != (self.n, 47)
            or u.shape != (self.n, 17)
            or p.shape != (self.n, 3)
            or not all(np.isfinite(a).all() for a in (x, u, p))
            or np.max(np.abs(u)) > 1
            or not np.isin(p[:, 0], np.arange(len(MASSES))).all()
        ):
            raise ValueError("Bad MJX batch")
        with jax.experimental.enable_x64():
            z = self._step(*(np.asarray(a, np.float64) for a in (x, u, p)))
            if {device.platform for device in z.devices()} != {self.backend}:
                raise RuntimeError("MJX execution deviated from selected backend")
            out = np.array(z)
        if out.dtype != np.float64 or out.shape != (self.n, 59) or not np.isfinite(out).all():
            raise FloatingPointError("Invalid MJX transition")
        return out

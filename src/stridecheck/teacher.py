"""Privileged PPO teacher for the MJX tracking task, with optional motion prior.

The actor learns a 16-D physics embedding. The critic also sees the uncompressed
privileged variables. Neither is a deployable observation for the student.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState

from .world import REWARD_KEYS


class ActorCritic(nn.Module):
    blind: bool = False
    critic_only: bool = False

    @nn.compact
    def __call__(self, obs, privileged):
        if self.blind and self.critic_only:
            raise ValueError("Choose one information mask")
        critic_input = privileged
        if self.blind or self.critic_only:
            # Preserve both branch widths and initialization, remove all physics information.
            privileged = jnp.zeros_like(privileged)
        z = nn.tanh(nn.Dense(16)(nn.elu(nn.Dense(32)(privileged))))
        actor = jnp.concatenate([obs, z], axis=-1)
        critic = jnp.concatenate([obs, critic_input if self.critic_only else privileged], axis=-1)
        for width in (128, 128):
            actor = nn.elu(nn.Dense(width)(actor))
            critic = nn.elu(nn.Dense(width)(critic))
        mean = nn.Dense(17, kernel_init=nn.initializers.orthogonal(0.01))(actor)
        log_sd = self.param("log_sd", nn.initializers.constant(-0.7), (17,))
        return mean, jnp.clip(log_sd, -4.0, 0.5), nn.Dense(1)(critic)[..., 0], z


class MotionScore(nn.Module):
    @nn.compact
    def __call__(self, pair):
        x = pair
        for _ in range(2):
            x = nn.elu(nn.Dense(128)(x))
        return nn.Dense(1)(x)[..., 0]


def _reference(path):
    """Already retargeted adjacent frames. Never join frames across episodes."""
    if path is not None:
        with np.load(path, allow_pickle=False) as file:
            frames = np.asarray(file["transitions"], dtype=np.float32)
        if frames.ndim != 3 or frames.shape[1:] != (2, 41) or len(frames) < 2:
            raise ValueError("Expected transitions of shape (N, 2, 41) with at least two pairs")
        if not np.isfinite(frames).all():
            raise ValueError("Motion reference contains non-finite values")
    else:
        # A diagnostic oscillator only. It is neither measured gait nor motion capture.
        phase = np.arange(512)[:, None] * (2 * np.pi / 512)
        omega = 2 * np.pi
        angles = phase + np.array([[0, 0.02 * omega]])
        frames = np.zeros((len(phase), 2, 41), dtype=np.float32)
        frames[..., 0] = 0.92 + 0.02 * np.sin(2 * angles)
        frames[..., 1] = 0.6
        frames[..., 3] = 0.04 * omega * np.cos(2 * angles)
        # Teaching biped order: spine, right/left arms, then right/left legs.
        for index, gain in ((10, 0.20), (11, 0.12), (14, -0.20), (15, -0.12)):
            frames[..., 7 + index] = gain * np.sin(angles)
            frames[..., 24 + index] = omega * gain * np.cos(angles)
    return frames.reshape(-1, 82)


def _logp(raw, mean, log_sd):
    # Store the pre-tanh sample. The Jacobian cancels in the PPO ratio because
    # both densities are evaluated for exactly the same transformed action.
    return -0.5 * jnp.sum(((raw - mean) * jnp.exp(-log_sd)) ** 2 + 2 * log_sd, axis=-1)


def _gae(reward, value, next_value, terminal, timeout):
    """Bootstrap a timeout from the last physical state, never the reset state."""
    delta = reward + 0.99 * jnp.where(terminal, 0.0, next_value) - value

    def add(carry, sample):
        diff, stop = sample
        adv = diff + (0.99 * 0.95) * jnp.where(stop, 0.0, carry)
        return adv, adv

    _, result = jax.lax.scan(
        add, jnp.zeros_like(delta[0]), (delta, terminal | timeout), reverse=True
    )
    return result


def _fit_motion(state, expert, generated):
    def loss(params):
        def score(pair):
            return state.apply_fn(params, pair)

        pos, neg = score(expert), score(generated)
        r1 = jnp.mean(jnp.sum(jax.vmap(jax.grad(score))(expert) ** 2, axis=-1))
        return 0.5 * (jnp.mean((pos - 1) ** 2) + jnp.mean((neg + 1) ** 2)) + 2.5 * r1

    metric, grad = jax.value_and_grad(loss)(state.params)
    return state.apply_gradients(grads=grad), metric


def _fit_policy(state, sample):
    obs, priv, raw, old_logp, advantage, target = sample

    def loss(params):
        mean, log_sd, value, _ = state.apply_fn(params, obs, priv)
        log_ratio = _logp(raw, mean, log_sd) - old_logp
        ratio = jnp.exp(log_ratio)
        surrogate = jnp.minimum(ratio * advantage, jnp.clip(ratio, 0.8, 1.2) * advantage)
        actor = -surrogate.mean()
        critic = 0.5 * jnp.mean((value - target) ** 2)
        # Gaussian base entropy up to a constant. No transformed-entropy claim.
        total = actor + 0.5 * critic - 0.001 * log_sd.sum()
        entropy = jnp.sum(log_sd + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
        return total, (
            actor,
            critic,
            jnp.mean(ratio - 1 - log_ratio),
            entropy,
            jnp.mean((ratio < 0.8) | (ratio > 1.2)),
        )

    (_, metrics), grad = jax.value_and_grad(loss, has_aux=True)(state.params)
    return state.apply_gradients(grads=grad), (*metrics, optax.global_norm(grad))


def _kernel(env, batch, horizon, prior):
    """Compile one rollout and optimisation block. Keep I/O outside JIT."""
    observe = jax.vmap(env.observe)
    step = jax.vmap(env.step)
    reset = jax.vmap(env.reset)
    size = batch * horizon
    pieces = next((i for i in (32, 16, 8, 4, 2) if size % i == 0 and size // i >= 64), 1)
    features = jax.vmap(env.features)

    @jax.jit
    def update(policy, disc, world, key):
        def advance(carry, _):
            current, key = carry
            key, action_key, reset_key = jax.random.split(key, 3)
            obs, priv = observe(current)
            mean, log_sd, value, _ = policy.apply_fn(policy.params, obs, priv)
            raw = mean + jnp.exp(log_sd) * jax.random.normal(action_key, mean.shape)
            logp = _logp(raw, mean, log_sd)
            post, task, terminal, timeout, info = step(current, jnp.tanh(raw))
            next_value = policy.apply_fn(policy.params, *observe(post))[2]
            reward = task
            pairs = None
            if prior is not None:
                pairs = jnp.concatenate([features(current), features(post)], axis=-1)
                score = disc.apply_fn(disc.params, pairs)
                reward = task + 0.15 * jnp.maximum(0.0, 1.0 - 0.25 * (score - 1.0) ** 2)
            done = terminal | timeout

            def reset_finished(states):
                fresh = reset(jax.random.split(reset_key, batch))

                def choose(old, new):
                    return jnp.where(done.reshape((batch,) + (1,) * (old.ndim - 1)), new, old)

                return jax.tree_util.tree_map(choose, states, fresh)

            following = jax.lax.cond(jnp.any(done), reset_finished, lambda x: x, post)
            return (following, key), (
                obs,
                priv,
                raw,
                logp,
                reward,
                value,
                next_value,
                terminal,
                timeout,
                pairs,
                task,
                info["velocity"],
                info["reach_error"],
                {k: info[k] for k in REWARD_KEYS if k in info},
            )

        (world, key), data = jax.lax.scan(advance, (world, key), None, length=horizon)
        (
            obs,
            priv,
            raw,
            logp,
            reward,
            val,
            nxt,
            term,
            trunc,
            pairs,
            task,
            speed,
            reach,
            contributions,
        ) = data
        adv = _gae(reward, val, nxt, term, trunc)
        target = adv + val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        samples = tuple(
            x.reshape((size,) + x.shape[2:]) for x in (obs, priv, raw, logp, adv, target)
        )

        def epoch(carry, _):
            state, rng = carry
            rng, subkey = jax.random.split(rng)
            order = jax.random.permutation(subkey, size).reshape(pieces, -1)

            def minibatch(state, indices):
                return _fit_policy(state, tuple(x[indices] for x in samples))

            state, stats = jax.lax.scan(minibatch, state, order)
            return (state, rng), stats

        (policy, key), stats = jax.lax.scan(epoch, (policy, key), None, length=4)
        actor, critic, kl, entropy, clip_fraction, grad_norm = stats
        target_variance = jnp.var(target)
        metrics = {
            "task_reward_per_step": task.mean(),
            "total_reward_per_step": reward.mean(),
            "terminations": term.sum(),
            "truncations": trunc.sum(),
            "mean_velocity": speed.mean(),
            "mean_reach_error": reach.mean(),
            "policy_loss": actor.mean(),
            "value_loss": critic.mean(),
            "approx_kl": kl.mean(),
            "entropy": entropy.mean(),
            "clip_fraction": clip_fraction.mean(),
            "grad_norm": grad_norm.mean(),
            "target_variance": target_variance,
            "residual_variance": jnp.var(target - val),
            "obs_mean": obs.mean(axis=(0, 1)),
            "obs_std": obs.std(axis=(0, 1)),
            **{f"reward_{k}": v.mean() for k, v in contributions.items()},
        }
        if prior is not None:
            # Never advance the rollout/optimiser stream solely because of the prior.
            pos_key, neg_key = jax.random.split(jax.random.fold_in(key, 7101))
            metrics["style_reward_per_step"] = (reward - task).mean()
            n = min(512, size)
            expert = prior[jax.random.randint(pos_key, (n,), 0, prior.shape[0])]
            samples = pairs.reshape(size, 82)[jax.random.randint(neg_key, (n,), 0, size)]
            disc, metrics["discriminator_loss"] = _fit_motion(disc, expert, samples)
        return policy, disc, world, key, metrics

    return update


def _atomic(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)


def _initial(model, key, *args):
    params = model.init(key, *args)
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(3e-4, eps=1e-5))
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx)


def _timings(rows, batch, horizon):
    """Never substitute a cold call for a missing steady-state observation."""
    warm = [r["update_seconds"] for r in rows if r.get("first_update_this_process") is False]
    median = float(np.median(warm)) if warm else None
    peaks = [r["gpu_peak_bytes"] for r in rows if r.get("gpu_peak_bytes") is not None]
    return dict(
        batch_size=batch,
        horizon=horizon,
        transitions_per_update=batch * horizon,
        update_1_wall_s=rows[0].get("update_seconds"),
        cold_updates=[r["update"] for r in rows if r.get("first_update_this_process")],
        steady_state_updates=len(warm),
        steady_state_median_update_s=median,
        steady_state_steps_per_sec=batch * horizon / median if median else None,
        peak_gpu_memory_mib=max(peaks) / (1024**2) if peaks else None,
        gpu_memory_scope="JAX allocator peak_bytes_in_use on the first device",
        checkpoint_save_ms=sum(r.get("checkpoint_seconds") or 0 for r in rows) * 1000,
        budgets=dict(
            env_steps=batch * horizon * len(rows), teacher_queries=0, student_grad_steps=0
        ),
    )


def _peak_bytes(device):
    if device.platform != "gpu":
        return None
    try:
        peak = (device.memory_stats() or {}).get("peak_bytes_in_use")
        return int(peak) if peak is not None else None
    except (RuntimeError, NotImplementedError):
        return None


def _diagnostics(metrics, history):
    if not all(np.isfinite(v).all() for v in metrics.values()):
        raise FloatingPointError(f"Non-finite metrics at update {len(history) + 1}")
    row = {k: np.asarray(v).tolist() for k, v in metrics.items()}
    var = row.pop("target_variance")
    residual = row.pop("residual_variance")
    row["explained_variance"] = 1 - residual / var if var > 0 else None
    first = next((r for r in history if "obs_mean" in r), row)
    for k in ("obs_mean", "obs_std"):
        row[k + "_max_abs_drift"] = float(np.max(np.abs(np.asarray(row[k]) - first[k])))
    return row


def train(
    out: Path,
    *,
    updates=2,
    batch=4,
    horizon=16,
    seed=0,
    amp=False,
    reference=None,
    resume=False,
    blind=False,
    critic_only=False,
    checkpoints=(),
    on_checkpoint=None,
    save_every=10,
) -> dict:
    """Train to an absolute target update count, optionally continuing a trusted run.

    Each checkpoint includes optimiser moments, RNG, simulator leaves, and the
    discriminator. Reuse the same code, dependencies and device for resumption.
    """
    from .world import MJXWorld

    if min(updates, batch, horizon) <= 0 or batch * horizon < 2 or seed < 0:
        raise ValueError("Check seed, batch, horizon and total updates")
    if reference is not None and not amp:
        raise ValueError("Set amp=True to use a motion reference")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "teacher.msgpack"
    working = out / "in_progress.msgpack"
    timing = out / "checkpoint.timing"
    device = jax.devices()[0]
    if (path.exists() or working.exists()) and not resume:
        raise FileExistsError(path)
    if resume and not (path.is_file() or working.is_file()):
        raise FileNotFoundError(path)
    if save_every < 1 or any(n < 1 or n > updates for n in checkpoints):
        raise ValueError("Invalid checkpoint schedule")
    prior = _reference(reference) if amp else None
    config = {
        "schema": 1,
        "batch": batch,
        "horizon": horizon,
        "seed": seed,
        "amp": amp,
        "prior": "disabled" if not amp else ("provided" if reference else "synthetic"),
        "prior_sha256": hashlib.sha256(prior.tobytes()).hexdigest() if amp else None,
    }
    if blind:
        config["blind"] = True
    if critic_only:
        config["critic_only"] = True
    if amp:
        config["style_sampler"] = "fold_in_7101"
    env = MJXWorld()
    key, pkey, dkey, reset_key = jax.random.split(jax.random.PRNGKey(seed), 4)
    policy = _initial(
        ActorCritic(blind=blind, critic_only=critic_only),
        pkey,
        jnp.zeros((1, 63)),
        jnp.zeros((1, 8)),
    )
    disc = _initial(MotionScore(), dkey, jnp.zeros((1, 82))) if amp else None
    state = jax.jit(jax.vmap(env.reset))(jax.random.split(reset_key, batch))
    leaves, tree = jax.tree_util.tree_flatten(state)
    history = []
    if resume:
        chosen, checkpoint = max(
            (
                (p, serialization.msgpack_restore(p.read_bytes()))
                for p in (path, working)
                if p.exists()
            ),
            key=lambda item: len(item[1]["history"]),
        )
        if config != checkpoint["config"]:
            raise ValueError("Checkpoint configuration mismatch")
        history = checkpoint["history"]
        # A snapshot cannot contain the elapsed time for its own atomic write.
        # Only trust the sidecar if it identifies this exact payload.
        if timing.exists():
            receipt = json.loads(timing.read_text(encoding="utf-8"))
            if hashlib.sha256(chosen.read_bytes()).hexdigest() == receipt["sha256"]:
                history[-1]["checkpoint_seconds"] = receipt["seconds"]
        if len(history) > updates:
            raise ValueError("Target update count is earlier than checkpoint")
        saved = checkpoint["world"]
        if len(saved) != len(leaves) or any(
            a.shape != b.shape or a.dtype != b.dtype for a, b in zip(saved, leaves, strict=True)
        ):
            raise ValueError("Simulator checkpoint schema mismatch")
        state = tree.unflatten([jnp.asarray(x) for x in saved])
        key = jnp.asarray(checkpoint["key"])
        policy = serialization.from_state_dict(policy, checkpoint["policy"])
        if amp:
            disc = serialization.from_state_dict(disc, checkpoint["disc"])

    step = _kernel(env, batch, horizon, jnp.asarray(prior) if amp else None)
    first_update = len(history) + 1
    for number in range(len(history) + 1, updates + 1):
        start = perf_counter()
        policy, disc, state, key, metrics = step(policy, disc, state, key)
        host = jax.device_get(metrics)
        elapsed = perf_counter() - start
        row = _diagnostics(host, history)
        row.update(
            update_seconds=elapsed,
            control_steps_per_second=batch * horizon / elapsed,
            first_update_this_process=number == first_update,
            checkpoint_seconds=0.0,
            gpu_peak_bytes=_peak_bytes(device),
        )
        history.append({"update": number, **row})
        if number % save_every == 0 or number == updates or number in checkpoints:
            snapshot = {
                "config": config,
                "history": history,
                "key": key,
                "policy": serialization.to_state_dict(policy),
                "disc": serialization.to_state_dict(disc),
                "world": jax.tree_util.tree_leaves(state),
            }
            checkpoint_start = perf_counter()
            # An interruption during a longer resumed run leaves the last
            # final checkpoint and its published manifest intact.
            dest = path if number == updates else out / "in_progress.msgpack"
            history[-1]["checkpoint_seconds"] = None
            payload = serialization.msgpack_serialize(jax.device_get(snapshot))
            _atomic(dest, payload)
            seconds = perf_counter() - checkpoint_start
            history[-1]["checkpoint_seconds"] = seconds
            _atomic(
                timing,
                json.dumps(
                    {"sha256": hashlib.sha256(payload).hexdigest(), "seconds": seconds}
                ).encode(),
            )

            if on_checkpoint is not None and number in checkpoints:
                on_checkpoint(dest, number, config, history, int(policy.step))

    if working.exists():
        if resume and len(checkpoint["history"]) == updates and not path.exists():
            _atomic(path, serialization.msgpack_serialize(checkpoint))
        elif resume and len(checkpoint["history"]) == updates:
            current = serialization.msgpack_restore(path.read_bytes())
            if len(current["history"]) < updates:
                _atomic(path, serialization.msgpack_serialize(checkpoint))
        working.unlink()
    systems = _timings(history, batch, horizon)
    report = {
        **config,
        "systems_telemetry": systems,
        "budgets": systems["budgets"],
        "device": device.device_kind,
        "backend": jax.default_backend(),
        "updates": len(history),
        "steps": batch * horizon * len(history),
        "metrics": history,
    }
    _atomic(out / "teacher.json", json.dumps(report, indent=2, allow_nan=False).encode())
    return report


def load_teacher(out: Path):
    """Return a deterministic, single-observation teacher for student labelling."""
    data = serialization.msgpack_restore((Path(out) / "teacher.msgpack").read_bytes())
    if data["config"]["schema"] != 1:
        raise ValueError("Unknown teacher format")
    params = jax.tree_util.tree_map(jnp.asarray, data["policy"]["params"])
    model = ActorCritic(
        blind=data["config"].get("blind", False),
        critic_only=data["config"].get("critic_only", False),
    )

    @jax.jit
    def infer(obs, priv):
        mean, _, _, z = model.apply(params, obs, priv)
        return jnp.tanh(mean), z

    def label(obs, priv):
        obs, priv = np.asarray(obs, np.float32), np.asarray(priv, np.float32)
        if obs.shape != (63,) or priv.shape != (8,):
            raise ValueError("Expected a single 63-D observation and 8-D physics vector")
        if not np.isfinite(obs).all() or not np.isfinite(priv).all():
            raise ValueError("Non-finite teacher input")
        action, z = infer(obs, priv)
        return np.asarray(action), np.asarray(z)

    return label

"""Phase-conditioned clipped PPO for the finite 250-tick straight tracking task."""

import hashlib
import json
import platform
import time
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from ..cli import digest, save, verify
from ..gait import _contacts
from ..motion import PLAN, plan
from ..planning import initial
from ..world import REST, TARGET
from .native import Batch


@lru_cache(maxsize=1)
def reference():
    commands = plan(Path(__file__).resolve().parents[3] / "results/development/steps")
    e = initial()
    feet = {e.model.body(side + "_foot").id: b for side, b in (("right", 1), ("left", 2))}
    jac = np.zeros((3, 23))
    ang = np.zeros_like(jac)
    projections = []
    raw = []
    for tick in range(251):
        if tick:
            _, term, trunc, info = e.step(commands[tick - 1])
            if term or trunc != (tick == 250):
                raise ValueError("Reference fell")
        mujoco.mj_jacSubtreeCom(e.model, e.data, jac, 1)
        mujoco.mj_angmomMat(e.model, e.data, ang, 1)
        speed = jac[:2] + ang[[1, 0]] * np.array([[1], [-1]]) / (
            e.model.body_subtreemass[1] * e.data.subtree_com[1, 2]
        )
        projections.append(np.hstack([jac[:2], 0.30 * speed]))
        mask, _ = _contacts(e, feet, 0)
        raw.append(
            np.r_[
                e.state.q,
                e.state.v,
                e.hand(),
                e.data.body("right_foot").xpos,
                e.data.body("left_foot").xpos,
                mask & 1,
                (mask >> 1) & 1,
            ]
        )
    e.close()
    t = np.arange(251)
    a = t * 2 * np.pi / 45
    basis = np.stack([np.ones_like(a), np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)], axis=1)
    return dict(
        commands=commands, states=np.stack(raw), basis=basis, projection=np.stack(projections)
    )


def chart(x):
    return np.concatenate([x[:, :3], 2 * x[:, 4:7], x[:, 7:47]], axis=1)


SCALE = np.array(
    [15, 24, 18, 12, 12, 6]
    + [4] * 3
    + [1] * 6
    + [4] * 8
    + [3.0, 4.0, 2.0]
    + [0.65] * 3
    + [0.08] * 17
)


def features(x, t):
    r = reference()
    d = chart(x) - chart(r["states"][t])
    err = np.column_stack([d * SCALE, 25 * np.einsum("ijk,ik->ij", r["projection"][t], d)])
    return np.clip(err, -4, 4).astype(np.float32), r["basis"][t].astype(np.float32)


def differentials():
    """Central differences in a local upright chart around the verified motion.
    One native call per tick, with 63 plus and 63 minus branches. At a motor
    limit this measures the derivative of the clipped simulator input.
    """
    ref = reference()
    cmds = ref["commands"]
    n = 126
    sim = Batch(n, 4)
    p = np.repeat(reset(np.random.default_rng(81), 1)[1], n, axis=0)
    h = np.array([0.001] * 23 + [0.01] * 23 + [0.01] * 17)
    d = np.vstack([np.diag(h), -np.diag(h)])
    matrices = []
    for t in range(250):
        x = np.repeat(ref["states"][None, t, :47], n, axis=0)
        x[:, :3] += d[:, :3]
        x[:, 4:7] += d[:, 3:6] / 2
        x[:, 3] = np.sqrt(1 - np.sum(x[:, 4:7] ** 2, axis=1))
        x[:, 7:] += d[:, 6:46]
        u = np.clip(cmds[t] + d[:, 46:], -1, 1)
        y = chart(sim.step(x, u, p))
        matrices.append(((y[:63] - y[63:]) / (2 * h[:, None])).T)
    return np.stack(matrices)


def whiten(matrices):
    # Per-phase terminal error sensitivity, whitened by the predicted variance
    # of independent actuator perturbations over the prediction interval.
    W = np.array([5, 6, 6, 7, 7, 5] + [1] * 17 + [1.4] * 3 + [0.2] * 3 + [0.06] * 17)
    nz = []
    for t in range(250):
        M = matrices[t]
        cov = M[:, 46:] @ M[:, 46:].T
        ff = []
        for dt in range(1, 41):
            j = t + dt
            if j <= 250 and dt > 1:
                edge = matrices[j - 1]
                a, b = edge[:, :46], edge[:, 46:]
                M = a @ M
                cov = a @ cov @ a.T + b @ b.T
            if dt in (4, 10, 20, 40):
                ff.append(M[:, 46:].T @ np.linalg.solve(cov + np.diag(0.02 / W**2), M[:, :46]))
        nz.append(ff)
    return np.array(nz)


@lru_cache(maxsize=1)
def tangent():
    """Open-loop sensitivities only. No fitted policy, rollout labels or Riccati recursion."""
    table = whiten(differentials())
    if table.shape != (250, 4, 17, 46) or not np.isfinite(table).all():
        raise ValueError("Invalid sensitivity table")
    table.setflags(write=False)
    return table


def basis_digest():
    h = hashlib.sha256()
    for a in [*reference().values(), tangent()]:
        h.update(np.ascontiguousarray(a, dtype="<f8"))
    return h.hexdigest()


def signals(x, t):
    """Four 17-motor features of current error, one per look-ahead time."""
    d = chart(x) - chart(reference()["states"][t])
    return np.clip(np.einsum("bkij,bj->bik", tangent()[t], d), -3, 3).astype(np.float32)


MOD = np.array([1, 0.35, 0.35, 0.2, 0.2], dtype=np.float32)


def command(t, signal, coefficients):
    # The fifth latent action selects the amplitude of the planned motor targets.
    amp = np.clip(coefficients[:, 4:5], 0, 1)
    feedback = np.einsum("bij,bj->bi", signal, coefficients[:, :4])
    return np.clip(amp * reference()["commands"][t] + feedback, -1, 1)


def policy(weights, *, clock=False):
    if weights.shape != (5, 5) or not np.isfinite(weights).all():
        raise ValueError("Invalid phase coefficients")
    coefficients = (reference()["basis"].astype(np.float32) * MOD).astype(float) @ weights
    if clock:
        coefficients[:, :4] = 0

    def act(s):
        if not 0 <= s.tick < 250:
            raise ValueError("End of trained interval")
        x = np.concatenate([s.q, s.v])[None, :]
        t = np.array([s.tick])
        return command(t, signals(x, t), coefficients[t])[0]

    return act


def uniform():
    # Equal unit-sum negative weights on the four response features, full motion.
    fixed = np.zeros((5, 5))
    fixed[0] = [-0.25, -0.25, -0.25, -0.25, 1.0]
    return policy(fixed)


def load_actor(root, update, *, clock=False):
    root = Path(root)
    folder = root / f"u{update:06d}"
    plan = json.loads((root / "plan.json").read_text())
    receipt = verify(folder)
    if (
        receipt.get("history") != [plan]
        or update not in plan["points"]
        or plan["reference"] != PLAN
        or "actor.npz" not in receipt["sha256"]
    ):
        raise ValueError("Untracked actor or changed plan")
    with np.load(folder / "actor.npz", allow_pickle=False) as saved:
        weights = saved["weights"]
        if str(saved["basis"].item()) != basis_digest() or int(saved["update"].item()) != update:
            raise ValueError("Incompatible response table or checkpoint")
    return policy(weights, clock=clock)


def _rotate_inverse(x, v):
    a = x[:, 4:7]
    c = 2 * np.cross(a, v)
    return v - x[:, 3:4] * c + np.cross(a, c)


def rewards(z, next_tick, u, previous, target):
    # Clock is advanced once. Score observations AFTER applying the interval command.
    y = reference()["states"][next_tick]
    up = 1 - 2 * (z[:, 4] ** 2 + z[:, 5] ** 2)
    local = _rotate_inverse(z, z[:, 24:27])
    reach = target - _rotate_inverse(z, z[:, 47:50] - z[:, :3])
    vel = (local[:, 0] - 0.5) ** 2 + local[:, 1] ** 2
    task = (
        1.5 * np.exp(-vel / 0.25)
        + 0.75 * np.exp(-(z[:, 29] ** 2) / 0.25)
        + 1.25 * np.exp(-np.sum(reach**2, axis=1) / 0.1)
        - 0.10 * np.mean((u - previous) ** 2, axis=1)
        - 0.08 * z[:, 58]
        - 0.5 * (1 - up)
    )
    d = z[:, :58] - y

    def sq(a, b):
        return np.sum(d[:, a:b] ** 2, axis=1)

    pose = np.exp(-180 * sq(0, 3) - 300 * sq(3, 7) - 3 * sq(7, 24))
    speed = np.exp(-5 * sq(24, 27) - 0.1 * sq(27, 30) - 0.006 * sq(30, 47))
    feet = np.exp(-120 * sq(50, 56))
    contact = 1 - 0.5 * sq(56, 58)
    combined = 0.4 * pose + 0.25 * speed + 0.25 * feet + 0.1 * contact
    return task, combined, up, np.stack([pose, speed, feet, contact, np.sqrt(vel)], axis=1)


def reset(rng, n):
    a = rng.random((n, 30))
    p = np.stack([np.floor(a[:, 0] * 3), 0.85 + 0.30 * a[:, 2], 0.85 + 0.30 * a[:, 3]], axis=1)
    target = TARGET + 0.1 * (a[:, 10:13] - 0.5)
    x = np.zeros((n, 47))
    x[:, 2] = 0.92
    x[:, 3] = 1
    x[:, 7:24] = REST + 0.04 * (a[:, 13:30] - 0.5)
    return x, p, target


def gae(rew, val, stop, bootstrap, gamma=0.98, lam=0.95):
    # No value beyond the end of this finite motion. A rollout cut still bootstraps.
    adv = np.empty_like(val)
    a = 0.0
    v = bootstrap
    for t in range(len(rew) - 1, -1, -1):
        a = rew[t] - val[t] + gamma * (~stop[t]) * (v + lam * a)
        adv[t] = a
        v = val[t]
    return adv


POINTS = (0, 20, 40, 80, 120, 160, 240, 320, 480)


def train(root, *, arm="tracking", seed=0, points=POINTS, threads=6):
    """Fit an on-policy Gaussian actor on CPU and retain deterministic replay snapshots."""
    if (
        arm not in ("task", "tracking")
        or type(seed) is not int
        or not 0 <= seed < 2**32
        or type(threads) is not int
        or not 1 <= threads <= 64
    ):
        raise ValueError("Invalid phase run")
    if (
        len(points) < 2
        or points[0] != 0
        or list(points) != sorted(set(points))
        or any(type(u) is not int for u in points)
    ):
        raise ValueError("Expected zero and increasing integer updates")
    batch, horizon, noise, lr = 64, 8, 0.27, 0.09
    mode = "phase"
    build_start = time.perf_counter()
    import torch
    from torch import nn

    root = Path(root)
    root.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config = dict(
        points=list(points),
        arm=arm,
        mode=mode,
        batch=batch,
        horizon=horizon,
        seed=seed,
        threads=threads,
        noise=noise,
        lr=lr,
        reference=PLAN,
        protocol="phase-ppo-v1",
        epochs=4,
        minibatch=256,
        gamma=0.98,
        gae=0.95,
        clip=0.2,
        platform=dict(
            python=platform.python_version(),
            mujoco=mujoco.__version__,
            numpy=np.__version__,
            torch=str(torch.__version__),
            device="cpu",
            machine=platform.machine(),
        ),
        source={
            f.name: digest(f)
            for f in [
                Path(__file__),
                Path(__file__).with_name("native.py"),
                Path(__file__).with_name("step.c"),
                *(
                    Path(__file__).parents[1] / name
                    for name in ("world.py", "body.py", "gait.py", "motion.py", "planning.py")
                ),
            ]
        },
    )
    save(root / "plan.json", config)
    n = batch
    count = batch * horizon
    simulator = Batch(batch, threads)
    x, p, target = reset(rng, n)
    tick = np.zeros(n, np.int64)
    last = np.zeros((n, 17))
    table_hash = basis_digest()
    w = nn.Parameter(torch.zeros(5, 5))
    critic = nn.Sequential(
        nn.Linear(54, 96), nn.ELU(), nn.Linear(96, 96), nn.ELU(), nn.Linear(96, 1)
    )
    actor_opt = torch.optim.Adam([w], lr=lr, eps=1e-5)
    value_opt = torch.optim.Adam(critic.parameters(), lr=0.003)
    history = []
    total_grad = 0
    start = time.perf_counter()
    setup = start - build_start

    def capture(i):
        folder = root / f"u{i:06d}"
        folder.mkdir()
        np.savez(
            folder / "actor.npz",
            weights=w.detach().numpy().astype(float) * noise,
            basis=table_hash,
            update=i,
        )
        report = dict(
            update=i,
            steps=i * count,
            optimizer_steps=total_grad,
            elapsed_s=time.perf_counter() - start,
            metrics=history,
            setup_s=setup,
            reference_steps=250,
            linearization_steps=31500,
            basis=table_hash,
        )
        save(folder / "metrics.json", report)
        save(
            folder / "manifest.json",
            dict(
                history=[config],
                sha256={f: digest(folder / f) for f in ("actor.npz", "metrics.json")},
            ),
        )

    capture(0)

    def obs():
        err, basis = features(x, tick)
        state = np.concatenate([err, basis, tick[:, None] / 250], axis=1).astype(np.float32)
        return torch.from_numpy(basis * MOD), torch.from_numpy(state)

    for i in range(1, points[-1] + 1):
        samples = []
        with torch.no_grad():
            for _ in range(horizon):
                inputs, states = obs()
                values = critic(states).squeeze(-1)
                mu = inputs @ w
                # PPO ratios are densities of the sampled 5D latent action,
                # before the deterministic map to 17 bounded motor targets.
                eps = torch.randn_like(mu)
                raw = mu + eps
                logp = -0.5 * eps.square().sum(-1)
                coefficients = noise * raw.numpy().astype(float)
                actions = command(tick, signals(x, tick), coefficients)
                z = simulator.step(x, actions, p)
                tick += 1
                task, track, up, terms = rewards(z, tick, actions, last, target)
                balance = np.exp(-0.4 * np.sum(features(z, tick)[0][:, 46:] ** 2, axis=1))
                reward = task * 0.25 + (track + 0.5 * balance if arm == "tracking" else 0.0)
                fallen = (z[:, 2] < 0.55) | (up < 0.45)
                done = fallen | (tick == 250)
                samples.append(
                    (
                        inputs,
                        states,
                        raw,
                        logp,
                        values,
                        reward.astype(np.float32),
                        done,
                        task,
                        track,
                        np.column_stack([terms, balance, np.clip(coefficients[:, 4], 0, 1)]),
                        fallen,
                        tick.copy(),
                    )
                )
                x = z[:, :47].copy()
                last = actions
                if done.any():
                    x[done], p[done], target[done] = reset(rng, done.sum())
                    last[done] = 0
                    tick[done] = 0
            bootstrap = critic(obs()[1]).squeeze(-1).numpy()
            inp, st, raw, old, values, rew, done, task, track, terms, falls, lengths = zip(
                *samples, strict=True
            )
            inp, st, raw, old = map(torch.cat, (inp, st, raw, old))
            val = torch.stack(values).numpy()
            done = np.stack(done)
            delta = gae(np.stack(rew), val, done, bootstrap)
            targets = torch.from_numpy((delta + val).reshape(-1))
            adv = torch.from_numpy(delta.reshape(-1))
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        kl = []
        for _ in range(4):
            for j in torch.randperm(count).split(256):
                logp = -0.5 * (raw[j] - inp[j] @ w).square().sum(-1)
                diff = logp - old[j]
                ratio = diff.exp()
                loss = -torch.minimum(ratio * adv[j], ratio.clamp(0.8, 1.2) * adv[j]).mean()
                actor_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w], 1.0)
                actor_opt.step()
                kl.append(float((ratio - 1 - diff).mean().detach()))
                vloss = (critic(st[j]).squeeze(-1) - targets[j]).square().mean()
                value_opt.zero_grad()
                vloss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
                value_opt.step()
                total_grad += 1
        means = np.mean(terms, axis=(0, 1))
        row = dict(
            update=i,
            task=float(np.mean(task)),
            tracking=float(np.mean(track)),
            kl=float(np.mean(kl)),
            falls=int(np.sum(falls)),
            caps=int(done.sum() - np.sum(falls)),
            mean_tick=float(np.mean(lengths)),
            weight=float(w.detach().abs().max()) * noise,
            terms=dict(
                zip(
                    ("pose", "speed", "feet", "contact", "velocity_error", "balance", "amplitude"),
                    means.tolist(),
                    strict=True,
                )
            ),
            objective=float(np.mean(rew)),
            value_loss=float(vloss.detach()),
        )
        if not np.isfinite([row["objective"], row["kl"], row["value_loss"], row["weight"]]).all():
            raise FloatingPointError("Nonfinite PPO update")
        history.append(row)
        if i == 1 or i % 10 == 0 or i in points:
            print(
                i,
                i * count,
                round(time.perf_counter() - start, 2),
                [
                    round(row[k], 4)
                    for k in ["task", "tracking", "kl", "falls", "caps", "mean_tick", "weight"]
                ],
                flush=True,
            )
        if i in points:
            capture(i)

"""Learn a finite-horizon feedback controller from perturbed expert demonstrations.

This separate full-state imitation experiment cannot be entered as a PPO teacher.
"""

from pathlib import Path
from statistics import fmean

import mujoco
import numpy as np

from .body import DT, REPEAT
from .cli import digest, save
from .gait import SEEDS, STRAIGHT, _contacts, _switches, _walking
from .motion import PLAN, plan
from .planning import initial
from .world import CPUWorld

FRESH = tuple(range(901, 921))
POINTS = (4, 16, 64)
SCALE = np.array([3, 3, 5, 5, 5, 3] + [1] * 17 + [1] * 3 + [0.2] * 3 + [0.06] * 17)


def difference(model, base, new):
    delta = np.zeros(model.nv)
    mujoco.mj_differentiatePos(model, delta, 1.0, base.q, new.q)
    return np.concatenate([delta, new.v - base.v])


def _perturb(env, state, u, delta):
    q = state.q.copy()
    mujoco.mj_integratePos(env.model, q, delta[:23], 1.0)
    env.state = state._replace(q=q, v=state.v + delta[23:46])
    env.data.qpos[:] = q
    env.data.qvel[:] = env.state.v
    env.done = False
    env.step(np.clip(u + delta[46:], -1, 1))
    return env.state


def linearize(commands):
    """Central differences through 10 native substeps, including the existing PD loop."""
    env = initial()
    rows = []
    variations = np.diag([0.001] * 23 + [0.01] * 23 + [0.01] * 17)
    state = env.state
    for u in commands:
        following = _perturb(env, state, u, np.zeros(63))
        matrix = np.stack(
            [
                difference(env.model, _perturb(env, state, u, -x), _perturb(env, state, u, x))
                for x in variations
            ]
        )
        rows.append((matrix / variations.diagonal()[:, None] / 2).T)
        state = following
    env.close()
    return np.stack(rows)


def gains(matrices):
    """Discrete time-varying LQR around the demonstrated state and command."""
    q = np.diag([20, 50, 100, 50, 50, 20] + [1] * 17 + [2] * 3 + [0.05] * 3 + [0.004] * 17)
    cost = 10 * q
    result = []
    for m in matrices[::-1]:
        a, b = m[:, :46], m[:, 46:]
        k = np.linalg.solve(np.eye(17) * 0.1 + b.T @ cost @ b, b.T @ cost @ a)
        cost = q + a.T @ cost @ (a - b @ k)
        cost = (cost + cost.T) / 2
        result.append(k)
    return np.stack(result[::-1])


def expert(commands, matrices):
    env = initial()
    path = []
    for u in commands:
        path.append(env.state)
        env.step(u)
    ks = gains(matrices)
    env.close()

    def policy(s):
        t = s.tick
        return np.clip(commands[t] - ks[t] @ difference(env.model, path[t], s), -1, 1)

    return policy


def inputs(s):
    # Local quaternion chart for upright motion, absolute pelvis translation and all velocities.
    return np.concatenate([s.q[:3], 2 * s.q[4:7], s.q[7:], s.v])


def fit(x, y):
    """Ridge regression with a separate mean per tick and Gaussian temporal pooling."""
    if x.shape != (len(x), 250, 46) or y.shape != (len(x), 250, 17) or not len(x):
        raise ValueError("Need complete matched demonstrations")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Invalid demonstration")
    center = x.mean(0)
    mean = y.mean(0)
    u = (x - center) * SCALE
    v = y - mean
    gram = np.einsum("nti,ntj->tij", u, u)
    rhs = np.einsum("nti,ntj->tij", u, v)
    ticks = np.arange(250)
    weights = np.exp(-0.5 * (ticks[:, None] - ticks[None, :]) ** 2)
    coef = np.linalg.solve(
        np.einsum("ij,jkl->ikl", weights, gram) + np.eye(46) * 1e-4,
        np.einsum("ij,jkl->ikl", weights, rhs),
    )
    return dict(center=center, mean=mean, coef=coef * SCALE[None, :, None])


def student(weights, feedback=True):
    # Only learned coefficients, simulator clock and current state enter prediction.
    center, mean, coef = [weights[k] for k in ("center", "mean", "coef")]
    if center.shape != (250, 46) or mean.shape != (250, 17) or coef.shape != (250, 46, 17):
        raise ValueError("Invalid feedback model")

    def policy(s):
        t = s.tick
        if not 0 <= t < 250:
            raise ValueError("Outside trained horizon")
        u = mean[t]
        if feedback:
            u = u + (inputs(s) - center[t]) @ coef[t]
        return np.clip(u, -1, 1)

    return policy


def roll(policy, seed, *, noise=0.0, delay=0, pulse=0, film=False):
    env = CPUWorld(seed, 0.8, delay, 250, push_scale=pulse)
    env.state = env.state._replace(cmd=np.array(STRAIGHT))
    start = {k: np.asarray(v).tolist() for k, v in env.state._asdict().items()}
    feet = {env.model.body(side + "_foot").id: b for side, b in (("right", 1), ("left", 2))}
    masks, slips, errors, reach, poses, x, y = [], [], [], [], [], [], []
    rng = np.random.default_rng(999 + seed)
    while not env.done:
        correct = policy(env.state)
        if noise:
            x.append(inputs(env.state))
            y.append(correct)
        action = np.clip(correct + noise * rng.normal(size=17), -1, 1) if noise else correct
        reward, term, trunc, info = env.step(action)
        mask, speed = _contacts(env, feet, env.model.geom("floor").id)
        if film:
            from .film import _pose

            poses.append(_pose(env, reward, mask))
        masks.append(mask)
        if speed is not None:
            slips.append(speed)
        errors.append(info["tracking_error"] ** 2)
        reach.append(info["reach_error"])
    switches = _switches(masks)
    row = dict(
        seed=seed,
        command=STRAIGHT,
        friction=0.8,
        delay_ms=delay * 20,
        pulse=pulse,
        steps=len(masks),
        terminated=term,
        truncated=trunc,
        dx_m=float(env.state.q[0]),
        dy_m=float(env.state.q[1]),
        progress_m=float(env.state.q[0]),
        tracking_rmse=float(np.sqrt(np.mean(errors))),
        mean_reach_error=fmean(reach),
        contact_fraction=len(slips) / len(masks),
        slip_m_s=fmean(slips) if slips else None,
        support_switches=len(switches),
        switch_ticks=switches,
    )
    row["walking"] = _walking(row)
    env.close()
    return row, x, y, start, poses


def run(source, output, video=False):
    commands = plan(source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    settings = dict(
        protocol="clocked-feedback-v1",
        plan=PLAN,
        train_seeds=list(range(400, 464)),
        action_noise_sd=0.02,
        prefixes=POINTS,
        train_filter="upright at 250 and RMSE below 0.33",
        linearization_steps=250 * (1 + 2 * 63),
        development=SEEDS,
        additional=FRESH,
        substeps=REPEAT,
        dt=DT,
    )
    save(output / "design.json", settings)
    teacher = expert(commands, linearize(commands))
    policies = {"tape": lambda s: commands[s.tick], "lqr": teacher}
    data_x, data_y, training = [], [], []
    for i, seed in enumerate(settings["train_seeds"], 1):
        row, x, y, _, _ = roll(teacher, seed, noise=0.02)
        row["retained"] = row["truncated"] and row["tracking_rmse"] < 0.33
        if row["retained"]:
            data_x.append(x)
            data_y.append(y)
        training.append(row)
        if i in POINTS:
            weights = fit(np.stack(data_x), np.stack(data_y))
            p = output / f"fit-{i}.npz"
            np.savez_compressed(p, **weights)
            with np.load(p, allow_pickle=False) as saved:
                policies[f"fit-{i}"] = student(saved)
                if i == POINTS[-1]:
                    policies["clock"] = student(saved, False)
            print(i, len(data_x), "retained", flush=True)
            save(output / "training.json", training)
    rows = []
    summary = {}
    for group, seeds, delay, pulse in [
        ("development", SEEDS, 0, 0),
        ("additional", FRESH, 0, 0),
        ("pulse", FRESH, 0, 1),
        ("delay", FRESH, 1, 0),
    ]:
        summary[group] = {}
        for name, policy in policies.items():
            if group in ("pulse", "delay") and name not in ("clock", "fit-64", "lqr"):
                continue
            subset = [
                dict(roll(policy, s, delay=delay, pulse=pulse)[0], group=group, policy=name)
                for s in seeds
            ]
            rows.extend(subset)
            summary[group][name] = dict(
                total=len(subset),
                walk=sum(int(r["walking"]) for r in subset),
                upright=sum(int(r["truncated"]) for r in subset),
                **{
                    k: fmean(r[k] for r in subset)
                    for k in ("steps", "progress_m", "tracking_rmse", "mean_reach_error")
                },
            )
            print(group, name, summary[group][name], flush=True)
    save(output / "episodes.json", rows)
    save(output / "summary.json", summary)
    save(
        output / "manifest.json",
        dict(
            history=[settings], sha256={p.name: digest(p) for p in output.iterdir() if p.is_file()}
        ),
    )
    if video:
        for seed in (83, 82):
            render(output, seed, output / f"film-{seed}")


def render(root, seed, output):
    from .analysis import read
    from .cli import verify
    from .film import _encode

    if seed not in SEEDS:
        raise ValueError("Film a development case")
    hashes = verify(root)["sha256"]
    rows = read(root / "episodes.json")
    clips = []
    for n in POINTS:
        name = f"fit-{n}"
        with np.load(root / f"{name}.npz", allow_pickle=False) as f:
            row, _, _, start, poses = roll(student(f), seed, film=True)
        recorded = next(
            r
            for r in rows
            if r["group"] == "development" and r["seed"] == seed and r["policy"] == name
        )
        if any(recorded[k] != v for k, v in row.items() if k != "command"):
            raise ValueError("Film differs from recorded trial")
        clips.append(
            (dict(name=f"{n} demo attempts", checkpoint=hashes[f"{name}.npz"], episode=row), poses)
        )
    return _encode(
        clips,
        output,
        seed,
        250,
        start,
        dict(protocol="clocked-feedback-v1"),
        "FULL-STATE IMITATION",
        0,
        True,
    )

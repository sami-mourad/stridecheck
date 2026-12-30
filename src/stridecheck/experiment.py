"""Matched replay on native MuJoCo. No OpenGL context needed for the film."""

from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .student import History, _session
from .teacher import load_teacher
from .world import REWARD_KEYS, CPUWorld, _rot


def _actors(out):
    label = load_teacher(out)
    sess = _session(Path(out) / "student.onnx")
    return {
        "neutral": lambda obs, priv, hist: np.zeros(17),
        "teacher": lambda obs, priv, hist: label(obs, priv)[0],
        "student": lambda obs, priv, hist: sess.run(["action"], {"history": hist[None]})[0][0],
    }


def episode(name, actor, seed, friction, delay, push_scale, horizon, frames=None):
    setup_start = perf_counter_ns()
    env = CPUWorld(seed, friction, delay, horizon, push_scale=push_scale)
    stack = History()
    values = []
    origin = env.state.q[:2].copy()
    totals = dict.fromkeys(REWARD_KEYS, 0.0)
    diagnostic = []
    setup_ns = perf_counter_ns() - setup_start
    observations_ns = actor_ns = physics_ns = 0
    try:
        for t in range(horizon):
            start = perf_counter_ns()
            obs, priv = env.observe()
            history = stack.append(obs)
            observed = perf_counter_ns()
            action = actor(obs, priv, history)
            inferred = perf_counter_ns()
            reward, term, trunc, info = env.step(action)
            stepped = perf_counter_ns()
            observations_ns += observed - start
            actor_ns += inferred - observed
            physics_ns += stepped - inferred
            values.append(
                [
                    reward,
                    info["velocity"],
                    info["reach_error"],
                    info["tracking_error"],
                    info["effort"],
                ]
            )
            for key in totals:
                totals[key] += info[key]
            diagnostic.append(
                [
                    info[k]
                    for k in (
                        "heading_cos",
                        "issued_delta",
                        "applied_delta",
                        "action_gap",
                        "in_contact",
                    )
                ]
            )
            if frames is not None:
                if t % 2 == 0:
                    frames.append(_draw(env, name, t, term))
                elif term or trunc:
                    frames[-1] = _draw(env, name, t, term)
            if term or trunc:
                break
        y = np.asarray(values)
        heading, issued, applied, gap, contact = np.mean(diagnostic, axis=0)
        dx, dy = env.state.q[:2] - origin
        if not np.isclose(sum(totals.values()), y[:, 0].sum(), atol=1e-8):
            raise ArithmeticError("Reward contributions do not sum to episode return")
        if not np.isfinite(y).all() or not np.isfinite(diagnostic).all():
            raise FloatingPointError("Non-finite episode")
        return dict(
            policy=name,
            seed=seed,
            friction=friction,
            delay=delay,
            delay_ms=20 * delay,
            push_scale=push_scale,
            steps=len(y),
            horizon=horizon,
            push_tick=int(env.state.params[6]) if push_scale else -1,
            decomposed_rewards=totals,
            mean_heading_cos=float(heading),
            mean_action_jerk=float(applied),
            mean_issued_delta=float(issued),
            mean_action_gap=float(gap),
            contact_fraction=float(contact),
            dx_m=float(dx),
            dy_m=float(dy),
            lateral_drift_ratio=float(abs(dy) / max(abs(dx), 0.05)),
            # Fixed 0.5 s window. Missing rather than a shorter substitute after an early fall.
            first_25_tracking_rmse=float(np.sqrt(np.mean(y[:25, 3] ** 2)))
            if len(y) >= 25
            else None,
            first_25_reach_m=float(y[:25, 2].mean()) if len(y) >= 25 else None,
            timing=dict(
                setup_ms=setup_ns / 1e6,
                observation_ms_per_tick=observations_ns / len(y) / 1e6,
                actor_ms_per_tick=actor_ns / len(y) / 1e6,
                env_step_ms_per_tick=physics_ns / len(y) / 1e6,
            ),
            terminated=term,
            truncated=trunc,
            survived_horizon=bool(trunc and not term),
            mean_x_velocity=float(y[:, 1].mean()),
            mean_reach_error=float(y[:, 2].mean()),
            tracking_rmse=float(np.sqrt((y[:, 3] ** 2).mean())),
            effort=float(y[:, 4].mean()),
            command=env.state.cmd.tolist(),
            chest_mass_factor=float(env.state.params[1]),
            pulse_start_tick=int(env.state.params[6]),
            pulse_ticks_observed=max(0, min(3, len(y) - int(env.state.params[6])))
            if push_scale
            else 0,
            pulse_xy_newtons=env.state.params[4:6].tolist(),
            **{"return": float(y[:, 0].sum())},
        )
    finally:
        env.close()


def probe(out, seeds, horizon):
    """Check a teacher against neutral before committing to distillation."""
    if not seeds or len(set(seeds)) != len(seeds) or horizon < 1:
        raise ValueError("Use distinct development seeds and a positive horizon")
    label = load_teacher(out)
    actors = {
        "neutral": lambda obs, priv, hist: np.zeros(17),
        "teacher": lambda obs, priv, hist: label(obs, priv)[0],
    }
    return [
        episode(name, actor, s, 0.8, 0, 0.0, horizon)
        for s in seeds
        for name, actor in actors.items()
    ]


def sweep(out, seeds, horizon, pushes):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not pushes
        or len(set(pushes)) != len(pushes)
        or horizon < 1
    ):
        raise ValueError("Use nonempty unique seeds and push scales")
    actors = _actors(out)
    return [
        episode(name, actor, s, f, d, p, horizon)
        for p in pushes
        for s in seeds
        for f in (0.4, 0.8, 1.2)
        for d in (0, 1, 2)
        for name, actor in actors.items()
    ]


def _draw(env, name, t, term):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (384, 448), "#f3f6f6")
    draw = ImageDraw.Draw(im)

    def project(x):
        return (
            round(142 + 184 * (x[0] + 0.38 * x[1] - 0.85 * env.state.q[0])),
            round(385 - 184 * (x[2] + 0.14 * x[1])),
        )

    draw.line((0, 385, 384, 385), fill="#9dafb6", width=2)
    chest = env.data.body("chest")
    x, y = project(chest.xpos + chest.xmat.reshape(3, 3) @ np.array([0, 0, 0.42]))
    draw.line([project(chest.xpos), (x, y)], fill="#2e777d", width=20)
    draw.ellipse((x - 16, y - 16, x + 16, y + 16), fill="#17374b")
    draw.line((0, 0, 0, 448), fill="#c1d3d2", width=2)
    for j in range(2, env.model.nbody):
        parent = env.model.body_parentid[j]
        a, b = project(env.data.xpos[parent]), project(env.data.xpos[j])
        draw.line(
            [a, b], fill="#0c6866" if "left" in env.model.body(j).name else "#18344b", width=10
        )
        draw.ellipse((b[0] - 5, b[1] - 5, b[0] + 5, b[1] + 5), fill="#527886")
    for side in ("left", "right"):
        a = project(env.data.body(side + "_forearm").xpos)
        b = project(env.data.site(side + "_hand").xpos)
        draw.line([a, b], fill="#14334d", width=7)
        foot = env.data.body(side + "_foot")
        draw.line(
            [
                project(foot.xpos + foot.xmat.reshape(3, 3) @ np.array([x, 0, -0.04]))
                for x in (-0.055, 0.115)
            ],
            fill="#16394c",
            width=13,
        )
    target = project(env.state.q[:3] + _rot(env.state.q, np) @ env.state.target)
    draw.ellipse(
        [target[0] - 7, target[1] - 7, target[0] + 7, target[1] + 7], outline="#cb5234", width=3
    )
    draw.text(
        (15, 14),
        name.upper() + "    /    " + f"{(t + 1) * 0.02:.2f} s",
        fill="#13344c",
        font_size=19,
    )
    draw.text(
        (15, 408),
        "FALL" if term else "Hand target in red    /    50 Hz",
        fill="#ba452d" if term else "#00655b",
        font_size=16,
    )
    return np.asarray(im)


def video(out, seed, horizon, push_scale):
    import imageio_ffmpeg

    path = Path(out) / "comparison.mp4"
    if path.exists():
        raise FileExistsError(path)
    clips = []
    for name, actor in _actors(out).items():
        frames = []
        episode(name, actor, seed, 0.8, 1, push_scale, horizon, frames)
        clips.append(frames)
    n = max(map(len, clips))
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (1152, 448),
        fps=25,
        codec="libx264",
        pix_fmt_in="rgb24",
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for i in range(n):
            writer.send(
                np.concatenate([clip[min(i, len(clip) - 1)] for clip in clips], axis=1).tobytes()
            )
    finally:
        writer.close()
    return {"video": path.name, "frames": n, "seed": seed, "friction": 0.8, "delay_ms": 20}

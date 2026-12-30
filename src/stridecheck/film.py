"""Draw matched teacher trajectories from native MuJoCo states without an OpenGL context."""

import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from flax.serialization import msgpack_restore
from PIL import Image, ImageDraw, ImageFont

from .analysis import read
from .body import DT, REPEAT
from .cli import digest, save, verify
from .gait import STRAIGHT, _contacts, _switches
from .teacher import load_teacher
from .world import CPUWorld, _rot

FPS = round(1 / (DT * REPEAT))
WIDTH, HEIGHT = 1440, 864
NAVY, TEAL, ORANGE = "#10283c", "#087c74", "#bf4a18"
INK, MUTED, PAPER = "#1c3649", "#4b6675", "#f4f8f8"
RIGHT, LEFT = (44, 91, 146), (27, 173, 153)


@dataclass
class Pose:
    segments: list
    pelvis: np.ndarray
    target: np.ndarray
    feet: tuple[bool, bool]
    reward: float


def _pose(env, reward, mask):
    """Read the refreshed site and geometry transforms after a complete control step."""
    m, d = env.model, env.data
    contact = {idx for c in d.contact if c.efc_address >= 0 for idx in c.geom}
    parts = []
    for i in range(1, m.ngeom):  # Skip the ground plane.
        radius, h = m.geom_size[i, :2]
        name = m.body(m.geom_bodyid[i]).name
        color = {"right": RIGHT, "left": LEFT}.get(name.split("_")[0], (69, 93, 116))
        if name == "chest" and h == 0:
            color = (189, 209, 221)
        if i in contact:
            color = (226, 149, 29)
        half = d.geom_xmat[i].reshape(3, 3)[:, 2] * h
        mid = d.geom_xpos[i]
        parts.append((mid - half, mid + half, radius, color))

    # Visual joint links bridge empty space between the XML's inertial shapes.
    chest = d.body("chest")
    parts.append(
        (
            d.body("pelvis").xpos.copy(),
            chest.xpos + chest.xmat.reshape(3, 3)[:, 2] * 0.42,
            0.048,
            (43, 61, 82),
        )
    )
    for side, color in (("left", LEFT), ("right", RIGHT)):
        p = d.site(side + "_hand").xpos.copy()
        parts.append((p, p, 0.043, color))
    root = env.state.q[:3].copy()
    target = root + _rot(env.state.q, np) @ env.state.target
    feet = (bool(mask & 2), bool(mask & 1))
    return Pose(parts, root, target, feet, reward)


def _trial(actor, seed, horizon, *, straight=False, delay=0):
    env = CPUWorld(seed, 0.8, delay, horizon, push_scale=0.0)
    try:
        if straight:
            env.state = env.state._replace(cmd=np.asarray(STRAIGHT))
        start = {k: np.asarray(v).tolist() for k, v in env.state._asdict().items()}
        poses, masks, slips, errors, reaches = [], [], [], [], []
        feet = {env.model.body(name + "_foot").id: bit for name, bit in (("right", 1), ("left", 2))}
        floor = env.model.geom("floor").id
        for _ in range(horizon):
            action = actor(*env.observe())
            reward, term, trunc, info = env.step(action)
            mask, slip = _contacts(env, feet, floor)
            poses.append(_pose(env, reward, mask))
            masks.append(mask)
            if slip is not None:
                slips.append(slip)
            errors.append(info["tracking_error"])
            reaches.append(info["reach_error"])
            if term or trunc:
                break
        switch_ticks = _switches(masks)
        trial = dict(
            steps=len(poses),
            terminated=term,
            truncated=trunc,
            dx_m=float(env.state.q[0] - start["q"][0]),
            dy_m=float(env.state.q[1] - start["q"][1]),
            final_height_m=float(env.state.q[2]),
            final_upright=info["upright"],
            mean_reach_error=float(np.mean(reaches)),
            tracking_rmse=float(np.sqrt(np.mean(np.square(errors)))),
            slip_m_s=float(np.mean(slips)) if slips else None,
            contact_fraction=len(slips) / len(poses),
            contact_masks=masks,
            switch_ticks=switch_ticks,
            support_switches=len(switch_ticks),
            left_contact_ticks=sum(p.feet[0] for p in poses),
            right_contact_ticks=sum(p.feet[1] for p in poses),
        )
        trial["return"] = sum(p.reward for p in poses)
        return start, trial, poses
    finally:
        env.close()


def _checkpoint(path):
    files = verify(path)["sha256"]
    if not {"teacher.json", "teacher.msgpack"} <= files.keys():
        raise ValueError("Untracked teacher files")
    report = read(path / "teacher.json")
    snapshot = msgpack_restore((path / "teacher.msgpack").read_bytes())
    config = snapshot["config"]
    updates = len(snapshot["history"])
    if (
        any(report.get(k) != v for k, v in config.items())
        or report.get("blind", False) != config.get("blind", False)
        or report["updates"] != updates
        or report["steps"] != config["batch"] * config["horizon"] * updates
    ):
        raise ValueError("Checkpoint metadata disagrees with teacher report")
    return config, dict(
        updates=updates,
        transitions=report["steps"],
        checkpoint=files["teacher.msgpack"],
        report_sha256=files["teacher.json"],
    )


def _match_probe(path, identity, seed, horizon, trial, start):
    probe = path / f"probe_{identity['updates']}.json"
    if not probe.exists():
        return False
    doc = read(probe)
    if probe.name not in verify(path)["sha256"] or doc["checkpoint"] != identity["checkpoint"]:
        raise ValueError("Probe checkpoint mismatch")
    matches = [
        r
        for r in doc["episodes"]
        if r["seed"] == seed
        and r["policy"] == "teacher"
        and r["horizon"] == horizon
        and r["friction"] == 0.8
        and r["delay"] == 0
        and r["push_scale"] == 0
    ]
    if not matches:
        return False
    if len(matches) != 1:
        raise ValueError("Duplicate matching probe episodes")
    _check_row(matches[0], trial, start)
    return True


def _check_row(row, trial, start):
    if (
        row["command"] != start["cmd"]
        or any(row[k] != trial[k] for k in ("steps", "terminated", "truncated"))
        or any(
            not np.isclose(row[k], trial[k], rtol=1e-6, atol=1e-7)
            for k in ("return", "dx_m", "dy_m", "tracking_rmse", "mean_reach_error")
        )
    ):
        raise ValueError("Replay disagrees with the recorded probe")


@lru_cache
def _font(size, bold):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def _label(d, x, y, text, size=18, fill=INK, bold=False, anchor="lm"):
    d.text((x, y), text, font=_font(size, bold), fill=fill, anchor=anchor)


def _capsule(pixels, depth, a, b, radius, color):
    """Orthographic ray intersections with a capsule, z-buffered across all body parts."""
    i, j = np.maximum(np.floor(np.minimum(a[:2], b[:2]) - radius).astype(int), 0)
    k, bottom = np.minimum(
        np.ceil(np.maximum(a[:2], b[:2]) + radius).astype(int) + 1,
        [pixels.shape[1], pixels.shape[0]],
    )
    if i >= k or j >= bottom:
        return
    y, x = np.ogrid[j:bottom, i:k]
    vx, vy, vz = b - a
    # The visible point maximises depth over spheres centred along segment a..b.
    # Maximise analytically on the infinite axis, then clamp to the end caps.
    dx, dy = x - a[0], y - a[1]
    length = np.hypot(vx, vy)
    if length > 1e-6:
        along = (dx * vx + dy * vy) / length
        across = (dx * vy - dy * vx) / length
        chord = np.sqrt(np.maximum(0, radius**2 - across**2))
        f = np.clip((along + chord * vz / np.hypot(length, vz)) / length, 0, 1)
    else:
        f = float(vz > 0)
    nx = (dx - f * vx) / radius
    ny = (dy - f * vy) / radius
    square = 1 - nx * nx - ny * ny
    nz = np.sqrt(np.maximum(0, square))
    z = a[2] + f * vz + radius * nz
    crop = depth[j:bottom, i:k]
    visible = (square >= 0) & (z > crop)
    if not visible.any():
        return
    crop[visible] = z[visible]
    diffuse = np.maximum(0, -0.44 * nx - 0.69 * ny + 0.57 * nz)
    gloss = np.maximum(0, -0.25 * nx - 0.39 * ny + 0.886 * nz) ** 22
    light = (0.49 + 0.57 * diffuse)[visible, None]
    highlight = (61 * gloss + 24 * (1 - nz) ** 3)[visible, None]
    pixels[j:bottom, i:k][visible] = np.minimum(255, light * np.asarray(color) + highlight)


@lru_cache(maxsize=3)
def _fade(width, height):
    y = np.arange(height)
    alpha = np.clip((height * 0.74 - y) / (height * 0.20), 0, 1)
    return Image.fromarray((255 * alpha).astype(np.uint8)[:, None]).resize((width, height))


@lru_cache(maxsize=3)
def _shadow(width, height):
    y, x = np.ogrid[:height, :width]
    alpha = np.exp(
        -(((x - width * 0.42) / (height * 0.158)) ** 2)
        - ((y - height * 0.86) / (height * 0.028)) ** 2
    )
    return Image.fromarray((54 * alpha).astype(np.uint8))


def _scene(pose, width, height):
    """A tracking camera with a world-fixed metric floor grid and hand target."""
    size = (width, height)
    width *= 2
    height *= 2
    # Orthogonal camera basis. Positive depth points towards the viewer.
    c, s = np.cos(0.43), np.sin(0.43)
    a, b = np.cos(0.18), np.sin(0.18)
    scale = height * 0.51
    camera = scale * np.array([[c, s, 0], [s * b, -c * b, -a], [s * a, -c * a, b]])
    center = np.r_[pose.pelvis[:2], 0.0]
    offset = np.array([width * 0.42, height * 0.86, 0]) - camera @ center

    def project(X):
        return camera @ X + offset

    background = Image.new("RGB", (width, height), PAPER)
    d = ImageDraw.Draw(background)
    cx, cy = center[:2]
    for x in range(round(cx * 4) - 20, round(cx * 4) + 21):
        d.line(
            [tuple(project([x / 4, cy + 4, 0])[:2]), tuple(project([x / 4, cy - 3, 0])[:2])],
            fill="#bdd2d6" if x % 4 == 0 else "#e1eaec",
            width=3 if x == 0 else 2,
        )
    for y in range(round(cy * 4) - 12, round(cy * 4) + 17):
        d.line(
            [tuple(project([cx - 6, y / 4, 0])[:2]), tuple(project([cx + 6, y / 4, 0])[:2])],
            fill="#c8dadd" if y % 4 == 0 else "#e1eaec",
            width=2,
        )
    # Fade the grid into the background, keeping a soft shadow below the pelvis.
    background.paste(PAPER, (0, 0, width, height), _fade(width, height))
    background.paste("#101c28", (0, 0, width, height), _shadow(width, height))
    pixels = np.array(background)
    depth = np.full((height, width), -np.inf)
    for p, q, r, color in pose.segments:
        _capsule(pixels, depth, project(p), project(q), scale * r, color)
    img = Image.fromarray(pixels)
    d = ImageDraw.Draw(img)
    x, y = project(pose.target)[:2]
    d.ellipse((x - 16, y - 16, x + 16, y + 16), outline="white", width=8)
    d.ellipse((x - 14, y - 14, x + 14, y + 14), outline=ORANGE, width=4)
    return img.resize(size, Image.Resampling.BILINEAR)


def _panel(img, left, width, identity, poses, tick, horizon):
    end = tick >= len(poses)
    t = min(tick, len(poses))
    pose = poses[t - 1]
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((left, 110, left + width, 774), radius=15, fill="white")
    x = left + 18
    if "name" in identity:
        name = identity["name"]
        size = 24
        while size > 10 and _font(size, True).getlength(name) > width - 196:
            size -= 1
        _label(d, x, 137, "POLICY", 15, MUTED, True)
        _label(d, x, 171, name, size, INK, True)
    else:
        _label(d, x, 137, "TRAINING TRANSITIONS", 15, MUTED, True)
        _label(d, x, 171, f"{identity['transitions']:,}", 32, INK, True)
    status = f"{t / FPS:.2f} s"
    tone = TEAL
    if end:
        if identity["episode"]["terminated"]:
            tone = ORANGE
            status = "FELL   " + status
        else:
            status = "CAP   " + status
    _label(d, left + width - 18, 170, status, 21, tone, True, "rm")
    img.paste(_scene(pose, width, 386), (left, 198))
    for j, (name, value) in enumerate(
        zip(("X TRAVEL", "Y TRAVEL", "HEIGHT"), pose.pelvis, strict=True)
    ):
        col = x + j * (width - 20) // 3
        _label(d, col, 609, name, 15, MUTED, True)
        _label(d, col, 637, f"{value:+.2f} m" if j < 2 else f"{value:.2f} m", 22, INK, True)
    d.line((x, 663, left + width - 18, 663), fill="#d3e1e4")
    start, span = x + 84, width - 121
    for row, label in enumerate(("L foot", "R foot")):
        y = 694 + 31 * row
        _label(d, x, y, label, 17, INK, True)
        d.rectangle((start, y - 6, start + span, y + 6), fill="#e3eaed")
        for n in range(t):
            if poses[n].feet[row]:
                d.rectangle(
                    (start + n * span // horizon, y - 6, start + (n + 1) * span // horizon, y + 6),
                    fill=(LEFT, RIGHT)[row],
                )
        marker = start + t * span // horizon
        d.line((marker, y - 9, marker, y + 9), fill=tone, width=2)
    _label(d, start, 752, "0 s", 14, MUTED)
    _label(d, start + span, 752, f"{horizon / FPS:g} s", 14, MUTED, False, "rm")


def _frame(
    group,
    seed,
    tick,
    horizon,
    command,
    page,
    pages,
    title="TEACHER REPLAY",
    delay=0,
    *,
    stress=None,
):
    img = Image.new("RGB", (WIDTH, HEIGHT), NAVY)
    d = ImageDraw.Draw(img)
    caption = "Same start, different checkpoints" if len(group) > 1 else "Checkpoint replay"
    if "name" in group[0][0]:
        caption = "Same start, different policies" if len(group) > 1 else "Policy replay"
    if title.startswith("TRAJECTORY SEARCH"):
        caption = "How far ahead was the motion planned?"
    _label(d, 32, 31, "STRIDECHECK    /    " + title.upper(), 17, "#7cd7c6", True)
    _label(
        d,
        32,
        75,
        caption,
        34,
        "white",
        True,
    )
    _label(
        d,
        WIDTH - 34,
        31,
        f"RESET {seed}      /      NATIVE MUJOCO      /      {FPS} Hz",
        17,
        "#c5d6df",
        True,
        "rm",
    )
    _label(
        d,
        WIDTH - 34,
        75,
        f"Command   {command[0]:+.2f}, {command[1]:+.2f} m/s     {command[2]:+.2f} rad/s",
        20,
        "white",
        False,
        "rm",
    )
    count = len(group)
    w = (WIDTH - 48 - 16 * (count - 1)) // count
    for j, item in enumerate(group):
        _panel(img, 24 + j * (w + 16), w, *item, tick, horizon)
    _label(
        d,
        30,
        808,
        "Colored bands show foot contact. Orange ring marks the hand target. Grid spacing is 0.25 m.",
        18,
        "#dbe6eb",
    )
    if stress is None:
        footer = f"Tracking camera   /   friction 0.8   /   {delay * 20} ms delay   /   no push   /   final pose held at episode end"
    else:
        pulse = (
            f"pulse at {stress['pulse_tick'] / FPS:.2f} s" if stress["push_scale"] else "no pulse"
        )
        hand = (
            f"{stress['load_z_n']} N at {stress['load_start_tick'] / FPS:.2f} s"
            if stress["load_z_n"]
            else "no load"
        )
        footer = f"Assigned   /   friction {stress['friction']}   /   {delay * 20} ms delay   /   {pulse}   /   {hand}   /   pose held after fall"
    _label(
        d,
        30,
        836,
        footer,
        17,
        "#acbfcd",
    )
    _label(
        d, WIDTH - 30, 820, f"{page} / {pages}     {tick / FPS:.2f} s", 23, "#85ddcb", True, "rm"
    )
    return img


def _validate(inputs, output, seed, horizon):
    if not inputs or seed not in (81, 82, 83, 84, 85, 201, 202, 203) or not 1 <= horizon <= 500:
        raise ValueError("Use at least one actor, a development seed and a 1–500 tick horizon")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    return output


def render(teachers, output, *, seed=81, horizon=250, straight=False):
    """Compare checkpoints from a single fit at one matched development start."""
    output = _validate(teachers, output, seed, horizon)
    clips = []
    config = start = None
    for directory in teachers:
        path = Path(directory)
        cfg, identity = _checkpoint(path)
        if clips and (cfg != config or clips[-1][0]["transitions"] >= identity["transitions"]):
            raise ValueError("Use matching configurations and strictly increasing checkpoints")
        label = load_teacher(path)
        state, trial, poses = _trial(
            lambda obs, priv, label=label: label(obs, priv)[0], seed, horizon, straight=straight
        )
        if clips and state != start:
            raise ValueError("Unmatched initial states")
        if identity["checkpoint"] != digest(path / "teacher.msgpack"):
            raise ValueError("Checkpoint changed during replay")
        config, start = cfg, state
        identity["episode"] = trial
        identity["matched_saved_probe"] = not straight and _match_probe(
            path, identity, seed, horizon, trial, state
        )
        clips.append((identity, poses))
    title = "BLIND PPO REPLAY" if config.get("blind") else "TEACHER REPLAY"
    return _encode(clips, output, seed, horizon, start, config, title, 0, straight)


def render_actors(
    actors, output, *, seed=81, horizon=250, straight=False, title="POLICY REPLAY", delay=0
):
    """Render (name, callable(obs,priv) -> action, sha256) triples. Use fresh actors."""
    return _actors(actors, output, seed, horizon, straight, title, delay, None, None)


def _actors(actors, output, seed, horizon, straight, title, delay, rows, config):
    output = _validate(actors, output, seed, horizon)
    if delay not in (0, 1, 2) or len(title) > 36:
        raise ValueError("Use delay 0, 1 or 2 and title up to 36 characters")
    if len({name for name, _, _ in actors}) != len(actors):
        raise ValueError("Duplicate actor names")
    clips = []
    start = None
    for name, actor, sha in actors:
        if (
            not 1 <= len(name) <= 21
            or len(sha) != 64
            or any(c not in "0123456789abcdef" for c in sha)
        ):
            raise ValueError("Specify a short actor name and its SHA-256")
        state, trial, poses = _trial(actor, seed, horizon, straight=straight, delay=delay)
        if start is not None and state != start:
            raise ValueError("Unmatched initial states")
        start = state
        if rows is not None:
            _check_row(rows[name], trial, start)
        clips.append(
            (
                dict(
                    name=name, checkpoint=sha, episode=trial, matched_saved_probe=rows is not None
                ),
                poses,
            )
        )
    return _encode(clips, output, seed, horizon, start, config, title, delay, straight)


def _encode(clips, output, seed, horizon, start, config, title, delay, straight, *, stress=None):
    output.mkdir(parents=True, exist_ok=False)
    video = output / "progression.mp4"
    # Avoid the imageio writer's pre-exec hook in a multi-threaded JAX process.
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-threads",
        "2",
        "-movflags",
        "+faststart",
        "-n",
        str(video),
    ]
    frames = 0
    pages = (len(clips) + 2) // 3
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        for page in range(1, pages + 1):
            group = clips[3 * (page - 1) : 3 * page]
            longest = max(len(poses) for _, poses in group)
            for tick in range(1, longest + 1):
                img = _frame(
                    group,
                    seed,
                    tick,
                    horizon,
                    start["cmd"],
                    page,
                    pages,
                    title,
                    delay,
                    stress=stress,
                )
                if page == 1 and tick == min(len(poses) for _, poses in group):
                    img.save(output / "preview.png")
                image = img.tobytes()
                writer.stdin.write(image)
                frames += 1
            # Explicit one-second final freeze, excluded from all episode statistics.
            for _ in range(FPS):
                writer.stdin.write(image)
                frames += 1
    if writer.returncode:
        raise subprocess.CalledProcessError(writer.returncode, command)
    n, _ = imageio_ffmpeg.count_frames_and_secs(str(video))
    if n != frames:
        raise RuntimeError("Incomplete MP4")
    report = dict(
        fps=FPS,
        frames=frames,
        checkpoints_per_page=3,
        final_hold_frames=FPS,
        seed=seed,
        horizon=horizon,
        friction=0.8 if stress is None else stress["friction"],
        delay=delay,
        delay_ms=delay * 20,
        straight=straight,
        title=title,
        push_scale=0 if stress is None else stress["push_scale"],
        **({"stress": stress} if stress is not None else {}),
        training=config,
        initial_state=start,
        checkpoints=[item[0] for item in clips],
        sha256={p.name: digest(p) for p in (video, output / "preview.png")},
    )
    save(output / "progression.json", report)
    return report


def _student_actor(path, history):
    from .distillation import _session
    from .student import History, _action

    session = _session(path, history)
    stack = History()

    def act(obs, priv):
        frames = stack.append(obs)
        prediction = session.run(["action"], {"history": frames[None, -history:]})[0][0]
        return _action(prediction)

    return act


def render_m4(
    teacher, students, output, *, policies=("teacher", "temporal", "single"), seed=201, delay_ms=0
):
    """Recreate one row per policy from the audited M4 development grid."""
    from hashlib import sha256

    from .distillation import ARMS, EXTENDED_ARMS, HORIZON, STARTS, _paired

    if seed not in STARTS or delay_ms not in (0, 20, 40):
        raise ValueError("Specify a recorded M4 development condition and policies")
    teacher, students = Path(teacher), Path(students)
    cfg, identity = _checkpoint(teacher)
    files = verify(students)["sha256"]
    if not {"report.json", "episodes.json"} <= files.keys():
        raise ValueError("Untracked M4 measurements")
    report = read(students / "report.json")
    if (
        cfg.get("blind")
        or cfg.get("critic_only")
        or report["teacher_sha256"] != identity["checkpoint"]
        or report["teacher_steps"] != identity["transitions"]
        or report["teacher_seed"] != cfg["seed"]
    ):
        raise ValueError("M4 teacher mismatch")
    trials = read(students / "episodes.json")
    arms = EXTENDED_ARMS if report["protocol"] == "M4-development-v2" else ARMS
    if set(policies) - {"neutral", "teacher", *arms} or set(report["arms"]) != set(arms):
        raise ValueError("Specify policies from the recorded M4 roster")
    _paired(trials, arms)
    rows = {r["policy"]: r for r in trials if r["seed"] == seed and r["delay_ms"] == delay_ms}
    actors = []
    for name in policies:
        if name == "teacher":
            label = load_teacher(teacher)

            def actor(obs, priv, label=label):
                return label(obs, priv)[0]

            sha = identity["checkpoint"]
        elif name == "neutral":

            def actor(obs, priv):
                return np.zeros(17)

            sha = sha256(np.zeros(17, dtype="<f8").tobytes()).hexdigest()
        else:
            fname = f"{name}.onnx"
            sha = files[fname]
            actor = _student_actor(students / fname, report["arms"][name]["history"])
        actors.append((name, actor, sha))
    source = dict(
        teacher=identity,
        student_seed=report["student_seed"],
        report_sha256=files["report.json"],
        episodes_sha256=files["episodes.json"],
    )
    return _actors(
        actors, output, seed, HORIZON, False, "M4 DEVELOPMENT", delay_ms // 20, rows, source
    )

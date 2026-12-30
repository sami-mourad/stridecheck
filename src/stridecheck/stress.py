"""M5 native development trials, including the force actually applied at each decision."""

import hashlib
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np

from .analysis import read
from .body import DT, REPEAT
from .cli import _versions, digest, save, verify
from .student import History
from .world import CPUWorld

STARTS = (201, 202, 203)
FRICTIONS = (0.4, 0.8)
DELAYS = (0, 2)
SWEEP = (0, 1, 2, 3, 4)
PUSHES = (0, 1)
LOADS = (0, -147)
ONSET = 150
HORIZON = 250
SECONDS = DT * REPEAT
BASE = ("neutral", "teacher")
STUDENTS = ("bc", "temporal", "single", "delay")
EXTRA = ("mlp", "staged", "delay_bc")
PROTOCOL = "M5-development-v2"
KEYS = ("seed", "friction", "delay_ms", "push_scale", "load_z_n")
SIGNALS = (
    "pelvis_fx_n",
    "pelvis_fy_n",
    "right_hand_fz_n",
    "tracking_error",
    "reach_error",
    "upright",
    "height",
    "reward",
    "issued_delta",
    "applied_delta",
    "action_gap",
    "x",
    "y",
)
DWELL = 10
DEADLINE = 50
TRACK = 0.30
REACH = 0.15
UPRIGHT = 0.9
EARLY = 25
RULE = {
    "seconds_per_tick": SECONDS,
    "horizon": HORIZON,
    "load_start_tick": ONSET,
    "early_ticks": EARLY,
    "recovery": {
        "dwell_ticks": DWELL,
        "deadline_ticks": DEADLINE,
        "min_upright": UPRIGHT,
        "max_tracking_m_s": TRACK,
        "max_reach_m": REACH,
    },
    "primary": "delay_minus_temporal_survival_at_40_ms",
    "minimum_survivor_gain_of_24": 3,
    "nominal_tracking_margin_m_s": 0.03,
    "nominal_reach_margin_m": 0.02,
    "nominal_survivors_required_each": 3,
    "nominal_mean_tracking_ceiling_m_s": TRACK,
    "nominal_mean_reach_ceiling_m": REACH,
}


def _hand_load(env, assigned_z):
    """Hold a world-frame wrench at the forearm COM for one 20 ms control interval."""
    body = env.model.site("right_hand").bodyid[0]
    wrench = env.data.xfrc_applied[body]
    wrench[:] = 0
    if assigned_z and env.state.tick >= ONSET:
        wrench[2] = assigned_z
        wrench[3:] = np.cross(env.hand() - env.data.xipos[body], wrench[:3])
    return bool(wrench[2])


def _recovery(in_band, onset, assigned):
    """Classify disturbance, including pre-existing instability and maintained control."""
    if not assigned:
        return "unassigned", None
    after = onset + 3
    if len(in_band) <= onset:
        return "unexposed", None
    if len(in_band) < after:
        return "partial", None
    if not np.all(in_band[onset - DWELL : onset]):
        return "outside_before", None
    for end in range(after + DWELL, min(len(in_band), after + DEADLINE) + 1):
        if np.all(in_band[end - DWELL : end]):
            if np.all(in_band[onset:end]):
                return "maintained", None
            return "recovered", end - after
    return "unrecovered", None


def _metrics(trace, params, push, load):
    """Compute all recorded endpoints from the ragged time series, excluding reset states."""
    if trace.shape != (len(trace), len(SIGNALS)) or not np.isfinite(trace).all():
        raise ValueError("Invalid trace")
    n = len(trace)
    if not 1 <= n <= HORIZON:
        raise ValueError("Invalid trial length")
    onset = int(params[6])
    t = np.arange(n)
    expected = np.zeros((n, 3))
    expected[onset : onset + 3, :2] = params[4:6]
    expected[ONSET:, 2] = load
    if not np.array_equal(trace[:, :3], expected):
        raise ValueError("Applied force differs from the assigned schedule")
    loaded = t[trace[:, 2] != 0]
    pushed = t[np.any(trace[:, :2] != 0, axis=1)]
    track, reach, upright, height, reward, issued, applied, gap, x, y = trace[:, 3:].T
    fallen = (height < 0.55) | (upright < 0.45)
    if fallen[:-1].any() or (n < HORIZON and not fallen[-1]):
        raise ValueError("Inconsistent physical ending")
    in_band = (track <= TRACK) & (reach <= REACH) & (upright >= UPRIGHT) & ~fallen
    recovery, ticks = _recovery(in_band, onset, push)
    if (not params[7] and not np.array_equal(issued, applied)) or np.any(gap[:n] < 0):
        raise ValueError("Invalid action telemetry")

    def rmse(x):
        return float(np.sqrt(np.mean(x**2)))

    return {
        "steps": n,
        "terminated": bool(fallen[-1]),
        "survived": not fallen[-1],
        "load_ticks": len(loaded),
        "push_ticks": len(pushed),
        "first_load_tick": int(loaded[0]) if len(loaded) else None,
        "first_push_tick": int(pushed[0]) if len(pushed) else None,
        "load_seconds": len(loaded) * SECONDS,
        "push_seconds": len(pushed) * SECONDS,
        "load_impulse_z_ns": float(trace[:, 2].sum() * SECONDS),
        "push_impulse_xy_ns": (trace[:, :2].sum(axis=0) * SECONDS).tolist(),
        "loaded_tracking_rmse": rmse(track[loaded]) if len(loaded) else None,
        "loaded_mean_reach_error": fmean(reach[loaded]) if len(loaded) else None,
        "recovery": recovery,
        "recovery_dwell_end_ticks_after_pulse": ticks,
        "return": float(reward.sum()),
        "tracking_rmse": rmse(track),
        "mean_reach_error": fmean(reach),
        "first_25_tracking_rmse": rmse(track[:EARLY]) if n >= EARLY else None,
        "first_25_reach_m": fmean(reach[:EARLY]) if n >= EARLY else None,
        "mean_issued_delta": fmean(issued),
        "mean_applied_delta": fmean(applied),
        "mean_action_gap": fmean(gap),
        "dx_m": float(x[-1]),
        "dy_m": float(y[-1]),
        "trace_sha256": hashlib.sha256(trace.astype("<f8", copy=False).tobytes()).hexdigest(),
    }


def _trial(policy, actor, seed, friction, delay, push, load, *, traces=None, poses=None):
    if seed not in STARTS:
        raise ValueError("Development starts only")
    env = CPUWorld(seed, friction, delay, HORIZON, push_scale=push)
    history = History()
    before = hashlib.sha256()
    samples = []
    hand = env.model.site("right_hand").bodyid[0]
    if poses is not None:
        from .film import _pose
        from .gait import _contacts

        feet = {env.model.body(side + "_foot").id: bit for side, bit in (("right", 1), ("left", 2))}
        floor = env.model.geom("floor").id
    try:
        for tick in range(HORIZON):
            obs, priv = env.observe()
            action = actor(obs, priv, history.append(obs))
            _hand_load(env, load)
            reward, term, trunc, info = env.step(action)
            force = env.data.xfrc_applied
            q = env.state.q
            samples.append(
                (
                    force[1, 0],
                    force[1, 1],
                    force[hand, 2],
                    info["tracking_error"],
                    info["reach_error"],
                    info["upright"],
                    q[2],
                    reward,
                    info["issued_delta"],
                    info["applied_delta"],
                    info["action_gap"],
                    q[0],
                    q[1],
                )
            )
            if tick < ONSET:
                before.update(q.tobytes())
                before.update(env.state.v.tobytes())
            if poses is not None:
                poses.append(_pose(env, reward, _contacts(env, feet, floor)[0]))
            if term or trunc:
                break
        trace = np.asarray(samples)
        if traces is not None:
            traces.append(trace)
        row = {
            "policy": policy,
            "seed": seed,
            "friction": friction,
            "delay_ms": 20 * delay,
            "push_scale": push,
            "load_z_n": load,
            "command": env.state.cmd.tolist(),
            "target": env.state.target.tolist(),
            "params": env.state.params.tolist(),
            "preload_sha256": before.hexdigest(),
            **_metrics(trace, env.state.params, push, load),
        }
        if term != row["terminated"] or trunc != row["survived"]:
            raise ValueError("Ending disagrees with telemetry")
        return row
    finally:
        env.close()


def _outcomes(rows):
    return {
        "n": len(rows),
        "survivors": sum(r["survived"] for r in rows),
        "survival_rate": fmean(r["survived"] for r in rows) if rows else None,
        "mean_steps": fmean(r["steps"] for r in rows) if rows else None,
    }


def summarize(rows, policies, delays=DELAYS):
    """Verify full assignments, matched load controls and actual exposure before reduction."""
    cells = list(product(policies, STARTS, FRICTIONS, delays, PUSHES))
    grid = {}
    starts = {}
    for row in rows:
        key = (
            row["policy"],
            row["seed"],
            row["friction"],
            row["delay_ms"] / 20,
            row["push_scale"],
            row["load_z_n"],
        )
        p = row["params"]
        start = (row["command"], row["target"], p)
        if starts.setdefault(key[1:-1], start) != start:
            raise ValueError("Unmatched development start")
        n = row["steps"]
        if (
            not 1 <= n <= HORIZON
            or row["terminated"] == row["survived"]
            or (row["survived"] and n != HORIZON)
            or p[7] != key[3]
            or p[0] != key[2]
            or row["load_ticks"] != (max(0, n - ONSET) if key[-1] else 0)
            or row["push_ticks"] != (min(3, max(0, n - p[6])) if key[-2] else 0)
        ):
            raise ValueError("Inconsistent assignment, ending or exposure")
        grid[key] = row
    if len(grid) != len(rows) or set(grid) != {(*cell, z) for cell in cells for z in LOADS}:
        raise ValueError("Incomplete or duplicated stress grid")
    report = {}
    for policy in policies:
        pairs = [(grid[*c, 0], grid[*c, -147]) for c in cells if c[0] == policy]
        for a, b in pairs:
            if a["preload_sha256"] != b["preload_sha256"]:
                raise ValueError("Trajectories diverged before hand load")
        assigned = [b for a, b in pairs]
        exposed = [(a, b) for a, b in pairs if b["load_ticks"]]
        pushed = [r for r in rows if r["policy"] == policy and r["push_scale"]]
        report[policy] = {
            "control": _outcomes([a for a, b in pairs]),
            "assigned_load": _outcomes(assigned),
            "received_load": _outcomes([b for a, b in exposed]),
            "matched_exposed_control": _outcomes([a for a, b in exposed]),
            "loaded_minus_control_steps": fmean(b["steps"] - a["steps"] for a, b in pairs),
            "assigned_push": _outcomes(pushed),
            "received_push": _outcomes([r for r in pushed if r["push_ticks"]]),
            "full_push_count": sum(r["push_ticks"] == 3 for r in pushed),
        }
    return report


def _student_actor(session, length):
    def actor(obs, priv, frames):
        return session.run(["action"], {"history": frames[None, -length:]})[0][0]

    return actor


def _actors(teacher, students):
    from .film import _checkpoint
    from .teacher import load_teacher

    config, identity = _checkpoint(teacher)
    label = load_teacher(teacher)
    actors = {
        "neutral": lambda o, p, h: np.zeros(17),
        "teacher": lambda o, p, h: label(o, p)[0],
    }
    models = {
        "teacher": identity["checkpoint"],
        "neutral": hashlib.sha256(np.zeros(17, dtype="<f8").tobytes()).hexdigest(),
    }
    roster = dict(config=config, teacher=identity, models=models)
    if students:
        from .distillation import _session

        hashes = verify(students)["sha256"]
        if "report.json" not in hashes:
            raise ValueError("Untracked student report")
        report = read(students / "report.json")
        if (
            report["teacher_sha256"] != models["teacher"]
            or report["teacher_seed"] != config["seed"]
            or report["teacher_steps"] != identity["transitions"]
            or report["private_label_delay"] != 0
        ):
            raise ValueError("M4 teacher or label protocol mismatch")
        arms = report["arms"]
        if set(arms) not in (set(STUDENTS), set(STUDENTS + EXTRA)):
            raise ValueError("Missing or unrecognized M4 student")
        roster.update(
            student_seed=report["student_seed"],
            student_report=hashes["report.json"],
            student_protocol=report["protocol"],
            full=report["full"],
            budgets={arm: a["budgets"] for arm, a in arms.items()},
        )
        for arm, settings in arms.items():
            length = settings["history"]
            if length != (1 if arm in ("single", "mlp") else 16):
                raise ValueError("Student input length mismatch")
            models[arm] = hashes[f"{arm}.onnx"]
            actors[arm] = _student_actor(_session(students / f"{arm}.onnx", length), length)
    return roster, actors


def run(teacher, out, students=None, *, sweep=False):
    """Write a prospective roster first, then measurements, and the manifest last."""
    teacher, out = Path(teacher).resolve(), Path(out).resolve()
    students = Path(students).resolve() if students else None
    if out.is_relative_to(teacher) or (students and out.is_relative_to(students)):
        raise ValueError("Keep the rehearsal outside model directories")
    roster, actors = _actors(teacher, students)
    delays = SWEEP if sweep else DELAYS
    plan = dict(
        protocol=PROTOCOL,
        rule=RULE,
        roster=roster,
        delays=list(delays),
        starts=list(STARTS),
        signals=list(SIGNALS),
    )
    out.mkdir(parents=True, exist_ok=False)
    save(out / "plan.json", plan)
    source = {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    rows, traces = [], []
    for name, actor in actors.items():
        for cell in product(STARTS, FRICTIONS, delays, PUSHES, LOADS):
            row = _trial(name, actor, *cell, traces=traces)
            rows.append(dict(**row, model_sha256=roster["models"][name]))
        print(name, len(rows), "episodes complete", flush=True)
    if verify(teacher)["sha256"]["teacher.msgpack"] != roster["models"]["teacher"] or (
        students and verify(students)["sha256"]["report.json"] != roster["student_report"]
    ):
        raise ValueError("Inputs changed during evaluation")
    raw = np.concatenate(traces)
    report = inspect_run(plan, rows, raw)
    np.savez_compressed(out / "traces.npz", samples=raw)
    save(out / "episodes.json", rows)
    save(out / "report.json", report)
    save(
        out / "manifest.json",
        {
            "history": [dict(versions=_versions(), models=roster["models"], source=source)],
            "sha256": {name: digest(out / name) for name in FILES},
        },
    )
    verify(out)
    return report


FILES = ("plan.json", "traces.npz", "episodes.json", "report.json")


def inspect_run(plan, rows, raw):
    """Reject a dropped level, changed roster, cross-policy mixup or inconsistent trace."""
    from .stress_analysis import analyze
    from .world import _draw

    roster = plan["roster"]
    models = roster["models"]
    delays = tuple(plan["delays"])
    if (
        plan["protocol"] != PROTOCOL
        or plan["rule"] != RULE
        or delays not in (DELAYS, SWEEP)
        or plan["signals"] != list(SIGNALS)
        or plan["starts"] != list(STARTS)
        or set(models) not in (set(BASE), set(BASE + STUDENTS), set(BASE + STUDENTS + EXTRA))
        or roster["teacher"]["checkpoint"] != models["teacher"]
        or any(len(d) != 64 for d in models.values())
    ):
        raise ValueError("Invalid development protocol or roster")
    if "delay" in models:
        rows_per_arm = (10 if roster["full"] else 1) * 384
        budget = dict(
            teacher_queries=rows_per_arm,
            env_steps=rows_per_arm,
            student_grad_steps=rows_per_arm * 10 // 128,
            row_presentations=rows_per_arm * 10,
        )
        if roster["budgets"] != {k: budget for k in models if k not in BASE}:
            raise ValueError("Unmatched M4 optimizers or label budget")
    summarize(rows, models, delays)
    cursor = 0
    neutral = {}
    for r in rows:
        n = r["steps"]
        p, cmd, target, _ = _draw(np.random.default_rng(r["seed"]).random(30), np)
        p[0], p[7] = r["friction"], r["delay_ms"] // 20
        p[4:6] *= r["push_scale"]
        if (
            r["model_sha256"] != models[r["policy"]]
            or p.tolist() != r["params"]
            or cmd.tolist() != r["command"]
            or target.tolist() != r["target"]
        ):
            raise ValueError("Start or model identity mismatch")
        measured = _metrics(raw[cursor : cursor + n], p, r["push_scale"], r["load_z_n"])
        if any(r[k] != v for k, v in measured.items()):
            raise ValueError("Saved endpoints differ from trace")
        if r["policy"] == "neutral":
            key = tuple(r[k] for k in KEYS if k != "delay_ms")
            if neutral.setdefault(key, r["trace_sha256"]) != r["trace_sha256"]:
                raise ValueError("Neutral trajectory changed under delay")
        cursor += n
    if len(raw) != cursor:
        raise ValueError("Unexpected trace length")
    core = [r for r in rows if r["delay_ms"] in (0, 40)]
    return dict(
        protocol=PROTOCOL,
        models=models,
        horizon=HORIZON,
        load_start_tick=ONSET,
        policies=summarize(core, models),
        **analyze(rows, models, delays),
    )


def audited(path):
    path = Path(path)
    manifest = verify(path)
    if set(manifest["sha256"]) != set(FILES):
        raise ValueError("Incomplete M5 manifest")
    plan, rows = read(path / "plan.json"), read(path / "episodes.json")
    with np.load(path / "traces.npz", allow_pickle=False) as archive:
        report = inspect_run(plan, rows, archive["samples"])
    if report != read(path / "report.json") or manifest["history"][0]["models"] != report["models"]:
        raise ValueError("Stale M5 report or manifest")
    return plan, rows, report

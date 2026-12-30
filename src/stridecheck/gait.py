"""Matched development probes for M2. Do not use these starts for final testing."""

from itertools import groupby
from math import cos, pi, sin, sqrt
from pathlib import Path
from statistics import fmean, median

import mujoco
import numpy as np

from .analysis import read
from .body import DT, REPEAT
from .cli import digest, verify
from .world import CPUWorld

PROTOCOL = "development-gait-v1"
SEEDS = (81, 82, 83, 84, 85)
POLICIES = ("neutral", "cpg", "teacher")
HORIZON = 250
INTERVAL = DT * REPEAT
STRAIGHT = (0.5, 0.0, 0.0)
METRICS = (
    "steps",
    "return",
    "tracking_rmse",
    "mean_reach_error",
    "mean_heading_cos",
    "yaw_rate_rmse",
    "dx_m",
    "dy_m",
    "progress_m",
    "support_switches",
    "contact_fraction",
)


def cpg(tick):
    """One cycle/s per leg. Offsets are radians before converting to normalized commands."""
    phase = 2 * pi * tick * INTERVAL
    ramp = min(1.0, tick * INTERVAL / 0.5)
    offsets = np.zeros(17)
    for hip, angle in ((10, phase), (14, phase + pi)):
        knee = 0.24 * max(0.0, sin(angle)) ** 2
        pitch = 0.12 * cos(angle) - 0.5 * knee
        offsets[hip : hip + 3] = (pitch, knee, -pitch - knee)
    return ramp * offsets / 0.38


def _contacts(env, feet, floor):
    """Contact bitmask and mean tangential point speed at the sampled post-state."""
    mask = 0
    speeds = []
    jac = np.empty((3, env.model.nv))
    for contact in env.data.contact:
        a, b = contact.geom
        if floor not in (a, b) or contact.efc_address < 0:
            continue
        body = env.model.geom_bodyid[b if a == floor else a]
        if body not in feet:
            continue
        mask |= feet[body]
        mujoco.mj_jac(env.model, env.data, jac, None, contact.pos, body)
        speeds.append(float(np.linalg.norm(jac[:2] @ env.data.qvel)))
    return mask, fmean(speeds) if speeds else None


def _switches(masks):
    """Return post-tick numbers of switches between sustained single-foot contacts."""
    start = 1
    previous = None
    changes = []
    for mask, group in groupby(masks):
        duration = sum(1 for _ in group)
        if mask in (1, 2) and duration >= 3:
            if previous is not None and previous != mask:
                changes.append(start)
            previous = mask
        start += duration
    return changes


def _walking(row):
    """Conservative kinematic screen. One passing film cannot qualify a policy."""
    return (
        row["truncated"]
        and row["support_switches"] >= 4
        and row["switch_ticks"][0] <= 125 < row["switch_ticks"][-1]
        and row["progress_m"] >= 0.5 * row["command"][0] * HORIZON * INTERVAL
        and row["contact_fraction"] >= 0.90
        and row["slip_m_s"] is not None
        and row["slip_m_s"] <= 0.15
        and row["tracking_rmse"] <= 0.30
    )


def _episode(condition, seed, policy, label):
    env = CPUWorld(seed, friction=0.8, delay=0, horizon=HORIZON, push_scale=0)
    try:
        if condition == "straight":
            env.state = env.state._replace(cmd=np.array(STRAIGHT))
        command = env.state.cmd
        feet = {env.model.body(name + "_foot").id: bit for name, bit in (("right", 1), ("left", 2))}
        floor = env.model.geom("floor").id
        origin = env.state.q[:2].copy()
        previous = origin
        scores, slips, masks = [], [], []
        progress = 0.0
        for tick in range(HORIZON):
            obs, priv = env.observe()
            if policy == "neutral":
                action = np.zeros(17)
            elif policy == "cpg":
                action = cpg(tick)
            elif policy == "teacher":
                action = label(obs, priv)[0]
            else:
                raise ValueError("Unknown controller")
            reward, term, trunc, info = env.step(action)
            heading = command[2] * (tick + 0.5) * INTERVAL
            xy = env.state.q[:2]
            progress += float((xy - previous) @ [cos(heading), sin(heading)])
            previous = xy.copy()
            mask, speed = _contacts(env, feet, floor)
            masks.append(mask)
            if speed is not None:
                slips.append(speed)
            scores.append(
                [
                    reward,
                    info["tracking_error"] ** 2,
                    info["reach_error"],
                    info["heading_cos"],
                    (env.state.v[5] - command[2]) ** 2,
                ]
            )
            if term or trunc:
                break
        y = np.asarray(scores)
        if not np.isfinite(y).all() or not np.isfinite(slips).all():
            raise FloatingPointError("Non-finite gait observation")
        switches = _switches(masks)
        dx, dy = xy - origin
        row = {
            "condition": condition,
            "seed": seed,
            "policy": policy,
            "command": command.tolist(),
            "target": env.state.target.tolist(),
            "params": env.state.params.tolist(),
            "steps": len(scores),
            "terminated": term,
            "truncated": trunc,
            "return": float(y[:, 0].sum()),
            "tracking_rmse": sqrt(y[:, 1].mean()),
            "mean_reach_error": float(y[:, 2].mean()),
            "mean_heading_cos": float(y[:, 3].mean()),
            "yaw_rate_rmse": sqrt(y[:, 4].mean()),
            "dx_m": float(dx),
            "dy_m": float(dy),
            "progress_m": progress,
            "contact_fraction": len(slips) / len(scores),
            "slip_m_s": fmean(slips) if slips else None,
            "support_switches": len(switches),
            "switch_ticks": switches,
            "contact_masks": masks,
        }
        row["walking"] = _walking(row)
        return row
    finally:
        env.close()


def _summary(rows):
    grid = {(r["seed"], r["policy"]): r for r in rows}
    if len(grid) != len(rows) or grid.keys() != {(s, p) for s in SEEDS for p in POLICIES}:
        raise ValueError("Expected one row per development seed and controller")
    for (seed, _), row in grid.items():
        reference = grid[seed, "neutral"]
        if any(row[k] != reference[k] for k in ("condition", "command", "target", "params")):
            raise ValueError(f"Unmatched start for seed {seed}")
    report = {}
    for policy in POLICIES:
        subset = [grid[s, policy] for s in SEEDS]
        slip = [r["slip_m_s"] for r in subset if r["slip_m_s"] is not None]
        report[policy] = {
            **{key: fmean(r[key] for r in subset) for key in METRICS},
            "falls": sum(r["terminated"] for r in subset),
            "walking_count": sum(r["walking"] for r in subset),
            "slip_m_s": fmean(slip) if slip else None,
            "slip_episodes": len(slip),
        }
        if policy != "teacher":
            report[f"teacher_minus_{policy}"] = {
                key: fmean(grid[s, "teacher"][key] - grid[s, policy][key] for s in SEEDS)
                for key in METRICS
            }
    return report


def _checks(nominal, straight):
    teacher = nominal["teacher"]
    checks = {
        "duration": teacher["steps"] > 220,
        "tracking": teacher["tracking_rmse"] <= 0.30,
        "reach": teacher["mean_reach_error"] <= 0.15,
        "straight_heading": straight["teacher"]["mean_heading_cos"] > 0.8,
        "straight_walking": straight["teacher"]["walking_count"] >= 4,
    }
    for control in ("neutral", "cpg"):
        delta = nominal[f"teacher_minus_{control}"]
        checks[f"longer_than_{control}"] = delta["steps"] > 0
        checks[f"tracks_better_than_{control}"] = delta["tracking_rmse"] < 0
        checks[f"reaches_better_than_{control}"] = delta["mean_reach_error"] < 0
    return checks


def evaluate(directory):
    """Probe a single trusted checkpoint. Return a JSON-ready report without writing files."""
    from flax.serialization import msgpack_restore

    from .teacher import load_teacher

    directory = Path(directory)
    if (directory / "manifest.json").exists():
        tracked = verify(directory)["sha256"]
        if not {"teacher.json", "teacher.msgpack"} <= tracked.keys():
            raise ValueError("Untracked teacher")
    info = read(directory / "teacher.json")
    checkpoint = digest(directory / "teacher.msgpack")
    data = msgpack_restore((directory / "teacher.msgpack").read_bytes())
    config = data["config"]
    if (
        any(info[k] != config[k] for k in ("batch", "horizon", "seed", "prior"))
        or info.get("blind", False) != config.get("blind", False)
        or info.get("critic_only", False) != config.get("critic_only", False)
        or info.get("prior_sha256") != config.get("prior_sha256")
        or len(data["history"]) != info["updates"]
        or info["steps"] != info["batch"] * info["horizon"] * info["updates"]
    ):
        raise ValueError("Teacher metadata differs from the checkpoint")
    training = {
        "batch": config["batch"],
        "horizon": config["horizon"],
        "updates": info["updates"],
        "prior": config["prior"],
        "blind": config.get("blind", False),
        "critic_only": config.get("critic_only", False),
        "prior_sha256": config.get("prior_sha256"),
    }
    del data
    label = load_teacher(directory)
    conditions = {}
    rows = []
    for condition in ("nominal", "straight"):
        subset = [_episode(condition, s, p, label) for s in SEEDS for p in POLICIES]
        conditions[condition] = _summary(subset)
        rows.extend(subset)
    checks = _checks(**conditions)
    return {
        "protocol": PROTOCOL,
        "training": training,
        "checkpoint": checkpoint,
        "training_seed": info["seed"],
        "steps": info["steps"],
        "horizon": HORIZON,
        "episodes": rows,
        **conditions,
        "checks": checks,
        "screen_pass": all(checks.values()),
    }


def qualify(reports):
    """Combine three trusted evaluate() outputs at the same predeclared training budget."""
    runs = {r["training_seed"]: r for r in reports}
    if len(reports) != 3 or set(runs) != {0, 1, 2} or len({r["checkpoint"] for r in reports}) != 3:
        raise ValueError("Expected three different checkpoints for training seeds 0, 1, 2")
    config = runs[0]["training"]
    block = config["batch"] * config["horizon"]
    steps = block * config["updates"]
    checks = {}
    for seed, report in sorted(runs.items()):
        if (
            report["training"] != config
            or report["steps"] != steps
            or report["protocol"] != PROTOCOL
            or report["horizon"] != HORIZON
            or len(report["episodes"]) != 2 * len(SEEDS) * len(POLICIES)
        ):
            raise ValueError("Different protocol, budget, training shape or conditions")
        for name in ("nominal", "straight"):
            rows = [r for r in report["episodes"] if r["condition"] == name]
            if _summary(rows) != report[name]:
                raise ValueError("Stale summary")
            if any(r["walking"] != _walking(r) for r in rows):
                raise ValueError("Stale walking screen")
        checks[str(seed)] = _checks(report["nominal"], report["straight"])
    design = (
        config["prior"] == "disabled"
        and not config["blind"]
        and not config.get("critic_only")
        and config["horizon"] == 24
        and any(steps - block < target <= steps for target in (2_000_000, 10_000_000, 20_000_000))
    )
    return {
        "protocol": PROTOCOL,
        "training_seeds": sorted(runs),
        "steps": steps,
        "training": config,
        "checkpoints": [runs[s]["checkpoint"] for s in sorted(runs)],
        "design_eligible": design,
        "checks_by_seed": checks,
        "qualified": design and all(all(c.values()) for c in checks.values()),
        "median_changes": {
            key: {k: median(r["nominal"][key][k] for r in reports) for k in METRICS}
            for key in ("teacher_minus_neutral", "teacher_minus_cpg")
        },
    }

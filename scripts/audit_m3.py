"""Compare access to private physics at equal rollout budgets and intervene at fixed states."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from stridecheck.analysis import read
from stridecheck.cli import digest, save, verify
from stridecheck.gait import PROTOCOL, SEEDS, _checks, _summary, _walking
from stridecheck.world import CPUWorld

NAMES = ("friction", "chest_mass", "kp", "kd", "pulse_x", "pulse_y", "delay_ticks", "height")
LEVELS = (
    (0.4, 1.2),
    (0.8, 1.2),
    (0.85, 1.15),
    (0.85, 1.15),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (0.0, 2.0),
    (0.70, 0.95),
)
ARMS = ("full", "critic-only", "blind", "amp")


def sensitivity(path):
    """Change one private input at a time while keeping the public vector exactly fixed."""
    import jax
    from flax.serialization import msgpack_restore

    from stridecheck.teacher import ActorCritic

    payload = msgpack_restore((path / "teacher.msgpack").read_bytes())
    config = payload["config"]
    params = payload["policy"]["params"]
    model = ActorCritic(
        blind=config.get("blind", False), critic_only=config.get("critic_only", False)
    )
    examples = []
    for s in SEEDS:
        world = CPUWorld(s, 0.8, 0, 250, push_scale=0)
        obs, priv = world.observe()
        world.close()
        for idx, values in enumerate(LEVELS):
            for level in values:
                p = priv.copy()
                p[idx] = level
                examples.append((obs, p))
    mu, sd, val, z = model.apply(params, *[np.stack(x) for x in zip(*examples, strict=True)])

    def gap(values):
        v = np.asarray(values).reshape(len(SEEDS), len(NAMES), 2, -1)
        return np.max(abs(v[:, :, 0] - v[:, :, 1]), axis=(0, 2))

    if np.shape(sd) != (17,) or not np.isfinite(sd).all():
        raise ValueError("Log SD must be independent of the state")
    result = {}
    for k, series in [("action", np.tanh(mu)), ("value", val), ("latent", z)]:
        d = gap(series)
        if not np.isfinite(d).all():
            raise ValueError("Nonfinite response")
        if (model.blind or (model.critic_only and k != "value")) and np.any(d):
            raise ValueError("Masked information changed the network output")
        result[k] = {name: float(x) for name, x in zip(NAMES, d, strict=True)}
    result["parameters"] = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
    result["log_sd_max_change"] = 0.0
    return result


def paired(plan, anchor, name, prior):
    if name not in ARMS:
        raise ValueError("Unknown arm")
    expected = dict(
        anchor,
        blind=name == "blind",
        critic_only=name == "critic-only",
        prior_sha256=prior if name == "amp" else None,
    )
    if plan != expected or (name == "amp" and not prior):
        raise ValueError(f"Unmatched design in {name}")


def collect(root, require_gpu=False):
    from flax.serialization import msgpack_restore

    from stridecheck.checkpoints import identity
    from stridecheck.motion import validate
    from stridecheck.parity import divergence

    report = validate(root / "prior/motion.npz")
    if (
        report["hz"],
        report["schema"],
        report["friction"],
        report["shape"],
        report["screen"]["steps"],
    ) != (50, 1, 0.8, [250, 2, 41], 250):
        raise ValueError("Wrong motion design")
    prior = report["features_sha256"]
    anchor = read(root / "full/fit/plan.json")
    if anchor["source"] != identity():
        raise ValueError("Teacher code differs from the training record")
    rows = []
    responses = {}
    baselines = {}
    for name in ARMS:
        parent = root / name
        d = parent / "fit"
        scored = root / (name + "-eval")
        plan = read(d / "plan.json")
        paired(plan, anchor, name, prior)
        parity = read(parent / "parity.json")
        computed = divergence(
            parity["qpos_error"], parity["height_error_m"], parity["first_contact_tick"]
        )
        if (
            (
                parity["ticks"],
                parity["dt_seconds"],
                parity["height_limit_m"],
                parity["position_limit"],
                parity["minimum_ticks"],
            )
            != (250, 0.02, 0.05, 1e-4, 25)
            or not computed["passed"]
            or any(parity[k] != v for k, v in computed.items())
            or len(parity["height_error_m"]) != 250
            or parity["backend"] != plan["backend"]
            or parity["device"] != plan["device"]
        ):
            raise ValueError("Backend or parity")
        if require_gpu or plan["backend"] == "gpu":
            gpu = read(parent / "gpu.json")
            if (
                plan["backend"] != "gpu"
                or gpu["backend"] != "gpu"
                or gpu["device"] != plan["device"]
            ):
                raise ValueError("Missing GPU training")
        doc = read(scored / "series.json")
        if doc["plan"] != plan:
            raise ValueError("Replayed different plan")
        for number, record in zip(plan["points"], doc["points"], strict=True):
            folder = d / f"u{number:06d}"
            receipts = verify(folder)
            teacher = read(folder / "teacher.json")
            path = scored / (folder.name + ".json")
            obs = read(path)
            payload = msgpack_restore((folder / "teacher.msgpack").read_bytes())
            if (
                any(teacher.get(k) != v for k, v in payload["config"].items())
                or int(payload["policy"]["step"]) != teacher["optimizer_steps"]
                or len(payload["history"]) != number
                or any(teacher[k] != plan[k] for k in ("batch", "horizon"))
                or any(
                    obs["training"][k] != teacher[k]
                    for k in ("batch", "horizon", "updates", "prior")
                )
                or (
                    int(payload["disc"]["step"]) != number
                    if name == "amp"
                    else payload["disc"] is not None
                )
                or any(
                    ("style_reward_per_step" in m) != (name == "amp")
                    or ("discriminator_loss" in m) != (name == "amp")
                    for m in teacher["metrics"]
                )
            ):
                raise ValueError("Checkpoint shape or optimizer state")
            if (
                receipts["history"] != [dict(plan=plan, updates=number)]
                or receipts["sha256"]["teacher.msgpack"] != obs["checkpoint"]
                or receipts["sha256"]["teacher.json"] != digest(folder / "teacher.json")
                or record
                != {
                    **{k: v for k, v in obs.items() if k != "episodes"},
                    "report_sha256": digest(path),
                }
                or obs["protocol"] != PROTOCOL
                or obs["horizon"] != 250
                or obs["training_seed"] != plan["seed"]
                or obs["steps"] != number * plan["batch"] * plan["horizon"]
                or teacher["backend"] != plan["backend"]
                or teacher["device"] != plan["device"]
                or teacher["steps"] != obs["steps"]
                or teacher["updates"] != number
                or teacher["seed"] != plan["seed"]
                or len(teacher["metrics"]) != number
                or any(
                    teacher.get(k, False) != plan[k] or obs["training"][k] != plan[k]
                    for k in ("blind", "critic_only", "prior_sha256")
                )
                or (name == "amp") != teacher["amp"]
                or len(obs["episodes"]) != 30
            ):
                raise ValueError(f"Mixed checkpoint or score {name}/{number}")
            transitions = teacher["batch"] * teacher["horizon"]
            pieces = next(
                (i for i in (32, 16, 8, 4, 2) if transitions % i == 0 and transitions // i >= 64), 1
            )
            if teacher["optimizer_steps"] != number * 4 * pieces:
                raise ValueError("Unequal policy update budgets")
            metrics = teacher["metrics"][-1]
            for condition in ("nominal", "straight"):
                trials = [r for r in obs["episodes"] if r["condition"] == condition]
                summary = _summary(trials)
                controls = [r for r in trials if r["policy"] != "teacher"]
                if (
                    summary != obs[condition]
                    or any(r["walking"] != _walking(r) for r in trials)
                    or baselines.setdefault(condition, controls) != controls
                ):
                    raise ValueError("Changed start, control or summary")
                y = summary["teacher"]
                rows.append(
                    dict(
                        arm=name,
                        update=number,
                        steps=obs["steps"],
                        condition=condition,
                        checkpoint=obs["checkpoint"],
                        gradients=teacher["optimizer_steps"],
                        discriminator_steps=number if teacher["amp"] else 0,
                        style=metrics.get("style_reward_per_step", 0.0),
                        task=metrics["task_reward_per_step"],
                        mean_ticks=y["steps"],
                        survivors=5 - y["falls"],
                        passes=y["walking_count"],
                        tracking=y["tracking_rmse"],
                        reach=y["mean_reach_error"],
                        switches=y["support_switches"],
                        progress=y["progress_m"],
                        slip=y["slip_m_s"],
                        screen=all(_checks(obs["nominal"], obs["straight"]).values()),
                    )
                )
        responses[name] = sensitivity(folder)
    return {
        "protocol": "access-v1",
        "plan": anchor,
        "motion": prior,
        "points": rows,
        "sensitivity": responses,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--require-gpu", action="store_true")
    a = p.parse_args()
    os.environ["JAX_PLATFORMS"] = "cpu"
    report = collect(a.run, a.require_gpu)
    a.output.mkdir(parents=True, exist_ok=False)
    rows = report["points"]
    with (a.output / "access.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save(a.output / "access.json", report)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    for name, label, color in zip(
        ARMS,
        ["Both", "Critic only", "Neither", "Both + motion prior"],
        ["#16467b", "#af5a1b", "#925386", "#008772"],
        strict=True,
    ):
        subset = [r for r in rows if r["arm"] == name and r["condition"] == "nominal"]
        xs = [r["steps"] for r in subset]
        for ax, key in zip(axes, ("mean_ticks", "tracking", "reach"), strict=True):
            ax.plot(xs, [r[key] for r in subset], color=color, marker="o", label=label)
            ax.set_xscale("log")
            ax.set_xticks(xs, [f"{x:,}" for x in xs], rotation=15)
            ax.minorticks_off()
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    for ax, label in zip(
        axes, ("Duration (ticks)", "Tracking RMSE (m/s)", "Reach error (m)"), strict=True
    ):
        ax.set_title(label)
        ax.set_xlabel("Cumulative transitions")
    axes[0].axhline(220, color="#505050", ls=":", lw=0.9)
    axes[0].set_ylim(0, 252)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(
        f"Who sees the physics?     /     Training seed {report['plan']['seed']}     /     Five matched nominal starts",
        fontsize=15,
    )
    fig.savefig(a.output / "access.png", dpi=155)
    print(a.output / "access.json")


if __name__ == "__main__":
    main()

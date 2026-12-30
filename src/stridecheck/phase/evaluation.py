"""Native M2 probes. Each scored reset is a repeated measure within a single fit."""

import csv
import hashlib
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import fmean

import numpy as np

from ..analysis import read
from ..cli import digest, save, verify
from ..gait import HORIZON, INTERVAL, SEEDS, STRAIGHT, _contacts, _switches, _walking, cpg
from ..motion import PLAN, plan
from ..world import CPUWorld

PROTOCOL = "phase-probe-v1"
TRANSFER = tuple(range(1001, 1021))
# FIFO ticks and scheduled external pulse multiplier, respectively.
CONDITIONS = {
    "clean": (0, 0),
    "delay20": (1, 0),
    "pulse": (0, 1),
    "both": (1, 1),
    "delay40": (2, 0),
}
CONTROLS = ("tape", "neutral", "cpg", "uniform")
POLICIES = ("ppo", "clock", *CONTROLS)


def episode(actor, seed, condition="clean", *, film=False):
    """Score one deterministic state -> normalized command policy. Stop at the first fall."""
    if seed not in (*SEEDS, *TRANSFER) or condition not in CONDITIONS:
        raise ValueError("Unknown phase reset or condition")
    if film:
        from ..film import _pose
    delay, pulse = CONDITIONS[condition]
    env = CPUWorld(seed, friction=0.8, delay=delay, horizon=HORIZON, push_scale=pulse)
    try:
        env.state = env.state._replace(cmd=np.array(STRAIGHT))
        start = {k: np.asarray(v).tolist() for k, v in env.state._asdict().items()}
        # Match the physical reset across treatments. Force and FIFO are assigned separately.
        p = env.state.params
        state = env.state
        baseline = np.concatenate(
            (state.q, state.v, state.hand, state.last, state.cmd, state.target, p[:4], p[6:7])
        )
        feet = {env.model.body(side + "_foot").id: bit for side, bit in (("right", 1), ("left", 2))}
        floor = env.model.geom("floor").id
        trace = hashlib.sha256()
        masks, slips, scores, poses = [], [], [], []
        pulse_ticks = 0
        while not env.done:
            reward, term, trunc, info = env.step(actor(env.state))
            mask, speed = _contacts(env, feet, floor)
            force = env.data.xfrc_applied[1, :2]
            pulse_ticks += int(np.any(force))
            masks.append(mask)
            if speed is not None:
                slips.append(speed)
            scores.append(
                [
                    reward,
                    info["tracking_error"] ** 2,
                    info["reach_error"],
                    info["heading_cos"],
                    info["action_gap"],
                    np.linalg.norm(force),
                ]
            )
            state = env.state
            trace.update(
                np.concatenate((state.last, env.applied, force, state.q, state.v)).astype(
                    "<f8", copy=False
                )
            )
            if film:
                poses.append(_pose(env, reward, mask))
        y = np.asarray(scores)
        if not np.isfinite(y).all() or not np.isfinite(slips).all():
            raise FloatingPointError("Non-finite native evaluation")
        switches = _switches(masks)
        dx, dy = state.q[:2] - start["q"][:2]
        row = dict(
            split="development" if seed in SEEDS else "transfer",
            seed=seed,
            condition=condition,
            start_sha256=hashlib.sha256(baseline.astype("<f8", copy=False)).hexdigest(),
            trace_sha256=trace.hexdigest(),
            command=start["cmd"],
            params=start["params"],
            friction=float(p[0]),
            delay_ms=delay * 20,
            pulse=pulse,
            pulse_start_tick=int(p[6]),
            pulse_ticks=pulse_ticks,
            impulse_ns=float(y[:, 5].sum() * INTERVAL),
            mean_action_gap=float(y[:, 4].mean()),
            steps=len(masks),
            terminated=term,
            truncated=trunc,
            tracking_rmse=sqrt(y[:, 1].mean()),
            mean_reach_error=float(y[:, 2].mean()),
            mean_heading_cos=float(y[:, 3].mean()),
            progress_m=float(dx),
            dx_m=float(dx),
            dy_m=float(dy),
            contact_fraction=len(slips) / len(masks),
            slip_m_s=fmean(slips) if slips else None,
            support_switches=len(switches),
            switch_ticks=switches,
            contact_masks=masks,
        )
        row["return"] = float(y[:, 0].sum())  # native task reward, excludes training-only bonuses
        row["walking"] = _walking(row)
        return row, start, poses
    finally:
        env.close()


def _points(config):
    points = config["points"]
    if (
        len(points) < 2
        or points[0] != 0
        or points != sorted(set(points))
        or any(type(u) is not int for u in points)
    ):
        raise ValueError("Require initialization and increasing checkpoint updates")
    return points


def _schedule(config, transfer, stress):
    points = _points(config)
    for split, seeds in (("development", SEEDS), ("transfer", TRANSFER)):
        if split == "transfer" and not (transfer or stress):
            continue
        updates = points if split == "development" else (0, points[-1])
        probes = [("ppo", u, "clean") for u in updates] + [("clock", points[-1], "clean")]
        probes += [(name, -1, "clean") for name in CONTROLS]
        if split == "transfer" and stress:
            probes += [("ppo", points[-1], cond) for cond in CONDITIONS if cond != "clean"]
        for policy, update, condition in probes:
            yield split, policy, update, condition, seeds


def _controller(fit, config, policy, update):
    """Reload the actor for this checkpoint. Each control gets its own physics rollout."""
    if policy in CONTROLS:
        if policy == "tape":
            commands = plan(Path(__file__).resolve().parents[3] / "results/development/steps")
            actor, sha = (lambda s: commands[s.tick]), PLAN
        elif policy == "uniform":
            from . import ppo

            actor, sha = ppo.uniform(), digest(ppo.__file__)
        elif policy == "cpg":
            actor, sha = (lambda s: cpg(s.tick)), digest(Path(__file__).parents[1] / "gait.py")
        else:
            actor, sha = (lambda s: np.zeros(17)), digest(__file__)
        steps = optimizer_steps = 0
    else:
        from .ppo import load_actor

        checkpoint = fit / f"u{update:06d}"
        receipt = verify(checkpoint)
        if receipt.get("history") != [config] or config["reference"] != PLAN:
            raise ValueError("Mixed training plan or reference")
        hashes = receipt["sha256"]
        if not {"metrics.json", "actor.npz"} <= hashes.keys():
            raise ValueError("Checkpoint missing actor or metrics digest")
        metrics = read(checkpoint / "metrics.json")
        steps, optimizer_steps = metrics["steps"], metrics["optimizer_steps"]
        if metrics["update"] != update or steps != config["batch"] * config["horizon"] * update:
            raise ValueError("Checkpoint step count does not match plan")
        sha = hashes["actor.npz"]
        actor = load_actor(fit, update, clock=policy == "clock")
    identity = dict(
        arm=config["arm"],
        mode=config["mode"],
        fit_seed=config["seed"],
        policy=policy,
        update=update,
        train_steps=steps,
        optimizer_steps=optimizer_steps,
        checkpoint_sha256=sha,
    )
    return actor, identity


AGGREGATES = ("steps", "progress_m", "tracking_rmse", "support_switches", "return")


def _pair(rows, baseline):
    """Compare within the same reset, retaining both directions of screen changes."""
    wins, losses = [], []
    for r, b in zip(rows, baseline, strict=True):
        if (r["seed"], r["start_sha256"]) != (b["seed"], b["start_sha256"]):
            raise ValueError("Unmatched physical reset")
        if r["walking"] != b["walking"]:
            (wins if r["walking"] else losses).append(r["seed"])
    b = baseline[0]
    return dict(
        against_policy=b["policy"],
        against_update=b["update"],
        against_condition=b["condition"],
        gained=wins,
        lost=losses,
        net_walks=len(wins) - len(losses),
        mean_delta={
            k: fmean(r[k] - b[k] for r, b in zip(rows, baseline, strict=True)) for k in AGGREGATES
        },
    )


def summarize(rows, config, *, transfer=False, stress=False):
    by_condition = defaultdict(dict)
    for r in rows:
        key = (r["split"], r["policy"], r["update"], r["condition"])
        if r["seed"] in by_condition[key]:
            raise ValueError("Duplicate episode")
        by_condition[key][r["seed"]] = r
    expected = {tuple(k): seeds for *k, seeds in _schedule(config, transfer, stress)}
    if by_condition.keys() != expected.keys() or any(
        set(by_condition[k]) != set(s) for k, s in expected.items()
    ):
        raise ValueError("Incomplete or unexpected probe grid")
    grid = {k: [by_condition[k][seed] for seed in seeds] for k, seeds in expected.items()}
    groups, pairs = [], []
    last = config["points"][-1]
    for (split, policy, u, condition), trials in grid.items():
        label = dict(
            split=split,
            policy=policy,
            update=u,
            condition=condition,
            train_steps=trials[0]["train_steps"],
        )
        walks = [r["seed"] for r in trials if r["walking"]]
        falls = [r["seed"] for r in trials if r["terminated"]]
        groups.append(
            dict(
                **label,
                n=len(trials),
                walking=len(walks),
                walking_seeds=walks,
                fall_seeds=falls,
                cap_without_walk=[r["seed"] for r in trials if r["truncated"] and not r["walking"]],
                pulse_reached=sum(r["pulse_ticks"] > 0 for r in trials),
                pulse_complete=sum(r["pulse_ticks"] == 3 for r in trials),
                mean={k: fmean(r[k] for r in trials) for k in AGGREGATES},
            )
        )
        if policy != "ppo" or u == 0:
            continue
        if condition == "clean":
            controls = [("ppo", 0)]
            if u == last:
                controls += [("clock", last), *((p, -1) for p in CONTROLS)]
        else:
            controls = [("ppo", last)]
        for name, point in controls:
            pairs.append({**label, **_pair(trials, grid[split, name, point, "clean"])})
    return dict(
        protocol=PROTOCOL,
        plan=config,
        transfer=bool(transfer or stress),
        stress=stress,
        groups=groups,
        pairs=pairs,
    )


def _plot(rows, output):
    from matplotlib.figure import Figure

    dev = [r for r in rows if r["split"] == "development" and r["policy"] == "ppo"]
    steps = sorted({r["train_steps"] for r in dev})
    fig = Figure(figsize=(8, 4.4), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1, 2])
    for seed in SEEDS:
        y = [r["steps"] for r in dev if r["seed"] == seed]
        bottom.plot(steps, y, ".-", label=str(seed), lw=1.2)
    top.plot(
        steps,
        [sum(r["walking"] for r in dev if r["train_steps"] == x) for x in steps],
        "o-",
        color="#00786a",
    )
    top.set(ylim=(-0.25, len(SEEDS) + 0.25), yticks=range(len(SEEDS) + 1), ylabel="Walking resets")
    top.set_title(
        f"PPO  /  {dev[0]['arm']}  /  {dev[0]['mode']}  /  fit {dev[0]['fit_seed']}  /  development"
    )
    bottom.set(xlabel="Training transitions", ylabel="Ticks to fall or cap", ylim=(0, HORIZON + 8))
    bottom.legend(title="Reset", ncol=len(SEEDS), loc="upper center", bbox_to_anchor=(0.5, -0.3))
    for ax in (top, bottom):
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "progression.png", dpi=145)


def score(fit, output, *, transfer=False, stress=False):
    config = read(fit / "plan.json")
    schedule = list(_schedule(config, transfer, stress))
    output.mkdir(exist_ok=False, parents=True)
    rows = []
    for split, policy, u, condition, seeds in schedule:
        actor, identity = _controller(fit, config, policy, u)
        trials = [{**identity, **episode(actor, seed, condition)[0]} for seed in seeds]
        rows.extend(trials)
        print(
            split,
            policy,
            u,
            condition,
            sum(r["walking"] for r in trials),
            "/",
            len(seeds),
            "walking",
            flush=True,
        )
    report = summarize(rows, config, transfer=transfer, stress=stress)
    save(output / "episodes.json", rows)
    save(output / "summary.json", report)
    with (output / "episodes.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[k for k, v in rows[0].items() if not isinstance(v, list)],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    _plot(rows, output)
    files = ("episodes.json", "episodes.csv", "summary.json", "progression.png")
    save(
        output / "manifest.json",
        dict(protocol=PROTOCOL, sha256={p: digest(output / p) for p in files}),
    )
    return report


def render(fit, score_dir, output, *, seed=83, condition="clean", updates=None, policies=None):
    from ..film import _encode

    receipt = verify(score_dir)
    config = read(fit / "plan.json")
    if (
        receipt.get("protocol") != PROTOCOL
        or not {"summary.json", "episodes.json"} <= receipt["sha256"].keys()
        or read(score_dir / "summary.json")["plan"] != config
    ):
        raise ValueError("Score and training plan do not match")
    rows = [
        r
        for r in read(score_dir / "episodes.json")
        if r["seed"] == seed and r["condition"] == condition
    ]
    if policies is not None:
        if updates is not None:
            raise ValueError("Choose updates or policies")
        selections = [(p, -1 if p in CONTROLS else _points(config)[-1]) for p in policies]
    else:
        if updates is None:
            updates = [r["update"] for r in rows if r["policy"] == "ppo"]
        selections = [("ppo", u) for u in updates]
    if not selections or len(set(selections)) != len(selections):
        raise ValueError("Choose distinct scored trials")
    clips = []
    start = None
    for policy, u in selections:
        saved = [r for r in rows if (r["policy"], r["update"]) == (policy, u)]
        if len(saved) != 1:
            raise ValueError("Expected exactly one saved trial")
        actor, identity = _controller(fit, config, policy, u)
        trial, reset, poses = episode(actor, seed, condition, film=True)
        row = {**identity, **trial}
        if row != saved[0] or (start is not None and start != reset):
            raise ValueError("Replay differs from recorded trial or reset")
        start = reset
        panel = dict(
            checkpoint=row["checkpoint_sha256"],
            episode=row,
            matched_saved_probe=True,
            transitions=row["train_steps"],
        )
        if policies is not None:
            panel["name"] = {"clock": "No feedback", "ppo": "PPO final"}.get(policy, policy.upper())
        clips.append((panel, poses))
    delay, pulse = CONDITIONS[condition]
    stress = (
        dict(
            friction=0.8,
            push_scale=pulse,
            pulse_tick=int(start["params"][6]),
            load_z_n=0,
            load_start_tick=150,
        )
        if pulse
        else None
    )
    return _encode(
        clips,
        output,
        seed,
        HORIZON,
        start,
        config,
        f"PPO / {config['arm']} / {config['mode']}",
        delay,
        True,
        stress=stress,
    )

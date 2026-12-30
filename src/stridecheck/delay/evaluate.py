"""Paired delay probes on native CPUWorld, independent of the training backend."""

import csv
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..analysis import read
from ..cli import digest, save, verify
from ..gait import SEEDS, STRAIGHT, _contacts, _switches, _walking
from ..phase.ppo import basis_digest
from ..world import CPUWorld
from .control import Controller
from .train import POINTS, load

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "results/delay"
PROTOCOL = "delay-screen-v1"
MATCHED = tuple(range(1001, 1021))
ADDITIONAL = tuple(range(1101, 1121))
MODES = {
    "nominal": "nominal",
    "advance": "advance",
    "unaware": "unaware",
    "muted": "calibrated",
    "previous": "unaware",
    "previous_predict": "calibrated",
}
KEY = ("split", "policy", "update", "lag", "pulse", "seed")
MEASURES = (
    "steps",
    "progress_m",
    "tracking_rmse",
    "switches",
    "slip",
    "contact",
    "reach",
    "return",
    "gap",
    "impulse_ns",
)


def schedule(cfg):
    """Keep the final comparison independent of the development progression."""
    final = cfg["points"][-1]
    for lag in range(3):
        for u in cfg["points"]:
            yield "development", "joint", u, lag, 0, SEEDS
        yield "matched", "joint", final, lag, 0, MATCHED
        yield "additional", "joint", final, lag, 0, ADDITIONAL
        if cfg["mode"] == "calibrated":
            yield "matched", "joint", final, lag, 1, MATCHED
            for policy in MODES:
                # Identity interventions at zero lag are redundant.
                if lag == 0 and policy not in ("previous", "muted"):
                    continue
                yield (
                    "matched",
                    policy,
                    -1 if policy.startswith("previous") else final,
                    lag,
                    0,
                    MATCHED,
                )


def prior(seed):
    rec = read(DATA / "previous.json")[str(seed)]
    with (ROOT / "results/phase/learning.csv").open() as f:
        expected = next(
            r for r in csv.DictReader(f) if r["fit"] == f"tracking-s{seed}" and r["update"] == "480"
        )
    if rec["basis"] != basis_digest() or expected["actor_sha256"] != rec["actor_sha256"]:
        raise ValueError("Previous motion used a different basis or checkpoint")
    return np.array(rec["weights"])


def episode(actor, seed, lag, pulse, film=False):
    """Measure issued/applied responses and independently verify the FIFO each tick."""
    if film:
        from ..film import _pose
    env = CPUWorld(seed, 0.8, lag, 250, push_scale=pulse)
    try:
        env.state = env.state._replace(cmd=np.array(STRAIGHT))
        state = env.state
        start = {k: np.asarray(v).tolist() for k, v in state._asdict().items()}
        p = state.params
        baseline = np.concatenate(
            (state.q, state.v, state.hand, state.last, state.cmd, state.target, p[:4], p[6:7])
        )
        feet = {env.model.body(side + "_foot").id: b for side, b in (("right", 1), ("left", 2))}
        trace = hashlib.sha256()
        contacts, slips, scores, poses = [], [], [], []
        history = [np.zeros(17) for _ in range(lag)]
        while not env.done:
            u = actor(env.state)
            history.append(u)
            reward, term, trunc, info = env.step(u)
            if not np.array_equal(env.applied, history[len(scores)]):
                raise ValueError("Unexpected actuator history")
            mask, speed = _contacts(env, feet, 0)
            contacts.append(mask)
            if speed is not None:
                slips.append(speed)
            force = env.data.xfrc_applied[1, :2]
            state = env.state
            scores.append(
                [
                    reward,
                    info["tracking_error"] ** 2,
                    info["reach_error"],
                    info["action_gap"],
                    np.linalg.norm(force),
                ]
            )
            trace.update(
                np.concatenate((state.last, env.applied, force, state.q, state.v)).astype(
                    "<f8", copy=False
                )
            )
            if film:
                poses.append(_pose(env, reward, mask))
        a = np.array(scores)
        switches = _switches(contacts)
        slip = float(np.mean(slips)) if slips else None
        row = dict(
            seed=seed,
            lag=lag,
            delay_ms=20 * lag,
            pulse=pulse,
            steps=len(a),
            terminated=term,
            truncated=trunc,
            start_sha256=hashlib.sha256(baseline.astype("<f8", copy=False)).hexdigest(),
            trace_sha256=trace.hexdigest(),
            pulse_ticks=int(np.count_nonzero(a[:, 4])),
            progress_m=float(state.q[0]),
            tracking_rmse=float(np.sqrt(a[:, 1].mean())),
            reach=float(a[:, 2].mean()),
            switches=len(switches),
            switch_ticks=switches,
            slip=slip,
            contact=len(slips) / len(a),
            gap=float(a[:, 3].mean()),
            impulse_ns=float(a[:, 4].sum() * 0.02),
        )
        row["return"] = float(a[:, 0].sum())
        row["walking"] = _walking(
            dict(
                **row,
                support_switches=len(switches),
                command=STRAIGHT,
                contact_fraction=row["contact"],
                slip_m_s=slip,
            )
        )
        if not all(np.isfinite(row[k]) for k in MEASURES if row[k] is not None):
            raise ValueError("Nonfinite score")
        return row, start, poses
    finally:
        env.close()


def select(cfg, weights, policy, u, lag):
    mode = cfg["mode"] if policy == "joint" else MODES[policy]
    return Controller(weights[u], lag, mode, mute=policy == "muted")


def _probe(task):
    cfg, weights, (split, policy, u, lag, pulse, seeds) = task
    actor = select(cfg, weights, policy, u, lag)
    return [
        dict(split=split, policy=policy, update=u, **episode(actor, s, lag, pulse)[0])
        for s in seeds
    ]


def index(rows, cfg):
    todo = {
        (split, policy, u, d, p, s)
        for split, policy, u, d, p, seeds in schedule(cfg)
        for s in seeds
    }
    starts = {}
    by = {}
    for r in rows:
        k = tuple(r[name] for name in KEY)
        if k not in todo or starts.setdefault(k[-1], r["start_sha256"]) != r["start_sha256"]:
            raise ValueError("Unmatched reset, duplicate or unexpected probe")
        todo.remove(k)
        if (
            r["steps"] > 250
            or r["delay_ms"] != 20 * r["lag"]
            or r["terminated"] == r["truncated"]
            or (r["truncated"] and r["steps"] != 250)
        ):
            raise ValueError("Inconsistent treatment or termination")
        if (
            _walking(
                dict(
                    **r,
                    support_switches=r["switches"],
                    command=STRAIGHT,
                    contact_fraction=r["contact"],
                    slip_m_s=r["slip"],
                )
            )
            != r["walking"]
        ):
            raise ValueError("Inconsistent walking label")
        by[k] = r
    if todo:
        raise ValueError("Missing probe")
    return by


def summarize(rows, cfg):
    by = index(rows, cfg)
    groups = []
    final = cfg["points"][-1]
    for split, policy, u, d, p, seeds in schedule(cfg):
        test = [by[split, policy, u, d, p, s] for s in seeds]
        passed = {r["seed"] for r in test if r["walking"]}
        ref = {s for s in seeds if by[split, "joint", final, d, 0, s]["walking"]}
        groups.append(
            dict(
                split=split,
                policy=policy,
                update=u,
                delay_ms=d * 20,
                pulse=p,
                n=len(test),
                walking=len(passed),
                walk_seeds=sorted(passed),
                final_only=sorted(ref - passed),
                comparison_only=sorted(passed - ref),
                mean_ticks=float(np.mean([r["steps"] for r in test])),
                mean_rmse=float(np.mean([r["tracking_rmse"] for r in test])),
            )
        )
    return groups


def score(fit, output, workers=1):
    cfg, weights = load(fit)
    if cfg["points"] != list(POINTS) or cfg["seed"] not in (0, 1, 2) or not 1 <= workers <= 8:
        raise ValueError("Require full design, seed 0–2 and 1–8 workers")
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    if cfg["mode"] == "calibrated":
        weights[-1] = prior(cfg["seed"])
    jobs = [(cfg, weights, j) for j in schedule(cfg)]
    if workers == 1:
        rows = [r for task in jobs for r in _probe(task)]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            rows = [r for chunk in pool.map(_probe, jobs) for r in chunk]
    groups = summarize(rows, cfg)
    meta = dict(
        protocol=PROTOCOL,
        plan=cfg,
        fit_sha256=digest(Path(fit) / "manifest.json"),
        source=digest(__file__),
        previous_sha256=digest(DATA / "previous.json"),
        groups=groups,
    )
    for g in groups:
        if g["policy"] == "joint" and g["update"] == POINTS[-1]:
            print(g["split"], g["delay_ms"], g["pulse"], g["walking"], "/", g["n"])
    save(output / "summary.json", meta)
    save(output / "episodes.json", rows)
    save(
        output / "manifest.json",
        dict(
            protocol=PROTOCOL,
            sha256={k: digest(output / k) for k in ("summary.json", "episodes.json")},
        ),
    )
    return groups


def checked(folder):
    folder = Path(folder)
    receipt = verify(folder)
    meta = read(folder / "summary.json")
    rows = read(folder / "episodes.json")
    if (
        receipt["protocol"] != PROTOCOL
        or set(receipt["sha256"]) != {"summary.json", "episodes.json"}
        or meta["protocol"] != PROTOCOL
        or meta["source"] != digest(__file__)
        or meta["previous_sha256"] != digest(DATA / "previous.json")
        or summarize(rows, meta["plan"]) != meta["groups"]
    ):
        raise ValueError("Incompatible score or changed summary")
    return meta, rows

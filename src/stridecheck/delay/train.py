"""Train one phase actor from zero on either clean or mixed actuator queues."""

import platform
import time
from importlib.metadata import version
from pathlib import Path

import mujoco
import numpy as np

from ..analysis import read
from ..cli import digest, save, verify
from ..phase.native import Batch
from ..phase.ppo import (
    MOD,
    PLAN,
    basis_digest,
    command,
    features,
    gae,
    reference,
    reset,
    rewards,
    signals,
)
from .control import FORECASTS, Lanes, decision_tick

POINTS = (0, 80, 160, 240, 320, 480, 640)


PROTOCOL = "delay-ppo-v1"
CLEAN_PROTOCOL = "clean-ppo-v1"
LANES = {PROTOCOL: [16, 16, 32], CLEAN_PROTOCOL: [64, 0, 0]}


class Immediate:
    """Zero-lag actuator. All else, including the timing of the reward, stays identical."""

    def __init__(self, batch):
        self.lag = np.zeros(batch, dtype=np.int64)

    def project(self, x, tick, params):
        return x, tick

    def issue(self, actions):
        return actions

    def reset(self, done):
        # No queued commands or hidden state to clear between episodes.
        pass


def forecast_steps(lanes, mode, ticks):
    return (lanes[1] + 2 * lanes[2]) * ticks if mode in ("nominal", "calibrated") else 0


def sources(backend):
    base = Path(__file__).resolve().parents[1]
    files = [
        "world.py",
        "body.py",
        "motion.py",
        "planning.py",
        "gait.py",
        "phase/ppo.py",
        "phase/native.py",
        "phase/step.c",
        "delay/control.py",
        "delay/train.py",
    ]
    if backend == "mjx":
        files.append("delay/mjx.py")
    return {k: digest(base / k) for k in files}


def check_parity(folder, simulator):
    if folder is None:
        raise ValueError("An MJX fit requires the matching check_delay_mjx.py receipt")
    from . import mjx

    folder = Path(folder)
    m = verify(folder)
    if not {"parity.json", "trace.csv"} <= m["sha256"].keys():
        raise ValueError("Incomplete parity receipt")
    rep = read(folder / "parity.json")
    script = Path(__file__).resolve().parents[3] / "scripts/check_delay_mjx.py"
    if (
        rep["protocol"] != "phase-mjx-gate-v1"
        or rep["passed"] is not True
        or rep["anchored_steps"] != 2250
        or rep["reference"] != PLAN
        or rep["backend"] != simulator.backend
        or rep["device"] != simulator.device
        or rep["source"] != {"mjx.py": digest(mjx.__file__), script.name: digest(script)}
        or rep["versions"]
        != {k: version(k) for k in ("jax", "jaxlib", "mujoco", "mujoco-mjx", "numpy")}
        or any(not 0 <= rep["max_abs_error"][k] <= tol for k, tol in rep["limits"].items())
    ):
        raise ValueError("Missing, stale, failed or incompatible MJX gate")
    return digest(folder / "parity.json")


def train(
    root,
    *,
    mode="calibrated",
    seed=0,
    points=POINTS,
    threads=6,
    backend="native",
    gpu=False,
    parity=None,
    regime="mixed",
):
    """PyTorch PPO with native forecasts and an explicitly selected physical simulator."""
    if (
        regime not in ("mixed", "clean")
        or (regime == "clean" and mode != "calibrated")
        or mode not in FORECASTS
        or backend not in ("native", "mjx")
        or (backend == "native" and (gpu or parity is not None))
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
    arm = "tracking"
    protocol = CLEAN_PROTOCOL if regime == "clean" else PROTOCOL
    lanes = LANES[protocol]
    build_start = time.perf_counter()
    import torch
    from torch import nn

    root = Path(root)
    if root.exists():
        raise FileExistsError(root)
    if backend == "mjx":
        from .mjx import MJXBatch

        simulator = MJXBatch(batch, threads, require_gpu=gpu)
        receipt = check_parity(parity, simulator)
    else:
        simulator = Batch(batch, threads)
        receipt = None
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
        protocol=protocol,
        backend=backend,
        source=sources(backend),
        parity_sha256=receipt,
        lanes=lanes,
        delays_ms=[0, 20, 40],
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
            optimizer="cpu",
            forecast="native-cpu",
            device=getattr(simulator, "device", "cpu"),
            plant=getattr(simulator, "backend", "cpu"),
            machine=platform.machine(),
        ),
    )
    fifo = Immediate(batch) if regime == "clean" else Lanes(batch, threads, mode)
    if np.bincount(fifo.lag, minlength=3).tolist() != lanes:
        raise ValueError("Actuator lanes disagree with the protocol")
    save(root / "plan.json", config)
    n = batch
    count = batch * horizon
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
            forecast_steps=forecast_steps(lanes, mode, i * horizon),
            train_steps_by_delay=[i * horizon * v for v in lanes],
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
        return torch.from_numpy(
            reference()["basis"][decision_tick(tick, fifo.lag, mode)].astype(np.float32) * MOD
        ), torch.from_numpy(state)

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
                future, lead = fifo.project(x, tick, p)
                actions = command(lead, signals(future, lead), coefficients)
                # The real plant consumes the oldest command only. Reference alignment
                # for the issued target may look ahead, reward always uses physical t+1.
                applied = fifo.issue(actions)
                z = simulator.step(x, applied, p)
                tick += 1
                task, track, up, terms = rewards(z, tick, actions, last, target)
                balance = np.exp(-0.4 * np.sum(features(z, tick)[0][:, 46:] ** 2, axis=1))
                reward = task * 0.25 + (track + 0.5 * balance)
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
                    fifo.reset(done)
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
            falls_by_delay=[int(np.sum(np.asarray(falls)[:, fifo.lag == d])) for d in range(3)],
            caps_by_delay=[
                int(np.sum((done & ~np.asarray(falls))[:, fifo.lag == d])) for d in range(3)
            ],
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

    save(root / "index.json", {str(i): digest(root / f"u{i:06d}/manifest.json") for i in points})
    save(
        root / "manifest.json",
        dict(protocol=protocol, sha256={k: digest(root / k) for k in ("plan.json", "index.json")}),
    )


def load(root):
    """Verify the complete fit, every checkpoint budget and its response basis before use."""
    root = Path(root)
    receipt = verify(root)
    cfg = read(root / "plan.json")
    pts = cfg["points"]
    expected = {"plan.json", "index.json"}
    index = read(root / "index.json")
    if (
        cfg["protocol"] not in LANES
        or receipt["protocol"] != cfg["protocol"]
        or (cfg["protocol"] == CLEAN_PROTOCOL and cfg["mode"] != "calibrated")
        or receipt["sha256"].keys() != expected
        or set(index) != {str(i) for i in pts}
        or cfg["reference"] != PLAN
        or cfg["source"] != sources(cfg["backend"])
        or sorted(set(pts)) != pts
        or pts[0] != 0
        or len(pts) < 2
        or cfg["mode"] not in FORECASTS
        or (cfg["batch"], cfg["horizon"], cfg["lanes"]) != (64, 8, LANES[cfg["protocol"]])
    ):
        raise ValueError("Incompatible delay plan, source or checkpoint grid")
    weights = {}
    expected_basis = basis_digest()
    for i in pts:
        folder = root / f"u{i:06d}"
        if digest(folder / "manifest.json") != index[str(i)]:
            raise ValueError("Changed snapshot")
        ledger = verify(folder)
        m = read(folder / "metrics.json")
        with np.load(folder / "actor.npz", allow_pickle=False) as data:
            w = data["weights"]
            if (
                ledger["history"] != [cfg]
                or set(ledger["sha256"]) != {"metrics.json", "actor.npz"}
                or m["steps"] != i * 512
                or m["train_steps_by_delay"] != [i * 8 * v for v in cfg["lanes"]]
                or m["forecast_steps"] != forecast_steps(cfg["lanes"], cfg["mode"], i * 8)
                or m["basis"] != expected_basis
                or m["optimizer_steps"] != i * 8
                or m["update"] != i
                or len(m["metrics"]) != i
                or int(data["update"]) != i
                or str(data["basis"]) != expected_basis
                or w.shape != (5, 5)
                or not np.isfinite(w).all()
                or (not i and np.any(w))
            ):
                raise ValueError("Invalid actor or training budget")
            weights[i] = w
    return cfg, weights

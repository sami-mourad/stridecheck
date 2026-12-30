"""Simulation-only temporal student, data aggregation and ONNX replay.

The history is left-padded, oldest first, and ends at the current observation.
Privileged parameters are passed to the teacher only. They are never appended
to the history, even while the teacher is controlling the simulator.
"""

import inspect
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

OBS, PRIV, ACT, LATENT, HISTORY = 63, 8, 17, 16, 16
Teacher = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def _vector(values, size: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"Expected a finite ({size},) vector, got {array.shape}")
    return array.copy()


def _action(values) -> np.ndarray:
    a = _vector(values, ACT)
    if np.abs(a).max() > 1.000001:
        raise ValueError("Expected a normalized action in [-1, 1]")
    return a.clip(-1, 1)


class History:
    """Only this public frame stack enters the student's inference graph."""

    def __init__(self):
        self.frames = np.zeros((HISTORY, OBS), dtype=np.float32)

    def append(self, obs) -> np.ndarray:
        obs = _vector(obs, OBS)
        self.frames[:-1] = self.frames[1:]
        self.frames[-1] = obs
        return self.frames.copy()


def _network():
    import torch
    from torch import nn

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.adapt = nn.Sequential(
                nn.Conv1d(OBS, 64, 4, stride=2),
                nn.ELU(),
                nn.Conv1d(64, 64, 4, stride=2),
                nn.ELU(),
                nn.Flatten(),
                nn.Linear(128, LATENT),
            )
            self.actor = nn.Sequential(
                nn.Linear(OBS + LATENT, 128),
                nn.ELU(),
                nn.Linear(128, 128),
                nn.ELU(),
                nn.Linear(128, ACT),
                nn.Tanh(),
            )

        def forward(self, frames):
            z = self.adapt(frames.transpose(1, 2))
            return self.actor(torch.cat((frames[:, -1], z), dim=-1)), z

    return Student()


def _collect(teacher, policy, *, count, rng, world, counters=None):
    """Label states visited by the executing policy, including its own mistakes."""
    histories, actions, latents = [], [], []
    episodes = 0
    while len(actions) < count:
        episodes += 1
        env = world(
            seed=int(rng.integers(10_000, 2**31)),
            friction=float(rng.uniform(0.6, 1.2)),
            delay=int(rng.integers(0, 3)),
        )
        stack = History()
        try:
            while len(actions) < count:
                obs, priv = env.observe()
                frames = stack.append(obs)
                label, latent = teacher(_vector(obs, OBS), _vector(priv, PRIV))
                if counters is not None:
                    counters["teacher_queries"] += 1
                label = _action(label)
                histories.append(frames)
                actions.append(label)
                latents.append(_vector(latent, LATENT))
                action = label if policy is None else _action(policy(frames))
                _, terminated, truncated, _ = env.step(action.copy())
                if counters is not None:
                    counters["env_steps"] += 1
                if terminated or truncated:
                    break
        finally:
            env.close()
    return (np.stack(histories), np.stack(actions), np.stack(latents)), episodes


def _session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].name != "history" or inputs[0].shape != [1, HISTORY, OBS]:
        raise ValueError("Expected one public float history input with shape [1, 16, 63]")
    return session


def _export(net, frames, path):
    import torch

    net = net.cpu().eval()
    # Use the legacy exporter for a fixed-shape model without onnxscript.
    options = (
        {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    )
    torch.onnx.export(
        net,
        torch.from_numpy(frames[:1]),
        str(path),
        input_names=["history"],
        output_names=["action", "latent"],
        opset_version=17,
        **options,
    )
    session = _session(path)
    maximum = 0.0
    with torch.no_grad():
        for x in frames[:16]:
            feed = {"history": x[None]}
            expected = net(torch.from_numpy(feed["history"]))
            actual = session.run(["action", "latent"], feed)
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_allclose(a, b.numpy(), atol=2e-5, rtol=2e-5)
                maximum = max(maximum, float(np.max(np.abs(a - b.numpy()))))
    for _ in range(50):
        session.run(["action"], feed)
    elapsed = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        session.run(["action"], feed)
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "max_abs_export_error": maximum,
        "onnx_cpu_batch1_ms": {f"p{q}": float(np.percentile(elapsed, q)) for q in (50, 95, 99)},
        "onnx_calls": len(elapsed),
    }


def fit(
    teacher: Teacher, out: Path, *, rounds=2, samples=256, epochs=3, seed=11, device="cpu"
) -> dict:
    """Round zero uses the teacher. Later rounds query it on student visits.

    The student learns from all earlier rounds. Holdout loss is imitation error
    on separate student visits, not a measure of successful locomotion.
    """
    import torch

    from .world import CPUWorld

    if min(rounds, samples, epochs) < 1 or seed < 0:
        raise ValueError("Positive rounds, samples and epochs required, with seed >= 0")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "student.onnx"
    if path.exists():
        raise FileExistsError(path)
    torch.manual_seed(seed)
    rng, testing = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    net = _network().to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)

    @torch.no_grad()
    def predict(history):
        return net(torch.from_numpy(history[None]).to(device))[0][0].cpu().numpy()

    data = []
    logs = []
    budget = dict(env_steps=0, teacher_queries=0, student_grad_steps=0)
    evaluation = budget.copy()
    for r in range(rounds):
        net.eval()
        chunk, visits = _collect(
            teacher, predict if r else None, count=samples, rng=rng, world=CPUWorld, counters=budget
        )
        data.append(chunk)
        x, y, z = (torch.from_numpy(np.concatenate(col)) for col in zip(*data, strict=True))
        net.train()
        for _ in range(epochs):
            losses = []
            for ids in torch.randperm(len(x)).split(128):
                act, latent = net(x[ids].to(device))
                problem = (act - y[ids].to(device)).square().mean()
                aux = (latent - z[ids].to(device)).square().mean()
                loss = problem + 0.5 * aux
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                optim.step()
                budget["student_grad_steps"] += 1
                losses.append([len(ids), problem.item(), aux.item()])
        weights, p, a = np.asarray(losses).T
        logs.append(
            {
                "visiting_policy": "student" if r else "teacher",
                "episodes_started": visits,
                "aggregate_rows": len(x),
                **budget,
                "fit_loss": float(np.average(p + 0.5 * a, weights=weights)),
                "train_action_mse": float(np.average(p, weights=weights)),
                "train_latent_mse": float(np.average(a, weights=weights)),
            }
        )
    net.eval()
    (xh, yh, _), _ = _collect(
        teacher,
        predict,
        count=min(512, max(16, samples // 4)),
        rng=testing,
        world=CPUWorld,
        counters=evaluation,
    )
    with torch.no_grad():
        pred = net(torch.from_numpy(xh).to(device))[0].cpu().numpy()
    tmp = out / "student.partial.onnx"
    metrics = _export(net, xh, tmp)
    heldout_mse = float(np.mean((pred - yh) ** 2))
    if not np.isfinite(heldout_mse):
        raise FloatingPointError("Non-finite holdout action loss")
    tmp.replace(path)
    return {
        "budgets": budget,
        "evaluation_budgets": evaluation,
        "arch_contract": dict(history_len=HISTORY, train_delays=[0, 1, 2], public_features=OBS),
        "heldout_action_mse": heldout_mse,
        "fit_loss": logs[-1]["fit_loss"],
        "onnx_max_abs_diff": metrics["max_abs_export_error"],
        **{f"onnx_{k}_ms": v for k, v in metrics["onnx_cpu_batch1_ms"].items()},
        "student": path.name,
        "seed": seed,
        "epochs_per_round": epochs,
        "rounds": logs,
        "holdout_rows": len(yh),
        "holdout_action_mse": heldout_mse,
        "holdout_zero_mse": float(np.mean(yh**2)),
        **metrics,
    }


def audit(out: Path, *, seeds: Sequence[int] = (100, 101), horizon=250) -> list[dict]:
    """Perform matched ONNX replays on native CPU MuJoCo with no teacher inputs."""
    from .world import CPUWorld

    seeds = tuple(seeds)
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(s) is not int or s < 0 for s in seeds)
        or horizon < 1
    ):
        raise ValueError("Need unique nonnegative seeds and positive horizon")
    session = _session(Path(out) / "student.onnx")
    rows = []
    for seed in seeds:
        for friction in (0.4, 0.8, 1.2):
            for delay in (0, 1, 2):
                env = CPUWorld(seed=seed, friction=friction, delay=delay, horizon=horizon)
                stack = History()
                trace = []
                try:
                    for _ in range(horizon):
                        obs, _ = env.observe()
                        feed = {"history": stack.append(obs)[None]}
                        action = _action(session.run(["action"], feed)[0][0])
                        reward, term, trunc, info = env.step(action)
                        trace.append((reward, info["velocity"], info["reach_error"]))
                        if term or trunc:
                            break
                    if not np.isfinite(trace).all():
                        raise ValueError("Non-finite simulation trace")
                    rewards, speed, reach = np.asarray(trace).T
                    rows.append(
                        {
                            "seed": seed,
                            "friction": friction,
                            "delay": delay,
                            "delay_ms": 20 * delay,
                            "steps": len(trace),
                            "return": float(rewards.sum()),
                            "terminated": bool(term),
                            "truncated": bool(trunc or not term),
                            "survived_horizon": bool(not term and len(trace) == horizon),
                            "mean_x_velocity": float(speed.mean()),
                            "mean_reach_error": float(reach.mean()),
                        }
                    )
                finally:
                    env.close()
    return rows

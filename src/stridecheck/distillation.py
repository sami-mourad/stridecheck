"""M4. Matched teacher labels, optimizer steps and public-history evaluation."""

import hashlib
import inspect
import time
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np

from .analysis import paired_grid, read
from .cli import _versions, digest, save, summary, verify
from .experiment import episode
from .student import ACT, HISTORY, LATENT, OBS, PRIV, History, _action, _network, _vector
from .teacher import load_teacher
from .world import CPUWorld

ARMS = ("bc", "temporal", "single", "delay")
EXTENDED_ARMS = (*ARMS, "mlp", "staged", "delay_bc")
POLICIES = ("neutral", "teacher", *ARMS)
STARTS = (201, 202, 203)
DELAYS = (0, 1, 2)
BLOCK = 128
HORIZON = 250
CONTRASTS = (("temporal", "bc"), ("temporal", "single"), ("delay", "temporal"))


def _model(single, *, mlp=False):
    """Change the second kernel from 4 to 5 so all 16 frames can affect the latent."""
    from torch import nn

    model = _network()
    model.adapt[2] = nn.Conv1d(64, 64, 5, stride=2)
    if mlp:
        # Single (63, 1) input after transposing. Keep the temporal arm's actor intact.
        model.adapt = nn.Sequential(
            nn.Flatten(),
            nn.Linear(OBS, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, LATENT),
        )
        return model
    if not single:
        return model

    class CurrentFrame(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, history):
            return self.base(history[:, -1:].expand(-1, HISTORY, -1))

    return CurrentFrame(model)


def _label(teacher, obs, priv):
    masked = _vector(priv, PRIV)
    masked[6] = 0
    action, latent = teacher(_vector(obs, OBS), masked)
    return _action(action), _vector(latent, LATENT)


def _collect(teacher, policy, blocks, seed, varied, *, test=None):
    """Freeze the reset stream by block, so a fall cannot shift later block assignments."""
    rows, exposure = [], []
    for block in blocks:
        used = attempt = 0
        delay = block % len(DELAYS) if varied else 0
        while used < BLOCK:
            rng = np.random.default_rng([seed, block, attempt])
            reset = int(rng.integers(10_000, 2**31))
            mu = float(rng.uniform(0.6, 1.2))
            env = CPUWorld(reset, mu, delay, BLOCK - used, push_scale=0.0)
            history = History()
            initial = used
            commands = [np.zeros(ACT) for _ in range(delay)]
            try:
                while used < BLOCK:
                    start = time.perf_counter_ns()
                    obs, priv = env.observe()
                    frames = history.append(obs)
                    issued = None if policy is None else _action(policy(frames))
                    elapsed = time.perf_counter_ns() - start
                    label, z = _label(teacher, obs, priv)
                    rows.append((frames, label, z))
                    action = label if issued is None else issued
                    commands.append(action)
                    start = time.perf_counter_ns()
                    _, term, trunc, _ = env.step(action)
                    physics = time.perf_counter_ns() - start
                    if not np.array_equal(commands[used - initial], env.applied):
                        raise ValueError("Native FIFO application differs from assigned delay")
                    if test is not None:
                        test.append((action, elapsed / 1e6, physics / 1e6))
                    used += 1
                    if term or trunc:
                        break
                exposure.append(
                    dict(
                        block=block,
                        attempt=attempt,
                        seed=reset,
                        push_scale=0,
                        assigned_delay=delay,
                        initial_zero_ticks=min(delay, used - initial),
                        commands_delivered=max(0, used - initial - delay),
                        friction=mu,
                        delay=int(env.state.params[7]),
                        steps=used - initial,
                        ended_by_fall=term,
                    )
                )
            finally:
                env.close()
            attempt += 1
    return tuple(np.stack(col) for col in zip(*rows, strict=True)), exposure


def _batch_digest(batch):
    h = hashlib.sha256()
    for data in batch:
        h.update(np.ascontiguousarray(data, dtype="<f4"))
    return h.hexdigest()


def _trained(arm, teacher, seed, scale, *, extended=False):
    import torch

    torch.manual_seed(seed)
    history = 1 if arm in ("single", "mlp") else HISTORY
    net = _model(arm == "single", mlp=arm == "mlp")
    order = torch.Generator().manual_seed(seed + 1000) if extended else None
    varied = arm in ("delay", "delay_bc")
    clone = arm in ("bc", "delay_bc")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    chunks, rounds = [], []
    updates = presented = 0

    @torch.no_grad()
    def predict(frames):
        return net(torch.from_numpy(frames[None, -history:]))[0][0].numpy()

    # At scale 10, BC gets 30 blocks for 10 epochs. Aggregation gets 10,
    # then 20, then 30 blocks for five epochs each.
    length, epochs = (3 * scale, 10) if clone else (scale, 5)
    for first in range(0, 3 * scale, length):
        net.eval()
        visitor = predict if first and arm != "staged" else None
        batch, exposure = _collect(teacher, visitor, range(first, first + length), seed, varied)
        chunks.append(batch)
        x, y, z = (torch.from_numpy(np.concatenate(c)) for c in zip(*chunks, strict=True))
        net.train()
        for _ in range(epochs):
            losses = []
            for ids in torch.randperm(len(x), generator=order).split(BLOCK):
                a, latent = net(x[ids, -history:])
                loss = (a - y[ids]).square().mean() + 0.5 * (latent - z[ids]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                updates += 1
                presented += len(ids)
                losses.append(loss.item())
        rounds.append(
            dict(
                round=len(rounds) + 1,
                visitor="student" if visitor else "teacher",
                new_rows=len(batch[0]),
                new_rows_sha256=_batch_digest(batch),
                reuse_per_new_row=epochs if clone else (3 - len(rounds)) * epochs,
                cumulative_presentations=presented,
                collection=exposure,
                aggregate_rows=len(x),
                last_epoch_loss=fmean(losses),
                updates=updates,
            )
        )
    labels = sum(len(x) for x, _, _ in chunks)
    ticks = {
        d: sum(e["steps"] for r in rounds for e in r["collection"] if e["delay"] == d)
        for d in DELAYS
    }
    expected = [scale * BLOCK] * 3 if varied else [3 * scale * BLOCK, 0, 0]
    if list(ticks.values()) != expected:
        raise ValueError("Incorrect training delay exposure")
    budgets = dict(
        teacher_queries=labels,
        env_steps=sum(ticks.values()),
        student_grad_steps=updates,
        row_presentations=presented,
    )
    if (labels, updates, presented) != (3 * scale * BLOCK, 30 * scale, 30 * scale * BLOCK):
        raise ValueError("Unmatched distillation budget")
    return net.eval(), dict(
        history=history,
        parameters=sum(p.numel() for p in net.parameters()),
        budgets=budgets,
        ticks_by_delay=ticks,
        rounds=rounds,
    )


def _session(path, history):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    inputs = [(i.name, i.shape) for i in sess.get_inputs()]
    if inputs != [("history", [1, history, OBS])]:
        raise ValueError("Unexpected student inputs")
    outputs = [(o.name, o.shape) for o in sess.get_outputs()]
    if outputs != [("action", [1, ACT]), ("latent", [1, LATENT])] or any(
        t.type != "tensor(float)" for t in (*sess.get_inputs(), *sess.get_outputs())
    ):
        raise ValueError("Unexpected student ONNX interface")
    return sess


def _export(net, history, path, holdout):
    """Check both outputs on the same teacher-visited frames for every arm."""
    import torch

    x, labels, _ = holdout
    x = np.ascontiguousarray(x[:, -history:])
    options = (
        {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    )
    with torch.no_grad():
        torch.onnx.export(
            net,
            torch.from_numpy(x[:1]),
            str(path),
            input_names=["history"],
            output_names=["action", "latent"],
            opset_version=17,
            **options,
        )
        sess = _session(path, history)
        expected = net(torch.from_numpy(x))
    outputs = [sess.run(["action", "latent"], {"history": frame[None]}) for frame in x]
    actual = [np.concatenate(c) for c in zip(*outputs, strict=True)]
    errors = []
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b.numpy(), atol=2e-5, rtol=2e-5, equal_nan=False)
        errors.append(float(np.max(np.abs(a - b.numpy()))))
    feed = {"history": x[:1]}
    for _ in range(50):
        sess.run(["action"], feed)
    elapsed = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        sess.run(["action"], feed)
        elapsed.append((time.perf_counter_ns() - start) / 1e6)

    def actor(obs, priv, frames):
        return _action(sess.run(["action"], {"history": frames[None, -history:]})[0][0])

    return actor, dict(
        onnx_max_abs_diff=max(errors),
        onnx_action_max_abs_diff=errors[0],
        onnx_latent_max_abs_diff=errors[1],
        action_latency=_latency(elapsed, 50),
        holdout_action_mse=float(np.mean((labels - actual[0]) ** 2)),
        onnx_cpu_batch1_ms={f"p{q}": float(np.percentile(elapsed, q)) for q in (50, 95, 99)},
    )


def _latency(values, warmup):
    return dict(
        warmup=warmup,
        calls=len(values),
        over_20_ms=int(np.count_nonzero(np.asarray(values) > 20.0)),
        **{f"p{q}_ms": float(np.percentile(values, q)) for q in (50, 95, 99)},
    )


def _on_policy(teacher, actor):
    """Independent labels on exported student visits. Exclude the teacher from timing."""
    test = []
    batch, exposure = _collect(
        teacher, lambda h: actor(None, None, h), range(3), 414_000_002, True, test=test
    )
    actions, command_ms, physics_ms = zip(*test, strict=True)
    warmup = min(50, len(test) // 2)
    _, labels, _ = batch
    return dict(
        teacher_queries=len(labels),
        env_steps=len(labels),
        collection=exposure,
        action_mse=float(np.mean((np.asarray(actions) - labels) ** 2)),
        zero_mse=float(np.mean(labels**2)),
        observation_to_command=_latency(command_ms[warmup:], warmup),
        env_step=_latency(physics_ms[warmup:], warmup),
    )


def _delay_sensitivity(teacher):
    """One state. Change only the private delay feature, leaving simulation untouched."""
    env = CPUWorld(STARTS[0], 0.8, 0, HORIZON, push_scale=0.0)
    try:
        obs, priv = env.observe()
    finally:
        env.close()
    base, latent = _label(teacher, obs, priv)
    results = []
    for delay in DELAYS[1:]:
        priv[6] = delay
        action, z = teacher(obs, priv)
        masked = _label(teacher, obs, priv)
        if not np.array_equal(base, masked[0]) or not np.array_equal(latent, masked[1]):
            raise ValueError("Masked teacher responds to delay")
        results.append(
            dict(
                delay_ms=delay * 20,
                action_max_abs=float(np.abs(action - base).max()),
                latent_max_abs=float(np.abs(z - latent).max()),
            )
        )
    return dict(seed=STARTS[0], teacher_queries=1 + 2 * len(results), changes=results)


def _paired(rows, arms=ARMS):
    grid = paired_grid(rows, ("neutral", "teacher", *arms))
    if set(grid) != {(s, 0.8, d * 20, 0.0) for s, d in product(STARTS, DELAYS)} or any(
        r["horizon"] != HORIZON for r in rows
    ):
        raise ValueError("Missing or incorrect M4 evaluation condition")
    out = {}
    contrasts = CONTRASTS
    if arms == EXTENDED_ARMS:
        contrasts += (("temporal", "mlp"), ("temporal", "staged"), ("delay_bc", "bc"))
    for a, b in contrasts:
        per_delay = {}
        for d in DELAYS:
            cells = [grid[s, 0.8, 20 * d, 0.0] for s in STARTS]
            per_delay[20 * d] = {
                key: fmean(c[a][key] - c[b][key] for c in cells)
                for key in (
                    "steps",
                    "survived_horizon",
                    "tracking_rmse",
                    "mean_reach_error",
                    "return",
                )
            }
        out[f"{a}_minus_{b}"] = per_delay
    if arms == EXTENDED_ARMS:
        out["delay_by_recipe"] = {
            ms: {key: value - out["delay_bc_minus_bc"][ms][key] for key, value in row.items()}
            for ms, row in out["delay_minus_temporal"].items()
        }
    return out


def run(teacher_dir, out, *, full=False, seed=11, extended=False):
    """One paired development comparison against one fixed teacher checkpoint."""
    import torch

    if not 0 <= seed < 2**32:
        raise ValueError("Use a nonnegative student seed")
    teacher_dir = Path(teacher_dir).resolve()
    out = Path(out).resolve()
    if out.is_relative_to(teacher_dir):
        raise ValueError("Keep student outputs separate from teacher artifacts")
    receipt = verify(teacher_dir)
    if not {"teacher.msgpack", "teacher.json"} <= receipt["sha256"].keys():
        raise ValueError("Missing teacher identity")
    checkpoint = receipt["sha256"]["teacher.msgpack"]
    training = read(teacher_dir / "teacher.json")
    allowed = {"disabled", "provided"} if extended else {"disabled"}
    if training.get("blind") or training.get("critic_only") or training["prior"] not in allowed:
        raise ValueError("Provide a privileged teacher with an allowed prior")
    if training["prior"] == "provided" and not training.get("prior_sha256"):
        raise ValueError("Missing motion prior identity")
    if training["steps"] != training["batch"] * training["horizon"] * training["updates"]:
        raise ValueError("Teacher budget mismatch")
    source = {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    teacher = load_teacher(teacher_dir)
    actors = {"neutral": lambda o, p, h: np.zeros(ACT), "teacher": lambda o, p, h: teacher(o, p)[0]}
    roster = EXTENDED_ARMS if extended else ARMS
    split_seed = 414_000_001 if extended else seed + 1
    holdout, starts = _collect(teacher, None, range(3), split_seed, True)
    holdout_seeds = {r["seed"] for r in starts}
    arms = {}
    train_seeds, test_seeds = set(), set()
    for name in roster:
        net, arm = _trained(name, teacher, seed, 10 if full else 1, extended=extended)
        if any(e["seed"] in holdout_seeds for r in arm["rounds"] for e in r["collection"]):
            raise ValueError("Holdout seed reused for training")
        actors[name], export = _export(net, arm["history"], out / f"{name}.onnx", holdout)
        if extended:
            audit = _on_policy(teacher, actors[name])
            train_seeds.update(e["seed"] for r in arm["rounds"] for e in r["collection"])
            test_seeds.update(e["seed"] for e in audit["collection"])
            if test_seeds.intersection(holdout_seeds | train_seeds):
                raise ValueError("On-policy test seed reused")
            arm["on_policy"] = audit
        arms[name] = {**arm, **export}
        print(name, arm["budgets"], export, flush=True)
    rows = [
        episode(k, actor, s, 0.8, d, 0.0, HORIZON)
        for s, d in product(STARTS, DELAYS)
        for k, actor in actors.items()
    ]
    report = dict(
        protocol="M4-development-v2" if extended else "M4-development-v1",
        teacher_prior=training["prior"],
        teacher_prior_sha256=training.get("prior_sha256"),
        full=full,
        student_seed=seed,
        teacher_sha256=checkpoint,
        teacher_steps=training["steps"],
        teacher_seed=training["seed"],
        private_label_delay=0,
        batch_size=BLOCK,
        arms=arms,
        shared_holdout=dict(
            teacher_queries=len(holdout[0]),
            env_steps=len(holdout[0]),
            collection=starts,
            rows_sha256=_batch_digest(holdout),
            zero_mse=float(np.mean(holdout[1] ** 2)),
        ),
        paired_by_delay_ms=_paired(rows, roster),
        means=summary(rows),
    )
    if extended:
        report["teacher_delay_sensitivity"] = _delay_sensitivity(teacher)
        report["query_ledger"] = dict(
            training=sum(a["budgets"]["teacher_queries"] for a in arms.values()),
            shared_holdout=len(holdout[0]),
            on_policy=sum(a["on_policy"]["teacher_queries"] for a in arms.values()),
            fixed_state=report["teacher_delay_sensitivity"]["teacher_queries"],
            teacher_comparator=sum(r["steps"] for r in rows if r["policy"] == "teacher"),
        )
    if digest(teacher_dir / "teacher.msgpack") != checkpoint:
        raise ValueError("Source teacher changed during distillation")
    save(out / "episodes.json", rows)
    save(out / "report.json", report)
    entry = dict(
        versions=_versions(),
        teacher_sha256=checkpoint,
        source=source,
    )
    save(
        out / "manifest.json",
        dict(
            history=[entry],
            sha256={p.name: digest(p) for p in out.iterdir() if p.suffix in {".json", ".onnx"}},
        ),
    )
    verify(out)
    return report

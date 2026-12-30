"""Check history visibility and the accounting behind one M4 experiment."""

from collections import Counter
from pathlib import Path

import numpy as np

from .analysis import read
from .cli import summary, verify
from .distillation import ARMS, EXTENDED_ARMS, _model, _paired, _session
from .student import HISTORY, OBS, _network


def _perturb(predict):
    """Hold 15 frames fixed. Measure one frame's effect on both outputs."""
    rng = np.random.default_rng(713)
    x = rng.standard_normal((1, HISTORY, OBS)).astype(np.float32)
    change = rng.standard_normal(OBS).astype(np.float32)
    base = predict(x)
    out = []
    for frame in range(HISTORY):
        varied = x.copy()
        varied[:, frame] += change
        action, latent = predict(varied)
        out.append(
            dict(
                frame=frame,
                action_max_abs=float(np.abs(action - base[0]).max()),
                latent_max_abs=float(np.abs(latent - base[1]).max()),
            )
        )
    return out


def architecture():
    """A negative control on the exact archived encoder, plus the M4 alternatives."""
    import torch

    result = {}
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        for name in ("archive", "temporal", "single", "mlp"):
            torch.manual_seed(17)
            model = _network() if name == "archive" else _model(name == "single", mlp=name == "mlp")
            model.eval()
            length = 1 if name in ("single", "mlp") else HISTORY

            def evaluate(x, model=model, length=length):
                return tuple(t.numpy() for t in model(torch.from_numpy(x[:, -length:])))

            rows = _perturb(evaluate)
            for row in rows:
                i = row["frame"]
                if name == "archive":
                    expected = (i != 14, i < 14)
                else:
                    expected = (name == "temporal" or i == 15,) * 2
                actual = (row["action_max_abs"] > 0, row["latent_max_abs"] > 0)
                if actual != expected:
                    raise ValueError(f"Unexpected {name} sensitivity at frame {i}")
            result[name] = dict(
                parameters=sum(p.numel() for p in model.parameters()), perturbations=rows
            )
    return result


def _visits(rows, key, blocks, varied):
    """Reconstruct scheduled blocks and attempts, including the FIFO prefill."""
    counts, attempts = Counter(), Counter()
    seeds = set()
    for row in rows:
        b = row["block"]
        rng = np.random.default_rng([key, b, attempts[b]])
        reset = int(rng.integers(10_000, 2**31))
        mu = float(rng.uniform(0.6, 1.2))
        delay = b % 3 if varied else 0
        n = row["steps"]
        counts[b] += n
        if (
            n < 1
            or counts[b] > 128
            or row["attempt"] != attempts[b]
            or row["seed"] != reset
            or row["friction"] != mu
            or row["push_scale"] != 0
            or row["delay"] != delay
            or row["assigned_delay"] != delay
            or row["initial_zero_ticks"] != min(n, delay)
            or row["commands_delivered"] != max(0, n - delay)
            or (counts[b] < 128 and not row["ended_by_fall"])
        ):
            raise ValueError("Inconsistent M4 visit or FIFO ledger")
        attempts[b] += 1
        seeds.add(reset)
    if counts != {b: 128 for b in blocks}:
        raise ValueError("Missing or extra collection block")
    return seeds


def _extended(doc, rows, scale):
    arms = doc["arms"]
    hold = doc["shared_holdout"]
    shared = _visits(hold["collection"], 414_000_001, range(3), True)
    train, test = set(), set()
    for name, arm in arms.items():
        on = arm["on_policy"]
        test.update(_visits(on["collection"], 414_000_002, range(3), True))
        if on["teacher_queries"] != 384 or on["env_steps"] != 384:
            raise ValueError("Unmatched on-policy evaluation")
        for record, expected in [
            (arm["action_latency"], 1000),
            (on["observation_to_command"], 334),
            (on["env_step"], 334),
        ]:
            if (
                record["warmup"] != 50
                or record["calls"] != expected
                or not 0 <= record["over_20_ms"] <= expected
                or not 0 < record["p50_ms"] <= record["p95_ms"] <= record["p99_ms"]
            ):
                raise ValueError("Invalid M4 latency record")
        clone = name in ("bc", "delay_bc")
        varied = name in ("delay", "delay_bc")
        n = 1 if clone else 3
        blocks = 3 * scale // n
        epochs = 10 if clone else 5
        if len(arm["rounds"]) != n:
            raise ValueError("Incorrect M4 rounds")
        updates = 0
        for i, stage in enumerate(arm["rounds"]):
            indices = range(i * blocks, (i + 1) * blocks)
            train.update(_visits(stage["collection"], doc["student_seed"], indices, varied))
            visitor = "teacher" if i == 0 or name == "staged" else "student"
            updates += (i + 1) * blocks * epochs
            if (
                stage["visitor"] != visitor
                or stage["round"] != i + 1
                or stage["new_rows"] != blocks * 128
                or stage["aggregate_rows"] != (i + 1) * blocks * 128
                or stage["updates"] != updates
                or stage["reuse_per_new_row"] != (n - i) * epochs
                or stage["cumulative_presentations"] != updates * 128
            ):
                raise ValueError("Incorrect M4 visitor, retention or optimizer schedule")
    if shared & (train | test) or train & test:
        raise ValueError("M4 split overlap")
    if (
        len(
            {
                arms[k]["rounds"][0]["new_rows_sha256"]
                for k in ("temporal", "single", "mlp", "staged")
            }
        )
        != 1
    ):
        raise ValueError("Mismatched undelayed first-round examples")
    if doc["query_ledger"] != dict(
        training=7 * 384 * scale,
        shared_holdout=384,
        on_policy=7 * 384,
        fixed_state=5,
        teacher_comparator=sum(r["steps"] for r in rows if r["policy"] == "teacher"),
    ):
        raise ValueError("Unbalanced teacher query ledger")


def inspect_run(root):
    """Recompute contrasts and verify logged budgets, then probe each trusted export."""
    root = Path(root)
    files = verify(root)
    doc = read(root / "report.json")
    rows = read(root / "episodes.json")
    extended = doc["protocol"] == "M4-development-v2"
    roster = EXTENDED_ARMS if extended else ARMS
    required = {"episodes.json", "report.json"} | {f"{name}.onnx" for name in roster}
    hold = doc["shared_holdout"]
    if (
        doc["protocol"] not in {"M4-development-v1", "M4-development-v2"}
        or set(doc["arms"]) != set(roster)
        or not required <= files["sha256"].keys()
        or doc["teacher_sha256"] != files["history"][0]["teacher_sha256"]
        or doc["batch_size"] != 128
        or doc["private_label_delay"] != 0
        or hold["teacher_queries"] != 384
        or hold["env_steps"] != 384
        or any(x["survived_horizon"] != x["truncated"] for x in rows)
    ):
        raise ValueError("Incorrect M4 identity, split or ending")
    pairs = {
        k: {str(ms): v for ms, v in table.items()} for k, table in _paired(rows, roster).items()
    }
    if doc["paired_by_delay_ms"] != pairs or doc["means"] != summary(rows):
        raise ValueError("M4 contrasts disagree with individual episodes")
    scale = 10 if doc["full"] else 1
    if extended:
        _extended(doc, rows, scale)
    measured = {}
    for name, arm in doc["arms"].items():
        length = 1 if name in ("single", "mlp") else 16
        varied = name in ("delay", "delay_bc")
        ticks = [128 * scale] * 3 if varied else [384 * scale, 0, 0]
        if (
            arm["history"] != length
            or arm["parameters"] != (55713 if name == "mlp" else 67745)
            or arm["ticks_by_delay"] != {str(k): v for k, v in enumerate(ticks)}
            or arm["budgets"]
            != dict(
                teacher_queries=384 * scale,
                env_steps=384 * scale,
                student_grad_steps=30 * scale,
                row_presentations=3840 * scale,
            )
        ):
            raise ValueError("Incorrect M4 arm or training budget")
        session = _session(root / f"{name}.onnx", length)

        def predict(x, session=session, length=length):
            return session.run(["action", "latent"], {"history": x[:, -length:]})

        measured[name] = _perturb(predict)
    return dict(
        protocol=doc["protocol"],
        sha256=files["sha256"],
        episodes=len(rows),
        falls=sum(x["terminated"] for x in rows),
        exported_models=measured,
    )

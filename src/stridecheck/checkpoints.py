"""Preserve selected points of one training trajectory outside the JIT."""

import shutil
import time
from pathlib import Path

import jax
from flax import serialization

from . import teacher
from .cli import _versions, digest, save, verify
from .motion import validate


def identity():
    files = ["teacher.py", "world.py", "body.py", "checkpoints.py", "motion.py"]
    return {name: digest(Path(__file__).with_name(name)) for name in files}


def fit(
    root,
    *,
    points,
    batch=16,
    horizon=24,
    seed=0,
    blind=False,
    critic_only=False,
    motion=None,
    resume=False,
):
    """Save each requested absolute update, with a separate rolling restart file."""
    root = Path(root)
    if not points or sorted(set(points)) != list(points) or min(points) < 1:
        raise ValueError("Supply increasing positive absolute updates")
    if blind and critic_only:
        raise ValueError("Conflicting information masks")
    prior = validate(motion)["features_sha256"] if motion else None
    versions = _versions()
    source = identity()
    backend = jax.default_backend()
    device = jax.devices()[0].device_kind
    plan = dict(
        points=list(points),
        batch=batch,
        horizon=horizon,
        seed=seed,
        blind=blind,
        critic_only=critic_only,
        prior_sha256=prior,
        source=source,
        versions=versions,
        backend=backend,
        device=device,
    )
    from .analysis import read

    if resume:
        if read(root / "plan.json") != plan:
            raise ValueError("Restore the same code, schedule, packages, seed and device")
    else:
        root.mkdir(exist_ok=False, parents=True)
        save(root / "plan.json", plan)

    def capture(path, number, config, history, step):
        dest = root / f"u{number:06d}"
        scratch = root / f".u{number:06d}.partial"
        if scratch.exists():
            scratch.rename(root / f"{scratch.name}.{time.time_ns()}")
        scratch.mkdir()
        shutil.copyfile(path, scratch / "teacher.msgpack")
        systems = teacher._timings(history, batch, horizon)
        report = dict(
            **config,
            updates=number,
            steps=number * batch * horizon,
            optimizer_steps=step,
            metrics=history,
            systems_telemetry=systems,
            budgets=systems["budgets"],
            device=device,
            backend=backend,
        )
        save(scratch / "teacher.json", report)
        save(
            scratch / "manifest.json",
            dict(
                history=[dict(plan=plan, updates=number)],
                sha256={p: digest(scratch / p) for p in ["teacher.msgpack", "teacher.json"]},
            ),
        )
        verify(scratch)
        scratch.rename(dest)
        print(
            f"Saved {dest.name}, {report['steps']} transitions, {step} gradient steps", flush=True
        )

    state = root / "state"
    if resume:
        resume = recover(root, plan)
    return teacher.train(
        state,
        updates=points[-1],
        batch=batch,
        horizon=horizon,
        seed=seed,
        blind=blind,
        critic_only=critic_only,
        amp=motion is not None,
        reference=motion,
        checkpoints=points,
        on_checkpoint=capture,
        resume=resume,
        save_every=max(10, points[-1] // 100),
    )


def recover(root, plan):
    """If a point was interrupted before directory publication, roll back to a verified prefix."""
    state = root / "state"
    committed = []
    for number in plan["points"]:
        dest = root / f"u{number:06d}"
        if not dest.exists():
            break
        if verify(dest)["history"] != [dict(plan=plan, updates=number)]:
            raise ValueError("Different committed generation")
        committed.append(number)
    if any((root / f"u{n:06d}").exists() for n in plan["points"][len(committed) :]):
        raise ValueError("Non-contiguous checkpoint generations")
    upper = next((p for p in plan["points"] if p not in committed), plan["points"][-1] + 1)
    latest = committed[-1] if committed else 0
    keep = False
    stamp = time.time_ns()
    for name in ("teacher.msgpack", "in_progress.msgpack"):
        f = state / name
        if not f.exists():
            continue
        try:
            payload = serialization.msgpack_restore(f.read_bytes())
            number = len(payload["history"])
            if (
                latest <= number < upper
                and number > 0
                and all(k in payload for k in ("policy", "disc", "key", "world", "config"))
            ):
                keep = True
                continue
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        f.rename(state / f"{name}.interrupted.{stamp}")
    if not keep and latest:
        state.mkdir(exist_ok=True)
        teacher._atomic(
            state / "teacher.msgpack", (root / f"u{latest:06d}" / "teacher.msgpack").read_bytes()
        )
        keep = True
    return keep

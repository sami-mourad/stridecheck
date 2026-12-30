"""Train a baseline or motion-prior teacher (M2) or its information ablation (M3)."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from stridecheck.analysis import read
from stridecheck.cli import save


def schedule(batch, points=None, targets=None):
    if batch < 1 or (points is not None and targets is not None):
        raise ValueError("Choose positive batch and only one schedule")
    block = batch * 24
    if targets is not None:
        points = [(n + block - 1) // block for n in targets]
    if points is None:
        points = [2, 32, 128, 512]
    if not points or sorted(set(points)) != list(points) or min(points) < 1:
        raise ValueError("Use positive increasing checkpoints in distinct rollout blocks")
    return points


def protect_rolling(fit):
    """Quarantine an interrupted rolling write, leaving the verified point intact."""
    from time import time_ns

    from stridecheck.cli import digest

    state = fit / "state"
    receipt = state / "checkpoint.timing"
    try:
        expected = read(receipt)["sha256"]
    except (OSError, KeyError, ValueError, TypeError):
        expected = None
        if receipt.is_file():
            receipt.rename(state / f"checkpoint.timing.invalid.{time_ns()}")
    for name in ("teacher.msgpack", "in_progress.msgpack"):
        f = state / name
        if f.exists() and digest(f) != expected:
            f.rename(state / f"{name}.unverified.{time_ns()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--points", nargs="+", type=int, help="Cumulative update numbers")
    how.add_argument(
        "--targets",
        nargs="+",
        type=int,
        help="Cumulative transition counts, rounded up to full updates",
    )
    mask = ap.add_mutually_exclusive_group()
    mask.add_argument("--blind", action="store_true")
    mask.add_argument("--critic-only", action="store_true")
    ap.add_argument("--motion", type=Path, help="Validated motion.npz from scripts/motion_prior.py")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    points = schedule(args.batch, args.points, args.targets)
    if args.seed < 0:
        ap.error("Use a nonnegative seed")
    backend = "gpu" if args.gpu else "cpu"
    print(
        "Backend",
        backend,
        "arm",
        "blind" if args.blind else ("critic-only" if args.critic_only else "privileged"),
        "prior",
        str(args.motion or "disabled"),
        "training seed",
        args.seed,
        "updates",
        points,
        "transitions",
        [n * 24 * args.batch for n in points],
        flush=True,
    )
    if not args.execute:
        print("Plan only. Add --execute to train.")
        return
    os.environ.pop("JAX_PLATFORM_NAME", None)
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if args.gpu:
        os.environ.pop("JAX_PLATFORMS", None)
    else:
        os.environ["JAX_PLATFORMS"] = "cpu"
    root = args.root.resolve()
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    if args.resume and not (root / "fit/plan.json").exists():
        raise ValueError("No prior fit to resume")

    def run(script, target):
        cmd = [sys.executable, str(Path(__file__).with_name(script)), str(root / target)]
        with (root / (script + ".log")).open("a") as stream:
            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
            print("exit", result.returncode, file=stream)
            result.check_returncode()
        data = read(root / target)
        if data["backend"] != backend:
            raise RuntimeError("Unexpected backend")
        return data

    if args.gpu:
        run("gpu_preflight.py", "gpu.json")
    parity = run("check_parity.py", "parity.json")
    if not parity["passed"]:
        raise RuntimeError("Physics parity failed")
    import jax

    from stridecheck.checkpoints import fit

    if jax.default_backend() != backend:
        raise RuntimeError("JAX backend mismatch")
    if args.resume:
        previous = read(root / "fit/plan.json")
        from stridecheck.checkpoints import identity
        from stridecheck.cli import _versions
        from stridecheck.motion import validate

        if previous != dict(
            batch=args.batch,
            horizon=24,
            seed=args.seed,
            blind=args.blind,
            critic_only=args.critic_only,
            points=points,
            backend=backend,
            device=jax.devices()[0].device_kind,
            versions=_versions(),
            source=identity(),
            prior_sha256=validate(args.motion)["features_sha256"] if args.motion else None,
        ):
            raise ValueError("Requested resume differs from original plan")
        protect_rolling(root / "fit")
    report = fit(
        root / "fit",
        points=points,
        batch=args.batch,
        seed=args.seed,
        blind=args.blind,
        critic_only=args.critic_only,
        motion=args.motion,
        resume=args.resume,
    )
    save(root / "systems.json", report["systems_telemetry"])
    print("Completed", report["steps"], "transitions on", report["device"])


if __name__ == "__main__":
    main()

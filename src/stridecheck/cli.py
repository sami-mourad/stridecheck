"""Run one stage per process so JAX and PyTorch need not share GPU memory."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import fmean


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(path, data):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def summary(rows):
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r["policy"], r.get("friction"), r["delay"])].append(r)
    results = []
    for (policy, mu, d), rs in sorted(buckets.items()):
        if len({r["seed"] for r in rs}) != len(rs):
            raise ValueError("Repeated evaluation seed within a condition")
        x = dict(
            policy=policy,
            friction=mu,
            delay=d,
            episodes=len(rs),
            endings=sum(r["terminated"] for r in rs),
        )
        for key in (
            "steps",
            "return",
            "mean_x_velocity",
            "mean_reach_error",
            "tracking_rmse",
            "effort",
            "terminated",
            "truncated",
            "survived_horizon",
            "mean_heading_cos",
            "mean_action_jerk",
            "mean_issued_delta",
            "mean_action_gap",
            "dx_m",
            "dy_m",
            "lateral_drift_ratio",
            "contact_fraction",
            "pulse_ticks_observed",
        ):
            if key in rs[0]:
                x[key] = fmean(r[key] for r in rs)
        if "decomposed_rewards" in rs[0]:
            x["decomposed_rewards"] = {
                key: fmean(r["decomposed_rewards"][key] for r in rs)
                for key in rs[0]["decomposed_rewards"]
            }
            x["push_ticks"] = sorted({r["push_tick"] for r in rs if r["push_tick"] >= 0})
            x["push_exposed"] = sum(r["pulse_ticks_observed"] > 0 for r in rs)
            x["early_window_n"] = sum(r["steps"] >= 25 for r in rs)
            for key in ("first_25_tracking_rmse", "first_25_reach_m"):
                x[key] = (
                    fmean(r[key] for r in rs if r[key] is not None) if x["early_window_n"] else None
                )
        results.append(x)
    return results


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(dest="stage", required=True)
    for name in ("baseline", "teacher", "probe", "student", "audit", "video", "verify"):
        s = subs.add_parser(name)
        s.add_argument("out", type=Path)
        if name in ("baseline", "teacher", "student", "video"):
            s.add_argument("--seed", type=int, default={"student": 11, "video": 100}.get(name, 0))
        if name in ("baseline", "audit", "probe"):
            s.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
        if name == "baseline":
            s.add_argument("--steps", type=int, default=2048)
            s.add_argument("--envs", type=int, default=2)
            s.add_argument("--imitate", action="store_true")
        if name == "teacher":
            s.add_argument("--updates", type=int, default=2)
            s.add_argument("--batch", type=int, default=4)
            s.add_argument("--horizon", type=int, default=16)
            s.add_argument("--amp", action="store_true")
            s.add_argument("--reference", type=Path)
            s.add_argument("--resume", action="store_true")
        if name == "student":
            s.add_argument("--rounds", type=int, default=2)
            s.add_argument("--samples", type=int, default=256)
            s.add_argument("--epochs", type=int, default=3)
            s.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
        if name == "probe":
            s.add_argument("--horizon", type=int, default=250)
        if name in ("audit", "video"):
            s.add_argument("--horizon", type=int, default=250)
            s.add_argument("--pushes", type=float, nargs="+", default=[1.0])
    return ap.parse_args()


def _versions():
    result = {
        "python": sys.version.split()[0],
        "system": platform.system(),
        "machine": platform.machine(),
    }
    for pkg in (
        "numpy",
        "torch",
        "mujoco",
        "mujoco-mjx",
        "jax",
        "jaxlib",
        "jax-cuda12-plugin",
        "jax-cuda12-pjrt",
        "jax-cuda13-plugin",
        "jax-cuda13-pjrt",
        "flax",
        "optax",
        "onnxruntime",
        "stable-baselines3",
        "gymnasium",
    ):
        try:
            result[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return result


def _revision():
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def verify(path):
    doc = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if not doc.get("sha256"):
        raise ValueError("Empty manifest")
    for name, sha in doc["sha256"].items():
        if Path(name).name != name or digest(path / name) != sha:
            raise ValueError(f"Artifact mismatch: {name}")
    return doc


def main():
    a = parse()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if a.stage == "verify":
        print("Verified", len(verify(out)["sha256"]), "files")
        return
    old = verify(out) if (out / "manifest.json").exists() else {"history": []}
    if a.stage == "baseline":
        from .control import evaluate, train
        from .policy import distill

        report = train(out, steps=a.steps, seed=a.seed, n_envs=a.envs)
        if a.imitate:
            report["cloning"] = distill(out / "policy.zip", out, seed=a.seed + 10)
        rows = evaluate(
            out / "policy.zip",
            seeds=a.seeds,
            delays=[0, 1, 2],
            student_path=out / "student.npz" if a.imitate else None,
        )
        save(out / "baseline_episodes.json", rows)
        report["summary"] = summary(rows)
        save(out / "baseline.json", report)
    elif a.stage == "teacher":
        from .teacher import train

        if (out / "student.onnx").exists():
            raise ValueError("Start a fresh run before modifying a distilled teacher")
        report = train(
            out,
            updates=a.updates,
            batch=a.batch,
            horizon=a.horizon,
            seed=a.seed,
            amp=a.amp,
            reference=a.reference,
            resume=a.resume,
        )
        report = {**report, "metrics": report["metrics"][-1]}
    elif a.stage == "probe":
        from .experiment import probe

        t = json.loads((out / "teacher.json").read_text(encoding="utf-8"))
        rows = probe(out, a.seeds, a.horizon)
        # Preserve each evaluated checkpoint before a cumulative resume replaces it.
        payload = (out / "teacher.msgpack").read_bytes()
        snapshot = out / f"probe_{t['updates']}.msgpack"
        if snapshot.exists() and snapshot.read_bytes() != payload:
            raise ValueError("Refusing to replace a different probe checkpoint")
        if not snapshot.exists():
            temp = snapshot.with_suffix(".partial")
            temp.write_bytes(payload)
            temp.replace(snapshot)
        report = dict(
            steps=t["steps"],
            checkpoint=digest(snapshot),
            means=summary(rows),
            training_seed=t["seed"],
            prior=t["prior"],
            horizon=a.horizon,
        )
        save(out / f"probe_{t['updates']}.json", {**report, "episodes": rows})
    elif a.stage == "student":
        from .student import fit
        from .teacher import load_teacher

        report = fit(
            load_teacher(out),
            out,
            rounds=a.rounds,
            samples=a.samples,
            epochs=a.epochs,
            seed=a.seed,
            device=a.device,
        )
        save(out / "student_metrics.json", report)
    elif a.stage == "audit":
        from .experiment import sweep

        if (out / "episodes.json").exists():
            raise FileExistsError("Use a fresh evaluation directory with a copy of both models")
        rows = sweep(out, a.seeds, a.horizon, a.pushes)
        save(out / "episodes.json", rows)
        report = [
            {"push_scale": p, "conditions": summary([r for r in rows if r["push_scale"] == p])}
            for p in a.pushes
        ]
        save(out / "summary.json", report)
    elif a.stage == "video":
        from .experiment import video

        report = video(out, a.seed, a.horizon, a.pushes[0])
    paths = [
        p
        for p in out.iterdir()
        if p.is_file()
        and p.name != "manifest.json"
        and p.suffix in {".npz", ".msgpack", ".zip", ".json", ".mp4", ".onnx"}
    ]
    entry = {
        "command": sys.argv[1:],
        "seconds": round(time.perf_counter() - start, 3),
        "versions": _versions(),
        "git_sha": _revision(),
        "budgets": report.get("budgets") if isinstance(report, dict) else None,
        "source": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    save(
        out / "manifest.json",
        {"history": [*old["history"], entry], "sha256": {p.name: digest(p) for p in paths}},
    )
    print(json.dumps(report, indent=2, allow_nan=False))

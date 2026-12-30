"""Compare perturbed and clean demonstrations on the same retained starts and label count."""

import argparse
from pathlib import Path
from statistics import fmean

import numpy as np

from stridecheck.cli import digest, save
from stridecheck.motion import PLAN, plan
from stridecheck.tracker import expert, fit, linearize, roll, student


def challenge(root, source):
    root.mkdir(parents=True, exist_ok=False)
    settings = dict(
        protocol="feedback-coverage-v1",
        plan=PLAN,
        train=list(range(500, 692)),
        evaluation=list(range(921, 941)),
        retain_if="both upright at 250 with RMSE below 0.33",
        mixed_conditions=["clean", "delay20", "pulse", "both"],
        noise_sd=0.02,
        evaluation_conditions=["clean", "delay20", "pulse", "both", "delay40"],
    )
    save(root / "design.json", settings)
    commands = plan(source)
    teacher = expert(commands, linearize(commands))
    training = []
    data = {"clean": ([], []), "mixed": ([], [])}
    for i, s in enumerate(settings["train"]):
        assignments = {"clean": (0, 0), "mixed": (i % 2, (i // 2) % 2)}
        pair = {
            arm: roll(teacher, s, delay=d, pulse=p, noise=settings["noise_sd"])
            for arm, (d, p) in assignments.items()
        }
        keep = all(r[0]["truncated"] and r[0]["tracking_rmse"] < 0.33 for r in pair.values())
        for arm, (r, x, y, _, _) in pair.items():
            training.append(dict(r, arm=arm, retained=keep))
            if keep:
                data[arm][0].append(x)
                data[arm][1].append(y)
        if (i + 1) % 32 == 0:
            print(i + 1, len(data["clean"][0]), "retained pairs", flush=True)
            save(root / "training.json", training)
    actors = {"lqr": teacher}
    summary = {"budget": {}, "evaluation": {}}
    for arm, (xs, ys) in data.items():
        summary["budget"][arm] = dict(
            queried=sum(r["steps"] for r in training if r["arm"] == arm),
            retained=250 * len(xs),
            retained_starts=len(xs),
        )
        file = root / (arm + ".npz")
        np.savez_compressed(file, **fit(np.stack(xs), np.stack(ys)))
        with np.load(file, allow_pickle=False) as weights:
            actors[arm] = student(weights)
    rows = []
    for cond, (d, p) in zip(
        settings["evaluation_conditions"], [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0)], strict=True
    ):
        results = {}
        for name, policy in actors.items():
            group = [
                dict(roll(policy, s, delay=d, pulse=p)[0], condition=cond, policy=name)
                for s in settings["evaluation"]
            ]
            rows.extend(group)
            results[name] = dict(
                n=len(group),
                passes=sum(int(r["walking"]) for r in group),
                upright=sum(int(r["truncated"]) for r in group),
                **{
                    k: fmean(r[k] for r in group)
                    for k in ("steps", "tracking_rmse", "mean_reach_error")
                },
            )
        summary["evaluation"][cond] = results
        print(cond, results, flush=True)
    save(root / "episodes.json", rows)
    save(root / "summary.json", summary)
    save(
        root / "manifest.json",
        dict(history=[settings], sha256={p.name: digest(p) for p in root.iterdir() if p.is_file()}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("results/development/steps"))
    args = parser.parse_args()
    challenge(args.output, args.source)

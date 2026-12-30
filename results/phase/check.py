"""Recount the six M2 fits from the released scalar rows using only the standard library."""

import csv
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FITS = {f"{arm}-s{s}": (arm, s) for arm in ("tracking", "task") for s in range(3)}
POINTS = [0, 20, 40, 80, 120, 160, 240, 320, 480]
DEV = range(81, 86)
TRANSFER = range(1001, 1021)
CONTROLS = ("tape", "neutral", "cpg", "uniform")
TREATMENTS = {
    "clean": (0, 0),
    "delay20": (20, 0),
    "pulse": (0, 1),
    "both": (20, 1),
    "delay40": (40, 0),
}
PLAN = dict(
    points=POINTS,
    mode="phase",
    batch=64,
    horizon=8,
    epochs=4,
    minibatch=256,
    protocol="phase-ppo-v1",
    gamma=0.98,
    gae=0.95,
    clip=0.2,
    noise=0.27,
    lr=0.09,
    reference="601a26e72c173a2fc355a36fe5e3cae6c141bb190970de447c4aee0a24c9264b",
)


def require(test, why):
    if not test:
        raise ValueError(why)


def expected():
    for fit in FITS:
        for seed in (*DEV, *TRANSFER):
            for point in POINTS if seed in DEV else (0, 480):
                yield fit, seed, "ppo", point, "clean"
            yield fit, seed, "clock", 480, "clean"
            for policy in CONTROLS:
                yield fit, seed, policy, -1, "clean"
            if seed in TRANSFER:
                for condition in TREATMENTS:
                    if condition != "clean":
                        yield fit, seed, "ppo", 480, condition


def verify():
    manifest = json.loads((ROOT / "sha256.json").read_text())
    require(
        set(manifest)
        == {
            "learning.csv",
            "episodes.csv",
            "plans.json",
            "direct.json",
            "pilots.csv",
            "repeat-diff.json",
            "protocol.txt",
        },
        "Phase table roster changed",
    )
    for name, sha in manifest.items():
        require(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha,
            f"Changed phase file {name}",
        )
    plans = json.loads((ROOT / "plans.json").read_text(encoding="utf8"))
    require(plans.keys() == FITS.keys(), "Expected three fitted seeds for each arm")
    for fit, (arm, seed) in FITS.items():
        p = plans[fit]
        require(all(p[k] == v for k, v in dict(PLAN, arm=arm, seed=seed).items()), f"{fit} plan")
        require(p["source"] == plans["task-s0"]["source"], f"{fit} changed training source")
    pkg = ROOT.parents[1] / "src" / "stridecheck"
    for name, sha in plans["task-s0"]["source"].items():
        path = pkg / "phase" / name if name in {"ppo.py", "native.py", "step.c"} else pkg / name
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == sha, f"Changed training code {name}"
        )
    remaining = set(expected())
    starts, weights, controls, rows = {}, {}, {}, {}
    with (ROOT / "episodes.csv").open(newline="", encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            fit, seed, policy, u, c = (
                r["fit"],
                int(r["seed"]),
                r["policy"],
                int(r["update"]),
                r["condition"],
            )
            key = fit, seed, policy, u, c
            require(key in remaining, f"Unexpected or duplicate {key}")
            remaining.remove(key)
            require(
                (r["arm"], int(r["fit_seed"])) == FITS[fit] and r["mode"] == "phase", f"Fit {key}"
            )
            require(r["split"] == ("development" if seed in DEV else "transfer"), f"Split {key}")
            require(
                int(r["train_steps"]) == max(u, 0) * 512
                and int(r["optimizer_steps"]) == max(u, 0) * 8,
                f"Budget {key}",
            )
            for k in ("start_sha256", "trace_sha256", "checkpoint_sha256"):
                require(re.fullmatch("[a-f0-9]{64}", r[k]), f"{k} {key}")
            onset = int(r["pulse_start_tick"])
            reset = (r["start_sha256"], onset)
            require(20 <= onset < 80 and starts.setdefault(seed, reset) == reset, f"Reset {key}")
            source = (fit, u) if u >= 0 else policy
            sha = r["checkpoint_sha256"]
            require(weights.setdefault(source, sha) == sha, f"Checkpoint {key}")
            if policy == "tape":
                require(sha == PLAN["reference"], "Wrong tape")
            if policy in ("uniform", "cpg"):
                module = "ppo.py" if policy == "uniform" else "gait.py"
                require(sha == plans[fit]["source"][module], f"Control source {key}")
            if policy in CONTROLS or u == 0:
                # The zero-weight initial policy should reproduce neutral exactly.
                control_key = ("neutral" if u == 0 else policy, seed)
                control = (r["trace_sha256"], r["walking"])
                require(controls.setdefault(control_key, control) == control, f"Control {key}")
            steps = int(r["steps"])
            require(
                all(r[k] in {"True", "False"} for k in ("walking", "terminated", "truncated")),
                f"Flags {key}",
            )
            cap = r["truncated"] == "True"
            require(
                1 <= steps <= 250
                and cap != (r["terminated"] == "True")
                and (not cap or steps == 250)
                and (cap or r["walking"] == "False"),
                f"Ending {key}",
            )
            delay, pulse = TREATMENTS[c]
            require(
                float(r["friction"]) == 0.8
                and (int(r["delay_ms"]), int(r["pulse"])) == (delay, pulse),
                f"Treatment {key}",
            )
            delivered = pulse * max(0, min(3, steps - onset))
            impulse = float(r["impulse_ns"])
            require(
                int(r["pulse_ticks"]) == delivered
                and math.isfinite(impulse)
                and (impulse > 0 if delivered else impulse == 0),
                f"Pulse exposure {key}",
            )
            rows[key] = r["walking"] == "True"
    require(not remaining and len(rows) == 1740, f"Missing {len(remaining)} episodes")
    require(len({s[0] for s in starts.values()}) == 25, "Reset hashes reused across seeds")
    return rows


def pair(a, b):
    return f"{len(a - b)}/{len(b - a)}"


def main():
    rows = verify()

    def passes(fit, policy="ppo", u=480, condition="clean", seeds=TRANSFER):
        return {s for s in seeds if rows[fit, s, policy, u, condition]}

    print("Verified 6 fits x 290 episodes. Recounting recorded walking labels.")
    print("Switch timing is absent from the CSV. This check cannot reconstruct the gait screen.")
    print("Development passes out of 5 at updates", *POINTS)
    for fit in FITS:
        print(f"{fit:12}", *(len(passes(fit, u=u, seeds=DEV)) for u in POINTS))
    print(
        "Transfer passes out of 20. Each control shows passes and paired final-only/control-only."
    )
    comparators = {"initial": ("ppo", 0), "clock": ("clock", 480), **{p: (p, -1) for p in CONTROLS}}
    print("Fit          Final", *(f"{k:>11}" for k in comparators))
    for fit in FITS:
        final = passes(fit)
        baselines = [passes(fit, p, u) for p, u in comparators.values()]
        print(f"{fit:12} {len(final):5}", *(f"{len(b):3} {pair(final, b):>7}" for b in baselines))
    conditions = list(TREATMENTS)[1:]
    print("Transfer stress passes out of 20 with stress-only/clean-only.")
    print("Fit         ", *(f"{k:>11}" for k in conditions))
    for fit in FITS:
        clean = passes(fit)
        stress = [passes(fit, condition=c) for c in conditions]
        print(f"{fit:12}", *(f"{len(s):3} {pair(s, clean):>7}" for s in stress))
    print("Paired tracking-only/task-only passes over the same 20 resets.")
    print("Training seed", *(f"{k:>9}" for k in TREATMENTS))
    for s in range(3):
        print(
            f"{s:13}",
            *(
                f"{pair(passes(f'tracking-s{s}', condition=c), passes(f'task-s{s}', condition=c)):>9}"
                for c in TREATMENTS
            ),
        )


if __name__ == "__main__":
    main()

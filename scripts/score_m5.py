"""Recompute development endpoints and draft a locked M5 plan without touching test starts."""

import argparse
import csv
from pathlib import Path

from stridecheck.analysis import read
from stridecheck.cli import digest, save, verify
from stridecheck.stress import (
    FRICTIONS,
    HORIZON,
    KEYS,
    LOADS,
    PUSHES,
    RULE,
    SECONDS,
    audited,
)
from stridecheck.stress_analysis import combine


def _preflight(runs, decision, gait):
    """Require an independently recomputed gate on the same exact checkpoint identities."""
    from stridecheck.gait import qualify

    fits = decision["fits"]
    roster = {p["roster"]["config"]["seed"]: p["roster"] for p, _, _ in runs}
    m2 = qualify([read(f) for f in gait]) if gait else None
    if m2 and m2["checkpoints"] != [fits[s]["teacher"] for s in sorted(fits)]:
        raise ValueError("M2 qualification and development identities disagree")
    return dict(
        proposal="M5-sealed-v2",
        execution_enabled=False,
        starts_pending_contamination_review=[301, 302, 303],
        frictions=FRICTIONS,
        delays_ms=[0, 40],
        pulse_scales=PUSHES,
        load_z_n=LOADS,
        rules=RULE,
        cells_per_policy_per_fit=48,
        roster=roster,
        development_candidate=decision["candidate_for_review"],
        m2=m2,
        blockers=[
            *([] if decision["candidate_for_review"] else ["Three development screens required"]),
            *([] if m2 and m2["qualified"] else ["Qualified M2 cohort required"]),
            "Audit prior use of proposed test starts, freeze protocol and review roster",
            "Independent review and explicit authorization for a separate test runner",
        ],
    )


def _figure(runs, file):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(runs), 3, figsize=(13, 3.9 * len(runs)), squeeze=False, layout="constrained"
    )
    colors = {"temporal": "#18796c", "delay": "#ca5926"}
    for (plan, rows, report), (fall, loads, delta) in zip(runs, axes, strict=True):
        seed = plan["roster"]["config"]["seed"]
        for name in colors:
            trials = [r for r in rows if r["policy"] == name and r["delay_ms"] == 40]
            times = range(0, HORIZON + 1)
            ys = [sum(r["steps"] > t or r["survived"] for r in trials) for t in times]
            fall.step(
                [t * SECONDS for t in times], ys, where="post", label=name, color=colors[name]
            )
        fall.set(
            xlabel="Simulated time (s)",
            ylabel="Upright out of 24",
            title=f"Fit {seed}   |   40 ms",
            ylim=(-1, 25),
        )
        fall.axvline(RULE["load_start_tick"] * SECONDS, linestyle=":", color="#64748b")
        fall.legend(frameon=False)
        policies = report["policies"]
        loads.barh(
            list(policies), [p["received_load"]["n"] for p in policies.values()], color="#456584"
        )
        loads.set(
            xlabel="Exposed out of 24 assignments",
            title="Hand load   |   0 and 40 ms",
            xlim=(0, 24),
        )
        effects = report["paired"]["delay_minus_temporal"]
        xs = [int(ms) for ms in effects]
        ys = [e["survival_pp"] for e in effects.values()]
        delta.axhline(0, color="#64748b", lw=0.8)
        delta.axhline(100 * RULE["minimum_survivor_gain_of_24"] / 24, color="#64748b", ls=":")
        delta.scatter(xs, ys, color="#ca5926")
        delta.set(
            xlabel="Delay (ms)",
            ylabel="Survival difference (pp)",
            title="Delay-trained minus temporal",
            xticks=xs,
            ylim=(min(-17, min(ys) - 5), max(17, max(ys) + 5)),
        )
        for ax in (fall, loads, delta):
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("StrideCheck M5   /   Development only", x=0.01, ha="left", size=16, weight="bold")
    fig.savefig(file, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh score directory")
    parser.add_argument("runs", nargs="+", type=Path, help="One M5 student rehearsal or all three")
    parser.add_argument(
        "--gait", type=Path, nargs=3, help="Three exact M2 score JSONs for a dry gate check"
    )
    parser.add_argument("--no-plot", action="store_true", help="Use without the plots extra")
    args = parser.parse_args()
    paths = args.runs
    runs = [audited(path) for path in paths]
    source = [verify(path)["history"][0]["source"] for path in paths]
    if any(x != source[0] for x in source):
        raise ValueError("Mixed package sources across fits")
    decision = combine(runs)
    plan = _preflight(runs, decision, args.gait)
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    save(out / "decision.json", decision)
    save(out / "sealed-proposal.json", plan)
    columns = [
        "fit",
        "policy",
        *KEYS,
        "steps",
        "survived",
        "push_ticks",
        "load_ticks",
        "recovery",
        "tracking_rmse",
        "mean_reach_error",
        "first_25_tracking_rmse",
        "first_25_reach_m",
        "mean_issued_delta",
        "mean_applied_delta",
        "mean_action_gap",
        "dx_m",
        "dy_m",
    ]
    with (out / "episodes.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for config, rows, _ in runs:
            for row in rows:
                writer.writerow(dict(fit=config["roster"]["config"]["seed"], **row))
    if not args.no_plot:
        _figure(runs, out / "exposure.png")
    save(
        out / "manifest.json",
        dict(
            history=[
                dict(
                    input_manifests=[digest(p / "manifest.json") for p in paths],
                    script=digest(__file__),
                    gait_reports=[digest(p) for p in args.gait or []],
                )
            ],
            sha256={p.name: digest(p) for p in out.iterdir()},
        ),
    )
    verify(out)
    for seed, info in decision["fits"].items():
        print("Fit", seed, "D minus B", info["primary"]["survival_pp"], "pp", info["checks"])
    print("Median", decision["median_pp"], "pp. Held-out execution disabled.")


if __name__ == "__main__":
    main()

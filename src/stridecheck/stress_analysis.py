"""Paired reductions on M5 trajectories. Each teacher fit is one experimental unit."""

from collections import Counter
from statistics import fmean, median

from .stress import KEYS, RULE, SECONDS, SWEEP, _outcomes

COMPARISONS = (
    ("delay", "temporal"),
    ("temporal", "bc"),
    ("temporal", "single"),
    ("temporal", "mlp"),
    ("temporal", "staged"),
    ("delay_bc", "bc"),
)
METRICS = (
    "steps",
    "mean_issued_delta",
    "mean_applied_delta",
    "mean_action_gap",
    "first_25_tracking_rmse",
    "first_25_reach_m",
    "dx_m",
    "dy_m",
)


def _limit(rate):
    """First failure ends the contiguous passing prefix, even on a non-monotone curve."""
    last = None
    for d in SWEEP:
        if rate[str(20 * d)]["survival_rate"] < 0.5:
            return {"delay_ms": last, "lower_bound": False}
        last = 20 * d
    return {"delay_ms": last, "lower_bound": True}


def _paired(a, b):
    if len(a) != 24 or len(b) != 24 or a.keys() != b.keys():
        raise ValueError("Expected exactly 24 paired assignments at each delay")
    pairs = [(a[k], b[k]) for k in sorted(a)]
    wins = sum(x["survived"] and not y["survived"] for x, y in pairs)
    losses = sum(y["survived"] and not x["survived"] for x, y in pairs)
    complete = [(x, y) for x, y in pairs if min(x["steps"], y["steps"]) >= RULE["early_ticks"]]
    deltas = {}
    for k in METRICS:
        matched = complete if k.startswith("first_") else pairs
        deltas[k] = fmean(x[k] - y[k] for x, y in matched) if matched else None
    return dict(
        first=_outcomes(list(a.values())),
        second=_outcomes(list(b.values())),
        wins=wins,
        losses=losses,
        tied=24 - wins - losses,
        survival_pp=100 * (wins - losses) / 24,
        mean_restricted_seconds=deltas["steps"] * SECONDS,
        early_complete_pairs=len(complete),
        differences=deltas,
    )


def _guardrails(d, b):
    """Nominal three starts. Cap failures are explicit even if they lasted all 250 ticks."""
    a, c = ([cell[k] for k in sorted(cell) if k[1:] == (0.8, 0, 0, 0)] for cell in (d, b))
    if len(a) != 3 or len(c) != 3:
        raise ValueError("Incomplete nominal cells")
    required = RULE["nominal_survivors_required_each"]
    summary = dict(delay=_outcomes(a), temporal=_outcomes(c))
    checks = {"nominal_survival": all(s["survivors"] == required for s in summary.values())}
    for name, key, units in (
        ("tracking", "tracking_rmse", "m_s"),
        ("reach", "mean_reach_error", "m"),
    ):
        limit = RULE[f"nominal_mean_{name}_ceiling_{units}"]
        margin = RULE[f"nominal_{name}_margin_{units}"]
        x, y = (fmean(r[key] for r in block) for block in (a, c))
        summary["delay"][key], summary["temporal"][key] = x, y
        checks[name] = max(x, y) <= limit and x - y <= margin
    return dict(nominal=summary, checks=checks)


def _failure(d, b):
    candidates = [k for k in d if d[k]["terminated"]]
    if not candidates:
        return None
    key = min(
        candidates,
        key=lambda k: (
            int(d[k]["survived"]) - int(b[k]["survived"]),
            d[k]["steps"] - b[k]["steps"],
            d[k]["steps"],
            k,
        ),
    )
    return dict(
        condition=dict(zip(KEYS, key, strict=True)),
        delay_steps=d[key]["steps"],
        temporal_steps=b[key]["steps"],
    )


def analyze(rows, models, delays):
    groups = {(name, 20 * delay): {} for name in models for delay in delays}
    for r in rows:
        key = tuple(r[k] for k in KEYS)
        groups[r["policy"], r["delay_ms"]][key] = r
    limits, stats = {}, {}
    for name in models:
        stats[name] = {}
        for delay in delays:
            subset = list(groups[name, delay * 20].values())
            if len(subset) != 24:
                raise ValueError("Incomplete delay stratum")
            assigned = [r for r in subset if r["load_z_n"]]
            loaded = [r for r in assigned if r["load_ticks"]]
            pushed = [r for r in subset if r["push_scale"]]
            stats[name][str(delay * 20)] = {
                **_outcomes(subset),
                "mean_restricted_seconds": fmean(r["steps"] for r in subset) * SECONDS,
                "shortest_seconds": min(r["steps"] for r in subset) * SECONDS,
                "load_assignments": len(assigned),
                "load_recipients": len(loaded),
                "falls_before_load": len(assigned) - len(loaded),
                "loaded_seconds": sum(r["load_ticks"] for r in loaded) * SECONDS,
                "loaded_tracking_rmse": fmean(r["loaded_tracking_rmse"] for r in loaded)
                if loaded
                else None,
                "loaded_reach_m": fmean(r["loaded_mean_reach_error"] for r in loaded)
                if loaded
                else None,
                "recovery_counts": dict(Counter(r["recovery"] for r in pushed)),
            }
        if tuple(delays) == SWEEP:
            limits[name] = _limit(stats[name])
    contrasts = {
        f"{a}_minus_{b}": {
            str(20 * d): _paired(groups[a, 20 * d], groups[b, 20 * d]) for d in delays
        }
        for a, b in COMPARISONS
        if a in models and b in models
    }
    result = dict(by_delay_ms=stats, contiguous_50_percent=limits, paired=contrasts)
    if "delay" in models:
        primary = contrasts["delay_minus_temporal"]["40"]
        guard = _guardrails(groups["delay", 0], groups["temporal", 0])
        guard["checks"]["minimum_effect"] = (
            primary["wins"] - primary["losses"] >= RULE["minimum_survivor_gain_of_24"]
        )
        result.update(
            **guard,
            adverse=_failure(groups["delay", 40], groups["temporal", 40]),
            development_screen=all(guard["checks"].values()),
        )
    if "delay_bc" in models:
        result["delay_by_aggregation_pp"] = {
            str(20 * d): (
                contrasts["delay_minus_temporal"][str(20 * d)]["survival_pp"]
                - contrasts["delay_bc_minus_bc"][str(20 * d)]["survival_pp"]
            )
            for d in delays
        }
    return result


def combine(runs):
    """Only combine independent seeds with the same treatment, budget and evaluation roster."""
    if len(runs) not in (1, 3):
        raise ValueError("Supply a single rehearsal or the complete three-fit cohort")
    reference = runs[0][0]
    fits, identities = {}, set()
    for plan, _, report in runs:
        r, base = plan["roster"], reference["roster"]
        seed = r["config"]["seed"]

        def training(arm):
            return {k: v for k, v in arm["config"].items() if k != "seed"}

        if (
            "delay" not in r["models"]
            or seed in fits
            or r["models"]["teacher"] in identities
            or plan["delays"] != reference["delays"]
            or training(r) != training(base)
            or r["teacher"]["transitions"] != base["teacher"]["transitions"]
            or any(r[k] != base[k] for k in ("budgets", "student_protocol", "full"))
            or (len(runs) == 3 and (not r["full"] or r["student_seed"] != 11 + seed))
        ):
            raise ValueError("Invalid or unmatched teacher/student cohort")
        identities.add(r["models"]["teacher"])
        p = report["paired"]["delay_minus_temporal"]["40"]
        fits[seed] = dict(
            teacher=r["models"]["teacher"],
            student_seed=r["student_seed"],
            primary=p,
            checks=report["checks"],
            adverse=report["adverse"],
        )
    if len(runs) == 3 and set(fits) != {0, 1, 2}:
        raise ValueError("Expected teacher seeds 0, 1, 2")
    values = [f["primary"]["survival_pp"] for f in fits.values()]
    return dict(
        scope="development only",
        fits=fits,
        median_pp=median(values),
        range_pp=[min(values), max(values)],
        candidate_for_review=len(fits) == 3
        and all(all(f["checks"].values()) for f in fits.values()),
    )

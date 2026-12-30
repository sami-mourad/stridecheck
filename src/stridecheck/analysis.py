"""Matched native replay. Reset seeds are repeated measures within one fitted teacher."""

import json
from collections import defaultdict
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import fmean, median

import numpy as np

from .cli import digest, verify
from .m1audit import CELLS, DELAYS, FRICTIONS, POLICIES

N_BOOT = 10_000
M1_GRID = frozenset(key[1:] for key in CELLS)
NOMINAL = (0.8, 0, 0.0)


def _invalid(value):
    raise ValueError(f"Non-finite JSON constant {value}")


def read(path):
    def number(s):
        x = float(s)
        return x if isfinite(x) else _invalid(s)

    return json.loads(
        Path(path).read_text(encoding="utf8"), parse_constant=_invalid, parse_float=number
    )


def bootstrap_median_ci(seed_deltas):
    """One paired difference per independent training seed. Suppress intervals for n < 2."""
    values = np.asarray(list(seed_deltas.values()), dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Need finite seed deltas")
    ci = None
    if len(values) > 1:
        draws = np.random.default_rng(42).choice(values, (N_BOOT, len(values)))
        ci = np.percentile(np.median(draws, axis=1), [2.5, 97.5]).tolist()
    return dict(per_training_seed=seed_deltas, median=float(np.median(values)), ci95=ci)


def _check_start(a, b, *, same_force=True):
    fields = ["seed", "command", "chest_mass_factor", "pulse_start_tick", "horizon"]
    if same_force:
        fields.append("pulse_xy_newtons")
    if any(a.get(k) != b.get(k) for k in fields):
        raise ValueError(f"Different starts for reset {a['seed']}")


def paired_grid(rows, policies=None, *, expected=None):
    """Default to the frozen M1 roster. For custom studies pass policies and their design."""
    if policies is None:
        policies = POLICIES
        if expected is None:
            expected = M1_GRID
    grid = {}
    for row in rows:
        key = (row["seed"], row["friction"], row["delay_ms"], row["push_scale"])
        cell = grid.setdefault(key, {})
        name = row["policy"]
        if name in cell:
            raise ValueError(f"Duplicate {name} at {key}")
        if row["delay_ms"] != 20 * row["delay"] or row["steps"] < 1:
            raise ValueError(f"Invalid delay units or duration at {key}")
        if bool(row["terminated"]) == bool(row["truncated"]):
            raise ValueError(f"Inconsistent boundary flags at {key}")
        if "horizon" in row and (
            row["steps"] > row["horizon"] or (row["truncated"] and row["steps"] != row["horizon"])
        ):
            raise ValueError(f"Inconsistent horizon at {key}")
        if row["push_scale"]:
            onset = row.get("push_tick", row.get("pulse_start_tick"))
            if onset is None or onset < 0 or onset != row.get("pulse_start_tick", onset):
                raise ValueError("Missing or inconsistent pulse onset")
            exposure = min(3, max(0, row["steps"] - onset))
            if row.get("pulse_ticks_observed", exposure) != exposure:
                raise ValueError("Inconsistent pulse exposure")
        if cell:
            _check_start(next(iter(cell.values())), row)
        cell[name] = row
    if not grid:
        raise ValueError("No episodes")
    if expected is not None and set(grid) != set(expected):
        raise ValueError(
            "incomplete M1 grid" if expected == M1_GRID else "Grid disagrees with declared design"
        )
    for k in product(*(set(col) for col in zip(*grid, strict=True))):
        if set(grid.get(k, {})) != set(policies):
            raise ValueError(f"Missing or unexpected controller at {k}")
    return grid


def probe_series(path):
    """Compare checkpoint probes on identical starts. Preserve unverified historical IDs."""
    path = Path(path)
    manifest = verify(path) if (path / "manifest.json").exists() else None
    teacher = read(path / "teacher.json")
    points = []
    starts = None
    for file in path.glob("probe_*.json"):
        report = read(file)
        update = int(file.stem.split("_")[-1])
        if (
            update > teacher["updates"]
            or report["steps"] != teacher["batch"] * teacher["horizon"] * update
        ):
            raise ValueError("Probe training budget mismatch")
        if (
            report.get("prior", teacher["prior"]) != teacher["prior"]
            or report.get("training_seed", teacher["seed"]) != teacher["seed"]
        ):
            raise ValueError("Probe training identity mismatch")
        checkpoint = file.with_suffix(".msgpack")
        if not checkpoint.exists() and update == teacher["updates"]:
            checkpoint = path / "teacher.msgpack"
        verified = checkpoint.exists()
        if verified and digest(checkpoint) != report["checkpoint"]:
            raise ValueError("Probe checkpoint digest mismatch")
        if manifest and (
            file.name not in manifest["sha256"]
            or (verified and checkpoint.name not in manifest["sha256"])
        ):
            raise ValueError("Untracked probe artifacts")
        grid = paired_grid(report["episodes"], ("teacher", "neutral"))
        if any(key[1:] != NOMINAL for key in grid):
            raise ValueError("Unexpected probe conditions")
        if starts is None:
            starts = grid
        if set(starts) != set(grid):
            raise ValueError("Different probe reset sets")
        pairs = []
        for k in sorted(grid):
            _check_start(starts[k]["neutral"], grid[k]["neutral"])
            pairs.append((grid[k]["teacher"], grid[k]["neutral"]))
        points.append(
            dict(
                steps=report["steps"],
                checkpoint=report["checkpoint"],
                verified_against_weights=verified,
                training_seed=teacher["seed"],
                prior=teacher["prior"],
                n=len(pairs),
                teacher_minus_neutral=_contrast(pairs),
            )
        )
    if not points or len({p["steps"] for p in points}) != len(points):
        raise ValueError("Missing or duplicate probe point")
    return sorted(points, key=lambda x: x["steps"])


def _load(path):
    path = Path(path)
    manifest = verify(path) if (path / "manifest.json").exists() else None
    required = ["teacher.json", "episodes.json"]
    if (path / "student_metrics.json").exists():
        required.append("student_metrics.json")
    if manifest and not set(required) <= manifest["sha256"].keys():
        raise ValueError("Inputs absent from manifest")
    t = read(path / "teacher.json")
    if t["steps"] != t["batch"] * t["horizon"] * t["updates"]:
        raise ValueError("Teacher budget mismatch")
    data = read(path / "episodes.json")
    rows = data["episodes"] if isinstance(data, dict) else data
    # Legacy fixtures without manifests can describe a custom exploratory grid.
    # The CLI's audit always sweeps the same three frictions and delays.
    expected = None
    if manifest:
        for entry in manifest["history"]:
            if entry["command"][0] == "audit":
                declared = {}
                for flag, cast, default in (
                    ("--seeds", int, [100, 101, 102]),
                    ("--pushes", float, [1.0]),
                ):
                    args = entry["command"]
                    values = []
                    if flag in args:
                        for word in args[args.index(flag) + 1 :]:
                            if word.startswith("--"):
                                break
                            values.append(cast(word))
                    else:
                        values = default
                    if not values or len(values) != len(set(values)):
                        raise ValueError(f"Invalid manifest levels for {flag}")
                    declared[flag] = values
                expected = set(
                    product(declared["--seeds"], FRICTIONS, DELAYS, declared["--pushes"])
                )
    if expected is None and any(r.get("horizon") in (50, 250) for r in rows):
        expected = M1_GRID
    grid = paired_grid(rows, POLICIES, expected=expected)
    sm = read(path / "student_metrics.json") if "student_metrics.json" in required else {}
    weights = path / "teacher.msgpack"
    checkpoint = digest(weights) if weights.exists() else None
    if manifest and checkpoint and checkpoint != manifest["sha256"].get("teacher.msgpack"):
        raise ValueError("Teacher not covered by manifest")
    config = {
        k: t.get(k)
        for k in ("batch", "horizon", "updates", "steps", "amp", "prior", "prior_sha256", "backend")
    }
    config["evaluation_horizon"] = sorted({r.get("horizon", 0) for r in rows})
    if len(config["evaluation_horizon"]) != 1:
        raise ValueError("Mixed evaluation horizons")
    if manifest:
        for receipt in manifest["history"]:
            if receipt["command"][0] == "audit":
                args = receipt["command"]
                if "--horizon" in args:
                    expected = int(args[args.index("--horizon") + 1])
                    if config["evaluation_horizon"] not in ([0], [expected]):
                        raise ValueError("Manifest horizon mismatch")
                    config["evaluation_horizon"] = [expected]
    return dict(
        seed=t["seed"],
        config=config,
        checkpoint=checkpoint,
        manifest_verified=bool(manifest),
        grid=grid,
        student=sm,
    )


def _by_seed(paths):
    runs = {}
    for path in paths:
        run = _load(path)
        seed = run["seed"]
        if seed in runs:
            raise ValueError(f"Repeated training seed {seed}")
        if runs:
            first = next(iter(runs.values()))
            if run["config"] != first["config"] or set(run["grid"]) != set(first["grid"]):
                raise ValueError("Incompatible teacher settings or audit grid")
            if run["checkpoint"] and any(
                run["checkpoint"] == r["checkpoint"] for r in runs.values()
            ):
                raise ValueError("Repeated teacher checkpoint")
            for k in ("arch_contract", "epochs_per_round", "budgets"):
                if run["student"].get(k) != first["student"].get(k):
                    raise ValueError("Incompatible student settings")
        runs[seed] = run
    return runs


def _outcomes(rows):
    if not rows:
        return None
    steps = sum(r["steps"] for r in rows)
    falls = sum(r["terminated"] for r in rows)
    early = [r for r in rows if r.get("first_25_reach_m") is not None]
    return dict(
        n=len(rows),
        falls=falls,
        survival_rate=1 - falls / len(rows),
        mean_steps=fmean(r["steps"] for r in rows),
        median_steps=median(r["steps"] for r in rows),
        falls_per_100_ticks=100 * falls / steps,
        mean_return=fmean(r["return"] for r in rows),
        reward_per_tick=sum(r["return"] for r in rows) / steps,
        reach_m=fmean(r["mean_reach_error"] for r in rows),
        tick_weighted_reach_m=sum(r["mean_reach_error"] * r["steps"] for r in rows) / steps,
        tracking_rmse=fmean(r["tracking_rmse"] for r in rows),
        pooled_tracking_rmse=float(
            np.sqrt(sum(r["tracking_rmse"] ** 2 * r["steps"] for r in rows) / steps)
        ),
        early_window_n=len(early),
        first_25_reach_m=fmean(r["first_25_reach_m"] for r in early) if early else None,
        first_25_tracking_rmse=fmean(r["first_25_tracking_rmse"] for r in early) if early else None,
    )


def _contrast(pairs):
    if not pairs:
        return None
    return {
        k: fmean(a[k] - b[k] for a, b in pairs)
        for k in ("steps", "mean_reach_error", "tracking_rmse", "return", "terminated")
    }


def _bc_comparison(run, bc, nominal):
    if bc is None:
        return None
    if (
        not run["checkpoint"]
        or run["checkpoint"] != bc["checkpoint"]
        or run["config"] != bc["config"]
    ):
        raise ValueError("Round-1 comparison needs the same verified teacher weights and settings")
    if set(run["grid"]) != set(bc["grid"]):
        raise ValueError("Round-1 grid mismatch")
    student, clone = run["student"], bc["student"]
    if len(clone.get("rounds", [])) != 1 or len(student.get("rounds", [])) < 2:
        raise ValueError("Expected one BC round and at least two aggregation rounds")
    pairs = []
    for k in nominal:
        a, b = run["grid"][k]["student"], bc["grid"][k]["student"]
        _check_start(a, b)
        pairs.append((a, b))
    keys = ("teacher_queries", "student_grad_steps")
    matched = all(
        student.get("budgets", {}).get(k) is not None
        and student["budgets"][k] == clone.get("budgets", {}).get(k)
        for k in keys
    )
    return dict(
        matched_training_budgets=matched,
        student_budget=student.get("budgets"),
        bc_budget=clone.get("budgets"),
        bc=_outcomes([b for _, b in pairs]),
        aggregation=_outcomes([a for a, _ in pairs]),
        aggregation_minus_bc=_contrast(pairs),
    )


def _sensitivity(grid):
    result = []
    for f, d, p in sorted({k[1:] for k in grid if not k[3]}):
        keys = [k for k in grid if k[1:] == (f, d, p)]
        for name in POLICIES:
            rows = [grid[k][name] for k in keys]
            pairs = []
            for r in rows:
                cell = grid.get((r["seed"], *NOMINAL))
                if cell:
                    _check_start(r, cell[name])
                    pairs.append((r, cell[name]))
            result.append(
                dict(
                    policy=name,
                    friction=f,
                    delay_ms=d,
                    summary=_outcomes(rows),
                    minus_nominal=_contrast(pairs),
                )
            )
    return result


def _recovery(grid):
    """Recovery endpoint is reaching the time limit after exposure. Report missing controls."""
    groups = defaultdict(list)
    for (seed, f, d, p), cell in grid.items():
        if p <= 0:
            continue
        for name, row in cell.items():
            groups[(name, d, p)].append((row, grid.get((seed, f, d, 0), {}).get(name)))
    result = []
    for (name, d, p), rows in sorted(groups.items()):
        valid = []
        pairs = []
        full = 0
        for r, base in rows:
            onset = r.get("push_tick", r.get("pulse_start_tick"))
            if base:
                _check_start(r, base, same_force=False)
                if (r["steps"] > onset) != (base["steps"] > onset):
                    raise ValueError("Pair diverged before pulse exposure")
            if r["steps"] <= onset:
                continue
            valid.append(r)
            full += int(r["steps"] >= onset + 3)
            if base:
                pairs.append((r, base))
        result.append(
            dict(
                policy=name,
                delay_ms=d,
                push_scale=p,
                assigned=len(rows),
                pre_push_dropped=len(rows) - len(valid),
                exposed=len(valid),
                fully_exposed=full,
                horizon_survivors=sum(r["truncated"] for r in valid),
                exposed_outcomes=_outcomes(valid),
                paired_controls=len(pairs),
                push_minus_no_push=_contrast(pairs),
            )
        )
    return result


def analyze(paths, round1=()):
    runs = _by_seed(paths)
    clones = _by_seed(round1)
    if not runs or (clones and set(clones) != set(runs)):
        raise ValueError("Supply one main directory and at most one BC directory per training seed")
    summaries = []
    counterexamples = []
    for seed, run in sorted(runs.items()):
        grid = run["grid"]
        nominal = sorted(k for k in grid if k[1:] == NOMINAL)
        by_policy = {p: _outcomes([grid[k][p] for k in nominal]) for p in POLICIES}
        contrasts = {}
        for name, base in (("teacher", "neutral"), ("student", "teacher"), ("student", "neutral")):
            pairs = [(grid[k][name], grid[k][base]) for k in nominal]
            contrasts[f"{name}_minus_{base}"] = _contrast(pairs)
        for k in nominal:
            cell = grid[k]
            counterexamples.append(
                (cell["student"]["steps"] - cell["teacher"]["steps"], seed, k[0])
            )
        sm = run["student"]
        summaries.append(
            dict(
                train_seed=seed,
                checkpoint=run["checkpoint"],
                manifest_verified=run["manifest_verified"],
                nominal=by_policy,
                contrasts=contrasts,
                round_comparison=_bc_comparison(run, clones.get(seed), nominal),
                sensitivity=_sensitivity(grid),
                push_recovery=_recovery(grid),
                export={
                    k: sm.get(k)
                    for k in (
                        "fit_loss",
                        "holdout_action_mse",
                        "max_abs_export_error",
                        "onnx_cpu_batch1_ms",
                        "budgets",
                    )
                },
            )
        )
    intervals = {}
    worst = None
    paragraph = "Nominal comparison unavailable. Include unpushed trials at 0 ms and friction 0.8."
    if counterexamples:
        for key in summaries[0]["contrasts"]:
            intervals[key] = {
                metric: bootstrap_median_ci(
                    {s["train_seed"]: s["contrasts"][key][metric] for s in summaries}
                )
                for metric in summaries[0]["contrasts"][key]
            }
        delta, seed, reset = min(counterexamples)
        worst = dict(train_seed=seed, reset_seed=reset, delta_ticks=delta)
        estimates = intervals["student_minus_teacher"]

        def describe(metric, scale, unit):
            x = estimates[metric]
            bounds = x["ci95"]
            band = f" [95% CI {scale * bounds[0]:+.2f}, {scale * bounds[1]:+.2f}]" if bounds else ""
            return f"{scale * x['median']:+.2f} {unit}{band}"

        failures = sum(s["nominal"]["student"]["falls"] for s in summaries)
        paragraph = (
            f"{len(runs)} training seed(s), {run['config']['steps']:,} teacher transitions each. "
            + (
                f"Evaluation horizon {run['config']['evaluation_horizon'][0]} ticks. "
                if run["config"]["evaluation_horizon"][0]
                else "Evaluation horizon unknown. "
            )
            + f"At friction 0.8 with no pulse or delay, median paired seed differences "
            f"(student minus teacher) were {describe('steps', 1, 'ticks')} in duration "
            f"and {describe('mean_reach_error', 1000, 'mm')} in reach error. "
            f"The student terminated in {failures}/{len(counterexamples)} trials. "
            f"The smallest duration difference was {delta:+d} ticks at training seed {seed}, reset {reset}. "
            + (
                "One fitted teacher cannot estimate between-seed uncertainty. "
                if len(runs) == 1
                else "Seed bootstrap intervals are exploratory. "
            )
            + "Check equal-duration tracking windows before interpreting full-episode errors."
        )
    return dict(
        config=run["config"],
        runs=summaries,
        bootstrap=dict(resamples=N_BOOT, seed=42, unit="training seed", nominal=intervals),
        worst_nominal_pair=worst,
        minimal_results=paragraph,
    )

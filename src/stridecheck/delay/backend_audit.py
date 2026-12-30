"""Reconcile six native and six MJX CPU fits through the same independent scorer."""

import csv
import math
import shutil
from collections import Counter
from pathlib import Path

from ..analysis import read
from ..cli import digest, save, verify
from . import paired, prefix, train

PROTOCOL = "backend-audit-v1"
SEEDS = (0, 1, 2)
BACKENDS = ("native", "mjx")
FIELDS = ("objective", "kl", "weight", "value_loss", "falls", "mean_tick")
ARTIFACTS = (
    "training.csv",
    "longer.json",
    "prefix.json",
    "solver.json",
    "parity.json",
    "report.json",
)
SWEEP = Path(__file__).resolve().parents[3] / "scripts/sweep_solver.py"


def folders(base, seed):
    return dict(native=base / f"seed-{seed}", mjx=base / f"mjx-seed-{seed}")


def training(matrix, base, probe):
    """Load full histories once. Only the recorded metric columns are required for a recount."""
    rows = []
    for c in probe["cases"]:
        arm, s = c["regime"], c["seed"]
        histories = {}
        checkpoint = {}
        for backend, folder in folders(base, s).items():
            fit = matrix / f"{backend}-{'clean' if arm == 'clean' else 'calibrated'}-{s}"
            plan, receipt, _ = paired._record(fit, arm)
            evidence = read(folder / "plan.json")
            if plan != evidence["plans"][arm] or receipt != evidence["fits"][arm]:
                raise ValueError("Pair references a different training run")
            history = read(fit / "u000640/metrics.json")["metrics"]
            if history[: prefix.UPDATES] != c[backend]:
                raise ValueError("Instrumented prefix differs from recorded training")
            histories[backend] = history
            checkpoint[backend] = digest(fit / "u000080/actor.npz")
        for i in range(640):
            row = dict(seed=s, arm=arm, update=i + 1)
            for backend, h in histories.items():
                if h[i]["update"] != i + 1:
                    raise ValueError("Missing training update")
                row.update({f"{backend}_{k}": h[i][k] for k in FIELDS})
                row[f"{backend}_actor80"] = checkpoint[backend] if i == 79 else ""
            rows.append(row)
    return rows


def check_training(rows, probe):
    pairs = {(s, a) for s in SEEDS for a in paired.ARMS}
    cases = {(c["seed"], c["regime"]): c for c in probe["cases"]}
    if set(cases) != pairs or len(probe["cases"]) != len(pairs):
        raise ValueError("Incomplete prefix roster")
    todo = {(s, a, i) for s, a in pairs for i in range(1, 641)}
    first = {k: {f: None for f in FIELDS} for k in pairs}
    for r in rows:
        i = int(r["update"])
        k = int(r["seed"]), r["arm"]
        if (*k, i) not in todo:
            raise ValueError("Unpaired or duplicate training update")
        todo.remove((*k, i))
        for key in FIELDS:
            x, y = (float(r[f"{b}_{key}"]) for b in BACKENDS)
            if not all(map(math.isfinite, (x, y))):
                raise ValueError("Invalid metric")
            if i <= prefix.UPDATES:
                for b, v in zip(BACKENDS, (x, y), strict=True):
                    if cases[k][b][i - 1][key] != v:
                        raise ValueError("Prefix metric mismatch")
            if x != y:
                first[k][key] = min(first[k][key] or i, i)
    if todo:
        raise ValueError("Missing training record")
    summaries = []
    for (s, a), c in sorted(cases.items()):
        ticks = c["updates"]
        if [r["update"] for r in ticks] != list(range(1, prefix.UPDATES + 1)):
            raise ValueError("Incomplete operator probe")
        hit = c["events"]["same_input_velocity"]
        for event in c["events"].values():
            if event and (
                not 1 <= event["tick"] <= prefix.UPDATES * 8
                or event["update"] != (event["tick"] - 1) // 8 + 1
                or not 0 <= event["lane"] < 64
                or not 0 < event["value"] < math.inf
            ):
                raise ValueError("Invalid event")
        for r in ticks:
            for key in ("over_limit", "same_input_mask_changes", "reward_changes"):
                if type(r[key]) is not int or not 0 <= r[key] <= 512:
                    raise ValueError("Invalid probe count")
            if any(not 0 <= v < math.inf for k, v in r.items() if k.startswith("max_")):
                raise ValueError("Invalid probe magnitude")
            if bool(r["over_limit"]) != (r["max_same_input_dv"] > prefix.VELOCITY_LIMIT):
                raise ValueError("Inconsistent probe threshold")
        crossing = next((t["update"] for t in ticks if t["over_limit"]), None)
        if (hit["update"] if hit else None) != crossing:
            raise ValueError("Inconsistent first crossing")
        if hit:
            e = c["example"]
            v = max(abs(x - y) for x, y in zip(e["native"][24:47], e["mjx"][24:47], strict=True))
            if (
                not v > prefix.VELOCITY_LIMIT
                or v != hit["value"]
                or v > ticks[crossing - 1]["max_same_input_dv"]
            ):
                raise ValueError("Unverified velocity crossing")
        summaries.append(
            dict(
                seed=s,
                arm=a,
                first_summary_difference=first[s, a],
                first_actor_difference=next(
                    (r["update"] for r in ticks if r["max_actor_gap"] > 0), None
                ),
                first_events=c["events"],
                over_limit=sum(r["over_limit"] for r in ticks),
                max_same_input_dv=max(r["max_same_input_dv"] for r in ticks),
                same_input_mask_changes=sum(r["same_input_mask_changes"] for r in ticks),
            )
        )
    return summaries


def endpoints(base, gate_sha):
    by_seed = []
    totals = {b: [] for b in BACKENDS}
    for s in SEEDS:
        paths = folders(base, s)
        scores = {}
        for backend, folder in paths.items():
            report, rows = paired.checked(folder)
            cfg = read(folder / "plan.json")["plans"]["mixed"]
            if (
                report["seed"] != s
                or report["backend"] != backend
                or cfg["platform"]["plant"] != "cpu"
                or (backend == "mjx" and cfg["parity_sha256"] != gate_sha)
            ):
                raise ValueError("Unmatched CPU run or solver gate")
            scores[backend] = paired.index(rows)
        result = paired.diff(paths["mjx"], paths["native"])
        cells = []
        for mode, d in paired.grid():
            values = {}
            for arm in paired.ARMS:
                keys = [(arm, mode, d, i) for i in paired.SEEDS]
                for b in BACKENDS:
                    runs = [scores[b][k] for k in keys]
                    values[b + "_" + arm] = sum(r["walking"] for r in runs)
                    values[b + "_" + arm + "_falls"] = sum(r["terminated"] for r in runs)
                for b, q in (("native", "mjx"), ("mjx", "native")):
                    values[b + "_" + arm + "_only"] = [
                        k[-1]
                        for k in keys
                        if scores[b][k]["walking"] and not scores[q][k]["walking"]
                    ]
            cells.append(dict(mode=mode, delay_ms=d, **values))
        for b in BACKENDS:
            counts = [
                (r[b + "_clean"], r[b + "_mixed"]) for r in cells if r["mode"] == "calibrated"
            ]
            totals[b].append(counts)
        by_seed.append(
            dict(
                seed=s,
                changed_traces=result["changed_traces"],
                flips=len(result["walking_flips"]),
                settings=cells,
                identities={b: digest(f / "manifest.json") for b, f in paths.items()},
            )
        )
    aggregate = {}
    for b, runs in totals.items():
        aggregate[b] = []
        for j, d in enumerate((0, 20, 40)):
            c = sum(a[j][0] for a in runs)
            m = sum(a[j][1] for a in runs)
            aggregate[b].append(
                dict(
                    delay_ms=d,
                    clean=c,
                    mixed=m,
                    interaction_by_seed=[(a[j][1] - a[j][0]) - (a[0][1] - a[0][0]) for a in runs],
                )
            )
    return dict(
        per_seed=by_seed,
        calibrated=aggregate,
        episodes_per_backend=1080,
        changed_traces=sum(r["changed_traces"] for r in by_seed),
        changed_walks=sum(r["flips"] for r in by_seed),
    )


def longer_search(rows, probe):
    cases = {(c["seed"], c["regime"]): c for c in probe["cases"]}
    if (
        probe["source"] != digest(SWEEP.with_name("probe_linesearch.py"))
        or probe["trainer"] != train.sources("native")
        or probe["ls_iterations"] != 25
        or probe["iterations"] != 5
        or probe["updates"] != 80
        or len(probe["cases"]) != 6
        or set(cases) != {(s, a) for s in SEEDS for a in paired.ARMS}
    ):
        raise ValueError("Wrong line-search intervention")
    results = []
    for (s, a), c in sorted(cases.items()):
        history = c["history"]
        baseline = sorted(
            (r for r in rows if (int(r["seed"]), r["arm"]) == (s, a) and int(r["update"]) <= 80),
            key=lambda r: int(r["update"]),
        )
        if [h["update"] for h in history] != list(range(1, 81)):
            raise ValueError("Incomplete line-search fit")
        result = dict(seed=s, arm=a)
        for b in BACKENDS:
            if not paired.HASH.fullmatch(baseline[-1][b + "_actor80"]) or not paired.HASH.fullmatch(
                c["actor_sha256"]
            ):
                raise ValueError("Missing control checkpoint identity")
            result[b + "_same_actor"] = c["actor_sha256"] == baseline[-1][b + "_actor80"]
            for field in ("objective", "weight", "falls"):
                result[b + "_first_" + field] = next(
                    (
                        h["update"]
                        for h, r in zip(history, baseline, strict=True)
                        if h[field] != float(r[b + "_" + field])
                    ),
                    None,
                )
        results.append(result)
    return results


def reduce(base, out):
    gate = read(out / "parity.json")
    probe = read(out / "prefix.json")
    sweep = read(out / "solver.json")
    gate_sha = digest(out / "parity.json")
    if (
        not gate["passed"]
        or gate["backend"] != "cpu"
        or gate["anchored_steps"] != 2250
        or gate["limits"]["v"] != prefix.VELOCITY_LIMIT
        or probe["protocol"] != "paired-prefix-v1"
        or probe["source"] != train.sources("mjx")
        or probe["parity"] != gate_sha
        or probe["instrument"] != digest(prefix.__file__)
        or probe["velocity_limit"] != prefix.VELOCITY_LIMIT
        or sweep["source"] != digest(SWEEP)
        or sweep["prefix"] != digest(out / "prefix.json")
    ):
        raise ValueError("Wrong solver gate, probe or source")
    with (out / "training.csv").open(newline="") as f:
        training_rows = list(csv.DictReader(f))
        start = check_training(training_rows, probe)
    selected = {
        (r["seed"], r["arm"]): r["first_events"]["same_input_velocity"]["value"]
        for r in start
        if r["first_events"]["same_input_velocity"]
    }
    settings = ((5, 5), (25, 5), (5, 25), (25, 25))
    counts = Counter(
        (r["seed"], r["regime"], r["iterations"], r["ls_iterations"]) for r in sweep["rows"]
    )
    if counts != Counter((s, a, n, ls) for s, a in selected for n, ls in settings):
        raise ValueError("Incomplete solver sweep")
    limits = []
    for n, ls in settings:
        rows = [r for r in sweep["rows"] if (r["iterations"], r["ls_iterations"]) == (n, ls)]
        if any(
            not 0 <= r[k] < math.inf
            for r in rows
            for k in ("velocity_gap", "native_change", "mjx_change")
        ):
            raise ValueError("Invalid solver replay")
        if (n, ls) == (5, 5) and any(
            max(
                r["native_change"],
                r["mjx_change"],
                abs(r["velocity_gap"] - selected[r["seed"], r["regime"]]),
            )
            > 1e-9
            for r in rows
        ):
            raise ValueError("Original discrepancy could not be replayed")
        limits.append(
            dict(
                iterations=n,
                ls_iterations=ls,
                tests=len(rows),
                over_limit=sum(r["velocity_gap"] > prefix.VELOCITY_LIMIT for r in rows),
                max_gap=max((r["velocity_gap"] for r in rows), default=None),
            )
        )
    return dict(
        protocol=PROTOCOL,
        early_updates=start,
        longer_native_search=longer_search(training_rows, read(out / "longer.json")),
        identical_input_steps=len(start) * prefix.UPDATES * 512,
        over_limit=sum(r["over_limit"] for r in start),
        solver_sweep=limits,
        **endpoints(base, gate_sha),
    )


def create(base, out, matrix, probe, parity):
    out.mkdir(parents=True, exist_ok=False)
    for k, source in (
        ("prefix.json", probe),
        ("solver.json", probe),
        ("longer.json", probe),
        ("parity.json", parity),
    ):
        shutil.copyfile(source / k, out / k)
    rows = training(matrix, base, read(out / "prefix.json"))
    with (out / "training.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save(out / "report.json", reduce(base, out))
    save(
        out / "manifest.json",
        dict(protocol=PROTOCOL, sha256={f: digest(out / f) for f in ARTIFACTS}),
    )


def checked(base, out):
    receipt = verify(out)
    if set(receipt["sha256"]) != set(ARTIFACTS) or receipt["protocol"] != PROTOCOL:
        raise ValueError("Incomplete backend evidence")
    report = reduce(base, out)
    if read(out / "report.json") != report:
        raise ValueError("Backend report does not agree with source trials")
    return report

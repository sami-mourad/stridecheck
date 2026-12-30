"""Read a complete StrideCheck M1 run using only the Python 3.11+ standard library.

Validate design independently of the observed scores. Never deserialize a model.
Adapted from the owner's independent checker. Read fixed paths, never manifest instructions.
"""

import csv
import hashlib
import itertools
import json
import math
import statistics
import zipfile
from pathlib import Path

POLICIES = ("neutral", "teacher", "student")
RESETS = (201, 202, 203)
FRICTIONS = (0.4, 0.8, 1.2)
DELAYS = (0, 20, 40)
PUSHES = (0, 1)
CELLS = set(itertools.product(POLICIES, RESETS, FRICTIONS, DELAYS, PUSHES))
COMMON = ("command", "chest_mass_factor", "pulse_start_tick", "pulse_xy_newtons")
WEIGHTS = ("teacher.msgpack", "student.onnx")
EXPECTED = (
    *WEIGHTS,
    "probe_2.msgpack",
    "probe_2.json",
    "teacher.json",
    "student_metrics.json",
    "episodes.json",
    "summary.json",
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def finite(obj):
    if isinstance(obj, float):
        require(math.isfinite(obj), "nonfinite number")
    elif isinstance(obj, dict):
        for v in obj.values():
            finite(v)
    elif isinstance(obj, list):
        for v in obj:
            finite(v)


def read(path):
    with path.open("rb") as f:
        content = f.read(16 * 1024**2 + 1)
    require(len(content) <= 16 * 1024**2, "oversized M1 JSON")
    obj = json.loads(content)
    finite(obj)
    return obj


def digests(directory, expected=EXPECTED):
    hashes = read(directory / "manifest.json")["sha256"]
    # Restrict reads to fixed filenames. Never act on a command from a manifest.
    for item in expected:
        with (directory / item).open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        require(hashes[item] == digest, f"manifest mismatch for {directory.name}/{item}")
    require(hashes["probe_2.msgpack"] == hashes["teacher.msgpack"], "probe snapshot changed")
    return {name: hashes[name] for name in expected}


def index_rows(rows, cap):
    table = {}
    for r in rows:
        p, s, f, d, w = key = tuple(
            r[k] for k in ("policy", "seed", "friction", "delay_ms", "push_scale")
        )
        require(key in CELLS and key not in table, f"invalid or duplicate key {key}")
        require(r["horizon"] == cap and r["delay"] * 20 == d, f"clock mismatch {key}")
        n, fall, trunc = r["steps"], r["terminated"], r["truncated"]
        for metric in ("first_25_reach_m", "first_25_tracking_rmse"):
            value = r[metric]
            require(
                (value is None if n < 25 else type(value) in (float, int) and value >= 0),
                f"early window {key}",
            )
        require(
            set(r["decomposed_rewards"])
            == {
                "cmd_vel_tracking",
                "yaw_tracking",
                "reach_reward",
                "action_rate",
                "ctrl_effort",
                "upright_cost",
            },
            "reward terms",
        )
        require(type(n) is int and 0 < n <= cap, f"duration {key}")
        require(
            type(fall) is bool
            and type(trunc) is bool
            and fall != trunc
            and trunc is r["survived_horizon"]
            and (fall or n == cap),
            f"ending {key}",
        )
        start = r["pulse_start_tick"]
        require(type(start) is int and 20 <= start < 80, f"pulse schedule {key}")
        require(r["push_tick"] == (start if w else -1), f"assignment {key}")
        expected = min(3, max(0, n - start)) if w else 0
        require(r["pulse_ticks_observed"] == expected, f"pulse exposure {key}")
        require(
            math.isclose(
                sum(r["decomposed_rewards"].values()), r["return"], abs_tol=1e-8, rel_tol=1e-9
            ),
            f"reward reconciliation {key}",
        )
        table[key] = r
    require(
        set(table) == CELLS, f"incomplete grid at {cap} ticks, missing {len(CELLS - set(table))}"
    )
    for (p, s, f, d, w), row in table.items():
        base = table["neutral", s, f, 0, w]
        require(all(row[k] == base[k] for k in COMMON), f"unmatched inputs at reset {s}")
        anchor = table["neutral", s, 0.8, 0, 0]
        require(all(row[k] == anchor[k] for k in COMMON[:-1]), f"unmatched seed at {s}")
        require(
            row["pulse_xy_newtons"] == table["neutral", s, 0.8, 0, w]["pulse_xy_newtons"]
            and (w or row["pulse_xy_newtons"] == [0, 0]),
            f"pulse vector {s}",
        )
        if p == "neutral" and d:

            def outcome(r):
                return {k: v for k, v in r.items() if k not in {"delay", "delay_ms", "timing"}}

            require(outcome(row) == outcome(base), f"neutral delay control at {s}/{f}/{d}/{w}")
    return table


def check_caps(short, long):
    for key, a in short.items():
        b = long[key]
        require(all(a[k] == b[k] for k in COMMON), f"cross-cap input mismatch {key}")
        require(
            a["steps"] == min(b["steps"], 50)
            and a["terminated"] == (b["terminated"] and b["steps"] <= 50),
            f"cross-cap end mismatch {key}",
        )
        for k in ("first_25_reach_m", "first_25_tracking_rmse"):
            require(a[k] == b[k], f"early summary mismatch at {key}")


def check_fit(root, hashes):
    d = root / "smoke"
    t, u, q = (read(d / file) for file in ("teacher.json", "student_metrics.json", "probe_2.json"))
    parity = read(root / "parity.json")
    require(
        parity["passed"] is True and parity["ticks"] == 250 and parity["backend"] == t["backend"],
        "parity receipt/backend",
    )
    require(
        (t["batch"], t["horizon"], t["updates"], t["seed"], t["prior"]) == (4, 16, 2, 0, "disabled")
        and t["steps"] == t["budgets"]["env_steps"] == 128,
        "M1 teacher specification",
    )
    require(
        u["budgets"] == {"env_steps": 128, "teacher_queries": 128, "student_grad_steps": 4}
        and u["holdout_rows"] == u["evaluation_budgets"]["teacher_queries"] == 16
        and u["seed"] == 11,
        "M1 student specification",
    )
    require(
        not t.get("blind")
        and not t.get("critic_only")
        and not t.get("amp")
        and not t.get("prior_sha256")
        and t["budgets"] == t["systems_telemetry"]["budgets"],
        "unexpected M1 treatment",
    )
    require(
        u["holdout_action_mse"] == u["heldout_action_mse"]
        and 0 <= u["onnx_max_abs_diff"] == u["max_abs_export_error"] < 1e-4,
        "student export or held-out scores",
    )
    require(
        u["epochs_per_round"] == 2
        and [
            (r["visiting_policy"], r["aggregate_rows"], r["student_grad_steps"])
            for r in u["rounds"]
        ]
        == [("teacher", 64, 2), ("student", 128, 4)],
        "student schedule",
    )
    require(q["checkpoint"] == hashes["teacher.msgpack"] and q["steps"] == 128, "probe checkpoint")
    pairs = {(r["policy"], r["seed"]): r for r in q["episodes"]}
    require(
        len(q["episodes"]) == 10
        and set(pairs) == set(itertools.product(("teacher", "neutral"), range(81, 86))),
        "probe grid",
    )
    require(
        all(
            (r["friction"], r["delay_ms"], r["push_scale"], r["horizon"]) == (0.8, 0, 0, 250)
            for r in pairs.values()
        ),
        "probe conditions",
    )
    for row in pairs.values():
        n = row["steps"]
        require(
            type(n) is int
            and 0 < n <= 250
            and row["terminated"] is not row["truncated"]
            and row["truncated"] is row["survived_horizon"]
            and (row["terminated"] or n == 250)
            and row["pulse_ticks_observed"] == row["delay"] == 0
            and math.isclose(sum(row["decomposed_rewards"].values()), row["return"], abs_tol=1e-8),
            "probe outcome",
        )
    for s in range(81, 86):
        require(
            all(pairs["teacher", s][k] == pairs["neutral", s][k] for k in COMMON),
            f"probe pairing {s}",
        )
    return {
        "backend_reported": t["backend"],
        "ppo_transitions": t["steps"],
        "student_budget": u["budgets"],
        "probe_teacher_minus_neutral_ticks": statistics.mean(
            pairs["teacher", s]["steps"] - pairs["neutral", s]["steps"] for s in range(81, 86)
        ),
        "student_holdout_mse": u["holdout_action_mse"],
        "zero_holdout_mse": u["holdout_zero_mse"],
        "export_max_abs_error_reported": u["max_abs_export_error"],
        "onnx_cpu_action_p99_ms_reported": u["onnx_p99_ms"],
        "weight_hashes": {name: hashes[name] for name in WEIGHTS},
    }


def summarize(table):
    rows = list(table.values())
    return {
        "total": len(rows),
        "upright_at_cap": sum(x["survived_horizon"] for x in rows),
        "pulse_assigned": sum(x["push_scale"] == 1 for x in rows),
        "pulse_began": sum(x["pulse_ticks_observed"] > 0 for x in rows),
        "pulse_complete": sum(x["pulse_ticks_observed"] == 3 for x in rows),
    }


def contrast(table, p):
    group = [row for key, row in table.items() if key[0] == p]
    cells = itertools.product(RESETS, FRICTIONS, PUSHES)
    delta = [table[p, s, f, 40, w]["steps"] - table[p, s, f, 0, w]["steps"] for s, f, w in cells]
    return {
        "episodes": len(group),
        "mean_steps": round(statistics.mean(x["steps"] for x in group), 6),
        "eligible_to_begin_tick_150": sum(x["steps"] > 150 for x in group),
        "survival_counts_from_long_records": {
            str(h): sum(x["steps"] > h or (x["steps"] == h and x["truncated"]) for x in group)
            for h in (50, 100, 110, 120, 125, 150, 250)
        },
        "delay_40_minus_0_ticks": {
            "pairs": len(delta),
            "mean": round(statistics.mean(delta), 6),
            "longer": sum(i > 0 for i in delta),
            "same": delta.count(0),
            "shorter": sum(i < 0 for i in delta),
        },
    }


def negative_controls(rows):
    """Change parsed copies in memory. The evidence on disk stays intact."""
    first = rows[0]
    test = next(r for r in rows if r["policy"] == "neutral" and r["delay_ms"] == 40)
    cases = [
        ([x for x in rows if x["friction"] != 0.4], "incomplete grid"),
        (rows + [first], "invalid or duplicate"),
        ([dict(first, pulse_ticks_observed=9), *rows[1:]], "pulse exposure"),
        ([dict(first, truncated=first["terminated"]), *rows[1:]], "ending"),
        ([dict(first, **{"return": first["return"] + 1}), *rows[1:]], "reward reconciliation"),
        ([dict(r, dx_m=r["dx_m"] + 1) if r is test else r for r in rows], "neutral delay"),
    ]
    for modified, expected in cases:
        try:
            index_rows(modified, 250)
        except ValueError as exc:
            if expected not in str(exc):
                raise
        else:
            raise ValueError(f"missed negative control {expected}")
    return len(cases)


def compare_cells(short, long, csv_path):
    """Report every departure from the compact historical endpoints, without a score gate."""
    changes = []
    seen = set()
    with csv_path.open("r", encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (
                row["policy"],
                int(row["seed"]),
                float(row["friction"]),
                int(row["delay_ms"]),
                int(row["push_scale"]),
            )
            require(key in CELLS and key not in seen, "bad reference grid")
            seen.add(key)
            for cap, table in ((50, short), (250, long)):
                episode = table[key]
                observed = (
                    episode["push_tick"],
                    episode["steps"],
                    int(episode["terminated"]),
                    episode["pulse_ticks_observed"],
                )
                old = tuple(
                    int(row[k])
                    for k in ("push_tick", f"steps_{cap}", f"fell_{cap}", f"push_ticks_{cap}")
                )
                if observed != old:
                    changes.append(
                        dict(
                            key=key,
                            cap=cap,
                            observed=observed,
                            reference=old,
                            delta_ticks=observed[1] - old[1],
                        )
                    )
    require(seen == CELLS, "incomplete reference grid")
    return dict(
        fields=["push_tick", "steps", "fell", "push_ticks"],
        compared=2 * len(seen),
        changed=len(changes),
        differences=changes,
    )


def _audit(root, test, gpu):
    short, long = root / "smoke", root / "replay250"
    a, b = digests(short), digests(long)
    origin = digests(
        root / "teacher", ("teacher.json", "teacher.msgpack", "probe_2.json", "probe_2.msgpack")
    )
    require(all(a[k] == v for k, v in origin.items()), "different teacher origin")
    for k in EXPECTED:
        if k not in ("episodes.json", "summary.json"):
            require(a[k] == b[k], f"changed between horizons {k}")
    fit = check_fit(root, a)
    provenance = identity(root, gpu)
    rows = read(long / "episodes.json")
    t50, t250 = index_rows(read(short / "episodes.json"), 50), index_rows(rows, 250)
    check_caps(t50, t250)
    fall = [x["steps"] for x in rows if x["terminated"]]
    report = {
        "scope": "M1 saved summaries and bytes only. No model execution or skill certification.",
        "fit": fit,
        "identity": provenance,
        "vs_published": compare_cells(
            t50, t250, Path(__file__).resolve().parents[2] / "results/m1/m1_pairs.csv"
        ),
        "episode_sha256": {"50": a["episodes.json"], "250": b["episodes.json"]},
        "by_cap": {"50": summarize(t50), "250": summarize(t250)},
        "long_observed_fall_tick_range": [min(fall), max(fall)] if fall else None,
        "neutral_pairs_equal_except_delay_and_timing": sum(
            key[0] == "neutral" and key[3] != 0 for t in (t50, t250) for key in t
        ),
        "exploratory_long_cap": {p: contrast(t250, p) for p in POLICIES},
    }
    if test:
        report["in_memory_corruptions_rejected"] = negative_controls(rows)
    return report


def identity(root, gpu):
    """Record identity by stage. A matching model digest alone cannot verify the source."""
    teacher = read(root / "teacher/teacher.json")
    parity = read(root / "parity.json")
    backend = teacher["backend"]
    device = teacher["device"]
    require(
        backend in ("cpu", "gpu") and (not gpu or backend == "gpu"),
        "GPU required or unexpected backend",
    )
    require(device == parity["device"], "parity and teacher device")
    q, dz, contact = parity["qpos_error"], parity["height_error_m"], parity["first_contact_tick"]
    require(len(q) == len(dz) == 250 and 0 < contact < 250 and min(q) >= 0, "parity trace")
    tau = next((i for i, z in enumerate(dz) if abs(z) > 0.05), 250)
    require(
        max(q[:contact]) == parity["pre_contact_max"] < 1e-4
        and tau == parity["tau_div"] >= 25
        and parity["censored"] is (tau == 250)
        and parity["ticks_from_contact"] == tau - contact
        and (
            parity["dt_seconds"],
            parity["height_limit_m"],
            parity["position_limit"],
            parity["minimum_ticks"],
        )
        == (0.02, 0.05, 1e-4, 25),
        "parity metrics",
    )
    if backend == "gpu":
        preflight = read(root / "gpu.json")
        require((preflight["backend"], preflight["device"]) == (backend, device), "GPU preflight")
        versions = preflight["versions"]
        require(
            all(
                versions[n] == "0.6.2"
                for n in ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt")
            )
            and not any(
                n.startswith("jax-cuda") and not n.startswith("jax-cuda12-") for n in versions
            ),
            "GPU plugins",
        )
    sources = {}
    versions = {}
    for folder, expected in (
        ("teacher", ("teacher", "probe")),
        ("smoke", ("teacher", "probe", "student", "audit")),
        ("replay250", ("teacher", "probe", "student", "audit")),
    ):
        history = read(root / folder / "manifest.json")["history"]
        require(
            tuple(e["command"][0] for e in history[: len(expected)]) == expected, "manifest stages"
        )
        for e in history[: len(expected)]:
            stage = folder + "/" + e["command"][0]
            require(
                {"world.py", "body.py", "teacher.py", "student.py", "experiment.py", "cli.py"}
                <= e["source"].keys(),
                "incomplete source identity",
            )
            sources[stage] = hashlib.sha256(
                json.dumps(e["source"], sort_keys=True).encode()
            ).hexdigest()
            versions[stage] = e["versions"]
    package = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob("*.py")
    }
    local_digest = hashlib.sha256(json.dumps(package, sort_keys=True).encode()).hexdigest()
    return dict(
        device=device,
        source_by_stage=sources,
        matches_auditor_package=set(sources.values()) == {local_digest},
        versions_by_stage=versions,
        same_package_within_run=len(set(sources.values())) == 1,
        parity_tau=tau,
        max_abs_height_gap_m=max(map(abs, dz)),
        parity_sha256=hashlib.sha256((root / "parity.json").read_bytes()).hexdigest(),
    )


def audit(source, test=False, gpu=False):
    """Accept the run folder or the notebook's direct archive. No extraction."""
    root = Path(source)
    if root.is_dir():
        return _audit(root, test, gpu)
    with zipfile.ZipFile(root) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate ZIP paths")
        require(
            all(
                m.file_size <= 128 * 1024**2
                for m in archive.infolist()
                if m.filename.endswith((".msgpack", ".json", ".onnx"))
            ),
            "oversized ZIP entry",
        )
        return _audit(zipfile.Path(archive), test, gpu)


def difference(current, reference):
    """Report every differing scalar in the shared receipt, including timing and hashes."""
    changes = {}

    def walk(path, a, b):
        if isinstance(b, dict):
            for k, v in b.items():
                walk(f"{path}.{k}" if path else k, a[k], v)
        elif a != b:
            row = {"reference": b, "observed": a}
            if type(a) in (int, float) and type(b) in (int, float):
                row["observed_minus_reference"] = a - b
            changes[path] = row

    for k in (
        "fit",
        "by_cap",
        "episode_sha256",
        "long_observed_fall_tick_range",
        "neutral_pairs_equal_except_delay_and_timing",
        "exploratory_long_cap",
    ):
        walk(k, current[k], reference[k])
    if "identity" in reference:
        walk("identity", current["identity"], reference["identity"])
    return changes

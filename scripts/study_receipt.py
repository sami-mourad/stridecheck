"""Audit a complete trusted pilot and diff every scored cell against an optional CPU receipt."""

import argparse
import csv
import os
import runpy
from collections import Counter
from itertools import product
from pathlib import Path

from stridecheck.analysis import read
from stridecheck.cli import digest, save, verify
from stridecheck.gait import _walking
from stridecheck.m1audit import audit
from stridecheck.stress import audited
from stridecheck.stress_analysis import combine

os.environ["JAX_PLATFORMS"] = "cpu"
FIELDS = (
    "steps",
    "terminated",
    "walking",
    "tracking_rmse",
    "mean_reach_error",
    "dx_m",
    "support_switches",
    "slip_m_s",
    "load_ticks",
    "push_ticks",
    "pulse_ticks_observed",
    "retained",
)
DESIGN = {
    "m0": 90,
    "m1": 334,
    "tracker": 270,
    "challenge": 300,
    "collection": 448,
    "bridge": 96,
    "ppo": 480,
    "students": 81,
    "stress": 1080,
}


def script(name):
    return runpy.run_path(str(Path(__file__).with_name(name + ".py")))


def compare(a, b):
    if a["protocol"] != b["protocol"] or a["source"] != b["source"]:
        raise ValueError("Changed protocol or Python package")
    changes = []
    for section in ("cells", "metrics"):
        if a[section].keys() != b[section].keys():
            raise ValueError(f"Different {section} roster")
        for key, r in a[section].items():
            q = b[section][key]
            if r.keys() != q.keys():
                raise ValueError(f"Different outcome keys at {key}")
            for field, x in r.items():
                base = q[field]
                delta = (
                    x - base
                    if isinstance(x, (float, int)) and isinstance(base, (float, int))
                    else None
                )
                if x != base:
                    changes.append(
                        dict(
                            section=section,
                            key=key,
                            metric=field,
                            reference=base,
                            observed=x,
                            delta=delta,
                        )
                    )
    return changes


def collect(root, gpu=False):
    if (root / "study.json").exists():
        record = read(root / "study.json")
        if record["source"] != script("study")["source"]() or (gpu and record["training"] != "gpu"):
            raise ValueError("Run source or backend differs")
    cells = {}
    metrics = {}
    systems = {}
    counts = Counter()

    def add(group, rows, fields, *prefix):
        for row in rows:
            key = "/".join(map(str, (group, *prefix, *(row[k] for k in fields.split()))))
            if key in cells:
                raise ValueError("Duplicate condition " + key)
            cells[key] = {k: row[k] for k in FIELDS if k in row}
            counts[group] += 1

    for trial in ("m0", "m0-repeat"):
        receipt = read(root / trial / "receipt.json")
        verify(root / trial / "baseline")
        if (
            receipt["traces_sha256"] != digest(root / trial / "traces.json")
            or receipt["max_displacement_error_m"] > 1e-6
        ):
            raise ValueError("Gym trace drift")
        add("m0", receipt["cells"], "policy seed delay", trial)
    metrics["gym"] = {
        "same_trace": digest(root / "m0/traces.json") == digest(root / "m0-repeat/traces.json")
    }
    first = audit(root / "ubuntu", test=True, gpu=gpu)
    if not first["identity"]["matches_auditor_package"]:
        raise ValueError("M1 package differs")
    for folder in ("smoke", "replay250"):
        add(
            "m1",
            read(root / "ubuntu" / folder / "episodes.json"),
            "policy seed friction delay_ms push_scale",
            folder,
        )
    add("m1", read(root / "ubuntu/teacher/probe_2.json")["episodes"], "policy seed", "probe")
    metrics["M1"] = {k: v for k, v in first["fit"].items() if isinstance(v, (float, int))}
    for folder in ("tracker", "challenge"):
        script("plot_walk")["checked"](root / folder, folder)
        add(
            folder,
            read(root / folder / "episodes.json"),
            ("group" if folder == "tracker" else "condition") + " policy seed",
        )
        add(
            "collection",
            read(root / folder / "training.json"),
            "seed" if folder == "tracker" else "arm seed",
            folder,
        )
    keys = "policy seed friction delay_ms push_scale load_z_n"
    model = verify(root / "walk-stress")["history"][0]["model"]
    bridge = read(root / "walk-stress/episodes.json")
    if model != digest(root / "tracker/fit-64.npz") or any(
        _walking(r) != r["walking"] for r in bridge
    ):
        raise ValueError("Wrong bridge model or gait")
    if {tuple(r[k] for k in keys.split()) for r in bridge} != set(
        product(("fit-64", "clock"), (201, 202, 203), (0.4, 0.8), (0, 40), (0, 1), (0, -147))
    ):
        raise ValueError("Bridge assignment")
    add("bridge", bridge, keys)
    access = script("audit_m3")["collect"](root, gpu)
    plan = access["plan"]
    if (
        plan["points"] != [2, 32, 128, 512]
        or (plan["batch"], plan["horizon"], plan["seed"]) != (16, 24, 0)
        or access != read(root / "access/access.json")
    ):
        raise ValueError("Wrong pilot schedule or stale M3")
    backend = plan["backend"]
    systems.update(
        backend=backend, device=plan["device"], versions=plan["versions"], motion=access["motion"]
    )
    if first["fit"]["backend_reported"] != backend:
        raise ValueError("M1 backend differs from M2")
    for stage in ("restart", "size"):
        prep = read(root / stage / "prep.json")
        if (
            prep["plan"]["stage"] != stage
            or prep["plan"]["backend"] != backend
            or prep["plan"]["batch"] != 16
            or prep["rows"][-1]["device"] != plan["device"]
            or not read(root / stage / "parity.json")["passed"]
        ):
            raise ValueError("Unmatched calibration")
        if stage == "restart":
            if (
                not prep["comparison"]["exact_match"]
                or not script("calibrate")["compare"](
                    root / stage / "split/teacher.msgpack",
                    root / stage / "continuous/teacher.msgpack",
                )["exact_match"]
            ):
                raise ValueError("Restart failed")
        else:
            systems["size"] = prep["rows"][0]["telemetry"]
            if systems["size"]["steady_state_updates"] != 4:
                raise ValueError("Warm sample count")
    for arm, response in access["sensitivity"].items():
        systems[arm] = read(root / arm / "systems.json")
        for head in ("action", "latent", "value"):
            metrics[f"access/{arm}/{head}"] = response[head]
        for n in plan["points"]:
            d = read(root / (arm + "-eval") / f"u{n:06d}.json")
            add("ppo", d["episodes"], "condition policy seed", arm, n)
    for r in access["points"]:
        metrics[f"ppo/{r['arm']}/{r['update']}/{r['condition']}"] = {
            k: r[k] for k in ("gradients", "style", "task", "screen")
        }
    students = root / "students"
    s = read(students / "report.json")
    hist = read(root / "history/history.json")
    verify(root / "history")
    if (
        s["teacher_sha256"] != digest(root / "full/fit/u000512/teacher.msgpack")
        or s["student_seed"] != 11
        or not s["full"]
        or s["protocol"] != "M4-development-v2"
        or hist["study"]["sha256"] != verify(students)["sha256"]
    ):
        raise ValueError("M4 teacher, roster or export mismatch")
    script("plot_m4")["checked"](students)
    metrics["queries"] = s["query_ledger"]
    for name, arm in s["arms"].items():
        metrics["students/" + name] = {
            "holdout": arm["holdout_action_mse"],
            "own": arm["on_policy"]["action_mse"],
            "action_export": arm["onnx_action_max_abs_diff"],
            "latent_export": arm["onnx_latent_max_abs_diff"],
            "p99_inference_ms": arm["action_latency"]["p99_ms"],
            "p99_loop_ms": arm["on_policy"]["observation_to_command"]["p99_ms"],
        }
    add("students", read(students / "episodes.json"), "policy seed delay_ms")
    trial = audited(root / "stress")
    if (
        trial[0]["roster"]["student_report"] != digest(students / "report.json")
        or any(digest(students / (k + ".onnx")) != trial[2]["models"][k] for k in s["arms"])
        or trial[2]["models"]["teacher"] != s["teacher_sha256"]
    ):
        raise ValueError("Wrong M5 roster")
    actual = combine([trial])
    recorded = read(root / "stress-score/decision.json")
    if actual["fits"][0] != recorded["fits"]["0"]:
        raise ValueError("Stale M5 decision")
    add("stress", trial[1], keys)
    if dict(counts) != DESIGN:
        raise ValueError(f"Grid sizes {counts}")
    return dict(
        protocol="research-pilot-v1",
        source=first["identity"]["source_by_stage"]["teacher/teacher"],
        counts=dict(counts),
        systems=systems,
        metrics=metrics,
        cells=cells,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--require-gpu", action="store_true")
    args = p.parse_args()
    doc = collect(args.root, args.require_gpu)
    changes = compare(doc, read(args.reference)) if args.reference else []
    args.output.mkdir(exist_ok=False, parents=True)
    save(args.output / "receipt.json", doc)
    if args.reference:
        with (args.output / "differences.csv").open("x", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["section", "key", "metric", "reference", "observed", "delta"]
            )
            w.writeheader()
            w.writerows(changes)
        save(
            args.output / "systems.json",
            dict(reference=read(args.reference)["systems"], observed=doc["systems"]),
        )
    changed = {r["key"] for r in changes if r["section"] == "cells"}
    save(
        args.output / "status.json",
        dict(
            training=doc["systems"]["backend"],
            counts=doc["counts"],
            cells=len(doc["cells"]),
            compared=bool(args.reference),
            changed_cells=len(changed) if args.reference else None,
            changed_fields=len(changes) if args.reference else None,
            capability="development only",
        ),
    )
    print(read(args.output / "status.json"))


if __name__ == "__main__":
    main()

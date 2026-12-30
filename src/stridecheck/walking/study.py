"""Versioned M2 through M5 development study. Never open a reserved test roster."""

import platform
import re
import shutil
import time
from pathlib import Path

import mujoco
import numpy as np

from ..analysis import read
from ..cli import digest, save, verify
from ..delay.evaluate import prior
from ..motion import PLAN
from . import information, recovery, student, transfer

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "phase-transfer-v1"
STARTS = (51001, 51002, 51003, 51004)
TABLES = ("information", "transfer", "recovery")
PUBLIC = {f"{k}.json" for k in ("plan", "training", "report", *TABLES)}
WEIGHTS = {f"student_{s}.npz" for s in student.FITS}
KEYS = dict(
    information=("seed", "delay_ms", "assumed_ms"),
    transfer=("arm", "seed", "delay_ms"),
    recovery=("arm", "seed", "delay_ms", "treatment"),
)


def plan():
    source = ROOT / "src/stridecheck"
    files = [
        *source.rglob("*.py"),
        source / "phase/step.c",
        ROOT / "scripts/run_walking.py",
        ROOT / "results/delay/previous.json",
        ROOT / "results/phase/learning.csv",
        ROOT / "results/development/steps/plan-250.csv",
    ]
    teacher = read(ROOT / "results/delay/previous.json")["0"]
    return dict(
        protocol=PROTOCOL,
        teacher=dict(
            seed=0,
            update=480,
            mode="calibrated",
            actor_sha256=teacher["actor_sha256"],
            basis=teacher["basis"],
            motion=PLAN,
        ),
        starts=list(STARTS),
        delays_ms=[0, 20, 40],
        training_seeds=list(student.FITS),
        lanes=student.LANES,
        noise=student.NOISE,
        ridge=student.RIDGE,
        inputs="public 0:6 and 12:63, internal clock and estimated head",
        training_starts={str(s): list(student.reset_ids(s)) for s in student.FITS},
        transfer_arms=transfer.ARMS,
        recovery_arms=transfer.RECOVERY_ARMS,
        onset=recovery.ONSET,
        force_y_n=recovery.FORCE,
        lengths=recovery.LENGTHS,
        telemetry=list(recovery.COLUMNS),
        source={str(p.relative_to(ROOT)): digest(p) for p in sorted(files)},
    )


def measure(weights, models):
    actors = transfer.factories(weights, models)
    yield "information", information.run(weights, STARTS)
    yield "transfer", transfer.run(actors, STARTS)
    yield "recovery", recovery.run({k: actors[k] for k in transfer.RECOVERY_ARMS}, STARTS)


def summarize(tables):
    info = information.summarize(tables["information"], STARTS)
    load = recovery.summarize(tables["recovery"], transfer.RECOVERY_ARMS, STARTS)
    handoff = transfer.summarize(
        tables["transfer"], STARTS, tables["information"], tables["recovery"]
    )
    return dict(information=info, transfer=handoff, recovery=load)


def seal(root, kind):
    files = PUBLIC if kind == "tables" else PUBLIC | WEIGHTS
    save(
        root / "manifest.json",
        dict(protocol=PROTOCOL, kind=kind, sha256={f: digest(root / f) for f in sorted(files)}),
    )


def execute(root):
    root.mkdir(parents=True, exist_ok=False)
    spec = plan()
    save(root / "plan.json", spec)
    t = time.perf_counter()
    weights = prior(0)
    training = dict(
        platform=dict(
            python=platform.python_version(),
            mujoco=mujoco.__version__,
            numpy=np.__version__,
            machine=platform.machine(),
            plant="native-cpu",
        ),
        fits=[],
        seconds={},
    )
    models = {}
    training["seconds"]["teacher"] = time.perf_counter() - t
    for s in student.FITS:
        t = time.perf_counter()
        model, receipt = student.fit(weights, s)
        path = root / f"student_{s}.npz"
        np.savez_compressed(path, **model)
        models[s] = student.load(path, receipt["model_sha256"])
        training["fits"].append(receipt)
        training["seconds"][f"fit_{s}"] = time.perf_counter() - t
        print("Fitted", s, receipt["model_sha256"], flush=True)
    t = time.perf_counter()
    tables = {}
    for name, rows in measure(weights, models):
        tables[name] = rows
        save(root / f"{name}.json", rows)
        training["seconds"][name] = time.perf_counter() - t
        print("Measured", name, len(rows), flush=True)
        t = time.perf_counter()
    save(root / "training.json", training)
    save(root / "report.json", summarize(tables))
    if spec != plan():
        raise ValueError("Study source changed during execution")
    seal(root, "full")
    checked(root)


def validate_training(log):
    if [f["seed"] for f in log["fits"]] != list(student.FITS):
        raise ValueError("Wrong student fits")
    if (
        log["platform"]["plant"] != "native-cpu"
        or set(log["seconds"]) != {"teacher", *TABLES, *(f"fit_{s}" for s in student.FITS)}
        or not all(np.isfinite(v) and v > 0 for v in log["seconds"].values())
    ):
        raise ValueError("Wrong training platform or timing")
    for fit in log["fits"]:
        if not re.fullmatch("[0-9a-f]{64}", fit["model_sha256"]) or [
            h["delay_ms"] for h in fit["heads"]
        ] != [0, 20, 40]:
            raise ValueError("Invalid fit identity or incomplete head list")
        for head in fit["heads"]:
            counts = head["counts"]
            if (
                len(counts) != 250
                or counts[0] != student.LANES
                or any(type(n) is not int or n < 2 for n in counts)
                or counts != sorted(counts, reverse=True)
                or sum(counts) != head["labels"]
                or not 0 <= head["fit_mse"] <= 4
            ):
                raise ValueError("Invalid training counts or errors")


def checked(root, replay=False):
    manifest = verify(root)
    kind = manifest["kind"]
    expected = PUBLIC if kind == "tables" else PUBLIC | WEIGHTS
    if (
        kind not in ("tables", "full")
        or manifest["protocol"] != PROTOCOL
        or set(manifest["sha256"]) != expected
        or read(root / "plan.json") != plan()
    ):
        raise ValueError("Incomplete, incompatible or changed walking study")
    log = read(root / "training.json")
    validate_training(log)
    if kind == "full":
        models = {
            f["seed"]: student.load(root / f"student_{f['seed']}.npz", f["model_sha256"])
            for f in log["fits"]
        }
    elif replay:
        raise ValueError("Closed-loop replay requires private fitted student arrays")
    tables = {k: read(root / f"{k}.json") for k in TABLES}
    if summarize(tables) != read(root / "report.json"):
        raise ValueError("Summary disagrees with evidence")
    if replay:
        for k, rows in measure(prior(0), models):
            if rows != tables[k]:
                raise ValueError(f"Closed-loop {k} replay changed")
    return tables


def export_tables(root, out):
    checked(root)
    out.mkdir(parents=True, exist_ok=False)
    for f in PUBLIC:
        shutil.copyfile(root / f, out / f)
    seal(out, "tables")
    checked(out)


def compare(root, tables, reference):
    other = checked(reference)
    differences = []
    changed = flips = 0
    for name, fields in KEYS.items():
        ref = {tuple(r[k] for k in fields): r for r in other[name]}
        for r in tables[name]:
            b = ref.pop(tuple(r[k] for k in fields))
            if r.get("start_sha256") != b.get("start_sha256"):
                raise ValueError("Reset identity changed between studies")
            trace = r["trace_sha256"] != b["trace_sha256"]
            changed += trace
            flips += r["walking"] != b["walking"]
            if r != b:
                keys = (
                    "steps",
                    "walking",
                    "selected_ms",
                    "eligible",
                    "status",
                    "exposed",
                    "survived",
                    "tracking_rmse",
                    "trace_sha256",
                    "prefix_sha256",
                    "probes",
                )
                differences.append(
                    dict(
                        table=name,
                        trial={k: r[k] for k in fields},
                        changes={k: [b[k], r[k]] for k in keys if r.get(k) != b.get(k)},
                        fields=sorted(k for k in r if r[k] != b[k]),
                    )
                )
    a, b = (read(p / "training.json") for p in (root, reference))
    return dict(
        order=["reference", "observed"],
        changed_traces=changed,
        walking_flips=flips,
        rows=sum(map(len, tables.values())),
        differences=differences,
        platforms=[b["platform"], a["platform"]],
        changed_models=[
            v["seed"]
            for u, v in zip(b["fits"], a["fits"], strict=True)
            if u["model_sha256"] != v["model_sha256"]
        ],
    )


def result(root, replay=False, reference=None):
    tables = checked(root, replay)
    report = dict(
        verified="closed_loop" if replay else "recount",
        summary=summarize(tables),
        manifest_sha256=digest(root / "manifest.json"),
    )
    if reference is not None:
        report["comparison"] = compare(root, tables, reference)
    return report

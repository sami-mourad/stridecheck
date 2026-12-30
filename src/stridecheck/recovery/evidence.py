"""Archive checks for paired M5 results. Recompute metrics from the native replay."""

import csv
import io
import re
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from ..analysis import read
from ..cli import _versions, digest, save, verify
from .experiment import measure, summarize
from .protocol import (
    DURATION,
    DWELL,
    RESPONSE,
    STUDENTS,
    assignments,
    check_trace,
    design,
    endpoint,
    in_band,
)

FILES = ("plan.json", "prefixes.csv", "episodes.csv", "paired.csv", "traces.npz", "report.json")


def _roster(students):
    """Keep label, optimization, training exposure and input contracts fixed."""
    manifest = verify(students)
    hashes = manifest["sha256"]
    if not {"report.json", "delay.onnx", "temporal.onnx"} <= set(hashes):
        raise ValueError("Missing M4 model or untracked student report")
    report = read(students / "report.json")
    if (
        report["protocol"] != "M4-development-v2"
        or report["private_label_delay"] != 0
        or not report["full"]
        or report["teacher_sha256"] != manifest["history"][0]["teacher_sha256"]
    ):
        raise ValueError("Expected full M4 study with hidden label delay")
    for arm in STUDENTS:
        detail = report["arms"][arm]
        counts = [3840, 0, 0] if arm == "temporal" else [1280] * 3
        if (
            detail["history"] != 16
            or detail["ticks_by_delay"] != {str(i): n for i, n in enumerate(counts)}
            or detail["budgets"]
            != dict(
                teacher_queries=3840,
                env_steps=3840,
                student_grad_steps=300,
                row_presentations=38400,
            )
        ):
            raise ValueError("Unexpected M4 history, delays or label budget")
    return dict(
        models={k: hashes[k + ".onnx"] for k in STUDENTS},
        report_sha256=hashes["report.json"],
        teacher_sha256=report["teacher_sha256"],
        teacher_seed=report["teacher_seed"],
        student_seed=report["student_seed"],
        teacher_steps=report["teacher_steps"],
    )


def _actors(students):
    from ..distillation import _session

    def load(path):
        session = _session(path, 16)
        return lambda frames: session.run(["action"], {"history": frames[None]})[0][0]

    return {k: load(students / (k + ".onnx")) for k in STUDENTS}


def _csv(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode("utf-8")


def _source():
    root = Path(__file__).parent
    paths = sorted(root.glob("*.py")) + [
        root.parent / n
        for n in ("world.py", "student.py", "body.py", "stress.py", "distillation.py")
    ]
    return {p.relative_to(root.parent).as_posix(): digest(p) for p in paths}


def run(out, students):
    out, students = out.resolve(), students.resolve()
    if out.is_relative_to(students):
        raise ValueError("Keep the new evidence outside the student directory")
    roster = _roster(students)
    source = _source()
    out.mkdir(parents=True, exist_ok=False)
    save(out / "plan.json", dict(**design(), roster=roster))
    report, tables, traces = measure(roster, _actors(students))
    if _roster(students) != roster or _source() != source:
        raise ValueError("Input models or source changed during evaluation")
    for name, rows in tables.items():
        (out / (name + ".csv")).write_bytes(_csv(rows))
    np.savez_compressed(out / "traces.npz", **traces)
    save(out / "report.json", report)
    save(
        out / "manifest.json",
        dict(
            history=[dict(versions=_versions(), source=source, roster=roster)],
            sha256={name: digest(out / name) for name in FILES},
        ),
    )
    verify(out)
    return report


def _check_header(out):
    """Validate input bytes and the prospective grid before interpreting recorded telemetry."""
    manifest = verify(out)
    if set(manifest["sha256"]) != set(FILES):
        raise ValueError("Incomplete recovery manifest")
    if manifest["history"][0].get("source") != _source():
        raise ValueError("Recovery source differs from this checkout")
    plan = read(out / "plan.json")
    roster = plan.pop("roster")
    if (
        plan != design()
        or roster != manifest["history"][0]["roster"]
        or set(roster["models"]) != set(STUDENTS)
        or any(
            not re.fullmatch("[0-9a-f]{64}", v)
            for v in [*roster["models"].values(), roster["teacher_sha256"], roster["report_sha256"]]
        )
    ):
        raise ValueError("Changed protocol or model identities")
    return roster


def _rows(path, name):
    with (path / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def recount(out):
    """Reduce the saved traces without assuming identical floating point on a new host."""
    roster = _check_header(out)
    prefixes, episodes, keys = [], [], set()
    with np.load(out / "traces.npz", allow_pickle=False) as traces:
        for i, (cell, saved) in enumerate(zip(assignments(), _rows(out, "prefixes"), strict=True)):
            key = f"p{i:02d}"
            trace = traces[key]
            keys.add(key)
            check_trace(trace, cell["onset"], 0)
            reached = bool(trace[-1, 3] >= 0.45 and trace[-1, 4] >= 0.55)
            eligible = reached and bool(in_band(trace[-DWELL:]).all())
            prefix = dict(
                id=key,
                **cell,
                reached=reached,
                prefix_steps=len(trace),
                eligible=eligible,
                prefix_sha256=sha256(trace.tobytes()).hexdigest(),
                state_sha256=saved["state_sha256"],
                history_sha256=saved["history_sha256"],
                fifo_sha256=saved["fifo_sha256"],
            )
            prefixes.append(prefix)
            if reached:
                for arm, treatment in product(STUDENTS, DURATION):
                    name = f"{key}_{arm}_{treatment}"
                    keys.add(name)
                    branch = traces[name]
                    check_trace(branch, RESPONSE, DURATION[treatment])
                    episodes.append(
                        dict(
                            **prefix, policy=arm, treatment=treatment, **endpoint(branch, eligible)
                        )
                    )
        if keys != set(traces):
            raise ValueError("Unexpected traces")
    report, tables = summarize(roster, prefixes, episodes)
    _check_outputs(out, report, tables)
    return report


def verified(out, students=None):
    """Rebuild prefixes, FIFO, interventions, endpoints and contrasts from the issued actions."""
    roster = _check_header(out)
    if students is not None and _roster(students) != roster:
        raise ValueError("Wrong student artifacts")
    actors = _actors(students) if students else {}
    with np.load(out / "traces.npz", allow_pickle=False) as replay:
        report, tables, _ = measure(roster, actors, replay)
    _check_outputs(out, report, tables)
    return report


def _check_outputs(out, report, tables):
    if report != read(out / "report.json") or any(
        _csv(v) != (out / (k + ".csv")).read_bytes() for k, v in tables.items()
    ):
        raise ValueError("Evidence differs from the reconstructed endpoints")


def comparison(current, reference):
    """Compare by proposed prefix ID, reporting cross-host state drift separately."""
    recount(reference)

    def load(path):
        return {(r["id"], r["treatment"]): r for r in _rows(path, "paired")}

    a, b = load(current), load(reference)
    common = sorted(a.keys() & b.keys())
    changed = []
    for key in common:
        diff = {
            k: dict(observed=v, reference=b[key][k]) for k, v in a[key].items() if v != b[key][k]
        }
        if diff:
            changed.append(dict(id=key[0], treatment=key[1], changes=diff))

    def changed_rows(table, keys, value):
        def indexed(path):
            return {tuple(row[k] for k in keys): row[value] for row in _rows(path, table)}

        observed, baseline = indexed(current), indexed(reference)
        return sorted(k for k in observed.keys() & baseline.keys() if observed[k] != baseline[k])

    def hashes(path):
        return {
            r["id"]: (r["state_sha256"], r["history_sha256"], r["fifo_sha256"])
            for r in _rows(path, "prefixes")
            if r["reached"] == "True"
        }

    x, y = hashes(current), hashes(reference)
    ma, mb = (read(p / "manifest.json")["history"][0] for p in (current, reference))
    return dict(
        same_models=ma["roster"]["models"] == mb["roster"]["models"],
        same_source=ma["source"] == mb["source"],
        same_versions=ma["versions"] == mb["versions"],
        matched=len(common),
        changed_prefix_traces=changed_rows("prefixes", ["id"], "prefix_sha256"),
        changed_branch_traces=changed_rows(
            "episodes", ["id", "policy", "treatment"], "trace_sha256"
        ),
        changed_start_states=sorted(k for k in x.keys() & y.keys() if x[k] != y[k]),
        observed_only=sorted(a.keys() - b.keys()),
        reference_only=sorted(b.keys() - a.keys()),
        changed=changed,
    )

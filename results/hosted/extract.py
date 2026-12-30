"""Recreate the public extract from the verified, unpacked default return."""

import csv
import hashlib
import io
import json
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M1 = runpy.run_path(str(HERE.parent / "m1/check_horizons.py"))
ARCHIVE = "895a20edabf4cf26521f791956e08b47418b756b0edbaee41c814555a8ef7cf0"
MANIFEST = "e975458e6bc1ec90234c596e4ca24d55bf53b353f3f47d03128f6fccc3dfaca1"
SOURCE = "47e4ea4b54a05dbf7f17f4db9700d60efa85eaad17aead72eea4501ec3087664"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def endpoints(root, audit):
    tables = []
    for folder, cap in (("smoke", 50), ("replay250", 250)):
        base = root / "study/ubuntu" / folder
        for file, expected in audit["fit"]["weight_hashes"].items():
            require(digest((base / file).read_bytes()) == expected, "M1 fit drift")
        data = (base / "episodes.json").read_bytes()
        require(digest(data) == audit["episode_sha256"][str(cap)], "Episodes digest")
        table = {}
        for row in json.loads(data):
            key = tuple(row[k] for k in M1["FIELDS"][:5])
            require(key not in table and row["horizon"] == cap, "Unexpected M1 cell")
            require(row["truncated"] == row["survived_horizon"] != row["terminated"], "Boundary")
            table[key] = row
        require(set(table) == set(M1["CASES"]), "M1 grid")
        tables.append(table)
    rows = []
    for key in M1["CASES"]:
        a, b = [table[key] for table in tables]
        for field in ("command", "pulse_xy_newtons", "push_tick", "chest_mass_factor"):
            require(a[field] == b[field], f"Unpaired {field}")
        values = [*key, a["push_tick"]]
        for row in (a, b):
            values.extend((row["steps"], int(row["terminated"]), row["pulse_ticks_observed"]))
        rows.append(dict(zip(M1["FIELDS"], map(str, values), strict=True)))
    M1["verify"](rows)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=M1["FIELDS"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def extract(root):
    manifest = (root / "SHA256SUMS").read_bytes()
    require(digest(manifest) == MANIFEST, "Unexpected inner manifest")
    hashes = {}
    for line in manifest.decode().splitlines():
        expected, file = line.split("  ", 1)
        require(digest((root / file).read_bytes()) == expected, f"Mismatch for {file}")
        hashes[file] = expected
    require(len(hashes) == 101, "Unexpected return size")

    def read(file):
        require(file in hashes, "Missing manifest entry")
        return json.loads((root / file).read_bytes())

    status, session = read("PASS.json"), read("session.json")
    require(status["source"] == SOURCE == session["source"], "Wrong source")
    require(status["status"] == "complete", "Incomplete run")
    stages = {}
    for key in status["completed_stages"]:
        step = read(f"steps/{key}.json")
        verified = step["verified"]
        require(verified["sha256"] == hashes[verified["file"]], "Stage receipt mismatch")
        stages[key] = dict(seconds=step["seconds"], output_sha256=verified["sha256"])

    durations = io.StringIO()
    writer = csv.writer(durations, lineterminator="\n")
    writer.writerow(["fit", "policy", "seed", "delay_ticks", "steps"])
    m0 = []
    for folder in ("m0", "m0-repeat"):
        summary = read(f"study/{folder}/receipt.json")
        baseline = read(f"study/{folder}/baseline/baseline.json")
        require(summary["traces_sha256"] == hashes[f"study/{folder}/traces.json"], "M0 digest")
        for row in summary["cells"]:
            writer.writerow([folder, row["policy"], row["seed"], row["delay"], row["steps"]])
        m0.append(
            dict(
                trace_script_sha256=summary["trace_script_sha256"],
                baseline_manifest_sha256=summary["baseline_manifest_sha256"],
                receipt_sha256=hashes[f"study/{folder}/receipt.json"],
                environment=summary["environment"],
                train_steps=baseline["actual_steps"],
                device=baseline["device"],
                conditions=len(summary["cells"]),
                total_ticks=summary["total_ticks"],
                traces_sha256=summary["traces_sha256"],
                changed_durations_vs_archive=summary["changed_durations_vs_archive"],
            )
        )

    audit = read("study/m1-ubuntu.json")
    parity = read("study/ubuntu/parity.json")
    files = {
        "m0.csv": durations.getvalue().encode(),
        "m1_pairs.csv": endpoints(root, audit),
        "demo.json": (root / "delay/demo/report.json").read_bytes(),
        "gate.json": (root / "delay/parity/parity.json").read_bytes(),
        "gate.csv": (root / "delay/parity/trace.csv").read_bytes().replace(b"\r\n", b"\n"),
    }
    receipt = dict(
        archive_sha256=ARCHIVE,
        source_sha256=SOURCE,
        manifest_sha256=MANIFEST,
        files_verified=len(hashes),
        settings=status["settings"],
        protocol=session["protocol"],
        accelerator=session["gpu"],
        software=session["packages"],
        gpu_runtime=read("study/ubuntu/gpu.json")["versions"],
        stages=stages,
        m0=m0,
        m1=dict(
            fit=audit["fit"],
            episode_sha256=audit["episode_sha256"],
            by_cap=audit["by_cap"],
            parity={
                k: parity[k]
                for k in (
                    "passed",
                    "backend",
                    "device",
                    "first_contact_tick",
                    "pre_contact_max",
                    "ticks_from_contact",
                    "ticks",
                    "censored",
                )
            },
        ),
        raw_gate_csv_sha256=hashes["delay/parity/trace.csv"],
        sha256={name: digest(data) for name, data in files.items()},
    )
    files["receipt.json"] = (
        json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    return files


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python extract.py UNPACKED_RETURN NEW_DIRECTORY")
    files = extract(Path(sys.argv[1]))
    output = Path(sys.argv[2])
    output.mkdir()
    for name, data in files.items():
        (output / name).write_bytes(data)

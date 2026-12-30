"""Reproduce the StrideCheck M1 horizon comparison with the Python standard library.

Without an argument, check the published extract. With an evidence root, also
verify both original episode files and model hashes against the local archives.
"""

import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "m1_pairs.csv"
CASES = tuple(
    itertools.product(
        ("neutral", "teacher", "student"), (201, 202, 203), (0.4, 0.8, 1.2), (0, 20, 40), (0, 1)
    )
)
ARCHIVE = {
    "smoke": "54165475e391a88d14c7ed8527c44fe82c8acf84516587da896c9fb5e4459d30",
    "replay250": "b317bd9228c31ed455045935874fbd2dcd783fe8f353755aab9a832513ed3c9f",
}
WEIGHTS = {
    "student.onnx": "33b9c39d668662b73a70b9e1750601b25edb50eed0bc07d179cc00a3a27a58d8",
    "teacher.msgpack": "5f1d1c8f2cc9b3bc3f7b6a34f66007185802b751634492798c341e17034af47d",
}
FIELDS = "policy seed friction delay_ms push_scale push_tick".split()
FIELDS += [f"{field}_{h}" for h in (50, 250) for field in ("steps", "fell", "push_ticks")]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def from_archive(root):
    tables = []
    for directory, episode_hash in ARCHIVE.items():
        path = root / directory
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf8"))["sha256"]
        for file, expected in {**WEIGHTS, "episodes.json": episode_hash}.items():
            actual = hashlib.sha256((path / file).read_bytes()).hexdigest()
            check(manifest[file] == actual == expected, f"Digest mismatch at {path / file}")
        table = {}
        for row in json.loads((path / "episodes.json").read_text(encoding="utf8")):
            key = tuple(row[f] for f in FIELDS[:4]) + (int(row["push_scale"]),)
            check(row["push_scale"] == key[-1] and key not in table, f"Unexpected row {key}")
            check(row["horizon"] == (50 if directory == "smoke" else 250), "Wrong cap")
            check(row["terminated"] != row["truncated"], "Ambiguous boundary")
            check(row["truncated"] == row["survived_horizon"], "Wrong survival flag")
            table[key] = row
        check(set(table) == set(CASES), "Incomplete condition grid")
        tables.append(table)
    for key in CASES:
        a, b = [t[key] for t in tables]
        for field in ("command", "pulse_xy_newtons", "push_tick", "chest_mass_factor"):
            check(a[field] == b[field], f"Mismatched {field} at {key}")
        values = [*key, a["push_tick"]]
        for row in (a, b):
            values += [row["steps"], int(row["terminated"]), row["pulse_ticks_observed"]]
        yield dict(zip(FIELDS, map(str, values), strict=True))


def verify(rows):
    seen = set()
    for row in rows:
        key = (
            row["policy"],
            int(row["seed"]),
            float(row["friction"]),
            int(row["delay_ms"]),
            int(row["push_scale"]),
        )
        check(key in CASES and key not in seen, f"Unexpected or repeated key {key}")
        seen.add(key)
        onset = int(row["push_tick"])
        check(onset == ({201: 29, 202: 53, 203: 57}[key[1]] if key[4] else -1), "Wrong onset")
        for h in (50, 250):
            n, fall, pulse = (int(row[f"{k}_{h}"]) for k in ("steps", "fell", "push_ticks"))
            check(0 < n <= h and fall in (0, 1) and (fall or n == h), "Invalid boundary")
            check(pulse == (max(0, min(n - onset, 3)) if key[4] else 0), "Wrong exposure")
        check(int(row["steps_50"]) == min(50, int(row["steps_250"])), "Duration mismatch")
        check(
            int(row["fell_50"]) == int(int(row["steps_250"]) <= 50 and int(row["fell_250"])),
            "Ending mismatch",
        )
    check(seen == set(CASES), "Missing experimental cells")
    assigned = sum(int(r["push_scale"]) for r in rows)
    for h in (50, 250):
        falls = sum(int(r[f"fell_{h}"]) for r in rows)
        exposed = sum(int(r[f"push_ticks_{h}"]) > 0 for r in rows)
        print(
            f"{h / 50:g} s | {len(rows) - falls}/{len(rows)} reached cap upright"
            f" | {exposed}/{assigned} assigned pushes began"
        )
    ticks = [int(r["steps_250"]) for r in rows if int(r["fell_250"])]
    if ticks:
        print(f"Fall times ranged from {min(ticks) / 50:.2f} to {max(ticks) / 50:.2f} s")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python check_horizons.py [path-to-M1-evidence-root]")
    with DATA.open(newline="", encoding="utf8") as stream:
        records = list(csv.DictReader(stream))
    verify(records)
    if len(sys.argv) == 2:
        check(records == list(from_archive(Path(sys.argv[1]))), "Archive and extract differ")
        print("Both episode digests, model identities and paired extract match.")
    else:
        print("Checked the extract only. Original weights and logs were not loaded.")

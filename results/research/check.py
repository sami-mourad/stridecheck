"""Recount the public evidence without installing StrideCheck or opening model files."""

import csv
import hashlib
import itertools
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def passes(r):
    t = json.loads(r["switch_ticks"])
    return (
        r["truncated"] == "True"
        and int(r["steps"]) == 250
        and len(t) >= 4
        and t[0] <= 125 < t[-1]
        and float(r["progress_m"]) >= 1.25
        and float(r["contact_fraction"]) >= 0.9
        and bool(r["slip_m_s"])
        and float(r["slip_m_s"]) <= 0.15
        and float(r["tracking_rmse"]) <= 0.30
    )


def main():
    for name, digest in json.loads((BASE / "sha256.json").read_text()).items():
        require(
            Path(name).name == name
            and hashlib.sha256((BASE / name).read_bytes()).hexdigest() == digest,
            name,
        )
    doc = json.loads((BASE / "cpu.json").read_text())
    require(sum(doc["counts"].values()) == len(doc["cells"]) == 3179, "Wrong roster")
    with (BASE / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == 570 and all(passes(r) == (r["walking"] == "True") for r in rows),
        "Walking classification",
    )

    def trials(group, name):
        r = [x for x in rows if x["condition"] == group and x["policy"] == name]
        require(len(r) == 20 and {int(x["seed"]) for x in r} == set(range(921, 941)), group)
        return {x["seed"]: passes(x) for x in r}

    clean = json.loads((BASE / "motion.json").read_text())
    print("Prior pairs", clean["shape"][0], "switches", clean["screen"]["support_switches"])
    print("Additional starts, walks out of 20")
    for policy in ("tape", "clock", "fit-4", "fit-16", "fit-64", "lqr"):
        selected = [x for x in rows if x["group"] == "additional" and x["policy"] == policy]
        require(
            len(selected) == 20 and {int(x["seed"]) for x in selected} == set(range(901, 921)),
            policy,
        )
        print(policy, sum(map(passes, selected)))
    print("Scenario     clean  mixed  mixed-only  clean-only")
    for cond in ("clean", "delay20", "pulse", "both", "delay40"):
        a, b = trials(cond, "clean"), trials(cond, "mixed")
        print(
            f"{cond:12s} {sum(a.values()):4d} {sum(b.values()):6d} {sum(b[s] and not a[s] for s in a):10d} {sum(a[s] and not b[s] for s in a):11d}"
        )
    for name in ("full", "critic-only", "blind", "amp"):
        cohort = [
            x
            for k, x in doc["cells"].items()
            if k.startswith("ppo/" + name + "/512/straight/teacher/")
        ]
        require(len(cohort) == 5, "Expected five straight starts")
        print(name, "PPO straight passes", sum(x["walking"] for x in cohort), "of 5")
    with (BASE / "stress.csv").open() as f:
        grid = list(csv.DictReader(f))
    names = {"teacher", "neutral", "bc", "temporal", "single", "mlp", "delay", "staged", "delay_bc"}

    def key(r):
        return (
            r["policy"],
            int(r["seed"]),
            float(r["friction"]),
            int(r["delay_ms"]),
            int(r["push_scale"]),
            int(r["load_z_n"]),
        )

    expected = set(
        itertools.product(
            names, (201, 202, 203), (0.4, 0.8), (0, 20, 40, 60, 80), (0, 1), (0, -147)
        )
    )
    require(len(grid) == len(expected) and set(map(key, grid)) == expected, "M5 assignments")
    for series in (grid, [r for r in grid if int(r["delay_ms"]) in (0, 40)]):
        loads = [r for r in series if int(r["load_z_n"])]
        print(
            "Stress rows",
            len(series),
            "survivors",
            sum(x["survived"] == "True" for x in series),
            "load exposures",
            sum(int(x["load_ticks"]) > 0 for x in loads),
            "of",
            len(loads),
        )
    for policy in ("delay", "temporal"):
        subset = [x for x in grid if x["policy"] == policy and int(x["delay_ms"]) == 40]
        print(
            policy,
            "40 ms",
            sum(x["survived"] == "True" for x in subset),
            "of",
            len(subset),
            "mean ticks",
            round(sum(int(x["steps"]) for x in subset) / len(subset), 3),
        )


if __name__ == "__main__":
    main()

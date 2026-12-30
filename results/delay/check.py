"""Recount the released delayed control study with the Python standard library."""

import csv
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PHASE = HERE.parent / "phase"
POINTS = [0, 80, 160, 240, 320, 480, 640]
FITS = [f"native-{m}-{s}" for m in ("calibrated", "unaware") for s in range(3)] + [
    "mjx-calibrated-0"
]
CONTROLS = ("previous", "muted", "nominal", "advance", "unaware", "previous_predict")
SEEDS = {
    "development": range(81, 86),
    "matched": range(1001, 1021),
    "additional": range(1101, 1121),
}
CONDITION = ("clean", "delay20", "delay40")
REFERENCE = "601a26e72c173a2fc355a36fe5e3cae6c141bb190970de447c4aee0a24c9264b"
HASH = re.compile("[a-f0-9]{64}")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    with path.open(newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            require(None not in row and None not in row.values(), f"Malformed row in {path.name}")
            yield row


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def verify_runs():
    plans, prev, gate = map(read, ("plans.json", "previous.json", "parity.json"))
    require(set(plans) == set(FITS) and set(prev) == set("012"), "Unexpected fit roster")
    src = REPO / "src/stridecheck"
    limits = dict(q=1e-7, v=1e-6, landmarks=1e-7, contact=0.0, effort=1e-8, task=1e-7, fall=0.0)
    require(
        gate["protocol"] == "phase-mjx-gate-v1"
        and gate["passed"] is True
        and gate["anchored_steps"] == 2250
        and (gate["lanes"], gate["ticks"], gate["dtype"]) == (9, 250, "float64")
        and gate["reference"] == REFERENCE
        and gate["limits"] == limits
        and all(0 <= gate["max_abs_error"][k] <= v for k, v in limits.items())
        and gate["source"]
        == {p.name: digest(p) for p in [src / "delay/mjx.py", REPO / "scripts/check_delay_mjx.py"]},
        "Invalid MJX gate",
    )
    names = "world.py body.py motion.py planning.py gait.py phase/ppo.py phase/native.py phase/step.c delay/control.py delay/train.py"
    common = {k: digest(src / k) for k in names.split()}
    # These seven receipts predate the equal-budget clean control. Pin their trainer
    # independently. The paired evidence verifies the current trainer on both arms.
    common["delay/train.py"] = "749a2b62797435f20735c9d064dc90e140f1c1541bf8382cf80b3a44cf9539a5"
    for fit, p in plans.items():
        backend, mode, seed = fit.split("-")
        hashes = common.copy()
        parity = None
        if backend == "mjx":
            hashes["delay/mjx.py"] = digest(src / "delay/mjx.py")
            parity = digest(HERE / "parity.json")
            require(
                (p["platform"]["plant"], p["platform"]["device"])
                == (gate["backend"], gate["device"]),
                "Gate device mismatch",
            )
        expected = dict(
            protocol="delay-ppo-v1",
            points=POINTS,
            batch=64,
            horizon=8,
            lanes=[16, 16, 32],
            delays_ms=[0, 20, 40],
            arm="tracking",
            mode=mode,
            backend=backend,
            seed=int(seed),
            epochs=4,
            minibatch=256,
            gamma=0.98,
            gae=0.95,
            noise=0.27,
            lr=0.09,
            clip=0.2,
            reference=REFERENCE,
            source=hashes,
            parity_sha256=parity,
        )
        require(all(p[k] == v for k, v in expected.items()), f"Unexpected plan or source for {fit}")
    old = {(r["fit"], r["update"]): r["actor_sha256"] for r in records(PHASE / "learning.csv")}
    for s, r in prev.items():
        require(
            r["actor_sha256"] == old["tracking-s" + s, "480"]
            and HASH.fullmatch(r["basis"])
            and r["basis"] == prev["0"]["basis"]
            and len(r["weights"]) == 5
            and all(len(w) == 5 and all(map(math.isfinite, w)) for w in r["weights"]),
            f"Previous actor {s}",
        )
    todo = {(fit, u) for fit in FITS for u in POINTS}
    for r in records(HERE / "learning.csv"):
        fit, u = r["fit"], int(r["update"])
        require((fit, u) in todo, f"Unexpected or duplicate checkpoint {fit} {u}")
        todo.remove((fit, u))
        expected = (512 * u, 8 * u, 640 * u if plans[fit]["mode"] == "calibrated" else 0)
        require(
            tuple(int(r[k]) for k in ("steps", "optimizer_steps", "forecast_steps")) == expected
            and HASH.fullmatch(r["actor_sha256"])
            and (u or r["actor_sha256"] == old["tracking-s0", "0"])
            and 0 <= float(r["amplitude"]) <= 1
            and min(int(r["falls"]), int(r["caps"])) >= 0
            and int(r["falls"]) + 250 * int(r["caps"]) <= expected[0]
            and all(0 <= float(r[k]) < math.inf for k in ("elapsed_s", "setup_s")),
            f"Checkpoint {fit} {u}",
        )
    require(not todo, "Missing training record")


def schedule():
    for fit in FITS:
        for d in range(3):
            for split, seeds in SEEDS.items():
                for u in POINTS if split == "development" else POINTS[-1:]:
                    yield (fit, split, "joint", u, d, 0), seeds
            if "calibrated" in fit:
                yield (fit, "matched", "joint", 640, d, 1), SEEDS["matched"]
                for policy in CONTROLS if d else CONTROLS[:2]:
                    u = -1 if policy.startswith("previous") else 640
                    yield (fit, "matched", policy, u, d, 0), SEEDS["matched"]


def check_walk(row, ticks):
    """Recompute passes and failures from the recorded post-step contact events."""
    n = int(row["steps"])
    name = row["trace_sha256"]
    # Each supporting foot must persist for at least three control ticks.
    require(
        isinstance(ticks, list)
        and len(ticks) == int(row["switches"])
        and all(type(t) is int and 4 <= t <= n - 2 for t in ticks)
        and all(b - a >= 3 for a, b in zip(ticks, ticks[1:], strict=False)),
        f"Invalid support events for {name}",
    )
    contact = float(row["contact"])
    slip = float(row["slip"]) if row["slip"] else None
    require(
        1 <= n <= 250
        and (row["terminated"], row["truncated"]) in (("True", "False"), ("False", "True"))
        and (row["truncated"] == "False" or n == 250)
        and 0 <= contact <= 1
        and (slip is None) == (contact == 0)
        and (slip is None or (0 <= slip and math.isfinite(slip)))
        and math.isfinite(float(row["progress_m"]))
        and 0 <= float(row["tracking_rmse"]) < math.inf,
        f"Invalid gait data for {name}",
    )
    passed = (
        row["truncated"] == "True"
        and len(ticks) >= 4
        and ticks[0] <= 125 < ticks[-1]
        and float(row["progress_m"]) >= 1.25
        and contact >= 0.9
        and slip <= 0.15
        and float(row["tracking_rmse"]) <= 0.3
    )
    require(row["walking"] == str(passed), f"Walk decision differs for {name}")
    return passed


def verify():
    verify_runs()
    support = read("support.json")
    old = {
        (r["fit"][-1], int(r["seed"]), r["condition"]): r
        for r in records(PHASE / "episodes.csv")
        if r["policy"] == "ppo" and r["fit"].startswith("tracking") and r["update"] == "480"
    }
    groups = {k: set() for k, _ in schedule()}
    todo = {(k, s) for k, seeds in schedule() for s in seeds}
    starts = {}
    for r in records(HERE / "episodes.csv"):
        fit, split, policy = r["fit"], r["split"], r["policy"]
        u, d, pulse, seed = (int(r[k]) for k in ("update", "lag", "pulse", "seed"))
        k = (fit, split, policy, u, d, pulse)
        require((k, seed) in todo, f"Unexpected or duplicate episode {k} {seed}")
        todo.remove((k, seed))
        start = r["start_sha256"]
        require(
            HASH.fullmatch(start)
            and HASH.fullmatch(r["trace_sha256"])
            and starts.setdefault(seed, start) == start
            and int(r["delay_ms"]) == d * 20,
            f"Pairing {k} {seed}",
        )
        if split != "additional":
            require(
                start == old[fit[-1], seed, "clean"]["start_sha256"], f"Changed old start {seed}"
            )
        if policy == "previous":
            prior = old[fit[-1], seed, CONDITION[d]]
            for key in (
                "trace_sha256",
                "walking",
                "steps",
                "terminated",
                "truncated",
                "return",
                "tracking_rmse",
            ):
                require(r[key] == prior[key], f"Previous {key} changed at {k} {seed}")
        n = int(r["steps"])
        numbers = ("progress_m", "return", "tracking_rmse", "reach", "gap", "impulse_ns")
        require(
            all(math.isfinite(float(r[f])) for f in numbers)
            and all(float(r[f]) >= 0 for f in numbers[2:]),
            f"Measurement {k}",
        )
        if check_walk(r, support.get(r["trace_sha256"])):
            groups[k].add(seed)
        ticks, impulse = 0, 0.0
        if pulse:
            ref = old[fit[-1], seed, "pulse"]
            ticks = max(0, min(3, n - int(ref["pulse_start_tick"])))
            require(ref["pulse_ticks"] == "3", "Invalid original pulse coverage")
            impulse = float(ref["impulse_ns"]) * ticks / 3
        require(
            int(r["pulse_ticks"]) == ticks
            and math.isclose(float(r["impulse_ns"]), impulse, abs_tol=1e-12),
            f"Pulse {k} {seed}",
        )
    require(
        not todo and len(set(starts.values())) == 45, f"Missing {len(todo)} probes or reused starts"
    )
    return groups


def supplemental():
    hashes = read("sha256.json")
    require(
        set(hashes)
        == set(
            [
                "episodes.csv",
                "plans.json",
                "parity.json",
                "learning.csv",
                "previous.json",
                "retention.json",
                "retention.csv",
                "backends.json",
                "protocol.md",
                "pilots.csv",
                "support.json",
            ]
        ),
        "Missing evidence",
    )
    for k, v in hashes.items():
        require(digest(HERE / k) == v, f"Changed evidence {k}")
    support = read("support.json")
    traces = {
        row["trace_sha256"]
        for table in ("episodes.csv", "retention.csv")
        for row in records(HERE / table)
    }
    require(set(support) == traces, "Missing or unexpected support events")
    ledger = read("retention.json")
    expected = {
        (name, d, s)
        for name in ("retained", "prior_forecast", "shared")
        for d in range(1 if name == "shared" else 3)
        for s in (*range(1001, 1021), *range(1201, 1251))
    }
    grid = {}
    starts = {}
    for r in records(HERE / "retention.csv"):
        s = int(r["seed"])
        k = (r["policy"], int(r["lag"]), s)
        require(
            k in expected
            and k not in grid
            and starts.setdefault(s, r["start_sha256"]) == r["start_sha256"],
            "Bad retention pairs",
        )
        check_walk(r, support[r["trace_sha256"]])
        grid[k] = r
    require(expected == grid.keys() and len(ledger["groups"]) == 6, "Retention grid mismatch")
    for g in ledger["groups"]:
        seeds = range(1001, 1021) if g["split"] == "matched" else range(1201, 1251)
        d = g["delay_ms"] // 20
        for key in ("retained", "shared", "prior_forecast"):
            policy = "retained" if d and key == "shared" else key
            require(
                g[key] == sum(grid[policy, d, s]["walking"] == "True" for s in seeds),
                "Wrong retention count",
            )
        if not d:
            require(
                all(
                    grid["retained", 0, s]["trace_sha256"]
                    == grid["prior_forecast", 0, s]["trace_sha256"]
                    for s in seeds
                ),
                "Clean trace changed",
            )
    print("Verified 490 post-study trials. Clean trace equality holds on all 70 starts.")


def main():
    supplemental()
    groups = verify()
    print("Checked 7 fits, 49 checkpoints and 2,935 episodes, including prior policy traces.")
    print("Recomputed all 3,425 walking labels using recorded support switches in both halves.")
    print("Final passes at 0/20/40 ms. Development uses 5 resets. Other groups use 20.")
    print("Pulse uses matched starts. A dash denotes an omitted treatment.")
    for fit in FITS:

        def counts(split, policy="joint", pulse=0, fit=fit):
            u = -1 if policy.startswith("previous") else 640
            return "/".join(
                str(len(groups[fit, split, policy, u, d, pulse]))
                if (fit, split, policy, u, d, pulse) in groups
                else "-"
                for d in range(3)
            )

        print(
            f"{fit:21} dev {counts('development')}  matched {counts('matched')}  additional {counts('additional')}  pulse {counts('matched', pulse=1)}"
        )
        if "calibrated" in fit:
            print("  " + "  ".join(f"{name} {counts('matched', name)}" for name in CONTROLS))
            pairs = []
            for d in range(3):
                a = groups[fit, "matched", "joint", 640, d, 0]
                b = groups[fit, "matched", "previous", -1, d, 0]
                pairs.append(f"+{len(a - b)} -{len(b - a)}")
            print("  Gains and losses vs original at 0, 20, 40 ms  " + "   ".join(pairs))


if __name__ == "__main__":
    main()

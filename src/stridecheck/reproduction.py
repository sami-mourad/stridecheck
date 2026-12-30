"""Read a complete trusted StrideCheck M1 directory or Colab evidence ZIP. No training or extraction."""

import hashlib
import itertools
import json
import math
import statistics
import zipfile
from pathlib import Path

from .analysis import paired_grid
from .m1audit import audit
from .parity import divergence
from .world import REWARD_KEYS


def require(ok, label):
    if not ok:
        raise ValueError(label)


def check_cells(rows, cap):
    grid = paired_grid(rows)
    require(all(x["horizon"] == cap for x in rows), "unexpected time limit")
    return grid


def key(x):
    return tuple(x[k] for k in ("policy", "seed", "friction", "delay_ms", "push_scale"))


def check_reward(row):
    terms = row["decomposed_rewards"]
    require(
        set(terms) == set(REWARD_KEYS)
        and math.isclose(sum(terms.values()), row["return"], abs_tol=1e-7),
        "reward decomposition",
    )


def report(source):
    from flax.serialization import msgpack_restore

    # Validate bytes, neutral invariance, fixed-window summaries and pairing first.
    portable = audit(source)
    base = Path(source)
    archive = zipfile.ZipFile(base) if base.is_file() else None
    try:
        if archive:
            require(len(set(archive.namelist())) == len(archive.namelist()), "Duplicate ZIP paths")

        def data(name):
            if archive:
                info = archive.getinfo(name)
                require(info.file_size < 128 * 1024**2, name)
                return archive.read(info)
            return (base / name).read_bytes()

        def load(name):
            return json.loads(data(name))

        def manifest(folder):
            m = load(folder + "/manifest.json")
            for n, digest in m["sha256"].items():
                require(
                    Path(n).name == n
                    and hashlib.sha256(data(folder + "/" + n)).hexdigest() == digest,
                    folder + "/" + n,
                )
            return m

        def summarize(rows):
            return {
                "episodes": len(rows),
                "ticks": sum(x["steps"] for x in rows),
                "mean_ticks": round(statistics.mean(x["steps"] for x in rows), 3),
                "falls": sum(x["terminated"] for x in rows),
                "at_cap": sum(x["truncated"] for x in rows),
            }

        docs = {n: manifest(n) for n in ("teacher", "smoke", "replay250")}
        hashes = {k: v["sha256"] for k, v in docs.items()}
        for folder in docs:
            require(
                {"teacher.json", "teacher.msgpack", "probe_2.json", "probe_2.msgpack"}
                <= hashes[folder].keys(),
                folder,
            )
            require(
                hashes[folder]["teacher.msgpack"]
                == hashes["teacher"]["teacher.msgpack"]
                == hashes[folder]["probe_2.msgpack"],
                "teacher mismatch",
            )
            if folder != "teacher":
                require(
                    {"student_metrics.json", "episodes.json", "student.onnx"}
                    <= hashes[folder].keys(),
                    folder,
                )
        for n in ("student.onnx", "student_metrics.json"):
            require(hashes["smoke"][n] == hashes["replay250"][n], n)
        for name in ("teacher.json", "probe_2.json"):
            require(len({h[name] for h in hashes.values()}) == 1, "mixed teacher metadata")
        t = load("teacher/teacher.json")
        s = load("smoke/student_metrics.json")
        parity = load("parity.json")
        require(parity["passed"] and parity["backend"] == t["backend"], "parity or backend")
        require(
            (t["batch"], t["horizon"], t["updates"], t["steps"], t["seed"], t["prior"])
            == (4, 16, 2, 128, 0, "disabled"),
            "unexpected M1 teacher",
        )
        require(not t.get("blind"), "unexpected blind M1 controller")
        recomputed = divergence(
            parity["qpos_error"], parity["height_error_m"], parity["first_contact_tick"]
        )
        require(
            all(parity[k] == v for k, v in recomputed.items())
            and len(parity["qpos_error"]) == parity["ticks"] == 250,
            "parity summary",
        )
        if t["backend"] == "gpu":
            preflight = load("gpu.json")
            require(
                preflight.get("backend") == "gpu" and preflight.get("device") == t["device"],
                "GPU preflight",
            )
        require(
            s["budgets"] == dict(env_steps=128, teacher_queries=128, student_grad_steps=4)
            and s["evaluation_budgets"]["teacher_queries"] == 16
            and 0 <= s["onnx_max_abs_diff"] < 1e-4,
            "student contract",
        )
        checkpoint = msgpack_restore(data("teacher/teacher.msgpack"))
        sys = t["systems_telemetry"]
        ms = t["metrics"]
        probe = load("teacher/probe_2.json")["episodes"]
        require(
            len(probe) == 10
            and {(x["policy"], x["seed"]) for x in probe}
            == set(itertools.product(["teacher", "neutral"], range(81, 86))),
            "probe starts",
        )
        probe_grid = paired_grid(probe, ("teacher", "neutral"))
        require(
            set(probe_grid) == {(i, 0.8, 0, 0) for i in range(81, 86)}
            and all(x["horizon"] == 250 for x in probe),
            "probe conditions",
        )
        for x in probe:
            check_reward(x)
        require(
            load("teacher/probe_2.json")["checkpoint"] == hashes["teacher"]["teacher.msgpack"],
            "probe weight mismatch",
        )
        require(int(checkpoint["policy"]["step"]) == 8 and len(ms) == 2, "optimizer budget")
        result = {
            "independent_audit": portable,
            "source": docs["teacher"]["history"][0]["source"],
            "weights": {k: hashes["smoke"][k] for k in ("teacher.msgpack", "student.onnx")},
            "max_height_gap_mm": 1000 * max(map(abs, parity["height_error_m"])),
            "probe_teacher_minus_neutral": {
                k: statistics.mean(
                    pair["teacher"][k] - pair["neutral"][k] for pair in probe_grid.values()
                )
                for k in ("steps", "tracking_rmse", "mean_reach_error", "return")
            },
            "backend": t["backend"],
            "device": t["device"],
            "parity_tau": parity["tau_div"],
            "teacher": {
                "transitions": t["steps"],
                "rollout_updates": t["updates"],
                "optimizer_steps": int(checkpoint["policy"]["step"]),
                "falls": sum(x["terminations"] for x in ms),
                "timeouts": sum(x["truncations"] for x in ms),
                "cold_s": sys["update_1_wall_s"],
                "warm_steps_s": sys["steady_state_steps_per_sec"],
                "updates": [
                    {
                        k: m[k]
                        for k in (
                            "update",
                            "update_seconds",
                            "grad_norm",
                            "approx_kl",
                            "policy_loss",
                            "value_loss",
                        )
                    }
                    for m in ms
                ],
            },
            "probes": {
                a: summarize([x for x in probe if x["policy"] == a]) for a in ["neutral", "teacher"]
            },
            "student": {
                "training": s["budgets"],
                "holdout": s["evaluation_budgets"],
                "episodes_started": [r["episodes_started"] for r in s["rounds"]],
                "heldout_action_mse": s["heldout_action_mse"],
                "onnx_max_abs_diff": s["onnx_max_abs_diff"],
            },
            "stage_seconds": {},
            "audits": {},
        }
        for folder, actions in (
            ("teacher", ["teacher", "probe"]),
            ("smoke", ["student", "audit"]),
            ("replay250", ["audit"]),
        ):
            for action in actions:
                entry = [e for e in docs[folder]["history"] if e["command"][0] == action][-1]
                result["stage_seconds"][folder + "/" + action] = entry["seconds"]
        short = {}
        for d, cap in (("smoke", 50), ("replay250", 250)):
            rows = load(d + "/episodes.json")
            check_cells(rows, cap)
            for x in rows:
                check_reward(x)
                require(x["truncated"] == x["survived_horizon"], "survival mismatch")
                require(
                    x["horizon"] == cap and x["steps"] <= cap and x["delay_ms"] == 20 * x["delay"],
                    "units",
                )
                require(
                    x["pulse_ticks_observed"]
                    == (
                        min(3, max(0, x["steps"] - x["pulse_start_tick"])) if x["push_scale"] else 0
                    ),
                    "exposure",
                )
                if cap == 50:
                    short[key(x)] = x
                else:
                    other = short[key(x)]
                    require(
                        other["steps"] == min(50, x["steps"])
                        and other["terminated"] == (x["steps"] <= 50 and x["terminated"])
                        and all(
                            other[k] == x[k]
                            for k in (
                                "command",
                                "chest_mass_factor",
                                "pulse_start_tick",
                                "pulse_xy_newtons",
                            )
                        ),
                        "unmatched horizons",
                    )
            pushed = [x for x in rows if x["push_scale"]]

            def select(policy, delay, pulse, rows=rows):
                return {
                    (x["seed"], x["friction"]): x["steps"]
                    for x in rows
                    if (x["policy"], x["delay_ms"], x["push_scale"]) == (policy, delay, pulse)
                }

            contrasts = {}
            for policy in ("neutral", "teacher", "student"):
                a, b, c, e = [select(policy, *pair) for pair in [(0, 0), (40, 0), (0, 1), (40, 1)]]
                contrasts[policy] = {
                    "delay_only": statistics.mean(b[k] - a[k] for k in a),
                    "push_assignment_only": statistics.mean(c[k] - a[k] for k in a),
                    "interaction": statistics.mean(e[k] - b[k] - c[k] + a[k] for k in a),
                }
            result["audits"][d] = dict(
                **summarize(rows),
                scheduled=len(pushed),
                exposed=sum(x["pulse_ticks_observed"] > 0 for x in pushed),
                full_pulses=sum(x["pulse_ticks_observed"] == 3 for x in pushed),
                paired_mean_tick_deltas=contrasts,
                by_policy={
                    p: summarize([x for x in rows if x["policy"] == p])
                    for p in ["neutral", "teacher", "student"]
                },
            )
        return result
    finally:
        if archive:
            archive.close()

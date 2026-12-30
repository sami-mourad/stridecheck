"""Validate M1 artifact identities and numerical contracts after a two-update smoke run."""

import argparse
import math
from pathlib import Path

from stridecheck.analysis import analyze, probe_series, read
from stridecheck.cli import verify
from stridecheck.parity import divergence
from stridecheck.world import REWARD_KEYS


def require(ok, what):
    if not ok:
        raise ValueError(f"M1 evidence failed: {what}")


def check(root, parity, *, gpu=False):
    receipt = verify(root)
    expected = {
        "teacher.msgpack",
        "teacher.json",
        "probe_2.json",
        "student.onnx",
        "student_metrics.json",
        "episodes.json",
        "summary.json",
    }
    require(expected <= receipt["sha256"].keys(), "missing artifacts")
    t = read(root / "teacher.json")
    require(
        (t["batch"], t["horizon"], t["updates"], t["steps"]) == (4, 16, 2, 128), "training shape"
    )
    require(
        t["budgets"] == dict(env_steps=128, teacher_queries=0, student_grad_steps=0),
        "teacher accounting",
    )
    sys = t["systems_telemetry"]
    require(sys["budgets"] == t["budgets"], "budget agreement")
    require(
        sys["cold_updates"] == [1] and sys["steady_state_updates"] == 1,
        "one uninterrupted two-update run required",
    )
    require(
        sys["update_1_wall_s"] > 0 and sys["checkpoint_save_ms"] > 0, "wall clock and checkpoint"
    )
    require(
        len(t["metrics"]) == 2
        and math.isclose(sys["steady_state_steps_per_sec"], 64 / t["metrics"][1]["update_seconds"]),
        "warm throughput",
    )
    for row in t["metrics"]:
        for k in (
            "policy_loss",
            "value_loss",
            "grad_norm",
            "clip_fraction",
            "entropy",
            "approx_kl",
            "explained_variance",
        ):
            require(math.isfinite(row[k]), k)
        require(len(row["obs_mean"]) == len(row["obs_std"]) == 63, "public feature width")
        require(
            math.isclose(
                sum(row[f"reward_{k}"] for k in REWARD_KEYS),
                row["task_reward_per_step"],
                abs_tol=2e-5,
            ),
            "training reward",
        )
    s = read(root / "student_metrics.json")
    require(
        s["budgets"] == dict(env_steps=128, teacher_queries=128, student_grad_steps=4),
        "student accounting",
    )
    require(
        s["evaluation_budgets"]["teacher_queries"] == s["holdout_rows"] == 16, "held-out labels"
    )
    for k in (
        "fit_loss",
        "heldout_action_mse",
        "onnx_max_abs_diff",
        "onnx_p50_ms",
        "onnx_p95_ms",
        "onnx_p99_ms",
    ):
        require(math.isfinite(s[k]) and s[k] >= 0, k)
    require(
        s["onnx_max_abs_diff"] < 1e-4
        and 0 < s["onnx_p50_ms"] <= s["onnx_p95_ms"] <= s["onnx_p99_ms"],
        "export and latency",
    )
    require(probe_series(root)[-1]["verified_against_weights"], "probe weights")
    probe = read(root / "probe_2.json")
    rows = read(root / "episodes.json")
    for r in rows + probe["episodes"]:
        require(
            math.isclose(sum(r["decomposed_rewards"].values()), r["return"], abs_tol=1e-7),
            "native reward",
        )
        require(set(r["decomposed_rewards"]) == set(REWARD_KEYS), "reward components")
        require(
            -1 <= r["mean_heading_cos"] <= 1
            and r["mean_action_jerk"] >= 0
            and r["lateral_drift_ratio"] >= 0,
            "kinematics",
        )
        require(r["push_tick"] == (r["pulse_start_tick"] if r["push_scale"] else -1), "onset")
    summaries = [r for group in read(root / "summary.json") for r in group["conditions"]]
    require(sum(r["episodes"] for r in summaries) == len(rows), "summary counts")
    for row in summaries + probe["means"]:
        require(
            math.isclose(sum(row["decomposed_rewards"].values()), row["return"], abs_tol=1e-7),
            "summary reward",
        )
    report = analyze([root])
    groups = report["runs"][0]["push_recovery"]
    require(
        bool(groups) and all(g["assigned"] == g["pre_push_dropped"] + g["exposed"] for g in groups),
        "pulse accounting",
    )
    p = read(parity)
    recomputed = divergence(p["qpos_error"], p["height_error_m"], p["first_contact_tick"])
    require(all(p[k] == v for k, v in recomputed.items()), "parity trace and summary disagree")
    require(
        p["passed"]
        and p["ticks"] == len(p["height_error_m"]) == 250
        and p["tau_div"] >= 25
        and p["pre_contact_max"] < 1e-4,
        "physics parity",
    )
    if gpu:
        require(t["backend"] == p["backend"] == "gpu", "unintended CPU fallback")
    return f"M1 passed on {t['backend']}. Verified {len(rows)} audit rows, {len(probe['episodes'])} probe rows and {len(receipt['sha256'])} manifest entries."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    print(check(args.run, args.trace, gpu=args.gpu))

"""Exercise full grids, matched horizons, real FIFO impulses and historical Gym cells."""

import csv
import runpy
import unittest
from pathlib import Path

import numpy as np

from stridecheck.analysis import paired_grid
from stridecheck.m1audit import (
    check_caps,
    compare_cells,
    index_rows,
    negative_controls,
    read,
)
from stridecheck.world import REWARD_KEYS, CPUWorld

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results/m1/m1_pairs.csv"


def fixture(cap):
    with REFERENCE.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = []
    for r in rows:
        delay = int(r["delay_ms"])
        force = int(r["push_scale"])
        seed = int(r["seed"])
        fell = bool(int(r[f"fell_{cap}"]))
        result.append(
            dict(
                policy=r["policy"],
                seed=seed,
                friction=float(r["friction"]),
                delay_ms=delay,
                delay=delay // 20,
                push_scale=force,
                horizon=cap,
                steps=int(r[f"steps_{cap}"]),
                terminated=fell,
                truncated=not fell,
                survived_horizon=not fell,
                command=[0.4, 0, 0],
                chest_mass_factor=1.0,
                pulse_start_tick={201: 29, 202: 53, 203: 57}[seed],
                push_tick=int(r["push_tick"]),
                pulse_ticks_observed=int(r[f"push_ticks_{cap}"]),
                pulse_xy_newtons=[10 * force, 0],
                dx_m=0.1,
                first_25_tracking_rmse=0.25,
                first_25_reach_m=0.15,
                decomposed_rewards=dict.fromkeys(REWARD_KEYS, 0.0),
                **{"return": 0.0},
            )
        )
    return result


class Audit(unittest.TestCase):
    def test_default_contract_rejects_a_whole_absent_axis_at_both_caps(self):
        for cap in (50, 250):
            rows = fixture(cap)
            self.assertEqual(len(paired_grid(rows)), 54)
            for key in ("policy", "seed", "friction", "delay_ms", "push_scale"):
                subset = [r for r in rows if r[key] != rows[0][key]]
                with self.subTest(key=key, cap=cap), self.assertRaises(ValueError):
                    paired_grid(subset)
                with self.subTest(key=key, cap=cap), self.assertRaises(ValueError):
                    index_rows(subset, cap)

    def test_early_window_and_paired_endpoint_diff(self):
        rows = fixture(250)
        self.assertEqual(negative_controls(rows), 6)
        short = index_rows(fixture(50), 50)
        long = index_rows(rows, 250)
        check_caps(short, long)
        self.assertEqual(compare_cells(short, long, REFERENCE)["changed"], 0)
        key = ("student", 201, 0.4, 0, 0)
        long[key]["steps"] += 1
        check_caps(short, long)
        change = compare_cells(short, long, REFERENCE)
        self.assertEqual(change["changed"], 1)
        self.assertEqual(change["differences"][0]["delta_ticks"], 1)
        long[key]["first_25_tracking_rmse"] += 0.2
        with self.assertRaisesRegex(ValueError, "early summary"):
            check_caps(short, long)

    def test_native_fifo_single_impulse(self):
        impulse = np.linspace(-0.15, 0.15, 17)
        zero = np.zeros_like(impulse)
        for delay in (0, 1, 2):
            for _ in range(2):
                env = CPUWorld(201, friction=0.8, delay=delay, horizon=4, push_scale=0)
                try:
                    for t in range(4):
                        u = (impulse if t == 0 else zero).copy()
                        env.step(u)
                        u[:] = 1.0
                        np.testing.assert_array_equal(env.applied, impulse if t == delay else zero)
                        np.testing.assert_array_equal(env.state.last, impulse if t == 0 else zero)
                finally:
                    env.close()

    def test_gym_grid_and_trace(self):
        driver = runpy.run_path(str(ROOT / "scripts/trace_m0.py"))
        rows = read(ROOT / "results/baseline_episodes.json")
        self.assertEqual(len(driver["index"](rows)), 45)
        with self.assertRaisesRegex(ValueError, "Gym grid"):
            driver["index"]([r for r in rows if r["delay"] != 1])
        import gymnasium as gym

        from stridecheck.control import rollout

        env = gym.make("Humanoid-v5")

        def policy(_):
            return np.linspace(-0.15, 0.15, 17, dtype=np.float32)

        try:
            row = rollout(env, policy, seed=101, delay=2, max_steps=1000)
            result = driver["trace"](env, policy, row)
            self.assertEqual(len(result["ticks"]), row["steps"])
            self.assertAlmostEqual(result["dx_m"], result["integrated_dx_m"], places=10)
            with self.assertRaisesRegex(ValueError, "return differs"):
                driver["trace"](env, policy, {**row, "return": row["return"] + 1})
        finally:
            env.close()

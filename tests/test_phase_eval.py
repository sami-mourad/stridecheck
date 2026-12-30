"""Development-only native probes. No PPO fitting required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from stridecheck.cli import digest, save
from stridecheck.gait import SEEDS, _episode, _switches
from stridecheck.phase import evaluation as ev


def neutral(state):
    return np.zeros(17)


class PhaseProbes(unittest.TestCase):
    def test_same_gait_screen_and_contact_trace(self):
        original = _episode("straight", 83, "neutral", None)
        actual, _, poses = ev.episode(neutral, 83, film=True)
        for k in (
            "steps",
            "terminated",
            "truncated",
            "walking",
            "switch_ticks",
            "contact_masks",
            "tracking_rmse",
            "slip_m_s",
            "contact_fraction",
            "progress_m",
            "return",
        ):
            self.assertEqual(actual[k], original[k], k)
        self.assertTrue(actual["terminated"])
        self.assertEqual(actual["steps"], len(poses))
        self.assertEqual(actual["switch_ticks"], _switches(actual["contact_masks"]))
        self.assertEqual(actual, ev.episode(neutral, 83)[0])
        with self.assertRaises(ValueError):
            ev.episode(neutral, 2000)

    def test_regular_delay_and_exogenous_pulse_are_separate(self):
        def actor(s):
            return ev.cpg(s.tick)

        rows = {k: ev.episode(actor, 1001, k)[0] for k in ev.CONDITIONS}
        self.assertEqual(len({r["start_sha256"] for r in rows.values()}), 1)
        self.assertEqual(len({r["trace_sha256"] for r in rows.values()}), 5)
        for key, row in rows.items():
            self.assertEqual(row["split"], "transfer")
            self.assertEqual(row["mean_action_gap"] > 0, key in ("delay20", "both", "delay40"))
            self.assertEqual(row["pulse_ticks"], 3 if key in ("pulse", "both") else 0)
            self.assertAlmostEqual(row["impulse_ns"], 0.06 * np.linalg.norm(row["params"][4:6]))
        self.assertEqual(rows["delay40"]["delay_ms"], 40)

    def test_matched_gains_losses_grid_and_transfer_budget(self):
        config = {"points": [0, 10, 20]}
        template = ev.episode(neutral, 81)[0]
        rows = []
        for split, policy, u, condition, seeds in ev._schedule(config, False, True):
            for seed in seeds:
                # Synthetic screen changes. Same total, one gain and one regression.
                walk = seed == (82 if u == 20 else 81)
                rows.append(
                    {
                        **template,
                        "policy": policy,
                        "split": split,
                        "condition": condition,
                        "update": u,
                        "train_steps": max(u, 0) * 32,
                        "seed": seed,
                        "walking": walk,
                        "terminated": not walk,
                        "truncated": walk,
                    }
                )
        self.assertEqual(len(rows), 8 * len(SEEDS) + 11 * 20)
        self.assertFalse(any(r["update"] == 10 and r["split"] == "transfer" for r in rows))
        report = ev.summarize(rows, config, stress=True)
        pair = next(
            p
            for p in report["pairs"]
            if p["split"] == "development" and p["update"] == 20 and p["against_policy"] == "ppo"
        )
        self.assertEqual((pair["gained"], pair["lost"], pair["net_walks"]), ([82], [81], 0))
        for invalid in (
            rows[:-1],
            rows + [rows[0]],
            [{**rows[0], "start_sha256": "altered"}, *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                ev.summarize(invalid, config, stress=True)

    def test_film_refuses_changed_replay_before_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fit, score = base / "fit", base / "score"
            fit.mkdir()
            score.mkdir()
            config = {"points": [0, 5], "arm": "tracking", "mode": "residual"}
            save(fit / "plan.json", config)
            save(score / "summary.json", dict(plan=config))
            identity = dict(policy="ppo", update=5, train_steps=50, checkpoint_sha256="a" * 64)
            row = {**identity, **ev.episode(neutral, 83)[0]}
            save(score / "episodes.json", [{**row, "trace_sha256": "mismatch"}])
            files = ("summary.json", "episodes.json")
            save(
                score / "manifest.json",
                dict(protocol=ev.PROTOCOL, sha256={k: digest(score / k) for k in files}),
            )
            with patch.object(ev, "_controller", return_value=(neutral, identity)):
                with self.assertRaisesRegex(ValueError, "Replay differs"):
                    ev.render(fit, score, base / "movie")
            self.assertFalse((base / "movie").exists())

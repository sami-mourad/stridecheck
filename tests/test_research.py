"""Adversarial checks for the motion evidence, clipped feedback and pilot roster."""

import importlib.util
import json
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stridecheck.cli import digest, save
from stridecheck.motion import build, features, validate
from stridecheck.planning import initial
from stridecheck.tracker import fit, student

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


class Research(unittest.TestCase):
    def test_continuity(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "prior"
            result = build(ROOT / "results/development/steps", target)
            self.assertEqual(result["shape"], [250, 2, 41])
            file = target / "motion.npz"
            with np.load(file) as data:
                pairs = data["transitions"]
            np.testing.assert_array_equal(pairs[0, 0], features(initial().state))
            pairs[5, 1] = pairs[20, 1]
            np.savez(file, transitions=pairs)
            with self.assertRaises(ValueError):
                validate(file)
            manifest = json.loads((target / "manifest.json").read_text())
            r = manifest["history"][0]
            import hashlib

            r["features_sha256"] = hashlib.sha256(pairs.tobytes()).hexdigest()
            save(target / "motion.json", r)
            for f in manifest["sha256"]:
                manifest["sha256"][f] = digest(target / f)
            save(target / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "Discontinuous"):
                validate(file)

    def test_clock_and_learning(self):
        x = np.zeros((2, 250, 46))
        x[0, :, 0] = -0.1
        x[1, :, 0] = 0.1
        y = np.zeros((2, 250, 17))
        y[:, :, 2] = 2 * x[:, :, 0]
        w = fit(x, y)
        state = initial().state
        sense = student(w)
        clock = student(w, False)
        state2 = state._replace(q=state.q.copy())
        state2.q[0] = 0.1
        self.assertAlmostEqual(sense(state2)[2], 0.2, places=3)
        np.testing.assert_array_equal(clock(state2), clock(state))
        with self.assertRaises(ValueError):
            sense(state._replace(tick=250))
        with self.assertRaises(ValueError):
            fit(x, y[:, :-1])

    @unittest.skipUnless(importlib.util.find_spec("flax"), "research dependencies")
    def test_mask(self):
        import jax

        from stridecheck.teacher import ActorCritic
        from stridecheck.world import MJXWorld

        state = initial().state
        np.testing.assert_allclose(features(state), MJXWorld.features(None, state), atol=1e-6)
        model = ActorCritic(critic_only=True)
        x = np.zeros((1, 63), np.float32)
        p = np.zeros((1, 8), np.float32)
        params = model.init(jax.random.PRNGKey(0), x, p)
        a = model.apply(params, x, p)
        for delta in np.eye(8, dtype=np.float32):
            b = model.apply(params, x, p + delta)
            for i in (0, 1, 3):
                np.testing.assert_array_equal(a[i], b[i])
            self.assertFalse(np.array_equal(a[2], b[2]))
        with self.assertRaises(ValueError):
            ActorCritic(critic_only=True, blind=True).apply(params, x, p)

    def test_roster_and_reference(self):
        audit = runpy.run_path(str(SCRIPTS / "audit_m3.py"))
        plan = dict(critic_only=False, blind=False, prior_sha256=None, batch=16, seed=0)
        audit["paired"](dict(plan, prior_sha256="a"), plan, "amp", "a")
        for k, v in [("batch", 64), ("blind", True), ("seed", 1), ("prior_sha256", None)]:
            bad = dict(plan, prior_sha256="a")
            bad[k] = v
            with self.assertRaises(ValueError):
                audit["paired"](bad, plan, "amp", "a")
        compare = runpy.run_path(str(SCRIPTS / "study_receipt.py"))["compare"]
        r = dict(protocol="a", source="h", cells={"a": {"steps": 1}}, metrics={})
        self.assertEqual(compare(r, r), [])
        self.assertEqual(compare(dict(r, cells={"a": {"steps": 3}}), r)[0]["delta"], 2)
        with self.assertRaises(ValueError):
            compare(dict(r, cells={}), r)
        with self.assertRaises(ValueError):
            compare(dict(r, source="wrong"), r)

    def test_quarantine_and_protocol(self):
        protect = runpy.run_path(str(SCRIPTS / "run_m2.py"))["protect_rolling"]
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            state = root / "state"
            state.mkdir()
            bad = state / "in_progress.msgpack"
            bad.write_bytes(b"interrupted")
            save(state / "checkpoint.timing", dict(sha256="another"))
            protect(root)
            self.assertFalse(bad.exists())
            self.assertEqual(next(state.glob("*.unverified.*")).read_bytes(), b"interrupted")
        study = runpy.run_path(str(SCRIPTS / "study.py"))
        for stage in study["ORDER"]:
            jobs = study["commands"](ROOT, stage, True)
            for script, *args in jobs:
                self.assertTrue((SCRIPTS / (script + ".py")).is_file())
                if stage in study["ARMS"] and script == "run_m2":
                    self.assertIn("--gpu", args)
                self.assertFalse({"301", "302", "303"} & set(map(str, args)))

    def test_notebook(self):
        doc = json.loads((ROOT / "notebooks/03_Learn_and_audit.ipynb").read_text())
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "notebook", "exec")
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])

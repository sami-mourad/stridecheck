"""Verify the notebook contract and CUDA checks without importing a CUDA plugin."""

import json
import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Workflow(unittest.TestCase):
    def test_gpu_preflight_rejects_duplicate_or_missing_plugins(self):
        validate = runpy.run_path(str(ROOT / "scripts/gpu_preflight.py"))["validate"]
        packages = dict.fromkeys(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt"), "0.6.2")
        validate(packages)
        with self.assertRaisesRegex(RuntimeError, "Mixed"):
            validate({**packages, "jax-cuda13-pjrt": "0.8.1"})
        with self.assertRaisesRegex(RuntimeError, "Expected"):
            validate({**packages, "jaxlib": "0.6.1"})
        packages.pop("jax-cuda12-plugin")
        with self.assertRaisesRegex(RuntimeError, "Expected"):
            validate(packages)

    def test_colab_has_no_saved_outputs_or_implicit_student(self):
        notebook = json.loads((ROOT / "notebooks/Start_here.ipynb").read_text(encoding="utf8"))
        cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        for cell in cells:
            compile("".join(cell["source"]), "Start_here.ipynb", "exec")
            self.assertEqual(cell["outputs"], [])
        code = "\n".join("".join(c["source"]) for c in cells)
        self.assertIn("RUN_STUDENT_SMOKE = False", code)
        self.assertIn("if RUN_STUDENT_SMOKE:", code)
        self.assertIn("scripts/run_m1.py", code)

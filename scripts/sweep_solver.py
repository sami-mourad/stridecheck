"""Change only iteration limits at recorded same-input discrepancies. No training."""

import argparse
import copy
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from stridecheck.analysis import read
from stridecheck.cli import digest, save
from stridecheck.delay import mjx, prefix
from stridecheck.phase.native import Batch
from stridecheck.world import _model

LIMITS = ((5, 5), (25, 5), (5, 25), (25, 25))


def compare(doc):
    import jax

    cases = [c for c in doc["cases"] if c["example"] is not None]
    if not cases:
        return []
    # Keep the training batch size, with the remaining independent lanes filled by repeats.
    ids = np.arange(64) % len(cases)
    x, u, p = [np.array([c["example"][field] for c in cases])[ids] for field in ("x", "u", "p")]
    results = []
    for it, ls in LIMITS:

        def variant(i, it=it, ls=ls):
            model = copy.copy(_model(i))
            model.opt.iterations = it
            model.opt.ls_iterations = ls
            return model

        native = Batch(64, 1)
        for model in native.models:
            model.opt.iterations = it
            model.opt.ls_iterations = ls
        a = native.step(x, u, p)
        # Compile once for each static model. Bypass the shared cache for modified options.
        with jax.experimental.enable_x64(), patch.object(mjx, "_model", variant):
            fun = mjx._kernel.__wrapped__()
            b = np.array(fun(x, u, p))
        if not np.isfinite(b).all() or b.dtype != np.float64 or jax.default_backend() != "cpu":
            raise ValueError("Expected finite double-precision CPU output")
        for i, c in enumerate(cases):
            nv = np.asarray(c["example"]["native"])[24:47]
            mv = np.asarray(c["example"]["mjx"])[24:47]
            a0 = a[i, 24:47]
            b0 = b[i, 24:47]
            row = dict(
                seed=c["seed"],
                regime=c["regime"],
                iterations=it,
                ls_iterations=ls,
                native_change=float(np.max(abs(a0 - nv))),
                mjx_change=float(np.max(abs(b0 - mv))),
                velocity_gap=float(np.max(abs(a0 - b0))),
                mask_changed=bool(np.any(a[i, 56:58] != b[i, 56:58])),
            )
            if (it, ls) == LIMITS[0] and max(row["native_change"], row["mjx_change"]) > 1e-9:
                raise ValueError("Base solver no longer reproduces the selected transition")
            print(row, flush=True)
            results.append(row)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        print("Replay one first threshold crossing per fit with four solver configurations.")
        return
    os.environ["JAX_PLATFORMS"] = "cpu"
    doc = read(a.prefix)
    if doc["instrument"] != digest(prefix.__file__) or doc["protocol"] != "paired-prefix-v1":
        raise ValueError("Incompatible prefix")
    if a.output.exists():
        raise FileExistsError(a.output)
    rows = compare(doc)
    save(a.output, dict(source=digest(__file__), prefix=digest(a.prefix), rows=rows))


if __name__ == "__main__":
    main()

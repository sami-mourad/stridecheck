"""Gate MJX against the independent CPUWorld step and measure open-loop drift."""

import argparse
import csv
import hashlib
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from stridecheck.body import DT, REPEAT
from stridecheck.cli import digest, save
from stridecheck.delay import mjx
from stridecheck.gait import HORIZON, STRAIGHT, _contacts
from stridecheck.motion import PLAN
from stridecheck.phase.ppo import reference, rewards
from stridecheck.world import MASSES, CPUWorld

LANES = [(s, d) for s in (81, 82, 83) for d in (0, 1, 2)]
LIMITS = dict(q=1e-7, v=1e-6, landmarks=1e-7, contact=0.0, effort=1e-8, task=1e-7, fall=0.0)


def start(seed, delay):
    w = CPUWorld(seed, 0.8, delay, HORIZON, push_scale=0.0)
    w.state = w.state._replace(cmd=np.asarray(STRAIGHT))
    return w


def physical(w, effort):
    feet = {w.model.body(side + "_foot").id: bit for side, bit in (("right", 1), ("left", 2))}
    mask, _ = _contacts(w, feet, w.model.geom("floor").id)
    return np.r_[
        w.state.q,
        w.state.v,
        w.hand(),
        w.data.body("right_foot").xpos,
        w.data.body("left_foot").xpos,
        mask & 1,
        mask >> 1,
        effort,
    ]


def run(output, *, gpu=False):
    plant = mjx.MJXBatch(len(LANES), require_gpu=gpu)
    output.mkdir(parents=True, exist_ok=False)
    commands = reference()["commands"]
    worlds = [start(*lane) for lane in LANES]
    drift = np.stack([np.r_[w.state.q, w.state.v] for w in worlds])
    fingerprints = {
        name: hashlib.sha256() for name in ("inputs", "native", "anchored", "open_loop")
    }
    rows = []
    durations = []
    try:
        for tick in range(HORIZON):
            x = np.stack([np.r_[w.state.q, w.state.v] for w in worlds])
            p = np.array([[MASSES.index(w.state.params[1]), *w.state.params[2:4]] for w in worlds])
            t = np.array([w.state.tick for w in worlds])
            targets = np.stack([w.state.target for w in worlds])
            previous = np.stack([w.state.last for w in worlds])
            issued = commands[t]
            result = [w.step(u) for w, u in zip(worlds, issued, strict=True)]
            applied = np.stack([w.applied for w in worlds])
            # Independently derive the planned delayed target. The FIFO starts with zeros.
            index = t - np.array([d for _, d in LANES])
            expected = np.where(index[:, None] >= 0, commands[index.clip(0)], 0.0)
            np.testing.assert_array_equal(applied, expected)
            native = np.stack(
                [physical(w, r[3]["effort"]) for w, r in zip(worlds, result, strict=True)]
            )
            stamp = time.perf_counter()
            anchored = plant.step(x, applied, p)
            durations.append(time.perf_counter() - stamp)
            free = plant.step(drift, applied, p)
            for name, data in (
                ("inputs", np.column_stack((x, p, issued, applied))),
                ("native", native),
                ("anchored", anchored),
                ("open_loop", free),
            ):
                fingerprints[name].update(np.ascontiguousarray(data, dtype="<f8"))
            task, _, up, _ = rewards(anchored, t + 1, issued, previous, targets)
            fallen = (anchored[:, 2] < 0.55) | (up < 0.45)
            free_fallen = (free[:, 2] < 0.55) | (1 - 2 * (free[:, 4] ** 2 + free[:, 5] ** 2) < 0.45)
            drift = free[:, :47].copy()
            delta = abs(native - anchored)
            for j, (seed, delay) in enumerate(LANES):
                reward, term, cap, _ = result[j]
                rows.append(
                    dict(
                        sample=tick,
                        seed=seed,
                        delay_ms=delay * 20,
                        tick=int(t[j]),
                        mass_index=int(p[j, 0]),
                        q=float(delta[j, :24].max()),
                        v=float(delta[j, 24:47].max()),
                        landmarks=float(delta[j, 47:56].max()),
                        contact=float(delta[j, 56:58].max()),
                        effort=float(delta[j, 58]),
                        task=float(abs(reward - task[j])),
                        fall=int(term != fallen[j]),
                        native_mask=int(native[j, 56] + 2 * native[j, 57]),
                        free_dz=float(abs(free[j, 2] - native[j, 2])),
                        native_fall=int(term),
                        free_fall=int(free_fallen[j]),
                    )
                )
                if term or cap or free_fallen[j]:
                    worlds[j].close()
                    worlds[j] = start(seed, delay)
                    drift[j] = np.r_[worlds[j].state.q, worlds[j].state.v]
    finally:
        for w in worlds:
            w.close()
    maxima = {k: max(row[k] for row in rows) for k in LIMITS}
    summary = dict(
        protocol="phase-mjx-gate-v1",
        backend=plant.backend,
        device=plant.device,
        versions={pkg: version(pkg) for pkg in ("jax", "jaxlib", "mujoco", "mujoco-mjx", "numpy")},
        source={Path(f).name: digest(f) for f in (__file__, mjx.__file__)},
        reference=PLAN,
        hashes={k: h.hexdigest() for k, h in fingerprints.items()},
        dtype="float64",
        lanes=len(LANES),
        ticks=HORIZON,
        substeps=REPEAT,
        dt=DT,
        shapes={k: [len(LANES), width] for k, width in dict(x=47, u=17, p=3, z=59).items()},
        anchored_steps=len(rows),
        limits=LIMITS,
        max_abs_error=maxima,
        open_loop_max_abs_height_m=max(r["free_dz"] for r in rows),
        open_loop_fall_disagreements=sum(r["native_fall"] != r["free_fall"] for r in rows),
        native_falls=sum(r["native_fall"] for r in rows),
        native_masks_seen=sorted({r["native_mask"] for r in rows}),
        first_batch_s=durations[0],
        warm_mean_batch_s=float(np.mean(durations[1:])),
        passed=all(maxima[k] <= v for k, v in LIMITS.items()),
    )
    with (output / "trace.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save(output / "parity.json", summary)
    save(
        output / "manifest.json",
        dict(
            protocol=summary["protocol"],
            sha256={name: digest(output / name) for name in ("trace.csv", "parity.json")},
        ),
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh directory")
    parser.add_argument("--gpu", action="store_true", help="Require JAX GPU execution")
    args = parser.parse_args()
    report = run(args.output, gpu=args.gpu)
    print(report)
    if not report["passed"]:
        raise SystemExit("Anchored MJX physics differs beyond tolerance")


if __name__ == "__main__":
    main()

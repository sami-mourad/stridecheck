"""Native phase training against CPUWorld on the fixed, clean straight task."""

import shutil
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from stridecheck.gait import HORIZON, STRAIGHT, _contacts
from stridecheck.motion import plan
from stridecheck.phase.native import Batch
from stridecheck.phase.ppo import reference, reset, rewards
from stridecheck.world import MASSES, CPUWorld


def start(seed):
    env = CPUWorld(seed, friction=0.8, delay=0, push_scale=0, horizon=HORIZON)
    env.state = env.state._replace(cmd=np.array(STRAIGHT))
    return env


def physical_state(env):
    feet = {env.model.body(side + "_foot").id: bit for side, bit in (("right", 1), ("left", 2))}
    mask, _ = _contacts(env, feet, env.model.geom("floor").id)
    s = env.state
    return np.concatenate(
        (
            s.q,
            s.v,
            s.hand,
            env.data.body("right_foot").xpos,
            env.data.body("left_foot").xpos,
            [mask & 1, mask >> 1],
        )
    )


def tracking(state, goal):
    """Compute each tracking component directly from the two CPUWorld post-states."""
    d = state - goal
    pose = np.exp(-180 * (d[:3] @ d[:3]) - 300 * (d[3:7] @ d[3:7]) - 3 * (d[7:24] @ d[7:24]))
    speed = np.exp(
        -5 * (d[24:27] @ d[24:27]) - 0.1 * (d[27:30] @ d[27:30]) - 0.006 * (d[30:47] @ d[30:47])
    )
    feet = np.exp(-120 * (d[50:56] @ d[50:56]))
    contact = np.mean(state[56:58] == goal[56:58])
    return np.array([pose, speed, feet, contact])


class PhaseReset(unittest.TestCase):
    def test_reset_matches_three_masses_and_random_gains(self):
        masses = set()
        for seed in (81, 82, 83):
            env = start(seed)
            self.addCleanup(env.close)
            x, p, target = reset(np.random.default_rng(seed), 1)
            s = env.state
            np.testing.assert_array_equal(x[0], np.concatenate((s.q, s.v)))
            np.testing.assert_array_equal(target[0], s.target)
            np.testing.assert_array_equal(p[0], [MASSES.index(s.params[1]), *s.params[2:4]])
            masses.add(s.params[1])
        self.assertEqual(masses, set(MASSES))


@unittest.skipUnless(sys.platform == "linux" and shutil.which("gcc"), "Requires Linux and gcc")
class PhasePhysics(unittest.TestCase):
    def test_batch_rollout_and_post_step_scores(self):
        # Lane 0 walks the full reference. Other lanes hold constant actions,
        # fall, and restart on the same workers with a different mass.
        batch = Batch(3, threads=2)
        seeds = [81, 82, 83]
        worlds = [start(seed) for seed in seeds]
        x, p, targets = (
            np.vstack(a)
            for a in zip(*(reset(np.random.default_rng(seed), 1) for seed in seeds), strict=True)
        )
        commands = plan(Path(__file__).resolve().parents[1] / "results/development/steps")
        goals = reference()["states"]
        np.testing.assert_array_equal(goals[0], physical_state(worlds[0]))
        masks = set()
        falls = 0
        for tick, cmd in enumerate(commands, 1):
            u = np.stack([cmd, np.zeros(17), np.linspace(-1, 1, 17)])
            previous = np.stack([env.state.last for env in worlds])
            next_tick = np.array([env.state.tick + 1 for env in worlds])
            z = batch.step(x, u, p)
            task, track, up, terms = rewards(z, next_tick, u, previous, targets)
            x = z[:, :47].copy()
            for i, env in enumerate(worlds):
                reward, term, trunc, info = env.step(u[i])
                state = physical_state(env)
                masks.add(int(state[56] + 2 * state[57]))
                np.testing.assert_array_equal(z[i, :58], state, err_msg=f"lane {i} tick {tick}")
                self.assertAlmostEqual(z[i, 58], info["effort"], places=13)
                self.assertAlmostEqual(task[i], reward, places=13)
                self.assertAlmostEqual(up[i], info["upright"], places=13)
                self.assertEqual(term, bool(z[i, 2] < 0.55 or up[i] < 0.45))
                self.assertEqual(trunc, bool(next_tick[i] == HORIZON and not term))
                if i == 0:
                    np.testing.assert_array_equal(goals[tick], state)
                    self.assertFalse(term)
                    self.assertEqual(trunc, tick == HORIZON)
                expected = tracking(state, goals[next_tick[i]])
                np.testing.assert_allclose(terms[i, :4], expected, rtol=0, atol=1e-13)
                self.assertAlmostEqual(terms[i, 4], info["tracking_error"], places=13)
                self.assertAlmostEqual(track[i], expected @ [0.4, 0.25, 0.25, 0.1], places=13)
                if term:
                    falls += 1
                    env.close()
                    seeds[i] = 82 if seeds[i] == 83 else 83
                    worlds[i] = start(seeds[i])
                    x[i], p[i], targets[i] = reset(np.random.default_rng(seeds[i]), 1)
        for env in worlds:
            env.close()
        self.assertGreater(falls, 0)
        self.assertEqual(masks, {0, 1, 2, 3})

    def test_invalid_batches_and_nonfinite_output(self):
        for n, threads in [(0, 1), (4097, 1), (2, 0), (2, 65)]:
            with self.assertRaises(ValueError):
                Batch(n, threads)
        batch = Batch(2, threads=1)
        x, p, _ = reset(np.random.default_rng(81), 2)
        u = np.zeros((2, 17))
        for i, a in enumerate((x, u, p)):
            args = [x, u, p]
            for bad in (a[:1], a[:, :-1], np.full_like(a, np.nan), np.full_like(a, np.inf)):
                args[i] = bad
                with self.assertRaises(ValueError):
                    batch.step(*args)
        for value in (-1.1, 1.1):
            with self.assertRaises(ValueError):
                batch.step(x, np.full_like(u, value), p)
        for value in (-1, 1.5, 3):
            bad = p.copy()
            bad[1, 0] = value
            with self.assertRaises(ValueError):
                batch.step(x, u, bad)
        with patch.object(batch, "_step", lambda *args: args[-1].fill(np.nan)):
            with self.assertRaises(FloatingPointError):
                batch.step(x, u, p)

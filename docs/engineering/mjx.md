# M2 · Is the delayed plant the same in MJX?

[Documentation](../README.md) / [Engineering](README.md)

[Phase controller](../experiments/m2-phase.md) · [Batched dynamics](../../src/stridecheck/delay/mjx.py) · [Parity check](../../scripts/check_delay_mjx.py) · [Tests](../../tests/test_delay_mjx.py)

The question here is whether two simulators produce the same measured result when given **the same current state and applied control**. A high score on a walking task cannot answer that question. The parity run uses fixed controls, deliberately retaining falls.

## Run the comparison first

Use the repository root in the research environment. This is a CPU check even on machines with an accelerator. Record the printed output path with the run.

~~~bash
export PYTHONPATH="$PWD/src"
root=$(mktemp -d)
echo "$root"
JAX_PLATFORMS=cpu python scripts/check_delay_mjx.py "$root/cpu"
cat "$root/cpu/parity.json"
~~~

On an independently prepared CUDA worker, run the same command with a fresh output directory. The GPU check fails if JAX selects CPU. A Colab runtime with no provisioned accelerator cannot validate this path.

~~~bash
JAX_PLATFORMS=cuda python scripts/check_delay_mjx.py "$root/gpu" --gpu
~~~

A numerical failure saves diagnostics and exits nonzero. A backend or setup failure can happen before a report exists. Retain the command, exit status and log in either case. Compare the input digest and simulation settings first, then examine any disagreements in contact, fall flags and numerical tolerances. The GPU result needs its own receipt. A CPU result cannot stand in for it.

## The transition contract

The caller owns the actuator FIFO. At control tick t the policy issues u[t]. The plant receives u[t−d] where d is 0, 1 or 2 ticks and negative indices mean zero targets. For a two-tick delay the first three applied actions are zero, zero and u[0]. Applying the queue twice would turn a 40 ms intervention into 80 ms. There is no external push during this test. The hand target and requested velocity influence the reward, never the physics transition.

| Array | Shape | One row |
|---|---|---|
| x | N × 47 | 24 positions including the base quaternion, then 23 velocities |
| u | N × 17 | Bounded **applied** motor targets |
| p | N × 3 | Chest mass index 0, 1 or 2, proportional gain scale and damping gain scale |
| z | N × 59 | 47 next-state values, 3 right-hand coordinates, 6 foot coordinates (right then left), 2 contact bits and mean actuator effort |

Each [MJXBatch](../../src/stridecheck/delay/mjx.py) step runs the actual MJX solver. The model selector includes derived inertias and solver scaling for the three compiled chest masses. Friction is fixed at 0.8. JAX vectorizes over lanes and compiles the ten 2 ms substeps. At each substep the shared proportional–derivative law reads the updated positions and velocities, computes a desired position from the rest pose and target offset, and limits torque. Warm starts are disabled and the biped has no activation state. The kernel recomputes geometry and active floor contacts after integration. Static contact slots require a distance test to distinguish a real contact from an unused slot. The phase task reward uses consecutive **issued** actions for the rate penalty and actual substep effort for the torque cost.

This path intentionally uses double precision within a scoped JAX context. The controller, queue, optimizer and data exchange still involve the host. Every batch crosses a NumPy boundary. The first synchronized call may include compilation. Measure subsequent latency and end-to-end training time separately before budgeting GPU hours. A different batch size may recompile. The original M1 replay exercises its own world and precision settings.

## Interpreting the gate

The experiment crosses resets 81–83, covering all three mass choices, with delays 0, 20 and 40 ms. Each of the nine lanes receives 250 commands from the verified motion. The phase restarts when either trajectory falls or reaches its horizon. These repeated starts are calibration samples, not independent experiments.

* **Anchored step.** At every tick MJX starts from the current native state. Compare its result to an independently stepped [CPUWorld](../../src/stridecheck/world.py). The FIFO is also checked against the expected shifted sequence. This isolates local numerical error from accumulated drift.
* **Open-loop trajectory.** A second MJX call carries its own state forward under the same applied command. The diagnostic records vertical position error and disagreements in fall timing. Large drift would warrant investigation even if every local transition passes.
* **Interpretation.** The gate covers these states, contacts and gains. It cannot establish that two optimizers will learn the same weights or that a policy will walk. A training comparison must use matched budgets, fixed checkpoints and the same independent evaluation starts.

| Maximum absolute difference across 2,250 anchored transitions | Gate | Local CPU result |
|---|---:|---:|
| Position coordinates | 1e−7 | 5.27e−15 |
| Velocities | 1e−6 | 3.64e−13 |
| Hand and foot coordinates | 1e−7 | 1.72e−15 |
| Effort | 1e−8 | 2.05e−15 |
| Native task reward | 1e−7 | 2.09e−13 |
| Foot contact bits and fall flags | exact | 0 mismatches |

The local JAX 0.6.2 / MuJoCo 3.3.7 run covered all four foot-contact masks. The 2,250 additional open-loop steps showed maximum vertical drift of 1.54e−12 m and no fall disagreement. The native trajectories fell 16 times. Each fall resets a matched pair, so later rows can repeat earlier parts of the motion. A solver matching a fall is evidence of agreement.

## Inspect a discrepancy

Check the hashes of `trace.csv` and `parity.json` against `manifest.json`. The report includes versions, backend, array shapes, code and motion identifiers. Its numerical fingerprints hash the batch arrays in time order using little-endian float64. The input fingerprint concatenates x, p, issued and applied action columns. Native, anchored and open-loop output hashes cover z separately.

In `trace.csv`, `sample` counts global control intervals, while `tick` is the zero-based motion phase before the action. Inspect the first affected lane and first contact change. A discrepancy before contact suggests checking reset, mass, gain, action order or precision. At contact, compare contact activation and post-step geometry. For reward-only differences, check frame transforms, previous issued command and substep effort. Preserve both reports when the floating-point bytes differ but all declared tolerances pass.

## Does this hold on PPO states?

The [matched training audit](backends.md) found 23 velocity discrepancies above the gate tolerance among 24,576 steps drawn from the first eight PPO updates. It includes the first affected input from each pair, a four-setting solver replay and six short training controls. The prescribed gate remains a prerequisite for training. Its pass is specific to its input tape.

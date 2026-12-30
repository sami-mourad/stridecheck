# Earlier release guide

[Current entry point](../../../README.md) · [Reading order](../../reading-order.md)


**Can PPO learn to use one planned walk and keep it balanced?** The phase-aligned M2 controller started with zero deterministic commands. Three training seeds each passed all 20 additional clean starts. Giving the same policy only the task reward, muting learned feedback or replaying the plan each yielded 0/20. A fixed feedback rule passed 9/20. All three learned policies failed every 40 ms delay trial.

[Run phase PPO](../../../docs/phase.md) · [Read the results](../../../results/phase/README.md) · [CPU notebook](../../../notebooks/04_Phase_PPO.ipynb) · [Reproduction tally](../../../results/research/tally.csv) · [VS Code](../../../StrideCheck.code-workspace)

![Walks by PPO checkpoint, seed and test condition](../../../results/phase/phase.png)

PPO learns the amplitude and stabilization of a five-second reference with a known simulator, full state and a clock. Each seed faces the same resets. This is a development result on one straight motion. The open questions include delayed control, sustained walking and generalization to other commands.

~~~bash
python -I -S results/phase/check.py
~~~

## Earlier imitation and style-reward studies

**Can a biped learn a walk from one planned motion?** A full-state imitation controller passed a five-second straight walking test on 16 of 20 additional simulated starts. Replaying the planned commands or switching off learned feedback each passed zero. A separate PPO teacher used the motion as a style reward. Its two straight survivors moved less than six centimetres. All five missed the walking criteria.

[Research findings](../../../results/research/README.md) · [Run the study](../../../docs/research.md) · [Colab](../../../notebooks/03_Learn_and_audit.ipynb) · [Tracking sheet](../../../results/research/tally.csv) · [VS Code workspace](../../../StrideCheck.code-workspace)

![Walking passes under nominal conditions, delay and disturbances](../../../results/research/walk.png)

The clean and mixed fits used 34,500 retained labels apiece, with different acquisition costs. In the second study the mixed fit walked on 13 of 20 delayed starts at 20 ms versus zero for the clean fit. Both failed all 20 at 40 ms. These are paired development probes on a synthetic body. The tracker receives full simulation state and a clock. It has no qualification for arbitrary commands, held-out conditions or hardware.

### Recount the published development tables

~~~bash
python -I -S results/research/check.py
~~~

The offline checker uses only the Python standard library. For the full workflow see the [research runbook](../../../docs/research.md). Earlier experiments and their original controls follow.

## Check the original result in under a minute

Run the following from the repository root with Python 3.11 or later. It validates the [published pairs](../../../results/m1/m1_pairs.csv) with the standard library. The [evidence note](../../../results/m1/Evidence.md) separates checking the extract from verifying the models.

~~~bash
python results/m1/check_horizons.py
~~~

## Earlier no-prior study and four-student rehearsal

Two CPU fits used 196,608 transitions each. At the final checkpoint the privileged teacher had smaller hand error but lasted 88.8 ticks on average versus 137.4 for neutral feedback. Neither PPO arm passed the straight walking screen. Across four students the best action predictor and longest-lasting controller were different models. All 54 student-comparison trials ended in falls.

A separate offline search found a five-second sequence of alternating steps for one initial condition. It failed from four other starts. [See how it was selected and replayed](../../../results/development/README.md). Keep this planned motion separate from the learned-policy evidence.

| Experiment | Evidence and method |
|---|---|
| M1 · Measurement | [Simulation parity, two horizons and push exposure](../../../results/m1/README.md) |
| M2 · Teacher | [Neutral, oscillator and gait criteria](../../../docs/gait.md) and [checkpoint replay](../../../docs/film.md) |
| M3 · Information | [Matched PPO with both actor and critic blinded](../../../docs/reproduce.md) |
| M4 · Imitation | [Four equal-budget students, ONNX and delay](../../../docs/milestone-4.md) |
| M5 · Development rehearsal | [Matched hand loads and exposure counts](../../../docs/milestone-5.md) |

All current findings are simulation-only development results from limited fits. Hosted GPU reproduction, multi-seed teacher qualification and the final held-out evaluation remain open. [Study guide](../../../docs/README.md) · [Definitions](../../../docs/definitions.md) · [Scope](../../../docs/scope-and-exclusions.md) · [Review prompts](../../../docs/critique.md)

## Two separate experiments

| | Reference environment | Walk and reach |
|---|---|---|
| Body | Gymnasium Humanoid-v5 | Original 17-hinge teaching biped |
| Question | Does cloning preserve the behaviour of a short PPO run? | Can a temporal student recover control under missing physics information? |
| Training | PyTorch and Stable-Baselines3, synchronous native environments | Vectorised JAX and MJX, privileged PPO, optional adversarial prior |
| Imitation | Small feed-forward behaviour clone | Temporal convolution, latent supervision, aggregated labels on student visits |
| Evaluation | Zero action, PPO, clone. Each tick is 15 ms | Neutral posture, teacher, ONNX student. Each tick is 20 ms |
| Evidence | [45 episodes](../../../results/baseline.json), one training seed | [162 pilot episodes](../../../results/README.md), all ended in falls |

The two policies have different inputs, physics and objectives. Do not transfer their weights or compare their raw scores. Neither body models a commercial robot. This repository contains no robot interface.

## Reproduce only M1 in Colab

1. Upload [Start_here.ipynb](../../../notebooks/Start_here.ipynb) to a fresh GPU runtime. Select the matching source ZIP in the first cell.
2. Choose the storage location and a fresh run name. The notebook checks the isolated JAX worker, tests the simulator pair and stops at the teacher probe by default.
3. Set `RUN_STUDENT_SMOKE = True` for the optional CPU export and both evaluation horizons. Inspect the figures and download the evidence ZIP. Video is optional.

## Local installation

Python 3.12 is the reference interpreter. Use a new environment. CPU runs work without an accelerator. The optional research install is substantial.

~~~bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[research,dev,plots]"
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
~~~

For just the Gymnasium experiment install the base package with `pip install -e .`. To reproduce the short comparison:

~~~bash
python -m stridecheck baseline runs/gym --steps 4096 --imitate --seeds 101 102 103 104 105
python -m stridecheck verify runs/gym
~~~

For the custom biped, use a separate directory. The first compilation can be slow. On a Linux CUDA 12 runtime, install `jax[cuda12]==0.6.2` in the same environment and verify that JAX sees the GPU. Use `XLA_PYTHON_CLIENT_PREALLOCATE=false` before importing JAX.

~~~bash
python -m stridecheck teacher runs/pilot --batch 4 --horizon 16 --updates 2
python -m stridecheck teacher runs/pilot --batch 4 --horizon 16 --updates 4 --resume
python -m stridecheck probe runs/pilot --seeds 81 82 83 84 85 --horizon 250
python -m stridecheck student runs/pilot --rounds 2 --samples 256 --epochs 3
python -m stridecheck audit runs/pilot --seeds 201 202 203 --horizon 250 --pushes 0 1
python -m stridecheck video runs/pilot --seed 201 --horizon 250
python -m stridecheck verify runs/pilot
~~~

Use **probe** to compare the teacher with neutral feedback before distilling. Each update count has one development report, overwritten if you rerun that probe. A snapshot of the evaluated weights is retained alongside each probe. Fixed friction 0.8, no pulse and zero delay keep this check simple. Reserve different starts for the final comparison.

The update target is cumulative. The second command advances from update 2 to 4. Keep the seed, batch size, horizon, prior and software fixed. Continue training before distillation. Resuming is supported at the last completed teacher checkpoint, not in the middle of an optimisation step or student epoch. A separate folder protects a finished result from an ablation. Only load trusted local models.

## How to read a run

- **teacher.json** records the actual step budget, learning diagnostics, per-update episode endings and backend. **teacher.msgpack** also restores optimiser state, physics state, RNG and the discriminator when enabled.
- **student_metrics.json** distinguishes fit loss, held-out action error, numerical export error and single-thread batch-one ONNX percentiles. These percentiles exclude control and physics.
- **episodes.json** contains all matched native-engine trials. **summary.json** aggregates across starting states within each policy and perturbation. **comparison.mp4** shows the selected example. **manifest.json** records commands, versions, wall time, source digests and artifact checksums.
- **--amp** enables a synthetic oscillator diagnostic. For licensed, previously retargeted reference transitions use **--amp --reference file.npz**. Never describe the synthetic fixture as human motion data.

## Read the implementation in this order

1. [Body and actuators](../../../src/stridecheck/body.py) and [shared dynamics](../../../src/stridecheck/world.py).
2. [Rollout, advantage calculation and PPO](../../../src/stridecheck/teacher.py).
3. [Data aggregation, temporal student and export](../../../src/stridecheck/student.py).
4. [Matched interventions and video](../../../src/stridecheck/experiment.py).
5. [Smaller baseline](../../../src/stridecheck/control.py), [clone](../../../src/stridecheck/policy.py) and [boundary tests](../../../tests/test_physics.py).

[Two-week experiment plan](../../../docs/study.md) · [Gymnasium Humanoid](https://gymnasium.farama.org/environments/mujoco/humanoid/) · [MuJoCo MJX](https://mujoco.readthedocs.io/en/3.3.7/mjx.html) · [PPO implementation reference](https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/ppo/ppo.py)

This is an independent simulation study. It does not use private company assets or proprietary training code.
[Notebook coverage, fault tests and profiling](../../../docs/notebook-audit.md) · [CPU pilot plots](../../../results/diagnostics.html)

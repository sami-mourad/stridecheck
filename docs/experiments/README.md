# From a motor command to a recovery claim

[Documentation](../README.md)

**What did the robot learn?** PPO learned to stabilize a planned five-second walk. Two students then imitated one successful controller using public sensors and a reset clock. Both walked on 11 of 12 development trials and failed on the same delayed start. A harder task combining locomotion with reaching remains open.

Read the milestones as a sequence of tests. Follow **general commands** for the original walk-and-reach experiment and **straight walking** for the successful M2 controller carried into M3–M5. The first comparisons use the local CPU runs. Hosted comparisons are labeled separately. Reused starts let us compare treatments directly. They give limited information about new environments or independent training runs.

## First follow one decision through the simulator

1. **Observe.** The [world](../../src/stridecheck/world.py) builds a 63-entry public observation including body motion, gravity direction, commands, hand error, joint offsets and velocities, and the previous issued action. A privileged teacher can receive extra information about the body, terrain and disturbances.
2. **Issue and deliver.** The controller chooses 17 normalized joint commands. An initially empty queue delivers the current command, the previous one or the one from two decisions ago. Missing entries are zero. At 50 Hz these are 0, 20 and 40 ms of actuator delay. A push instead applies an external force to the body. The two interventions can occur together.
3. **Actuate.** For delivered command `u`, the target is `REST + 0.38 u` radians. A proportional term corrects position error and a derivative term damps joint velocity. The simulator clips the resulting torque request against [per-joint limits](../../src/stridecheck/body.py). Ten 2 ms physics steps advance one decision. Even replaying a fixed sequence leaves this low-level feedback active.
4. **Score.** Pelvis height below 0.55 m or upright cosine below 0.45 ends the episode. The [straight gait screen](m2-gait.md) requires all 250 decisions, four or more sustained support switches with at least one in each half, contact on ≥90% of ticks, mean contact slip ≤0.15 m/s, planar velocity RMSE ≤0.30 m/s and ≥1.25 m forward travel against 2.5 m requested. Survival alone can reward standing still.

## M1 · Can we trust the measurement?

[Train and export](../../scripts/run_m1.py) a tiny teacher and history student. Two teacher updates cover 4 worlds × 16 ticks × 2 = 128 transitions. The student gets two rounds of 64 teacher labels and four optimizer steps. Compare its ONNX actions with the original network, then let each controller drive the robot.

The [same-weight horizon audit](../../results/m1/README.md) crosses neutral feedback, teacher and student with three resets, three frictions, three delays and pulse off/on. **162/162 survived one second and 0/162 survived five seconds.** Only 27/81 assigned pulses started in the short run versus 81/81 in the long run. On 16 held-out labels a zero predictor also beat the student on action error. The pipeline ran successfully while the control task remained unsolved.

## M2 · Which part of the controller produces a walk?

### A. Reward plausible motion during general commands

The [PPO teacher](../../src/stridecheck/teacher.py) rewards velocity and yaw tracking and reaching, with costs for effort, changing commands and tilt. Estimate advantages from rewards and values, limit the incentive for large policy changes with a clipped probability ratio, fit the value estimate and encourage exploration.

[Four seed-0 fits](../../results/research/README.md) expose private inputs to both actor and critic, only the critic, neither, or both with an adversarial motion prior (AMP). Each uses 512 updates of 16 worlds × 24 ticks, or 196,608 transitions. The AMP arm also trains a discriminator on adjacent reference and rollout states. A score `D` earns an extra `0.15 × max(0, 1 − 0.25 × (D − 1)²)`. The deployed policy receives no reference clock. Two of five straight starts survived with AMP, advancing only 3.5 and 5.2 cm. **Each final arm walked on 0/5.**

### B. Give PPO an explicit phase and test feedback

[Beam search](../../results/development/README.md) found a motion for reset 81. On the straight task, [phase PPO](../../src/stridecheck/phase/ppo.py) learns 25 coefficients governing motion amplitude and four feedback corrections over time. Both arms use the same motion structure and a quarter-weight task reward. Tracking adds a phase-matched score (40% pose, 25% speed, 25% feet, 10% contact) and a half-weight balance bonus. This comparison tests the combined reward change.

[Three fits per arm](../../results/phase/README.md) each use 480 updates × 64 worlds × 8 ticks. Across 20 common clean starts per fit, tracking walked on **60/60** and task-only on **0/60**. Planned commands alone scored 0/20 and fixed feedback 9/20. Mean progress was 0.319 m/s against 0.50 requested. Tightening the RMSE cutoff to 0.29 m/s after seeing the results would retain 49/60.

### C. Separate prediction at deployment from exposure during training

[Freeze those weights](../../results/delay/README.md), forecast the full state through the queued commands and advance the reference clock accordingly. Calibrated prediction raised passes from 16 to 60 of 60 at 20 ms and from 0 to 60 at 40 ms.

A [separate training comparison](../engineering/backends.md) crosses two simulation backends, clean or mixed delay training and three seeds. All 12 fits use 640 updates and 327,680 physical transitions each. Mixed training adds 409,600 forecast transitions per fit. Native MuJoCo evaluates every policy. The [2,160 evaluations](../../results/paired/backends/report.json) include prediction controls. Each cell below shows **clean / mixed passes out of 60** with calibrated prediction.

| Training simulator | 0 ms | 20 ms | 40 ms |
|---|---:|---:|---:|
| Native MuJoCo | 55 / 46 | 56 / 49 | 53 / 50 |
| MJX CPU | 51 / 57 | 54 / 57 | 52 / 57 |

At 40 ms the ranking reverses across simulators. On MJX the mixed lead was already larger at zero delay. Subtract the clean-condition lead before attributing gains to delay exposure. [Simulator diagnostics](../engineering/backends.md) track how small transition differences grow during training.

The [later T4 comparison](../../results/t4/README.md) used the same native scorer. Mixed training gained one pass in 60 at 40 ms. Removing seed 2 leaves a tie at 40 ms and reverses the baseline-adjusted contrast. A [post hoc push test](../../results/t4/push/README.md) found a larger difference that also appeared without delay.

## M3 · Did the controller learn to use privileged information?

**General commands.** [Change one hidden input](m3-access.md) while holding the public observation fixed. The 160 teacher rollouts measure behavior across two tasks, five starts, four training arms and four checkpoints. For the separate sensitivity test, four arms × four checkpoints × 25 states × eight variables yield [3,200 paired probes](../../results/accountability/probes.json). Changing the delay label moved one actor's normalized action by up to 0.17827. That input was always zero during training. Its weights stayed fixed and its optimizer second moments stayed zero. An untrained input path can still change an output.

**Straight walking.** Freeze the seed-0 **update-480** tracking teacher for all remaining walking tests. Cross four new starts with three physical delays and three assumed delays. In [36 rollouts](m3-assumed-delay.md), at a true 40 ms the teacher walked on 0/4, 0/4 and 4/4 for assumptions of 0, 20 and 40 ms. Separately, [6,000 probes](../../results/walking/information.json) change the prediction horizon and phase on fixed histories. The rollouts include consequences of earlier mistakes. The probes isolate the immediate decision.

## M4 · Can a student take over?

**General commands.** [Seven students](m4-distillation.md) vary history, architecture, delay exposure and who visits the training states. Behavior cloning imitates teacher visits. Dataset aggregation adds labels on states visited by the learner. Each fit gets 3,840 queries and 300 gradient updates. All 81 student and comparator trials fell with this weak donor.

**Straight walking.** [Collect](../../src/stridecheck/walking/student.py) clean teacher targets before adding motor noise to the executed commands. Fit a regularized linear feedback rule for each tick and delay on two independently sampled datasets. At deployment, joint velocities after the first two commands route each student to a delay-specific rule. It uses 57 public entries and a clock. The true delay supervises the routing classifiers during fitting only.

[Seven arms × four starts × three delays](m4-walking.md) yield 84 trials. The teacher scored 12/12. Both students chose the correct delay 12/12 and walked 11/12. Removing continuous feedback gave 0/12 for each. Both full students fell on start 51004 at 40 ms, after 129 and 222 ticks. Correct routing leaves a feedback problem to investigate.

The [three-teacher replication](../../results/replication/README.md) refit two students per teacher and scored eight fresh starts across 504 evaluations. The load experiment below still uses the first teacher and original students. All 144 full-student episodes selected the correct delay. At 40 ms the students passed 41/48 walks with feedback and 0/48 without it. The next test asks whether giving them the correct head from the first tick would prevent the remaining misses.

## M5 · Did an exposed robot recover?

**General commands.** In [1,080 assignments](m5-stress.md), only 42 of 540 scheduled hand loads began. [Restoring 15 states](m5-hand-loads.md) gave 90 branches, 60 with measured force. None of the three mission states met the pre-load tracking criterion. Prepared stances answer a separate handoff question.

**Straight walking.** Replay each controller's own history to tick 125. Verify identical prefixes and first intervention commands. Apply zero force, a 45 N lateral pelvis force for 60 ms, or the same force continuously. [Three controllers × four starts × three delays × three branches](m5-pushes.md) yield 108 trials and 72 delivered loads.

| Five-second gait passes | Sham | Short push | Sustained |
|---|---:|---:|---:|
| Teacher | 12/12 | 12/12 | 0/12 |
| Student 11 | 11/12 | 10/12 | 0/12 |
| Student 29 | 11/12 | 11/12 | 0/12 |

Only **6/36** pre-load histories passed both the partial gait screen and a recent tracking check. The latter requires 25-tick velocity RMSE ≤0.30 m/s and minimum upright cosine ≥0.90. After the first three response ticks, the controller has one second to complete ten consecutive in-band observations. All six returned to the tracking band after the short push and all six also returned under sham. The [walking record](../../results/walking/report.json) contains 36 + 84 + 108 = 228 trials with repeated conditions. One donor and four development starts limit inference. A stronger test would fix new starts, push phases and strengths in advance, replicate donors, and report gait completion alongside conditional recovery.

[Reproduce the experiments](../engineering/reproduce.md)

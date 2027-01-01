# When does a successful motion become a learned walk?

**An Ubuntu CPU pilot on a synthetic 17-joint biped.** One five-second motion supplied two different learning experiments. A feedback controller learned by imitation passed the gait test on 16 of 20 additional starts. A PPO teacher rewarded for resembling the motion passed zero of five straight starts. The controllers have different information, training data and tasks. Their fractions answer different questions.

[Run it yourself](../../docs/engineering/general-commands.md) · [Every scored condition](cpu.json) · [Original M1 controls](../m1/README.md)

Run `python -I -S results/research/check.py` at the repository root. The standard-library check hashes the exhibit, reconstructs the walking decisions and counts the stress assignments. The underlying simulation, training and timing measurements require the full environment.

![Temporal progression on development start 83](feedback.png)

## 1. Did the fitted controller learn to use feedback?

The original [beam search](../development/README.md) produced joint targets for 250 decisions from reset 81. At 50 Hz a target lasts ten 2 ms physics steps. The simulator's PD loop remains active even when the high-level sequence is fixed. Native replay travelled 1.599 m against 2.5 m commanded, switched sustained single-foot support ten times, and passed the [gait screen](../../docs/experiments/m2-gait.md). Four other development starts fell. The clock and body state both matter.

[The feedback experiment](../../src/stridecheck/tracker.py) linearizes those closed-loop dynamics around the demonstration. Each tick uses 63 pairs of positive and negative perturbations in tangent position, velocity and action plus one reference step, or 31,750 simulated transitions per linearization. A finite-horizon [time-varying LQR](https://underactuated.mit.edu/lqr.html) computes a full-state feedback expert. Contact changes and clipping make the approximation local. Earlier exploration on the development starts included multiple control penalties and regression widths. The chosen settings are exploratory.

The expert acts on training resets 400–463. Independent Gaussian command noise with standard deviation 0.02 perturbs the visited states. Labels are the expert's corrections **before** the noise. Retain an attempt only when it ends upright with tracking RMSE below 0.33 m/s. The log includes all failed attempts. Of 15,484 labels queried, 13,000 entered the last fit. The three training prefixes retained 3, 13 and 52 complete demonstrations from 4, 16 and 64 attempts.

Each fit estimates a mean action and a linear correction from current state deviations separately at every tick. Neighboring ticks share data through Gaussian weighting with width one tick. Ridge regularization is 0.0001. The saved policy evaluates `clip(mean[t] + (state − center[t]) @ coef[t], −1, 1)`. It needs full position and velocity, including absolute pelvis position, and an episode clock. The prediction path reads only fitted coefficients and live state. The original command file and the expert are absent from inference. The clock ablation sets the correction to zero and preserves the same learned mean and PD loop.

| Straight trials, resets 901–920 | Passes out of 20 |
|---|---:|
| Original targets / learned mean only | 0 / 0 |
| Fitted after 4 / 16 / 64 attempts | 0 / 2 / 16 |
| LQR expert | 17 |

These were additional development resets, distinct from fitting, trajectory search and the proposed final test. One paired comparison removes the learned state term. It loses all 16 successes. The 64-attempt fit also fell on development reset 82 after advancing 2.247 m in 204 ticks. Distance alone rewards that failure. Its mean hand error on the additional nominal trials was 0.173 m. It has one straight command and five seconds of trained phase. No continuing gait, arbitrary-command, reach, onboard-sensing or real-robot claim follows.

## 2. How far does that learning transfer?

A three-tick pelvis pulse and a one-tick command delay each reduced the original fit to one successful walk in 20. The LQR expert still passed 16 and 19 respectively. That gap motivated a second, explicitly exploratory study.

[The second study](../../scripts/challenge_walk.py) uses fresh demonstration starts 500–691 and fresh development probes 921–940. Both fits use the same algorithm, same seed per pair and same command-noise stream. Clean collection has no assigned disturbance. Mixed collection cycles clean, 20 ms, pulse, and both. Both demonstrations must survive and satisfy the same retention rule. Exactly 138 of 192 pairs survived selection, yielding 34,500 labels per fit. The mixed set retained 37 clean, 39 delayed, 28 pushed and 34 combined demonstrations. The recorder charged 46,140 clean and 45,346 mixed queries including rejected trajectories. This is a matched retained-data comparison with unequal acquisition cost. Joint filtering favors starts the expert can already manage. The intervention bundles pulse and delay coverage.

![Every arm at each tested disturbance, including failures](walk.png)

| Evaluation on 20 matched starts | Clean fit | Mixed fit | Mixed only | Clean only |
|---|---:|---:|---:|---:|
| Nominal | 18 | 17 | 0 | 1 |
| 20 ms | 0 | 13 | 13 | 0 |
| Pulse | 8 | 15 | 7 | 0 |
| Both | 0 | 13 | 13 | 0 |
| 40 ms | 0 | 0 | 0 | 0 |

At 40 ms one mixed rollout lasted the full five seconds. It still failed gait. The expert passed zero there too. The +65 percentage points at 20 ms are a within-fit observation. These 20 starts share a model. The next discriminating comparison would randomize pulse and delay collection separately, keep the same acquisition budget, repeat independent fits and report discarded rows. [Training ledger](training.csv) · [Individual trials](episodes.csv) · [Paired wins and losses](paired.csv) · [Counts](counts.csv)

## 3. What did PPO learn from the same demonstration?

[The prior builder](../../src/stridecheck/motion.py) checks the selected command digest, replays the exact native trajectory and verifies the gait test. Every feature vector contains pelvis height, three local linear velocities, three angular velocities, 17 joint offsets and 17 joint velocities. The 251 states form 250 adjacent pairs of 41-dimensional vectors. Consecutive pairs share the boundary frame. [The receipt](motion.json) identifies both the plan and the features. One selected demonstration gives very narrow coverage.

The [PPO learner](../../src/stridecheck/teacher.py) uses an adversarial style reward inspired by [Peng et al., AMP](https://xbpeng.github.io/projects/AMP/). The discriminator sees real state transitions, with native simulated reference pairs as positives and MJX rollouts as negatives. The task reward gains `0.15 × max(0, 1 − 0.25 × (score − 1)²)`. A separate random stream samples classifier examples, leaving the nominal policy sampling stream aligned. Dynamics and early resets can still diverge. No target tape, phase or classifier is supplied to the deployed teacher. This contrasts with a phase-aligned tracking objective, an alternative motivated by [DeepMimic](https://xbpeng.github.io/projects/DeepMimic/). StrideCheck is a local adaptation of these ideas.

Four seed-0 fits used 16 worlds × 24 decisions × 512 updates each. Each consumed 196,608 transitions and 8,192 PPO optimizer steps. The prior arm also made 512 discriminator updates. All four had 55,635 policy and value parameters. Neutral and oscillator baselines were replayed on the same five starts at each point. At the last point the nominal controls lasted 137.4 and 135.8 ticks.

| Private inputs and objective | Nominal mean ticks | Nominal RMSE, m/s | Mean hand error, m | Straight survivors | Straight gait passes |
|---|---:|---:|---:|---:|---:|
| Both networks, task | 88.8 | 0.798 | 0.080 | 0/5 | 0/5 |
| Critic only, task | 188.8 | 0.507 | 0.112 | 0/5 | 0/5 |
| Neither, task | 77.4 | 0.742 | 0.138 | 0/5 | 0/5 |
| Both, task and prior | 177.6 | 0.486 | 0.078 | 2/5 | 0/5 |

The straight survivors with the prior moved only 0.035 and 0.052 m forward, against 2.5 m commanded. No final PPO policy achieved even one sustained support change on these straight trials. The style bonus coincided with better survival and lower nominal tracking error in this fit. Static balance remains a plausible explanation. Scaling this recipe directly to 20 million transitions would be a poor next experiment.

![Matched treatment curves](access.png)

M3 asks who can use hidden physics. Changing one of eight private inputs at a time at each of five fixed public states changed the critic-only value by up to 16.25 and changed its action and latent by exactly zero. The fully masked model had zero change in all three. The fully privileged baseline changed its normalized action by up to 0.276. These are finite interventions including combinations absent from training. They test access, without establishing that information is physically identifiable or useful. [Sensitivity and source record](access.json) · [All checkpoints](access.csv)

## 4. Can the study reject an unqualified release?

**M0 and M1.** The [Gym trace](gym.json) repeated locally, while 30 learned durations differed from the historical environment. The [fresh M1 audit](m1.json) agreed with all 324 archived endpoints checked. It still rejected the capability claim. Every policy fell at the longer cap. See [lineage and limitations](../../docs/engineering/reconciliation.md).

**M4.** We deliberately froze the unqualified no-prior baseline to rehearse the [seven-arm study](../../docs/experiments/m4-distillation.md). The original encoder ignored public frame 14. The revised temporal encoder has an information path from all 16 frames. A repeated-current-frame model matches capacity. A separate one-frame MLP changes architecture too. Staged teacher-only collection controls for the training schedule. Delay-aware BC permits inspecting a delay-by-recipe contrast. All 81 exported-policy and comparator trials fell. At 40 ms delayed aggregation lasted 13.67 ticks less than ordinary aggregation, while delayed cloning lasted 23.67 ticks longer than ordinary cloning. This test used three starts per condition. [Frame interventions](frames.json) · [Student outcomes](students.png)

**M5.** The [development sweep](../../docs/experiments/m5-stress.md) recorded 121,149 decisions across 1,080 episodes. The 432 core assignments are part of that count. Of 216 core hand loads assigned, only 16 began. All 216 assigned core pelvis pulses completed, but 200 trials already lay outside the required recovery band. At 40 ms both delay-trained and ordinary temporal aggregation survived 0/24. Their restricted mean difference of +0.03 seconds includes all assigned starts. Early tracking deteriorated by 0.0186 m/s in the delay-trained arm. Its worst matched failure lasted 125 ticks against 177. The changed sign versus M4 reflects a different grid. [Paired decision](decision.json) · [Sweep rows](stress.csv) · [Exposure plot](exposure.png)

**Separate straight-task stress test.** The original learned 64-attempt fit passed all three undisturbed nominal starts 201–203. Clock-only passed zero. At zero delay, 12 paired assignments reached the −147 N downward hand force. Six unloaded counterparts survived, zero loaded survived, and loaded duration averaged 30.5 ticks less. At 40 ms the tracker fell before onset in every assigned case. A force on a site omits payload inertia. [Bridge outcomes](bridge.json)

**Execution record.** Local runs used Ubuntu on CPU. The critic-only fit resumed after update 240. An interrupted restart check and an interrupted stress sweep were preserved and repeated in fresh folders. The two-update split and continuous comparison matched exact state and non-timing metrics. A separate five-update B16 calibration measured a median 1,626 transitions/s across four warm blocks. See [timings](systems.png). Compilation, concurrent load and the small sample preclude forecasting hosted performance. The published CPU comparison receipt was built from the individual stage outputs. Rechecking it against the same files tests the comparison machinery. Independent operator and GPU reproduction are open.

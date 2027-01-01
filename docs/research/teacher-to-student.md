# What survives when the robot loses the simulator?

[Documentation](../README.md) / [Research](README.md)

[Experiment guide](../experiments/README.md) · [Walking trials](../../results/walking/transfer.json) · [Reproduction steps](../experiments/m4-walking.md) · [Literature and limitations](README.md)

**Both students identified the correct actuator delay on all 12 trials. Both fell on the same start.** At 40 ms on reset 51004, the teacher finished five seconds. Student 11 fell after 129 decisions (2.58 s) and student 29 after 222 (4.44 s). Why can an imitator identify the environment correctly and still lose its balance?

A *teacher* supplies training targets. Here a controller trained with proximal policy optimization (PPO) improves its expected reward by sampling actions and updating their probabilities. Once frozen, it can teach through deterministic examples. A *student* learns to act from the information available at deployment. These roles say little about model size or ability. To interpret a result, identify who chose the actions during data collection, who labeled the states, and which inputs remain available when the learner drives.

## Five experiments that use the word “teacher”

| Experiment | Source of supervision | What the student receives | What it establishes |
|---|---|---|---|
| [Gymnasium pilot](../../src/stridecheck/policy.py) | Stable-Baselines3 PPO on Humanoid-v5 | Current observation, normalized before a small neural network | Basic behavior cloning on a separate body. The [hosted CPU repeats](../../results/hosted/README.md) agreed with each other and diverged from local training. |
| [M1 measurement](../../results/m1/README.md) | Two updates of a privileged PPO teacher | Sixteen public frames, action and latent targets during fitting | Export and horizon checks. All 162 short trials survived and all 162 longer trials fell. |
| [General-command M2–M5](../experiments/m4-distillation.md) | A 512-update walk-and-reach teacher, frozen without the motion prior for the seven-student study | Public history or a controlled reduction of it | Effects of data collection and representation with a weak donor. All 81 evaluation episodes fell. |
| [Local feedback study](../../src/stridecheck/tracker.py) | A time-varying linear quadratic regulator around a planned motion | Full simulated state and time | A fitted feedback controller walked on 16/20 starts. Removing feedback gave 0/20. |
| [Walking transfer](../experiments/m4-walking.md) | Seed 0 of the phase-tracking PPO experiment at update 480, with calibrated prediction | Public sensor features, previous issued command, a reset clock and a learned delay estimate | Transfer of one finite straight walk. The [640-update training comparison](../engineering/backends.md) supplies separate evidence about simulator choice. |

The experiments share a question about transfer. Their scores belong to different tasks, training budgets and information sets.

## Why a good label can make a poor policy

Let $Y$ be the teacher's action, $H$ the information available to the student, and $m(H)=\mathbb E[Y\mid H]$. Insert and subtract $m(H)$ in the squared imitation error. The cross term vanishes because $\mathbb E[Y-m(H)\mid H]=0$.

$$
\mathbb E\|Y-f(H)\|^2
=\mathbb E\|Y-m(H)\|^2+\mathbb E\|m(H)-f(H)\|^2.
$$

The first term measures ambiguity given the observations. Two physically different queues can look identical at reset. If they require different actions, a larger network alone cannot remove that error. The second term measures how closely the fitted rule approximates the conditional mean. Both expectations refer to the states used for scoring. Once the student moves, it changes which states occur next.

[Ross, Gordon and Bagnell, AISTATS 2011](https://proceedings.mlr.press/v15/ross11a.html) address this shift by collecting expert labels along trajectories induced by successive policies. StrideCheck's [M1 collector](../../src/stridecheck/student.py) starts with teacher visits, then labels student visits and pools the rounds. The later [seven-arm comparison](../../src/stridecheck/distillation.py) adds a teacher-only control with the same staged optimization. Comparing against that arm holds the schedule fixed. Comparing against one-shot cloning also changes how often early examples are reused.

### Can the history actually carry the missing information?

In the [general-command teacher](../../src/stridecheck/teacher.py), $o_t$ has 63 public entries. Eight private entries $e_t$ describe friction, chest mass, two gain multipliers, two active force components, delay and pelvis height. The actor encodes these into $z_t\in\mathbb R^{16}$. The full critic reads the eight values directly. The deterministic label is $u_t=\tanh\mu(o_t,z_t)$. The temporal student minimizes

$$
L=\frac{\|\hat u_t-u_t\|^2}{17}
  +\frac{1}{2}\frac{\|\hat z_t-z_t\|^2}{16}.
$$

The latent is a learned representation. A low latent error need not recover any physical parameter in its original units. [Kumar et al., RSS 2021](https://www.roboticsproceedings.org/rss17/p011.pdf#page=5) estimate a learned environment representation from recent states and actions for a quadruped. Here the temporal student also fits its own action network. The later walking student uses a different estimator with explicit delay labels.

Three controls clarify the history result.

1. **Check the wiring.** In M1, two width-four, stride-two valid convolutions reduce 16 frames to seven and then two. Each output spans $4+2(4-1)=10$ original frames. Their windows are 0–9 and 4–13. The actor receives frame 15 directly. Frame 14 is missing. [M4 widens the second kernel](../experiments/m4-distillation.md) to five and tests every input frame. Repeating the current frame removes useful history while keeping parameter count fixed.
2. **Check what the teacher learned.** The [M3 interventions](../experiments/m3-access.md) changed one private input at a time. The teacher's training delay was always zero. Changing the label moved a normalized action by up to 0.17827 even though the corresponding input weights stayed fixed and the optimizer's second moments were zero. An initial random connection can transmit a signal. The critic-only and fully masked variants block this private route to the actor. Only the former preserves the critic’s privileged input. M4 sets the teacher's delay label to zero when collecting targets, even when physical delivery is delayed. M1 exposed the actual label during collection.
3. **Close the loop.** Each M4 student received 3,840 training queries and 300 gradient updates. Delayed cloning had the lowest shared action MSE, yet lasted 93.67 ticks on average at zero delay against ordinary cloning's 103.33. With three starts per cell and no five-second survivors, this is a useful counterexample to ranking controllers by label error.

## How the walking teacher acquired its advantage

[Beam search](../../results/development/README.md) produced one 250-command motion. The first successful imitator learned from a local regulator around that path. [Levine and Koltun, ICML 2013](https://proceedings.mlr.press/v28/levine13.html) use trajectory optimization to guide policy search. Here the regulator supplies demonstrations for [separate supervised fits](../../results/research/README.md). The subsequent phase PPO experiment instead builds its feedback features from open-loop dynamics sensitivities.

One version of the general teacher received a style reward inspired by [Peng et al., AMP, SIGGRAPH 2021](https://xbpeng.github.io/projects/AMP/). Its discriminator compared neighboring simulated states against 250 pairs from one trajectory. Two of five straight trials survived and advanced just 3.5 and 5.2 cm. The [phase experiment](../experiments/m2-phase.md) takes a different idea from [Peng et al., DeepMimic, SIGGRAPH 2018](https://xbpeng.github.io/projects/DeepMimic/), combining synchronized imitation with a task reward. Here the reference also enters the motor command and feedback construction. These experiments cannot rank AMP against DeepMimic.

A decision lasts 20 ms. For an assumed delay $d$ in control ticks, [the predictor](../../src/stridecheck/delay/control.py) starts from the current full state $x_t$ and applies only commands already in flight. The dynamics $F_p$ use the actual mass setting and gain multipliers. Commands before reset are zero. The projected state and decision index follow

$$
\hat x_0=x_t,\qquad
\hat x_{j+1}=F_p(\hat x_j,u_{t-d+j})\quad(0\le j<d),\qquad
k=\min(t+d,249).
$$

The [phase actor](../../src/stridecheck/phase/ppo.py) evaluates five clock features, a constant and two sine/cosine pairs with a 45-tick fundamental period. Multiplying those scaled features by a learned $5\times5$ matrix gives five coefficients $c$. Its deterministic command is

$$
u_t=\operatorname{clip}_{[-1,1]}\left(
\operatorname{clip}_{[0,1]}(c_5)u_k^{\rm ref}
+\sum_{i=1}^4 c_i s_i(\hat x_d,k)\right).
$$

The four 17-component signals $s_i$ project state error through sensitivities for 4, 10, 20 and 40 ticks ahead, capped at the motion endpoint. PPO optimizes a Gaussian over five latent choices before the bounded motor mapping. The 25 learned coefficients depend on a reference, a sensitivity table and a simulator for delayed prediction.

[Tracking plus balance](../../results/phase/README.md) scored 60/60 clean walks against 0/60 for task reward alone with the same structure. [Adding prediction to frozen weights](../../results/delay/README.md) raised 40 ms passes from 0/60 to 60/60. Those are three fits on 20 common starts. The connected transfer study takes just one of those fits. With a physical lag of 40 ms, [changing its assumed delay](../experiments/m3-assumed-delay.md) to either 0 or 20 ms lost all four walks. This changes both the forecast and the clock.

## How a student replaces the forecast

[Collection](../../src/stridecheck/walking/student.py) saves the teacher command before injecting Gaussian motor noise with standard deviation 0.014. The perturbed command enters the queue. The next clean label therefore describes a correction on a perturbed trajectory. [Laskey et al., CoRL 2017](https://proceedings.mlr.press/v78/laskey17a.html) tune demonstration noise to approximate learner error in DART. This study fixes the noise level. The two datasets retain 191,892 and 191,625 live labels from 192,000 slots each.

For each lag and tick, center and scale 57 sensor features to form $X$, and center the 17 target commands to form $Y$. Differentiating $\|XW-Y\|_F^2+\lambda\|W\|_F^2$ gives $2X^\top(XW-Y)+2\lambda W$. Setting it to zero yields

$$
(X^\top X+10^{-4}I)W=X^\top Y.
$$

The implementation folds the diagonal scale $S$ into the gain. For public features $f$ and the selected rule, it issues $\operatorname{clip}_{[-1,1]}(\bar u+(f-\bar f)SW)$. The inputs omit the task command and hand error. The student stores 750 affine rules and two response detectors. It trades access to calibrated simulation for a larger stored policy specialized to one motion.

Each detector fits a regularized linear score on 17 joint velocities plus an intercept, using labels of $+1$ for responding and $-1$ for waiting. The student starts on the immediate rule. Negative scores can advance it once at tick 1 and again at tick 2. The selection then freezes. This assumes a standing reset, an empty queue, fixed latency and an informative first action.

| [Matched control](../../results/walking/report.json) | Fit 11 | Fit 29 | What changes |
|---|---:|---:|---|
| Full student | 11/12 | 11/12 | Reference comparison |
| Mean commands | 0/12 | 0/12 | Routing remains, continuous feedback removed |
| Immediate rule throughout | 5/12 | 4/12 | Feedback remains, routing removed |

The teacher passed 12/12. The [gait screen](../experiments/m2-gait.md) requires five seconds upright plus forward travel, alternating support, floor contact, limited slip and velocity tracking. Four starts crossed with three delays produce twelve conditions per controller. The two student datasets share one teacher. [Information probes](../experiments/m3-assumed-delay.md) reuse factual histories and [sham rollouts](../experiments/m5-pushes.md) repeat the unloaded traces. Neither adds independent training replicates. Only six of 36 pre-push histories qualified for recovery analysis. All six returned to the tracking band under both sham and short push.

## What changes across teachers?

A [local comparison with a protocol fixed before fitting](../../results/replication/protocol.md) extended the walking experiment to the three existing PPO teachers, two student fits each and eight different starts. At 40 ms, the teachers all walked. Student deficits averaged 6.25, 31.25 and 6.25 percentage points by donor. The final delay choices were right in all 144 full-student trials, including every miss. Read the [paired losses](../../results/replication/paired.csv) alongside the no-feedback and fixed-head controls. The new evidence covers more teachers and starts, while retaining one body and one prior. It does not resolve whether a student's early commands matter more than later feedback errors.

## A testable next paper question

**How much of the transfer gap at 40 ms comes from commands issued before the delay becomes observable?** A correct final selection still uses rules 0, 1 and 2 on the first three decisions. The first two commands enter the physical queue and take effect after the selection has caught up. The current evidence isolates routing and feedback separately but leaves this startup cost unresolved.

A proposed experiment would freeze each fitted student and replay identical unseen starts under three schedules.

* **Observed** uses the trained detector.
* **Scheduled** follows the earliest correct progression given the true lag, $h_t=\min(t,d)$. Comparing with observed isolates routing mistakes.
* **Informed** uses $h_t=d$ from reset. At 40 ms this changes only the first two rule choices relative to scheduled. Later state differences are consequences of those choices.

Predeclare the primary contrast as the paired difference in [five-second gait passes](../experiments/m2-gait.md) between informed and scheduled at 40 ms. Use zero delay as a negative control, where those schedules must generate identical traces. Record initial issued and delivered commands, state divergence, falls and tracking errors. Retain every assigned start. Repeat across independently trained teachers, nest student fits within each teacher and keep matched starts together when estimating uncertainty. Choose the number of teachers from a separate pilot before opening the test set.

A gain would quantify the value of immediate delay knowledge for this controller. A negligible difference with a sufficiently narrow interval would redirect attention to later feedback errors. The contribution is a way to distinguish **when information arrives** from **what the controller does with it** on a controlled simulated task.

# Mechanics, learning and measurement

[Documentation](../README.md)

This reference explains the original teacher and public-history student. For the finite-duration full-state actor, read the [phase controller](../experiments/m2-phase.md) and [delay model](../experiments/m2-delay.md) separately.

[Guide](../README.md) · [Definitions](definitions.md) · [Field paths](fields.csv) · [Diagnosis](diagnosis.md)

Suppose the right hand misses its goal. The learner can see the direction of the miss, but it cannot see the floor coefficient or its own height. The teacher knows both. If they issue the same action today, the learner may still face a different state tomorrow because the previous command reached its motors late. This is the experiment in miniature. Work backwards from that miss before blaming a network.

**Reading convention.** The current contract follows the source. A derived value follows from a stated assumption. Design choices such as reward widths, horizon and tolerances are falsifiable preferences. Their current values carry no claim of optimality. Examples marked proposed do not describe a completed experiment.

## The teaching story and the measurement

| In the story | In the current experiment |
|---|---|
| The puppet holds a cup while walking. | A named right-hand point approaches a pelvis-relative goal. There is no cup or grasp. |
| The wire is always 20 ms late. | The teacher trains at zero action delay. Student collection and the M1 replay include 0, 20 and 40 ms. |
| The coach has perfect knowledge. | Eight extra inputs give useful information. The force appears only while active. The coach is a learned policy that can fail. |
| The pupil falls about 35 steps into walking. | The 34.8-step mean belongs to the separate 15 ms Gym clone. A 35-step Gym rollout lasts 0.525 s. The native biped has a 20 ms tick. |
| Four soles on each foot or left-hand-first indexing. | The compiled body has two contact spheres per foot. Right precedes left. Resolve motors through driven joint IDs. |
| The pupil discovers friction from its recent movements. | The learner estimates a teacher latent. Whether that history uniquely identifies friction is an empirical question. |
| Fast inference means the whole loop fits the tick. | A fixed-feed, single-thread action timer excludes sensing, transport and physical control. |

## 1. Body, frames and actuation

[Body generator](../../src/stridecheck/body.py) · [Shared world](../../src/stridecheck/world.py) · [Motor worksheet](../../notebooks/S1_Control.ipynb)

The pelvis is free. Ground reaction can change the whole body’s motion while joint torque changes relative motion. A compact bookkeeping equation is

$$M(q)\dot v + h(q,v) = S^\top\tau + J_c(q)^\top\lambda + J_h(q)^\top F_h + Q_{\rm other}, \qquad \dot q=N(q)v.$$

Here `M` is 23 × 23, `S` is 17 × 23 and `J_h` would map velocity to a three-dimensional hand velocity. The hand force term is a proposed intervention. Other terms can include passive, limit and externally applied pelvic forces. The balance describes the forces conceptually. The engine solves the numerical constraints.

### Trace a hinge without guessing its name

Rows give motor index, exact joint name, q/v indices, axis and limits in radians, reference in radians, proportional gain in N m/rad and gear in N m per unit command. Every derivative gain is 0.075 s times its proportional gain. The root free joint takes ID 0. The XML builds the two arm subtrees before the legs in the final body. Right precedes left.

| j | Joint | q / v | Axis | Range | REST | KP | L |
|---|---|---|---|---|---|---|---|
| 0 | roll | 7 / 6 | x | −0.4…0.4 | 0 | 100 | 80 |
| 1 | pitch | 8 / 7 | y | −0.5…0.5 | 0 | 100 | 80 |
| 2 | yaw | 9 / 8 | z | −0.6…0.6 | 0 | 100 | 70 |
| 3 | right_shoulder_pitch | 10 / 9 | y | −2.4…1.5 | −0.12 | 42 | 40 |
| 4 | right_shoulder_roll | 11 / 10 | x | −1.45…1.45 | 0 | 42 | 35 |
| 5 | right_elbow | 12 / 11 | y | −2.3…0.08 | −0.28 | 42 | 30 |
| 6 | left_shoulder_pitch | 13 / 12 | y | −2.4…1.5 | −0.12 | 42 | 40 |
| 7 | left_shoulder_roll | 14 / 13 | x | −1.45…1.45 | 0 | 42 | 35 |
| 8 | left_elbow | 15 / 14 | y | −2.3…0.08 | −0.28 | 42 | 30 |
| 9 | right_hip_roll | 16 / 15 | x | −0.6…0.6 | 0 | 145 | 100 |
| 10 | right_hip_pitch | 17 / 16 | y | −1.3…1.0 | −0.07 | 155 | 130 |
| 11 | right_knee | 18 / 17 | y | −0.06…2.2 | 0.14 | 150 | 135 |
| 12 | right_ankle | 19 / 18 | y | −0.75…0.75 | −0.07 | 100 | 70 |
| 13 | left_hip_roll | 20 / 19 | x | −0.6…0.6 | 0 | 145 | 100 |
| 14 | left_hip_pitch | 21 / 20 | y | −1.3…1.0 | −0.07 | 155 | 130 |
| 15 | left_knee | 22 / 21 | y | −0.06…2.2 | 0.14 | 150 | 135 |
| 16 | left_ankle | 23 / 22 | y | −0.75…0.75 | −0.07 | 100 | 70 |

**Worked example.** At the right knee with unit gain multipliers, q = 0.20 rad, speed 0.4 rad/s and u = 0.5, the desired angle is 0.14 + 0.38 × 0.5 = 0.33 rad. Requested torque is 150 × 0.13 − 11.25 × 0.4 = 15 N m. Control is 15/135 = 1/9. The gear restores 15 N m. With u = 0 at the same instant, torque is −13.5 N m. This is why a neutral biped remains actively controlled. At u = −1 the requested knee angle would be −0.24 rad, beyond its lower limit. Keeping u bounded does not guarantee attainable targets.

### Where the constants enter

| Choice in the code | Physical or numerical consequence | What to check before changing it |
|---|---|---|
| 7 kg pelvis, 11 kg scaled capsule, 3 kg head, each arm 1.7 + 1.1 kg, each leg 5 + 3 + 0.8 + 2 × 0.02 kg | Nominal total 44.28 kg. Chest variation changes total by ±2.2 kg, including changed inertial properties | Inspect compiled body masses for all three choices. A multiplier on the entire torso would give another experiment. |
| Thigh 0.38 m, calf 0.37 m, upper arm 0.27 m, forearm 0.25 m | Sets reach and support leverage | Use named sites and inspect reachability at the reset posture. |
| Sole sphere radius 0.045 m at foot x = −0.055 and +0.115 m | Two contacts per foot, four total. Contact bit pairs 2/1 and floor 1/2 exclude self-contact | Inspect contact onset and slipping. A high contact fraction can describe dragging. |
| Base z = 0.92 m, identity orientation, zero rates, 17 independent angle offsets ±0.02 rad | Small spread of initial postures | Retain the same starts across competing controllers. |
| 2 ms × 10 substeps, Euler, five Newton and five line-search iterations | Makes feedback faster than decisions and fixes computation per interval up to early solver termination | Changing either clock changes the physical meaning of the delay, discount, pulses and horizon. Recheck parity. |
| 0.38 rad full-scale, chosen gains, clipping | Balances authority and command range. Saturation and joint stops can obscure sensitivity | Inspect single-joint torque and travel. Do not infer motor calibration from synthetic settings. |

### Actuator equations and checks

Let $u_k$ be the issued offset in $[-1,1]^{17}$. The queue emits $\tilde u_k=u_{k-d}$ with zero initialization for negative indices. Command zero selects the reference pose. The PD feedback law still acts when a joint is displaced or moving.

$$q^*=q_{\mathrm{rest}} + 0.38\tilde u_k,\quad c_i=\operatorname{clip}\!\left(\frac{g_p K_{p,i}(q_i^*-q_i)-g_d K_{d,i}\dot q_i}{L_i},-1,1\right),\quad\tau_i=L_i c_i.$$

The controller holds the target for ten substeps and recalculates the normalized motor control at each one. The motor gear supplies the final factor $L_i$. For example, a 0.1 rad error at a 100 N·m/rad proportional gain and unit scale with zero velocity requests 10 N·m before clipping. Multiplying by gear twice would alter the dynamics.

| Quantity | Why it has this value | What would falsify the implementation |
|---|---|---|
| 2 ms, 10 substeps | Chosen integrator interval and hold count in [body.py](../../src/stridecheck/body.py). Their product gives 20 ms per control step, hence 500 Hz feedback and 50 Hz decisions. | Native time after one step differs from 0.020 s. |
| 0, 1, 2 delay ticks | Perturbations corresponding to 0, 20 and 40 ms. At delay two, command zero first acts on substep index 20. | An applied action appears one tick early or a prior episode leaks into the queue. |
| 0.38 rad | Existing policy-to-target excursion. A design choice, about 21.8 degrees. | A unit action implies a different target displacement before feedback. |
| 0.075 × KP | Existing derivative-gain rule. The numerical ratio has units of time. No critical-damping claim follows without inertia. | Velocity has the wrong sign in the torque law. |
| 0.55 m, upright cosine 0.45 | Chosen fall criteria. A 0.45 cosine is about 63.3 degrees from vertical. The training time cap is 500 ticks. | A true fall bootstraps a new state value, or a surviving timeout loses its final physical value. |

## 2. What is known at each instant

| Public slice in Python | Contents | Source and unit |
|---|---|---|
| `[0:3]` | Spin | v[3:6], rad/s |
| `[3:6]` | Down direction | −R[2,:], unit vector |
| `[6:9]` | Command | Forward 0.10…0.80 m/s, lateral ±0.10 m/s, yaw ±0.20 rad/s |
| `[9:12]` | Signed reach error | target − Rᵀ(hand − pelvis), m |
| `[12:29]` | Joint deviations | q[7:] − REST, rad |
| `[29:46]` | Joint rates | v[6:], rad/s |
| `[46:63]` | Previous issue | 17 normalised offsets, initially zero |

The 30 reset draws are indexed 0 for the mass category, 1 for friction, 2–3 for gains, 4–5 for horizontal force, 6 for onset, 7–9 for command, 10–12 for target jitter and 13–29 for posture. Continuous draws use a half-open unit interval. Native replay replaces selected conditions after drawing. Its collector uses friction [0.6,1.2) and delays 0…2. At μ=0.4 the audit is beyond both training friction ranges.

| Slot | Internal params | Privileged vector seen now |
|---|---|---|
| 0…3 | μ, chest multiplier, g_p, g_d | Same four values |
| 4…5 | Planned Fx and Fy in N after scaling | Active force divided by 65 N, zero outside pulse |
| 6 | Scheduled onset in ticks | Delay in ticks |
| 7 | Delay in ticks | Pelvis height in m |

The teacher thus has no warning of the pulse through the last two slots. It also lacks a full record of a delayed queue. A temporal student can infer some consequences from history. Two stationary histories can still be compatible with different friction coefficients, especially without any slipping. Good latent prediction establishes agreement with the learned code on these examples. Physical parameter identification would require a separate test.

### One interval, including a delay

For tick k observe the pre-step state. Append the public observation, issue uₖ and enqueue a copy. Native replay takes the oldest vector. MJX training supplies the new action directly at d=0. Keep the selected target for ten substeps, updating the PD torque each time. Refresh the site before scoring. Keep the just-issued uₖ in the resulting state. Then evaluate fall and timeout. A reset starts with zero history and neutral queue.

| Tick | Issued | Applied d=0 | Applied d=1 | Applied d=2 | First substep |
|---|---|---|---|---|---|
| 0 | a | a | 0 | 0 | 0 |
| 1 | b | b | a | 0 | 10 |
| 2 | c | c | b | a | 20 |
| 3 | d | d | c | b | 30 |

At 2 Hz a 40 ms pure transport delay shifts a sinusoid by 2 × 360° × 0.040 = 28.8° behind. This calculation alone cannot predict instability. A 16-frame student window has 15 gaps = 0.30 s timestamp span. Two width-four, stride-two convolutions give lengths 7 and 2. The two final positions each see 10 frames, spanning indices 0…9 and 4…13. The action head also sees frame 15 directly. **Frame 14 has no direct path through either branch** in the present layout. Changing history length to eight would leave only three positions after the first convolution. An H=1 comparison needs a different encoder.

## 3. What is rewarded and what ends the episode

[All six contributions](definitions.md#03-reward-and-episode-records) · [Faults](diagnosis.md)

The three positive terms peak at 1.5, 0.75 and 1.25. The largest combined credit is 3.5 per tick before costs. For a term `w exp(−e²/b)` the distance retaining 1/e of peak credit is √b. Thus 0.25 means an e-fold width of 0.5 m/s for planar speed or 0.5 rad/s for yaw. For reach, 0.10 m² gives approximately 0.316 m. None is an acceptance tolerance. Pick the engineering tolerance separately before looking at final data.

The largest issued-change penalty magnitude is 0.10 × 4 = 0.40 for a simultaneous reversal of every coordinate. The effort term is bounded by 0.08. The tilt term ranges from 0 to −1 algebraically. These are design weights, independent of mass and actuator energy. Positive rewards accumulated across more ticks can favour survival without any survival bonus.

Height < 0.55 m or R33 < 0.45 ends a biped episode. The latter corresponds to a tilt above about 63.3°. Equality alone does not terminate. A simultaneous cap and fall is recorded as a fall. A 50-tick cap asks about one second, 250 about five seconds. A result at one cap cannot simply be extrapolated to the other.

### Reward scales and units

See the six signed components in [world._score](../../src/stridecheck/world.py). The comparison must preserve the existing task.

| Contribution | Per-step expression | Meaning |
|---|---|---|
| Planar velocity | $1.5\exp(-\|e_v\|^2/0.25)$ | At 0.5 m/s error the term falls to $1/e$ of its maximum. |
| Yaw rate | $0.75\exp(-e_\omega^2/0.25)$ | The corresponding error scale is 0.5 rad/s. |
| Hand target | $1.25\exp(-\|e_h\|^2/0.10)$ | The scale is $\sqrt{0.10}$ m, about 31.6 cm. The target moves with the pelvis. |
| Issued change | $-0.10\,\operatorname{mean}[(u_k-u_{k-1})^2]$ | A change in the command, even when its application is delayed. |
| Motor effort | $-0.08\,\operatorname{mean}[c^2]$ | Average squared normalized control over actuators and substeps. Dimensionless, with no energy interpretation in joules. |
| Upright cost | $-0.5(1-R_{33})$ | Penalizes deviation from vertical. |

The positive coefficients sum to 3.5. The three costs are nonpositive. The per-step maximum is therefore bounded by 3.5 for a valid rotation. The weights and widths are inherited empirical choices. The error scales and upper bound follow algebraically. Survival and end-of-tick native contact fraction are separate outcomes. A healthy bonus or a new contact penalty would change what PPO learns.

**Falsification test.** Sum each component over the episode. The six totals must reconstruct return. Separately sum the average components per training step and compare with the task mean. When a synthetic prior is used, compare against the task reward before its optional style bonus.

### 3. Separate motion from posture

The diagnostic called `mean_action_jerk` in the study is the mean Euclidean norm of successive **applied** normalized command differences. In mechanics, jerk is the derivative of acceleration. This historical field has no units of m/s³. The separate issued difference and issued-to-applied gap expose FIFO behaviour. Initialize both previous commands at zero.

Heading is the cosine of the pelvis yaw obtained from the projected forward axis. An upright robot can still face sideways. A robot facing forward can also stay nearly motionless. Pair heading with signed world displacements, command tracking and duration. The commanded yaw rate can itself be nonzero.

$$D=\frac{|y_T-y_0|}{\max(|x_T-x_0|,0.05\text{ m})}.$$

The 5 cm floor follows the later study checklist. With 1 mm lateral sway and zero forward displacement, it gives 0.02. An additive $10^{-6}$ m denominator would give 1,000. The chosen floor is a numerical convention. Backwards travel still yields a positive ratio, so retain signed $\Delta x$. A low drift score alone is insufficient.

### Read a saved M1 discrepancy

The [compact CPU record](../../results/m1/measurements.json) has one 128-transition teacher. In its five nominal probe starts teacher minus neutral is −18.4 ticks, −1.68 mm in mean reach error and +0.0500 m/s in tracking RMSE. A shorter-lived actor also has fewer opportunities to accumulate late error. The reach difference alone cannot establish a benefit.

The student’s holdout action MSE is 0.0003181 versus 0.0002616 for predicting zero. On these 16 learner-visit rows the zero predictor has smaller error. Export disagreement is only about 1.04 × 10⁻⁷. These results can all be true at once. Numerical fidelity, label quality and task competence answer different questions.

## 4. Learning and supervision

[Teacher](../../src/stridecheck/teacher.py) · [Student](../../src/stridecheck/student.py)

Write T for a true fall and D for either ending. With δ = r + 0.99(1−T)V(post) − V(current) and A = δ + 0.99 × 0.95(1−D)A_next, a timeout can use the final posture without ever importing the next episode’s advantage. At r=1, V=2, V(post)=10 and A_next=4, an ordinary transition gives 12.662, a timeout 8.9 and a fall −1. The trace multiplier 0.9405 progressively downweights more distant residuals. At the rollout edge the reverse scan starts with zero carry.

For PPO use ρ = exp(logp_new − logp_old). The policy loss is the negative mean of min(ρA, clip(ρ,0.8,1.2)A). For A=2 and ρ=1.5 the surrogate is 2.4. For A=−2 it is −3. PPO still penalises moving in the wrong direction. Add 0.5 times the reported half-squared value loss and subtract 0.001 times the sum of log standard deviations. Compare clip fraction with KL, entropy and actual task change.

The teacher chooses the first divisor in 32, 16, 8, 4, 2 that leaves at least 64 rows per minibatch, otherwise one. Four shuffled epochs reuse a rollout. With 4 × 16 × 2 there are 128 transitions and eight policy optimiser calls. The separate student counter is zero during teacher training.

A teacher label contains both action and z. For R student rounds of s fresh rows and E epochs per round, total training queries are Rs and optimiser calls are

$$G=E\sum_{i=1}^R \left\lceil is/128 \right\rceil.$$

The M1 smoke used s=64, R=2, E=2, giving 128 queries and four optimiser calls. A further 16 queries evaluated the learner. With the proposed 4,096-row clone and 15 epochs, G=480. Three rounds of 1,365 and five epochs give 4,095 labels and 5 × (11 + 22 + 32) = 325 calls. This is a confounded design. One feasible arithmetic control is 3,840 labels, 1 × 3,840 for ten epochs versus 3 × 1,280 for five epochs per round. Both give 300 full minibatches and 38,400 row presentations. This is a planning example. The original near-4,096 target can also be met exactly by allocating unequal round sizes with an explicit update scheduler. Freeze the choice before implementation.

## 5. Systems, agreement and limitations

The [CPU parity record](../../results/m1/measurements.json) starts from reset 0 at μ=0.8 with neutral joints lifted by 0.05 m, no pulse or delay. The tape uses amplitude 0.15 at 1 Hz with phases from 0 to π across motors. The lift creates a free-motion segment. No resetting on falls means the tape can continue to reveal discrepancies.

| Gate | Observed in the CPU record | Limits of inference |
|---|---|---|
| qpos L2 before contact < 10⁻⁴ | 2.35 × 10⁻⁷, first native contact at index 5 | Mixed-coordinate check over five free intervals |
| First absolute z gap > 0.05 m occurs no earlier than index 25 | No crossing in 250 ticks, largest gap 3.01 × 10⁻⁵ m | Censored at 250. Different tapes, devices and closed loops remain separate questions. |
| PyTorch and ONNX element agreement | Action and latent compared on 16 inputs with absolute and relative tolerances each 2 × 10⁻⁵ | No guarantee for all future inputs or the whole robot loop |

### How strict are the checks?

The source uses several tolerances for different purposes. None is a physical safety margin.

| Check | Implementation choice | Reason to keep it separate |
|---|---|---|
| Policy bounds | Native action guard rejects magnitude above 1.00001. The student helper rejects above 1.000001 then clips to one. | Small numerical slack around a normalised command. The final actuator clip is a different quantity. |
| Reward identity | [Episode producer](../../src/stridecheck/experiment.py) uses NumPy isclose with absolute tolerance 1e−8 and default relative tolerance. [Smoke verifier](../../scripts/check_smoke.py) uses math.isclose with absolute tolerance 1e−7 for replay and 2e−5 for teacher contributions. | Summation order and precision differ. Treat a missing or additional reward term as a schema change. |
| Export agreement | The fit compares both outputs elementwise with absolute and relative 2e−5. The separate smoke verifier also requires maximum error below 1e−4 and positive ordered latency percentiles. | These thresholds operate at different stages. A small difference in export does not validate the policy. |
| Model agreement | The tape compares compiled body masses with relative tolerance 2e−6 before looking at positions. | A wrong inertia can masquerade as integration drift. |

The first CPU update took about 59.21 s. The sole warm sample took 0.08017 s for 64 transitions, about 798 transitions/s. A warm median of one cannot characterise variability. Checkpoint timing, cold starts and the CLI clock measure different scopes. A nominal 20 ms control budget must cover sensing, history, inference, communication and actuation under representative scheduling. A 0.126 ms p99 isolated CPU call measures just one of those operations.

### The prescribed parity input

[parity.py](../../src/stridecheck/parity.py) uses one initialization drawn by the native world at seed 0. The mass, gains, explicit pose, velocities and other state are copied into MJX. The reference joint angles are restored, the root is raised by 5 cm, friction is fixed at 0.8, and pulse and delay are disabled. Reusing an integer seed across unrelated random-number libraries would not guarantee the same values.

$$u_{k,j}=0.15\sin(2\pi \cdot 1\,\mathrm{Hz}\cdot0.020\,\mathrm{s}\cdot k+\pi j/16).$$

The 1 Hz frequency and 0.15 normalized amplitude define a bounded diagnostic, with 17 distinct phases and five cycles over 250 ticks. The tape is open loop at the target level. Both paths retain PD feedback. The native loop continues after a fall without a policy reset so both traces have the same length. Contact means the first native control interval containing a contact at any of its ten integration steps.

- Before contact, require $\max_k\|q^\mathrm{CPU}_k-q^\mathrm{MJX}_k\|_2<10^{-4}$. This is a coordinate-space regression norm containing mixed units. It is specific to this representation and launch state. Equivalent antipodal quaternion signs can otherwise confound it.
- Define $\tau=\min\{k:|\Delta z_k|>0.05\text{ m}\}$, with zero-based interval indices. The supplied acceptance rule uses the absolute index $\tau\ge25$ (0.5 s). The trace also records the distance from contact. A missing pre-contact window or missing contact fails the protocol.
- With no crossing, report a right-censored lower bound of 250 intervals. In this run contact was at interval 5 and 245 intervals remained including that interval. A finite-trace threshold is not an estimate of a Lyapunov exponent.

The 5 cm elevation, 5 cm height tolerance and 5 cm drift floor serve three distinct purposes. None follows from the others. Replaying a learned policy in both engines would introduce different future actions after the first state mismatch. This test deliberately removes that source of amplification.

## 6. What is the denominator?

| Question | Correct denominator or pairing | M1 example |
|---|---|---|
| Did this actor survive to the cap? | All assigned episodes for that actor and condition | Across actors 162/162 reached 50. None reached 250. |
| Was force ever applied? | Enabled and length > onset | 27/81 exposed at 50 ticks. The remaining 54 were time-limited before exposure. |
| Was the complete pulse experienced? | Length ≥ onset + 3 | All 81 enabled long episodes received three intervals. This does not imply recovery. |
| What is the nominal effect? | Take policy differences on common resets, average within fit, then summarise across fits | Long nominal student minus teacher was −4.33 ticks, worst −10 at reset 202. |
| How many replications? | Independent trained models for this contrast | One. No between-fit confidence interval. |

If onset is 53, lengths 53, 54, 55 and 56 receive 0, 1, 2 and 3 intervals. The early M1 proxy for conditional recovery was the fraction of exposed trials reaching the cap. This proxy cannot prove the robot returned to its previous trajectory. Report unconditional results, conditional rates, eligibility and matched controls. When no trial qualifies, leave the estimate undefined.

Consider two episodes with lengths 10 and 90, reach means 0.1 and 0.3 m, and tracking RMSEs 0.1 and 0.3 m/s. Episode-mean reach is 0.20 m and tick-weighted reach 0.28 m. Mean episode RMSE is 0.20 m/s and pooled RMSE is √0.082 ≈ 0.286 m/s. The common 25-tick window retains only the second episode. No single reduction removes selection on survival.

## 7. Hand load and interpretation

See the [M5 hand-load protocol](../experiments/m5-hand-loads.md) for the implemented intervention and eligibility checks.

A constant −147 N vertical force corresponds roughly to the weight of 15 kg under 9.81 m/s². For an illustrative world lever arm (0.24, −0.225, −0.10) m, the equivalent moment at the chosen centre is (33.075, 35.28, 0) N m. The actual lever arm would be the current hand position minus that centre in the same world frame. Do not substitute the commanded target. Applying a force at the centre alone loses the moment. Applying it at the site and adding the same moment again would double count.

Tick 150 begins at 3.00 s. Length 150 contains intervals 0…149, so the episode never sees the load. Pair loaded and unloaded starts and retain earlier failures. A static force cannot test a carried object’s inertia, grip, motor heating or physical control reliability.


## Research anchors

- [Schulman et al., Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) motivates the ratio-based surrogate and repeated minibatch optimization.
- [Ross, Gordon and Bagnell, 2011](https://proceedings.mlr.press/v15/ross11a.html) motivates labels on states induced by the learner.
- [Kumar et al., Rapid Motor Adaptation](https://arxiv.org/abs/2107.04034) motivates adaptation to latent dynamics. The controller and thresholds here belong to the StrideCheck experiment.

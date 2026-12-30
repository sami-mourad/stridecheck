# StrideCheck from first principles

## Milestone 1 · Which conclusion does a measurement support?

**Worked observation.** A teacher with 128 training transitions and a small exported student were frozen. All 162 trials reached the one-second cap. None reached the five-second cap. The first failure happened on the 102nd transition. Changing the observation window changed the endpoint without changing the policy.

Study this chapter alongside [the original mechanics and objective](formulation.md) and [the runnable protocol](milestone-1.md). The experiment concerns an original simulation model. It provides no evidence of physical transfer.

### 1. Trace one command from policy to motion

The free base uses 3 position coordinates and a 4-component unit quaternion for orientation. It has 3 translational and 3 rotational velocities. Add 17 hinge positions and velocities to get 24 generalized positions and 23 velocities. A quaternion has one unit-length constraint, which accounts for the difference.

The public input contains $3+3+3+3+17+17+17=63$ numbers. The teacher also sees friction, mass factor, two gain factors, two external-force components, delay and height. That makes eight privileged values. The student's deployed input is one history of 16 public frames. Inspect the interface in [world.py](../src/stridecheck/world.py) and [student.py](../src/stridecheck/student.py). Logging a hidden variable into an input tensor would change the information available to the controller.

Let $u_k$ be the issued offset in $[-1,1]^{17}$. The queue emits $\tilde u_k=u_{k-d}$ with zero initialization for negative indices. Command zero selects the reference pose. The PD feedback law still acts when a joint is displaced or moving.

$$q^*=q_{\mathrm{rest}} + 0.38\tilde u_k,\quad c_i=\operatorname{clip}\!\left(\frac{g_p K_{p,i}(q_i^*-q_i)-g_d K_{d,i}\dot q_i}{L_i},-1,1\right),\quad\tau_i=L_i c_i.$$

The controller holds the target for ten substeps and recalculates the normalized motor control at each one. The motor gear supplies the final factor $L_i$. For example, a 0.1 rad error at a 100 N·m/rad proportional gain and unit scale with zero velocity requests 10 N·m before clipping. Multiplying by gear twice would alter the dynamics.

| Quantity | Why it has this value | What would falsify the implementation |
|---|---|---|
| 2 ms, 10 substeps | Chosen integrator interval and hold count in [body.py](../src/stridecheck/body.py). Their product gives 20 ms per control step, hence 500 Hz feedback and 50 Hz decisions. | Native time after one step differs from 0.020 s. |
| 0, 1, 2 delay ticks | Perturbations corresponding to 0, 20 and 40 ms. At delay two, command zero first acts on substep index 20. | An applied action appears one tick early or a prior episode leaks into the queue. |
| 0.38 rad | Existing policy-to-target excursion. A design choice, about 21.8 degrees. | A unit action implies a different target displacement before feedback. |
| 0.075 × KP | Existing derivative-gain rule. The numerical ratio has units of time. No critical-damping claim follows without inertia. | Velocity has the wrong sign in the torque law. |
| 0.55 m, upright cosine 0.45 | Chosen fall criteria. A 0.45 cosine is about 63.3 degrees from vertical. The training time cap is 500 ticks. | A true fall bootstraps a new state value, or a surviving timeout loses its final physical value. |

### 2. Reconstruct the return before interpreting its curve

See the six signed components in [world._score](../src/stridecheck/world.py). The comparison must preserve the existing task.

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

### 4. What the two simulators agree on

[parity.py](../src/stridecheck/parity.py) uses one initialization drawn by the native world at seed 0. The mass, gains, explicit pose, velocities and other state are copied into MJX. The reference joint angles are restored, the root is raised by 5 cm, friction is fixed at 0.8, and pulse and delay are disabled. Reusing an integer seed across unrelated random-number libraries would not guarantee the same values.

$$u_{k,j}=0.15\sin(2\pi \cdot 1\,\mathrm{Hz}\cdot0.020\,\mathrm{s}\cdot k+\pi j/16).$$

The 1 Hz frequency and 0.15 normalized amplitude define a bounded diagnostic, with 17 distinct phases and five cycles over 250 ticks. The tape is open loop at the target level. Both paths retain PD feedback. The native loop continues after a fall without a policy reset so both traces have the same length. Contact means the first native control interval containing a contact at any of its ten integration steps.

- Before contact, require $\max_k\|q^\mathrm{CPU}_k-q^\mathrm{MJX}_k\|_2<10^{-4}$. This is a coordinate-space regression norm containing mixed units. It is specific to this representation and launch state. Equivalent antipodal quaternion signs can otherwise confound it.
- Define $\tau=\min\{k:|\Delta z_k|>0.05\text{ m}\}$, with zero-based interval indices. The supplied acceptance rule uses the absolute index $\tau\ge25$ (0.5 s). The trace also records the distance from contact. A missing pre-contact window or missing contact fails the protocol.
- With no crossing, report a right-censored lower bound of 250 intervals. In this run contact was at interval 5 and 245 intervals remained including that interval. A finite-trace threshold is not an estimate of a Lyapunov exponent.

The 5 cm elevation, 5 cm height tolerance and 5 cm drift floor serve three distinct purposes. None follows from the others. Replaying a learned policy in both engines would introduce different future actions after the first state mismatch. This test deliberately removes that source of amplification.

### 5. Account for learning and machine time

[teacher.py](../src/stridecheck/teacher.py) collects a tensor of shape (horizon, parallel environments, features). One fresh run of four environments for sixteen ticks and two updates generates 128 transitions, or 1,280 integration substeps. Four PPO epochs reuse those transitions. The elapsed training clock is a different quantity from accumulated simulated time.

$$\mathrm{warm\ rate}=\frac{B H}{\operatorname{median}\{t_i:\text{first update in this process is false}\}}.$$

Materializing device metrics blocks on the work they depend on. The first call can include tracing, compilation and execution. On a resumed process exclude its first update too. Only one warm sample exists in the M1 smoke. It cannot establish sustained throughput, predict a long job or compare GPU types. The checkpoint timer includes materialization, serialization and atomic write. The stage receipt includes wider process work. A sampled device-wide memory log and a JAX allocator high-water mark measure different things.

| Signal | First-principles interpretation | Caution |
|---|---|---|
| Gaussian entropy | Sum across 17 coordinates of $\log\sigma + \frac12\log(2\pi e)$. | This is the unsquashed distribution. The loss omits a constant whose gradient is zero. |
| Clip fraction | Share of probability ratios outside [0.8, 1.2]. | A ratio outside the band need not change the selected surrogate for both signs of advantage. |
| Approximate KL | Mean of $r-1-\log r$ using the stored pre-tanh sample. | The Jacobian cancels in the same-sample ratio. A large jump warrants investigation. |
| Explained variance | $1-\mathrm{Var}(y-V)/\mathrm{Var}(y)$, using pre-update values and GAE targets. | Null for a constant target. A negative value means the residual variance exceeds target variance. |
| Gradient norm | Global norm of the raw policy gradient before the existing 0.5 cap. | Repeated clipping is a diagnostic. The threshold is a training choice. |
| Observation drift | Per-channel means and standard deviations over both rollout axes. Record the maximum absolute change against the first available update. | Compare the underlying channel values before interpreting a maximum across different units. |

For the student, collection queries the teacher once on each visited state. The counters sit at the actual call sites. Round one adds 64 rows, round two adds 64 and trains on the accumulated 128. Each round uses two epochs and a maximum minibatch size of 128, giving $2\lceil64/128\rceil+2\lceil128/128\rceil=4$ optimizer steps. Sixteen holdout visits and labels are recorded separately. The final fit loss is the final epoch’s example-weighted action MSE plus half the latent MSE.

ONNX validation compares both outputs for up to 16 held-out histories. After 50 warm-up calls, 1,000 single-thread, batch-one CPU calls establish inference percentiles for the action output. These counts are benchmark choices. The protocol omits sensor handling, the queue and physics. The current model can export accurately and still predict the teacher less well than a zero predictor.

### 6. Identify who was exposed before counting recoveries

At zero-based onset $k$, the first affected transition ends with length $k+1$. For a three-tick pulse and episode length $L$, the number of observed pulse ticks is $\min(3,\max(0,L-k))$. A fall on the first affected transition counts as exposure. A timeout at length $k$ does not. Report both full and partial exposures.

The audit uses the observed onset per row. Pair with the same policy, reset, delay and friction without the pulse. Recovery here means survival to the declared horizon after exposure. It does not demonstrate a return to the pre-pulse pose or tracking error. The script also gives paired effects on duration and errors. Comparing different policies only among their respective survivors can select different populations.

The conditional estimate should accompany **all** assignments, exclusions, terminations, and time at risk. Falls per 100 ticks are an incidence rate. The first 25 ticks provide a common 0.5 s window. An episode shorter than that has a missing window and remains in the failure denominator. Full-episode averages and time-weighted estimates answer different questions. Neither removes selection by early termination.

Each training seed contributes one paired mean difference. The reported central contrast is their median. The analysis samples these differences with replacement 10,000 times using seed 42 and takes the 2.5th and 97.5th percentiles. With one seed the interval is undefined. Even three seeds give only $3^3=27$ ordered resamples before repetition. Inspect each seed and treat a future interval as exploratory.

## Closed-book review

Answer before opening the source. Identify the code path, unit, failure mode and test for each answer.

1. For delay two, give the first four applied commands and the exact substep at which the first issued offset acts.
2. Show how a zero command can produce nonzero torque. Where does gear enter?
3. Reconstruct the six-term reward and explain why adding the study’s survival bonus changes the task.
4. If the native body never touches the floor, why must a parity test fail even with tiny position error?
5. Calculate the warm rate for two two-update processes when their first calls each compile.
6. Predict how changing the buffer size alters optimizer steps while keeping teacher queries fixed.
7. Explain how every trial could finish the short audit and every trial fail the long audit.
8. Given a pulse at tick 53, classify lengths 53, 54, 55 and 56. Which are valid for a full-pulse comparison?
9. Why can export agreement coexist with poor imitation and poor task performance?
10. Which conclusions change when a single trained checkpoint is evaluated on 1,000 new resets?

Use the [16-question review and answer key](exam.md) for cross-milestone assessment. Revisit the [worked derivations](appendix.md) if an answer omits units, confuses rollout exposure with randomized assignment, or treats repeated conditions as independent training runs.

## Research anchors

- [Schulman et al., Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) motivates the ratio-based surrogate and repeated minibatch optimization.
- [Ross, Gordon and Bagnell, 2011](https://proceedings.mlr.press/v15/ross11a.html) motivates labels on states induced by the learner.
- [Kumar et al., Rapid Motor Adaptation](https://arxiv.org/abs/2107.04034) motivates adaptation to latent dynamics. The controller and thresholds here belong to the StrideCheck experiment.

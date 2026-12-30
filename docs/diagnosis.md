# Why a result can fail

[Guide](README.md) · [Definitions](definitions.md) · [Worked examples](appendix.md) · [Tests and scope](scope-and-exclusions.md)

A symptom suggests hypotheses. It does not identify a cause. First establish the exact model, condition, denominator and unit. Look for a check that could disprove the preferred explanation. If the signal was never recorded, mark the cause unresolved. Change one factor on development data and keep the original failure.

| ID | Candidate explanation | Starting symptom |
|---|---|---|
| [F01](#f01) | Static local optimum | High duration, weak reach or command response |
| [F02](#f02) | Heading drift | Good local speed with circles or lateral travel |
| [F03](#f03) | Inverted reach feature | Reach moves away under a seemingly good label |
| [F04](#f04) | Frame mismatch | Forward metric changes when rotating world axes |
| [F05](#f05) | Joint permutation or polarity | Asymmetric or backward gait under mirrored offsets |
| [F06](#f06) | Double gear or ineffective actuation | Tiny offsets clip immediately or barely move |
| [F07](#f07) | Torque saturation | Effort rises while tracking worsens |
| [F08](#f08) | Delay phase lag | Oscillations or falls concentrated at 40 ms |
| [F09](#f09) | Queue leakage | First command of an episode depends on the previous one |
| [F10](#f10) | History leakage | Spurious first-frame skill or irreproducible starts |
| [F11](#f11) | Insufficient excitation | Low latent error on average but heavy and light starts need different actions |
| [F12](#f12) | Privilege leakage | A supposedly blind model reacts to private inputs |
| [F13](#f13) | Weak teacher | Clone follows labels but all policies fail |
| [F14](#f14) | Covariate shift and compounding error | Low offline action MSE, early student falls |
| [F15](#f15) | Normalisation mismatch | Offline predictions agree but replay inputs look extreme |
| [F16](#f16) | Critic failure | High value loss or negative explained variance |
| [F17](#f17) | Trace contamination | Value spikes at reset or artificial collapse near time limits |
| [F18](#f18) | Exploration collapse | Raw entropy shrinks while progress stalls |
| [F19](#f19) | Oversized update | approx_kl, clip_fraction or grad_norm spikes |
| [F20](#f20) | Style shortcut | Total reward improves while the task stagnates |
| [F21](#f21) | Off-axis load response | Proposed falls just after tick 150 |
| [F22](#f22) | Mixed JAX runtimes | Import warning, plugin error or CPU fallback on a GPU host |
| [F23](#f23) | Memory pressure or OOM | Worker dies, allocations fail or speed degrades at larger B |
| [F24](#f24) | Cold compilation or retracing | First block or every new shape is slow |
| [F25](#f25) | Asynchronous timing | Implausibly high steps/s |
| [F26](#f26) | Host or I/O bottleneck | Low device utilisation and long wall time |
| [F27](#f27) | Contact solver divergence | GPU rollout and CPU evaluation disagree after contact |
| [F28](#f28) | Parity false reassurance | Parity passes but task behaviour differs |
| [F29](#f29) | Non-finite propagation | NaN, Inf or impossible aggregate |
| [F30](#f30) | Export discrepancy | PyTorch and ORT disagree |
| [F31](#f31) | Tail latency | Median is fast but long calls threaten the tick |
| [F32](#f32) | Checkpoint discontinuity | Resume repeats or skips work |
| [F33](#f33) | Artifact drift | Digest mismatch or wrong probe identity |
| [F34](#f34) | Incomplete grid | Unexpected means or too few conditions |
| [F35](#f35) | Unequal budgets | One student looks better after more training |
| [F36](#f36) | Informative censoring | Short failures appear unusually accurate |
| [F37](#f37) | Exposure bias | High reported recovery despite many untested episodes |
| [F38](#f38) | Pseudoreplication | Very narrow intervals from one checkpoint |
| [F39](#f39) | Selection leakage | Final performance improves after repeated review |
| [F40](#f40) | Misleading visual evidence | Video contradicts the reported worst pair |

## Model, mechanics and data

### F01

**Static local optimum**  
High duration, weak reach or command response

A posture earns enough task credit to discourage stepping. An incompetent teacher can also drift slowly before falling.

**Discriminating check**  
Compare local velocity, signed dx_m, command and first-window errors against neutral. Large aligned progress weakens this explanation.

**Response**  
Check reward decomposition and action authority before changing one weight. There is no survival coefficient to tune.

### F02

**Heading drift**  
Good local speed with circles or lateral travel

Local tracking does not constrain accumulated world yaw. A requested turn can also be correct.

**Discriminating check**  
Compare mean_heading_cos, dx_m, dy_m, yaw command and yaw_tracking. A matched requested turn weakens the fault claim.

**Response**  
Use a straight-command diagnostic and report travel. Declare any extra heading objective as a new task.

### F03

**Inverted reach feature**  
Reach moves away under a seemingly good label

Reversing the signed vector preserves its norm and scalar reward but changes actor input.

**Discriminating check**  
Hand displaced +x relative to target must produce negative x error at identity rotation. Check _sensors on both paths.

**Response**  
Restore target minus local hand and review checkpoint compatibility.

### F04

**Frame mismatch**  
Forward metric changes when rotating world axes

A world displacement or angular velocity may be compared to a pelvis command.

**Discriminating check**  
Rotate an identical local velocity with the pelvis. Rᵀv must be invariant. Check Gym COM versus native local x separately.

**Response**  
Align frame, sign and sampling instant before interpreting tracking.

### F05

**Joint permutation or polarity**  
Asymmetric or backward gait under mirrored offsets

A hard-coded index, side switch or wrong sagittal axis can actuate the wrong hinge.

**Discriminating check**  
Trace joint ID to actuator_trnid and apply a signed single-channel thought experiment. Correct local motion weakens this diagnosis.

**Response**  
Verify the compiled map and signs before tuning gait amplitude. Preserve separate axis and displacement checks.

### F06

**Double gear or ineffective actuation**  
Tiny offsets clip immediately or barely move

Passing physical torque into a normalised actuator or dividing twice changes gain.

**Discriminating check**  
For a small known error compute τ, c and Lc by hand. A correct map directs attention to gains or contact.

**Response**  
Use exactly one normalisation and one motor gear. Compare with the S1 calculation.

### F07

**Torque saturation**  
Effort rises while tracking worsens

A clamp limits corrective authority under large offsets, gain mismatch or loading.

**Discriminating check**  
Inspect per-joint requested and clipped control. Low aggregate effort cannot rule out one saturated ankle. Those traces are currently absent.

**Response**  
Collect a saturation fraction and change only one scale in development.

### F08

**Delay phase lag**  
Oscillations or falls concentrated at 40 ms

Stale corrections arrive after the state changes. A queue defect can add an unintended third tick.

**Discriminating check**  
With the same issued sequence d=2 must yield 0,0,u₀,u₁. Compare applied versus issued differences, action gap and fixed-command outcomes.

**Response**  
Prove FIFO timing and the actual training distribution before any delay ablation. M1 already samples delays.

### F09

**Queue leakage**  
First command of an episode depends on the previous one

Pending offsets survive reset or mutable arrays change after enqueue.

**Discriminating check**  
Vary the old last command only. First d applied vectors must stay zero even after mutating the submitted array.

**Response**  
Construct fresh queues with copied entries per reset and per environment.

### F10

**History leakage**  
Spurious first-frame skill or irreproducible starts

The student retained another episode or read future information.

**Discriminating check**  
Check H−1 zero rows, current frame last, copied windows and response to changing only future values.

**Response**  
Reset history on both boundaries. Keep label generation separate.

### F11

**Insufficient excitation**  
Low latent error on average but heavy and light starts need different actions

Initial observations can coincide despite different hidden parameters. History may carry little identifying information.

**Discriminating check**  
Match public histories and vary one hidden parameter. If labels differ before motion, deterministic imitation cannot exactly fit both.

**Response**  
Report ambiguity and compare an excited window with a one-frame control. More history alone proves nothing.

### F12

**Privilege leakage**  
A supposedly blind model reacts to private inputs

The critic, an input channel or normalisation still depends on side information.

**Discriminating check**  
Hold public features fixed, vary private values and inspect both heads. For ONNX inspect the single input and graph preprocessing.

**Response**  
Mask both blind branches consistently. Keep history and label paths separate.

### F13

**Weak teacher**  
Clone follows labels but all policies fail

Teacher actions may be close to zero, poorly trained or worse than neutral.

**Discriminating check**  
Compare holdout_zero_mse to learner MSE and probe deltas to feedback controls. Strong task skill weakens this explanation.

**Response**  
Resolve the teacher gate before crediting or blaming distillation.

### F14

**Covariate shift and compounding error**  
Low offline action MSE, early student falls

Small action errors alter future inputs and can compound off the demonstration distribution.

**Discriminating check**  
First check preprocessing and export. Compare teacher-visit and learner-visit errors using fixed weights, then budget-matched BC and aggregation.

**Response**  
Query on learner states and retain older labels. A difference with unmatched updates is ambiguous.

### F15

**Normalisation mismatch**  
Offline predictions agree but replay inputs look extreme

Observation scaling, ordering or clipping differs at inference.

**Discriminating check**  
Compare raw and transformed vectors on the same state. Gym has stored mean and scale. The biped logs moments without applying a running normaliser.

**Response**  
Restore the right task’s preprocessing and order. Check preprocessed inputs before fitting again.

### F16

**Critic failure**  
High value loss or negative explained variance

Targets may drift or the critic may predict poorly. Nearly constant targets destabilise the ratio.

**Discriminating check**  
Check target and residual variance, reward scale, resets and masks. A constant target makes the ratio undefined.

**Response**  
Fix target construction first. Revisit value weighting only in a controlled revision.

### F17

**Trace contamination**  
Value spikes at reset or artificial collapse near time limits

Bootstrapping a fall, dropping timeout value or carrying advantage through a reset corrupts returns.

**Discriminating check**  
Use V(post)=10, r=1, V=2. Fall δ=−1 and timeout δ=8.9. Neither accepts the next episode’s advantage.

**Response**  
Compute post value before reset. Use separate termination and trace-stop masks.

### F18

**Exploration collapse**  
Raw entropy shrinks while progress stalls

Gaussian variance can contract before a useful strategy emerges. Conversely tanh can saturate even at high raw entropy.

**Discriminating check**  
Compare log scales, raw means, issued spread, task components and clip fraction. Check action saturation separately.

**Response**  
Isolate initial scale or entropy weight only after verifying action bounds.

### F19

**Oversized update**  
approx_kl, clip_fraction or grad_norm spikes

Large effective steps can move policy mass sharply. Scaling changes and minibatch issues can look similar.

**Discriminating check**  
Align spikes with observation moments, reward components and update boundaries. A high norm alone may be clipped safely.

**Response**  
Inspect finite targets and permutations, then vary learning rate alone on development data.

### F20

**Style shortcut**  
Total reward improves while the task stagnates

The discriminator rewards a fixture-like pattern unrelated to walking.

**Discriminating check**  
Inspect total minus task and the prior digest. A zero difference with AMP disabled rules out style credit.

**Response**  
Compare equal-transition conditions and retain task-only primary metrics.

### F21

**Off-axis load response**  
Proposed falls just after tick 150

Pitch compensation, insufficient torque or an incorrect force application could cause the same timing.

**Discriminating check**  
Require actual exposure, compare an identical unloaded start and check force, r × F and pose. A pre-onset fall gives no load evidence.

**Response**  
Validate site wrench before changing training. Preserve pre-onset losses in the primary table.

## Systems, numerical and evidence failures

### F22

**Mixed JAX runtimes**  
Import warning, plugin error or CPU fallback on a GPU host

Kernel and worker may resolve incompatible JAX, jaxlib, CUDA plugin or PJRT packages.

**Discriminating check**  
Check the isolated interpreter’s versions and path, backend and synchronised operation. A preinstalled JAX alone is insufficient evidence.

**Response**  
Use the existing isolated setup and keep the original error log. GPU compatibility remains unverified here.

### F23

**Memory pressure or OOM**  
Worker dies, allocations fail or speed degrades at larger B

Compilation buffers, concurrent frameworks and retained rollout arrays can exhaust device memory.

**Discriminating check**  
Compare allocator peak with device-wide polls and stage processes. Missing peaks on CPU are expected. Check exit logs for preemption.

**Response**  
Separate workers, reduce one dimension and remeasure headroom. Record failed shapes.

### F24

**Cold compilation or retracing**  
First block or every new shape is slow

JIT compile cost recurs across processes, shapes or static settings.

**Discriminating check**  
Inspect cold_updates, shape changes, number of warm rows and checkpoint timing. Stable warm calls weaken a throughput regression claim.

**Response**  
Fix shapes per profile and separate setup, cold, steady and save costs.

### F25

**Asynchronous timing**  
Implausibly high steps/s

Timing dispatch alone can omit device computation.

**Discriminating check**  
Verify host materialisation or block_until_ready inside the measurement. Check B × H, elapsed units and scope.

**Response**  
Time synchronised work. Keep epochs and physics substeps out of the transition numerator.

### F26

**Host or I/O bottleneck**  
Low device utilisation and long wall time

Python loops, transfers, frequent saves, rendering or storage stalls can dominate.

**Discriminating check**  
Compare command seconds with update_seconds, checkpoint_seconds, thread timings and GPU samples. Low utilisation alone is inconclusive.

**Response**  
Move plots to offline analysis and isolate I/O before resizing the model.

### F27

**Contact solver divergence**  
GPU rollout and CPU evaluation disagree after contact

Contact constraints can amplify small precision or solver differences. Closed-loop decisions amplify them further.

**Discriminating check**  
Look at first_contact_tick, pre_contact_max, height trace and tau_div on the same action tape. Early disagreement calls for start and model checks first.

**Response**  
Match compiled inertias, cone, precision settings and feedback. Test a broader tape set before claiming agreement.

### F28

**Parity false reassurance**  
Parity passes but task behaviour differs

A single height threshold ignores lateral drift, pose and policy sensitivity.

**Discriminating check**  
Compare coordinate errors, first-contact timing and matched task endpoints. Check censored sentinel and initial quaternion sign.

**Response**  
Keep tape, export, observation and policy checks distinct.

### F29

**Non-finite propagation**  
NaN, Inf or impossible aggregate

Bad inputs, unstable dynamics, extreme gradients or invalid division can contaminate later statistics.

**Discriminating check**  
Find first non-finite state, score, prediction or serialized field. Distinguish explicit null from non-finite.

**Response**  
Stop at the boundary, retain failing case and record missing coverage. Never silently drop or replace by zero.

### F30

**Export discrepancy**  
PyTorch and ORT disagree

Shape, dtype, temporal order, operator semantics or model mode differs.

**Discriminating check**  
Use identical float32 windows, compare action and latent elementwise. If both pass, inspect closed-loop inputs and policy quality.

**Response**  
Correct export contract first. Keep a failing history for comparison.

### F31

**Tail latency**  
Median is fast but long calls threaten the tick

OS scheduling, threads or a cold session inflate tails. Input assembly and actuation may dominate elsewhere.

**Discriminating check**  
Compare p50/p95/p99 with live actor, observation and step timing. These are different samples.

**Response**  
Measure the end-to-end path separately. Avoid adding percentiles or claiming hard real-time execution.

### F32

**Checkpoint discontinuity**  
Resume repeats or skips work

Wrong target semantics, partial writes or missing RNG, optimiser, world or prior state break continuation.

**Discriminating check**  
Compare saved update and history, config, fixed-input actions and budget to uninterrupted execution. File bytes can differ through timing.

**Response**  
Keep final and temporary checkpoints distinct. Restore a verified compatible save and reject mismatched config.

### F33

**Artifact drift**  
Digest mismatch or wrong probe identity

Overwriting a checkpoint or mixing run directories can attach measurements to other weights.

**Discriminating check**  
Check manifest membership, probe checksum and frozen student ID. A valid hash for the wrong design is still the wrong comparison.

**Response**  
Preserve originals and isolate each fit. Quarantine mismatches and check source independently.

### F34

**Incomplete grid**  
Unexpected means or too few conditions

Missing a policy, duplicate reset or dropping a whole axis changes weights.

**Discriminating check**  
Compare exact planned Cartesian keys to actual keys. A complete product of observed levels can still miss an entire intended level.

**Response**  
Reject gaps and duplicates. Keep an explicit failure ledger.

### F35

**Unequal budgets**  
One student looks better after more training

Equal epochs or similar query totals can hide unequal gradient updates.

**Discriminating check**  
Compare all three counters and aggregate_rows per round, including partial minibatches. Check teacher identity.

**Response**  
Use an exact allocation and explicit update count before attributing gains.

### F36

**Informative censoring**  
Short failures appear unusually accurate

Hard later states are missing for actors that fall early.

**Discriminating check**  
Compare first_25 metrics and early_window_n, tick-weighted and episode-weighted outcomes, survival and signed changes.

**Response**  
Report all endings and a predeclared common window with its eligible denominator.

### F37

**Exposure bias**  
High reported recovery despite many untested episodes

Counting assignment as exposure, or excluding failures after assignment, changes the estimand.

**Discriminating check**  
Reconcile assigned = pre_push_dropped + exposed. Split timeouts and falls, then partial and full pulses.

**Response**  
Publish unconditional outcomes alongside the exposed subset and matched controls.

### F38

**Pseudoreplication**  
Very narrow intervals from one checkpoint

Repeated starts, cells or controllers share the same fitted model.

**Discriminating check**  
Count independent fits and unique weights. More episode rows do not create training seeds.

**Response**  
Bootstrap paired fit-level differences. Suppress a one-fit interval.

### F39

**Selection leakage**  
Final performance improves after repeated review

Choosing a checkpoint or changing a threshold on the final resets consumes the holdout.

**Discriminating check**  
Check timestamped selection criteria, seed registry and history of viewed outcomes.

**Response**  
Relabel inspected cases development data. Freeze before independent final evaluation.

### F40

**Misleading visual evidence**  
Video contradicts the reported worst pair

A fixed nominal camera recipe may replay another delay, pulse or seed. Finished clips hold the last frame.

**Discriminating check**  
Compare exact condition tuple, checkpoint IDs, termination tick and video metadata to the row. Current video fixes 0.8 and 20 ms.

**Response**  
Label illustrative media explicitly. A future counterexample renderer must accept the full condition.

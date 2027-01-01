# StrideCheck definitions

[Documentation](../README.md) / [Reference](README.md)

This glossary and CSV describe the original measurement snapshot. The status “proposed” refers to that edition. For implemented later comparisons use the [current runbooks](../README.md), [M3 accountability](../experiments/m3-access.md), [phase policy](../experiments/m2-phase.md) and [delay model](../experiments/m2-delay.md).

[Guide](../README.md) · [Layer relationships](README.md) · [Fault index](diagnosis.md) · [Field map](fields.csv) · [Study coverage](../../notebooks/README.md)

Use search for a field, symbol or synonym. D numbers identify definitions in this edition. F numbers identify competing explanations and tests. For a raw file, find its path in the CSV first. Read the aggregation before interpreting its units. Section 11 contains proposed and excluded design vocabulary. The other sections describe the current and historical systems, including definitions of derived quantities.

**Snapshot coverage** covers 336 term entries and 40 diagnostic entries. The field map assigns all 1,018 distinct file and normalised path combinations found in 55 saved JSON or CSV files to definitions. This is coverage of supplied records, including historical variants. It cannot establish that no concept or failure mode is missing.

| Layer | Source of meaning |
|---|---|
| [01 · Body and control](#01-body-and-control) | body.py · xml / world.py · _rot, _torque, CPUWorld |
| [02 · Task and information](#02-task-and-information) | world.py · _draw, _observe, _force, _score |
| [03 · Reward and episode records](#03-reward-and-episode-records) | world.py · _score / experiment.py · episode / cli.py · summary |
| [04 · Teacher and optimisation](#04-teacher-and-optimisation) | teacher.py · ActorCritic, _gae, _kernel, _fit_policy, _diagnostics |
| [05 · Style prior and reference](#05-style-prior-and-reference) | teacher.py · MotionScore, _reference, _fit_motion / world.py · features |
| [06 · Distillation and export](#06-distillation-and-export) | student.py · History, _network, _collect, fit, _export |
| [07 · Compute and provenance](#07-compute-and-provenance) | teacher.py · train, _timings / cli.py · main, verify / scripts · gpu_preflight |
| [08 · Parity and invariants](#08-parity-and-invariants) | parity.py · replay, divergence / tests · test_physics, test_m1_workflow |
| [09 · Pairing and inference](#09-pairing-and-inference) | analysis.py · paired_grid, _outcomes, _contrast, _recovery, analyze |
| [10 · Gym reference](#10-gym-reference) | control.py · train, rollout / policy.py · distill |
| [11 · Proposed comparisons and boundaries](#11-proposed-comparisons-and-boundaries) | Study designs only · see architecture and scope |
| [12 · Artifacts and decision rules](#12-artifacts-and-decision-rules) | cli.py · main / scripts · run_m1, check_smoke, analyze_audit |

## How to read a field

The map uses `[]` for array elements, `{seed}` for training-seed keys, `{horizon}` for the two caps under `audits`, `{file}` and `{package}` for dynamic names. `N` in a filename means the recorded update or cap. A dot inside a GPU column is literal. Paths are relative to the named artifact. An empty or null node is recorded at that node. Some earlier records omit newer fields. Preserve missing values. They do not count as zero.

The provenance tags represent the curated repository examples (Repo), verified local CPU pack (M1), supplied historical GPU archive including Gym (T4) and prior CPU archive including Gym (CPU). The same bytes can appear more than once. Counts describe files, never independent experiments. Logs, model internals and images are outside this field census. The setup worker can additionally produce `gpu.json` with `versions`, `python`, `device` and `backend`. Video command output adds `video` (relative file), `frames` (encoded frame count), reset, friction and delay. A BC comparison can add matched budgets, both groups’ outcome summaries and aggregation minus BC. These are producer contracts even if absent from this sample.

| Location | Interpretation rule |
|---|---|
| `teacher.json → metrics[].reward_*` | Strip the first prefix and look up the signed per-tick term. The value is averaged over rollout transitions. |
| `episodes.json → [].decomposed_rewards.*` | Sum that contribution over a whole episode. In `summary.json` and `probe_N.json → means[]` average these sums over resets. |
| `summary.json → [].conditions[]` | Group by push, policy, friction and delay. Means for scalar outcomes, fractions for flags, counts for endings, eligible means for the 25-tick window. |
| `audit_N.json → runs[].contrasts.*` | Within a fit subtract the named reference on each matched start and average. A positive termination difference means more falls. |
| `bootstrap.nominal.*` | Median of the paired seed changes with a fit-level interval only where defined. The enclosing metric supplies units. |
| `probe_N.json → steps` versus `episodes[].steps` | Header is completed training volume. Episode field is evaluated duration. Horizon is a cap in the probe and a rollout length in the teacher config. |
| `student_metrics.json → rounds[].teacher_queries` | Cumulative through a round. The separate evaluation budget must never be added to a training comparison. |
| `baseline.json → batch_size` | Gym optimisation minibatch. In the teacher telemetry the same spelling counts parallel environment slots. |

## 01 Body and control

body.py · xml / world.py · _rot, _torque, CPUWorld

| ID | Term or field | Unit or type | Definition |
|---|---|---|---|
| D001 | **MJCF** | model | MuJoCo XML for this synthetic articulated body. Compiling it assigns joint, actuator, body and site indices. Changing the tree can silently change ordering. |
| D002 | **MuJoCo / MJX** | engines | Native physics used for replay and the JAX implementation used for vectorised rollouts. MJX may execute on CPU. Check backend separately. |
| D003 | **plant** | system | The simulated mechanics receiving actuator effort and external forces. The controller closes the loop through observations. |
| D004 | **State** | record | q, v, hand, last, cmd, target, params, tick. Native replay additionally carries the queue, last applied offset and boundary state. |
| D005 | **free base / floating pelvis** | 6 DoF | Three translations and three rotations. No motor acts directly on these coordinates. Floor reaction and internal motion matter. |
| D006 | **DoF / hinge** | coordinate | An independent motion direction. A hinge supplies one rotation about its declared local axis with a limited angular range. |
| D007 | **q / qpos / nq** | 24 values | Pelvis xyz in m, orientation quaternion wxyz, then 17 hinge angles in radians. q[2] is height. |
| D008 | **v / qvel / nv** | 23 rates | Base linear velocity in world m/s, angular components in rad/s and 17 hinge rates in rad/s. A unit quaternion has only three independent rates. |
| D009 | **N(q)** | kinematics | Maps generalised velocities to coordinate derivatives. q dot = N(q)v. Differencing four quaternion entries does not yield three angular rates. |
| D010 | **Q / quaternion** | unit 4-vector | Rotation representation with norm 1. Q and −Q encode the same orientation. Raw coordinate parity can react to sign changes. |
| D011 | **R / rotation matrix** | 3 × 3 | Maps pelvis vectors to world coordinates. R transpose maps back. R[2,2] is the upward alignment of the pelvis. |
| D012 | **M, h, S, Jc, λ** | dynamics | M is inertia, h collects velocity and gravity terms, S selects hinges, Jc maps velocity to contact motion and λ is contact force. See the force balance in the appendix. |
| D013 | **actuator_trnid / nu** | 17 motors | Column zero gives driven joint IDs 1…17. Motor index j addresses q[7+j] and v[6+j]. Look up joint names, motors are unnamed. |
| D014 | **joint range / limit** | rad | Hinge travel constrained by the model. The desired position may lie outside this interval. A torque clamp is a separate bound. |
| D015 | **contact / ncon** | count | Active contact records at sampling time. Two spheres per foot can contact the plane. Sampled contact alone cannot measure ground reaction or slip. |
| D016 | **armature / damping** | kg m², N m s/rad | Added hinge inertia 0.06 and passive damping 1.4. Both affect response alongside active feedback. |
| D017 | **solver / integrator** | settings | Newton constraint solver with five iterations and five line-search iterations, pyramidal friction cone, Euler integration, warm start disabled. |
| D018 | **DT / physics substep** | 0.002 s | One integration and feedback update at 500 Hz. |
| D019 | **REPEAT / control tick** | 10 substeps | One new offset every 0.020 s at 50 Hz. Zero-based tick k starts at physics substep 10k. |
| D020 | **u / action / issued** | 17 offsets | Normalised policy outputs in [−1,1]. Each specifies a position offset in units of 0.38 rad. s.last stores the last issued vector. |
| D021 | **FIFO / applied** | 17 offsets | First in, first out. Pop the oldest entry after appending the issued vector. Prefill exactly d zeros per episode. Native replay exposes applied separately. |
| D022 | **delay** | ticks | Action transport lag d. At d=2, u₀ first enters PD at tick 2, substep 20. Gym uses its own clock. |
| D023 | **delay_ms** | ms | Native d × 20. A condition label independent of ONNX timing. |
| D024 | **REST / q₀** | 17 rad | Reference angles. Neutral has bent elbows and small hip, knee and ankle offsets. Joint order and values are in the appendix. |
| D025 | **q_des / desired posture** | rad | REST + 0.38 × applied. One offset is held for ten integrations while torque changes. |
| D026 | **KP / KD** | N m/rad, N m s/rad | Proportional position gain and derivative velocity gain. KD = 0.075 s × KP elementwise. See motor table. |
| D027 | **g_p / g_d** | factors | Independent episode multipliers for active stiffness and damping, each uniform in [0.85,1.15). They modify actual control. |
| D028 | **LIMITS / L / gear** | N m at c=1 | Each hinge’s motor scale. Divide desired torque by L, clip the resulting control and let the simulator apply gear once. |
| D029 | **PD / τ** | N m | Spring and damping feedback. Requested torque is g_p KP(q_des − q_joint) − g_d KD v_joint. Motor torque is L × c. |
| D030 | **c / ctrl / saturation** | normalised | Applied motor control clipped to [−1,1] after dividing requested torque by L. Saturation destroys additional command authority. |
| D031 | **neutral / zero offset** | controller | All 17 offsets zero. Feedback still resists postural error. Gym zero is a different intervention. |
| D032 | **phase lag** | rad | A pure d-tick delay shifts a sinusoid of frequency f by −2π f d × 0.020. A full controller includes further dynamics. |

[Back to index](#stridecheck-definitions)

## 02 Task and information

world.py · _draw, _observe, _force, _score

| ID | Term or field | Unit or type | Definition |
|---|---|---|---|
| D033 | **domain randomisation** | distribution | Draw reset properties to vary dynamics and tasks. Native conditions override friction, delay and pulse scale. A drawn variable must actually influence the transition. |
| D034 | **params / p** | 8 slots | Friction, chest multiplier, proportional and damping gains, two pulse components, onset and delay. Different from the eight numbers shown to the teacher. |
| D035 | **friction** | coefficient | Tangential sliding parameter μ. Teacher draws 0.55 + 0.65U with U uniform on [0,1). Native evaluation overrides all geoms. Gym summary null means unswept. |
| D036 | **chest_mass_factor** | factor | Multiplies the 11 kg chest capsule by 0.8, 1 or 1.2. Head, limbs and base retain their own masses. |
| D037 | **command** | 3 components | cmd = requested local forward and lateral velocity in m/s and yaw rate in rad/s. Episode constant. Manifest command is an argument vector. |
| D038 | **target / TARGET** | 3 m | Pelvis-relative point [0.24, −0.225, −0.10] plus independent ±0.05 m jitter per axis. Its world position moves with the pelvis. |
| D039 | **hand / right_hand** | 3 m | World position of the named right forearm site. A point with no grasp constraint. |
| D040 | **reach_error / e_h** | m | Norm of the vector target − Rᵀ(hand − pelvis). The observation retains the signed vector. The score uses its squared norm. |
| D041 | **velocity / tracking_error** | m/s | velocity is the first component of Rᵀv_world. tracking_error is the norm of the first two local components minus commanded planar velocity. |
| D042 | **yaw rate / e_ω** | rad/s | The task subtracts cmd[2] from v[5]. This local angular component need not equal the derivative of world yaw under tilt. |
| D043 | **upright / R33** | cosine | R[2,2] in [−1,1]. Measures tilt relative to world up and determines one fall boundary. |
| D044 | **heading_cos / cos ψ** | cosine | Cosine of atan2(R[1,0],R[0,0]) relative to world +x. Heading, translation direction and respecting a turn command are distinct. |
| D045 | **o / obs / public_features** | 63 values | Policy-visible spin, gravity direction, command, reach vector, joint offsets, rates and previous issued action. public_features records the width. |
| D046 | **projected gravity** | 3 ratios | −R[2,:] = Rᵀ[0,0,−1]. Unit down vector. Yaw about gravity leaves this cue unchanged. |
| D047 | **privileged / priv / e** | 8 values | μ, chest multiplier, g_p, g_d, current Fx/65, current Fy/65, d in ticks and height in metres. Onset and future forces are hidden. |
| D048 | **pulse_xy_newtons** | 2 N | Horizontal pelvis force components after scaling. Base draws each in [−65,65). The vector norm can exceed 65 N. |
| D049 | **push_scale** | factor | Multiplier on the two pulse components. Zero disables force, one applies the original draw. Replay accepts values in [0,3]. |
| D050 | **pulse_start_tick** | tick index | Scheduled floor(20 + 60U), 20…79. Retained even for a disabled pulse. |
| D051 | **push_tick** | tick index | First enabled pulse interval. −1 when disabled. Treat this as a schedule, then check actual exposure. |
| D052 | **pulse_ticks_observed** | 0…3 ticks | Enabled count min(3,max(0,steps − onset)). Zero if disabled. A fall at the end of the first affected interval still counts. |
| D053 | **impulse** | N s | Force integrated over time. Full constant pulse contributes F × 0.060 s, up to 3.9 N s per axis at scale one. |

[Back to index](#stridecheck-definitions)

## 03 Reward and episode records

world.py · _score / experiment.py · episode / cli.py · summary

| ID | Term or field | Unit or type | Definition |
|---|---|---|---|
| D054 | **policy** | identifier | Actor driving this episode. Native names are neutral, teacher and student. Gym uses zero, ppo and student (clone). |
| D055 | **seed** | integer | Reset identifier on an episode. Model or data RNG seed in a training report. Bootstrap seed controls resampling alone. Use the path to disambiguate. |
| D056 | **steps** | ticks or transitions | Episode length L counts completed commands including the last. In teacher and probe headers it counts completed training transitions. In cell summaries it is a mean. |
| D057 | **horizon** | ticks | Replay cap H in an episode or probe. Teacher config uses rollout length per environment per update, independent of the MJX episode cap of 500. |
| D058 | **terminated** | flag | Fall after integration if height <0.55 m or upright <0.45. Takes precedence over timeout in the biped. In summaries this is a fraction. |
| D059 | **truncated** | flag | Native cap reached without falling. Preserve the last physical value for bootstrap. Summary is the timeout fraction. |
| D060 | **survived_horizon** | flag | Native truncated and not terminated. In summaries the fraction reaching the cap upright. A capped observation gives only a lower bound on lifetime. |
| D061 | **return** | reward | Undiscounted sum over completed ticks. Biped replay includes the six task terms only. Gym sums its own environment rewards. |
| D062 | **decomposed_rewards** | six signed sums | Episode sums of each contribution. Their sum must reproduce return. Cell summaries average episode sums. |
| D063 | **cmd_vel_tracking** | reward/tick | +1.5 exp(−planar error² / 0.25). Local velocity matching can coexist with poor world progress. |
| D064 | **yaw_tracking** | reward/tick | +0.75 exp(−yaw-rate error² / 0.25). Rewards matching rotation rate. |
| D065 | **reach_reward** | reward/tick | +1.25 exp(−reach_error² / 0.10). A larger error reduces credit. |
| D066 | **action_rate** | reward/tick | −0.10 mean over joints of squared change in issued action from the previous issue, initialised at zero. |
| D067 | **ctrl_effort** | reward/tick | −0.08 times mean squared normalised control across motors and substeps. |
| D068 | **upright_cost** | reward/tick | −0.5(1 − R33). Zero when upright. No separate survival bonus or contact penalty in this score. |
| D069 | **effort** | normalised² | Mean c² over hinges and substeps, then ticks for an episode. No velocity factor, so it cannot estimate mechanical work or battery use. |
| D070 | **mean_reach_error** | m | Arithmetic tick mean of reach_error. In teacher telemetry it averages rollout transitions. Easily biased by unequal duration. |
| D071 | **mean_x_velocity** | m/s | Biped mean local forward speed. Gym averages its reported x_velocity. Integrate the latter for signed Gym displacement. |
| D072 | **tracking_rmse** | m/s | Square root of mean squared planar error norm over ticks. Group outcome averages episode RMSEs. No yaw term. |
| D073 | **mean_heading_cos** | cosine | Mean of the per-tick heading cosines. Near zero can be sideways or cancellation. Inspect trajectory and requested yaw. |
| D074 | **dx_m** | m | Final minus initial world pelvis x. Positive is forward along the initial world axis. |
| D075 | **dy_m** | m | Signed world pelvis y displacement. Read alongside the lateral command. |
| D076 | **lateral_drift_ratio** | ratio | abs(dy_m)/max(abs(dx_m),0.05 m). The denominator floor bounds numerical sensitivity at very small x travel. |
| D077 | **issued_delta / mean_issued_delta** | L2 | Euclidean change of issued offsets per tick then episode mean. Initial vector is zero. |
| D078 | **applied_delta / mean_action_jerk** | L2 | Change of queued offsets reaching PD per tick then episode mean. This proxy measures a first difference, with no time division. |
| D079 | **action_gap / mean_action_gap** | L2 | Norm of current issued minus applied vector then episode mean. Should vanish at zero delay. |
| D080 | **in_contact / contact_fraction** | fraction | Indicator that native ncon > 0 at the sampled post-step, then tick mean. No estimate of force or number of supporting feet. |
| D081 | **first_25_reach_m** | m | Mean distance over exactly the first 25 ticks (0.5 s). Null below 25. Aggregation uses eligible episodes only. |
| D082 | **first_25_tracking_rmse** | m/s | Planar RMSE over the same 25 ticks, null when too short. The interval can overlap an early pulse. |
| D083 | **early_window_n** | episodes | Number supplying a complete 25-tick window. Report losses to this denominator. |

[Back to index](#stridecheck-definitions)

## 04 Teacher and optimisation

teacher.py · ActorCritic, _gae, _kernel, _fit_policy, _diagnostics

| ID | Term or field | Unit or type | Definition |
|---|---|---|---|
| D084 | **MDP / POMDP** | model | A Markov state suffices to predict the next-state distribution given action. A partially observed controller sees a projection which can merge states needing different actions. |
| D085 | **policy π / rollout** | mapping and sequence | π maps information to an action distribution or decision. A rollout records successive transitions generated under it. |
| D086 | **reward / discounted return** | objective | r is immediate credit. The training value estimates expected sum of γᵏ times future rewards from k=0. Episode return in replay uses no discount. |
| D087 | **teacher / privileged PPO** | policy | Learns through environment rewards. Actor uses public observations plus an encoded side channel. Critic receives public observations and raw privileged inputs. |
| D088 | **encoder / latent z** | 16 values | Teacher maps eight private values via 32 ELU units and 16 tanh outputs. A learned code can expand dimensionality and need not identify physics uniquely. |
| D089 | **actor / μθ** | 17 means | Two 128-wide ELU layers on 63+16 values, small orthogonal output scale 0.01. Deterministic label = tanh(mean). |
| D090 | **critic / V** | reward | Two separate 128-wide ELU layers on 63+8 inputs predict scalar continuation value. Used for learning. |
| D091 | **log_sd / tanh Gaussian** | 17 log scales | Raw standard deviation exp(log_sd), initial log_sd −0.7 clipped to [−4,0.5]. Gaussian sample passed through tanh for training. |
| D092 | **logp / likelihood ratio ρ** | ratio | exp(new minus old log density) at the same raw action. Common transformation Jacobian cancels. This compares policy updates. |
| D093 | **γ / discount** | 0.99 | Weight of one more tick of continuation. Geometric weight reaches 1/e near 100 ticks. A learning choice independent of the episode cap. |
| D094 | **TD residual δ** | reward | Temporal difference r + γ(1−T)V(post) − V(current). T is true termination. Evaluate before resetting. |
| D095 | **GAE / λ** | 0.95 | Generalised advantage estimate A = δ + γλ(1−D)A_next. D is termination or truncation. The last rollout carry starts at zero. |
| D096 | **advantage / target** | reward | Advantage estimates excess return over the critic. Value target uses unnormalised A + V. Actor uses centred A divided by std + 1e−8. |
| D097 | **PPO / clipping** | objective | Proximal policy optimisation limits sampled improvement via the smaller of ρA and clipped-ρ A. It gives no hard KL bound. |
| D098 | **policy_loss** | loss | Negative mean clipped surrogate, averaged over optimisation minibatches. Its sign alone cannot establish task improvement. |
| D099 | **value_loss** | reward² | Mean half-squared critic error against target. Enters loss with another factor 0.5. |
| D100 | **entropy** | nats | Sum of Gaussian differential entropies across 17 raw dimensions averaged over minibatches. The objective subtracts 0.001 × sum(log_sd). |
| D101 | **approx_kl** | nats | Sample mean ρ − 1 − log ρ. Approximate old-to-new policy divergence. Interpret with clipping and task progress. |
| D102 | **clip_fraction** | fraction | Share of sampled ratios strictly below 0.8 or above 1.2, averaged over minibatches. Distinct from motor clipping. |
| D103 | **grad_norm** | L2 | Mean global policy/critic parameter gradient norm before the optimiser clips at 0.5. Compare with losses and update size. |
| D104 | **target_variance / residual_variance** | reward² | Internal rollout variances of value target and target minus old value. Consumed by explained_variance. |
| D105 | **explained_variance** | ratio | 1 − Var(target − V)/Var(target). Null for a constant target. Negative means residual variation exceeds target variation. |
| D106 | **obs_mean** | 63 mixed | Per-channel public observation mean over current batch and rollout axes before resets for each transition. No normalisation implied. |
| D107 | **obs_std** | 63 mixed | Per-channel population standard deviation over the same axes. A constant feature can legitimately have zero spread. |
| D108 | **obs_mean_max_abs_drift** | mixed | Largest absolute channel mean change relative to the earliest row with observations. Identify the channel before interpreting units. |
| D109 | **obs_std_max_abs_drift** | mixed | Largest absolute channel spread change from that same reference. Does not by itself diagnose distribution shift. |
| D110 | **task_reward_per_step** | reward/tick | Mean of summed six task contributions over rollout transitions. Compare across prior settings. |
| D111 | **total_reward_per_step** | reward/tick | Mean task plus enabled style bonus. Equals task reward with prior disabled. |
| D112 | **mean_velocity** | m/s | Mean pelvis-local x velocity across rollout transitions. A signed average can hide backtracking. |
| D113 | **terminations** | events/update | Number of true falls across rollout slots. A slot may reset and fall again during one rollout. |
| D114 | **truncations** | events/update | Number of non-fall episode time limits in this rollout. Reaching a rollout boundary alone adds none. |
| D115 | **Adam / AdamW** | optimisers | Adaptive moment updates. Teacher uses Adam at 3e−4 with epsilon 1e−5 after clipping. Student uses decoupled weight decay AdamW at 1e−3 and clips gradients at 1. |
| D116 | **epoch / minibatch** | work | One pass over available rows and one optimisation subset. Teacher runs four shuffled passes. Student uses chunks of up to 128 including a remainder. |

[Back to index](#stridecheck-definitions)

## 05 Style prior and reference

teacher.py · MotionScore, _reference, _fit_motion / world.py · features

| ID | Term or field | Unit or type | Definition |
|---|---|---|---|
| D117 | **amp** | flag | Enable an adversarial motion prior. Unrelated to mixed precision. Optional diagnostic outside the main no-prior comparison. |
| D118 | **prior** | label | Identifies disabled, synthetic or external reference mode. Report alongside task metrics. |
| D119 | **prior_sha256** | digest | SHA-256 of processed reference bytes when enabled. Null otherwise. Does not certify motion quality or usage rights. |
| D120 | **motion features / transitions** | 2 × 41 | Adjacent states each contain height, three local linear and three angular components, 17 offsets and 17 rates. Flatten to 82. Never bridge resets. |
| D121 | **synthetic oscillator** | fixture | 512 phase pairs at 1 Hz separated by 20 ms. Includes nominal 0.6 m/s and opposite leg oscillations. No human trajectories. |
| D122 | **discriminator / LSGAN** | score | Least-squares classifier D on transition pairs, two 128-wide ELU hidden layers. Targets +1 for reference and −1 for generated. |
| D123 | **R1 / discriminator_loss** | loss | Half the sum of reference and generated mean squared score errors plus 2.5 times mean squared input-gradient norm on reference. Only recorded when enabled. |
| D124 | **style_reward** | reward/tick | 0.15 max(0,1 − 0.25(D−1)²). Bounded between 0 and 0.15. Infer the mean from total minus task. |

[Back to index](#stridecheck-definitions)

## 06 Distillation and export

student.py · History, _network, _collect, fit, _export

| ID | Term or field | Unit or type | Definition |
|---|---|---|---|
| D125 | **distillation / imitation** | learning | Supervised matching of teacher action and representation on labelled states. The student receives only public history at inference. |
| D126 | **BC / behaviour cloning** | variant | Imitate a fixed demonstrator on demonstrator visits. One collection round in the biped. Gym has a separate cloning implementation. |
| D127 | **DAgger / dataset aggregation** | variant | Collect on learner visits, query the teacher on the very same states, append labels and refit the growing dataset. Here round one is teacher-driven. |
| D128 | **d^π / occupancy** | distribution | State visitation induced by a policy and environment over time. Its dependence on earlier actions creates feedback in imitation. |
| D129 | **covariate shift** | mechanism | Learner visits differ from demonstration inputs. Low loss on one distribution can coexist with poor error correction elsewhere. |
| D130 | **aliasing / identifiability** | inference | Two hidden worlds can generate indistinguishable histories. Identification needs excitation that distinguishes their effects. Privileged supervision cannot create missing evidence. |
| D131 | **history_len** | 16 frames | Rolling public input, oldest first, left-zero-padded after reset. Covers 16 sampled ticks, with 300 ms between first and last timestamps. |
| D132 | **TCN / temporal convolution** | encoder | Two valid Conv1d layers, width 4, stride 2, 64 channels, ELU. Length 16 → 7 → 2. Flatten 128 features to 16 latent estimates. |
| D133 | **latent estimate / z_hat** | 16 values | Student linear output supervised against z. Action head concatenates current 63-vector and estimate, two 128 ELU layers then 17 tanh outputs. |
| D134 | **arch_contract** | record | Saved history length, public feature count and training delay support. Does not by itself specify all learned weights or training settings. |
| D135 | **train_delays** | ticks | Existing collector draws 0, 1 or 2 uniformly per episode for every round and held-out collection. The teacher sees actual delay. |
| D136 | **student** | filename or actor | student.onnx in native fit and student.npz in Gym. As a policy label, the learner acting in closed loop. |
| D137 | **visiting_policy** | label | Actor that advances the world in the given round. Teacher supplies labels even on student visits. |
| D138 | **episodes_started** | episodes | Resets begun in that collection round. The last can be cut short by the label budget. |
| D139 | **aggregate_rows** | labels | Cumulative examples through the current round. Reused rows count towards training passes only. |
| D140 | **epochs_per_round** | passes | Number of shuffled epochs on each cumulative dataset, including older rows. |
| D141 | **MSE / RMSE** | squared / original | Mean squared difference and its square root. Specify axes. Action MSE averages over examples and 17 coordinates. |
| D142 | **train_action_mse** | normalised² | Sample-weighted mean of minibatch action MSEs during the last epoch of a round, as weights change. |
| D143 | **train_latent_mse** | latent² | Corresponding final-epoch loss across 16 latent coordinates against the teacher code. |
| D144 | **fit_loss** | loss | train_action_mse + 0.5 × train_latent_mse. Top level repeats the last round. Cannot be interpreted as action error alone. |
| D145 | **holdout_rows** | rows | New student-visit rows from a separate RNG stream. min(512,max(16,floor(samples/4))). No training updates. |
| D146 | **holdout_action_mse / heldout_action_mse** | normalised² | Mean squared prediction error against teacher labels on the held-out student visits. Both spellings are saved for compatibility. |
| D147 | **holdout_zero_mse** | normalised² | Mean squared teacher action over those same examples. Error of a zero-offset predictor. Useful when the teacher barely moves. |
| D148 | **ONNX / ORT** | export | Open Neural Network Exchange model executed by ONNX Runtime. Opset 17, float history [1,16,63] to action [1,17] and latent [1,16]. |
| D149 | **max_abs_export_error / onnx_max_abs_diff** | absolute | Largest PyTorch versus ORT discrepancy over both outputs on the first 16 held-out histories. Elementwise atol and rtol are each 2e−5. |
| D150 | **onnx_cpu_batch1_ms** | ms | Single-thread CPU action call percentiles for one fixed feed after 50 warmups. Excludes history assembly, scheduling outside the call and physics. |
| D151 | **onnx_calls** | calls | 1,000 timed action calls. No warmups in the sample. |
| D152 | **p50 / onnx_p50_ms** | ms | Median timed call. Typical inference time on this host. |
| D153 | **p95 / onnx_p95_ms** | ms | 95th percentile of the same call distribution. Roughly one call in twenty lies above. |
| D154 | **p99 / onnx_p99_ms** | ms | 99th percentile. The upper tail can include host scheduling. No whole-loop deadline guarantee. |

[Back to index](#stridecheck-definitions)

## 07 Compute and provenance

teacher.py · train, _timings / cli.py · main, verify / scripts · gpu_preflight

| ID | Term or field | Unit or type | Definition |
|---|---|---|---|
| D155 | **JAX / jaxlib / XLA** | execution | Array and transformation API, compiled runtime and compiler. jit specialises a program to input shapes, dtypes and static options. New shapes can compile again. |
| D156 | **vmap / scan** | execution | Vectorise a function over environment slots and carry state over sequential steps. Parallel slots share policy weights. |
| D157 | **Flax / Optax / PyTorch** | libraries | Teacher module and parameter state, functional optimisers and student tensor/autograd framework respectively. |
| D158 | **PRNG / RNG** | state | Pseudo-random generator. Key splitting and independent streams separate actions, resets and holdout. Equal integer seeds across libraries need not yield the same draws. |
| D159 | **backend** | label | Selected JAX execution platform. Require gpu in the isolated hosted worker before attributing measurements to a GPU. |
| D160 | **device** | label | Hardware kind reported by the backend or model device in Gym. Account hardware name alone cannot verify placement. |
| D161 | **CUDA / plugin / PJRT** | runtime | GPU compute stack, device support package and execution interface. Hosted worker expects one matching CUDA 12 JAX family at 0.6.2. |
| D162 | **batch / batch_size** | slots | Number B of parallel teacher environments. Gym batch_size instead means optimisation minibatch. Student inference batch equals one. |
| D163 | **updates** | blocks | Cumulative completed teacher rollout and optimisation blocks. Resume targets the new total. |
| D164 | **update** | index | One-based block number in the teacher metrics list. |
| D165 | **transitions_per_update** | transitions | B × rollout horizon. Includes transitions ending in a reset. Optimiser epochs add no environment steps. |
| D166 | **budgets** | record | Three counters scoped to a stage. Null receipts lack a stage budget. Never interpret missing accounting as zero. |
| D167 | **env_steps** | transitions | Completed environment advances in this stage. Teacher B × horizon × updates. Student counts fresh collection steps and keeps evaluation separate. |
| D168 | **teacher_queries** | calls | Teacher labels requested for student supervision. One call yields action and latent. Excludes teacher RL rollouts and label reuse. |
| D169 | **student_grad_steps** | updates | Actual optimiser step calls for the student. Round logs are cumulative. Do not sum cumulative rows. |
| D170 | **evaluation_budgets** | record | Separate counts for held-out collection. These labels and transitions are excluded from the training budget. |
| D171 | **first_update_this_process** | flag | True on the first timed block of each invocation, including resume. Treat as cold even if a compilation cache helps. |
| D172 | **update_seconds** | s | Elapsed teacher update through fetching metrics to host. Can include compilation. Checkpoint I/O is timed separately. |
| D173 | **control_steps_per_second** | transitions/s | B × horizon divided by that update’s elapsed seconds. Includes cold overhead when flagged. |
| D174 | **update_1_wall_s** | s | Elapsed time of the first recorded update. A mixture of tracing, compilation and execution. |
| D175 | **cold_updates** | indices | One-based update numbers flagged as first in their process. |
| D176 | **steady_state_updates** | blocks | Count explicitly marked warm. Missing cold flags are excluded. One observation gives no variability estimate. |
| D177 | **steady_state_median_update_s** | s | Median over warm update durations. Null without qualifying updates. |
| D178 | **steady_state_steps_per_sec / SPS** | transitions/s | B × horizon divided by warm median duration. Omits setup, checkpointing and probes. |
| D179 | **checkpoint_seconds** | s | Per-update serialization and atomic write duration. Zero for no save in current rows. Null if elapsed time was unavailable. |
| D180 | **checkpoint_save_ms** | ms | Sum of available checkpoint durations ×1,000. Missing durations contribute nothing to this aggregate. |
| D181 | **gpu_peak_bytes** | bytes | First JAX GPU allocator’s peak bytes in use when sampled. Null on CPU or unsupported runtime. |
| D182 | **peak_gpu_memory_mib** | MiB | Maximum available allocator peak divided by 2²⁰. Distinguish from device-wide nvidia-smi memory. |
| D183 | **gpu_memory_scope** | label | Description of allocator and device used for peak telemetry. |
| D184 | **timestamp** | device sample | Wall-clock label on a GPU poll. Align with stage log. A short spike may fall between polls. |
| D185 | **index** | device ordinal | GPU index in the monitoring process. Check visibility remapping. |
| D186 | **name** | device label | GPU model name returned by nvidia-smi. |
| D187 | **memory.used [MiB]** | MiB | Device-wide occupied memory at poll time including other processes and runtime reservations. |
| D188 | **memory.total [MiB]** | MiB | Reported device memory capacity. Subtract used for approximate headroom at sample time. |
| D189 | **utilization.gpu [%]** | percent | Device busy fraction reported for a sampling interval. A low value alone cannot locate the bottleneck. |
| D190 | **setup_ms** | ms/episode | CPUWorld construction, history setup and episode bookkeeping before the loop. |
| D191 | **observation_ms_per_tick** | ms/tick | Mean time to construct observations and append history. |
| D192 | **actor_ms_per_tick** | ms/tick | Mean actor dispatch and inference per live tick, including any cold costs on that episode. |
| D193 | **env_step_ms_per_tick** | ms/tick | Mean native environment step including feedback, physics and score. Excludes actor and rendering. |
| D194 | **command argv** | arguments | CLI stage, destination and options preserved in manifest history in order. |
| D195 | **seconds** | s | CLI stage elapsed at receipt creation, including internal work before writing the manifest. |
| D196 | **manifest / history** | receipt | Ordered invocation records plus current artifact digests. Each record scopes command, budget, versions and module hashes. |
| D197 | **sha256 / digest** | hex | Hash of file bytes. verify checks listed basenames. This detects changed bytes relative to a trusted receipt. It cannot authenticate the author. |
| D198 | **source** | digest map | Hashes of package Python files recorded at invocation. Scripts, notebooks and full dependencies require separate provenance. |
| D199 | **git_sha** | revision | Git HEAD when discoverable, null for extracted sources. Does not prove a clean working tree. |
| D200 | **versions** | mapping | Reported interpreter, platform and installed package versions available to that process. Missing package entry gives no version evidence. |
| D201 | **platform** | label | Host operating system and runtime description accompanying archived results. |
| D202 | **python** | version | Interpreter version of the reporting process. |
| D203 | **schema** | version | Teacher configuration format version. Loader expects schema 1. Recheck fields across archive revisions. |
| D204 | **checkpoint** | digest | SHA-256 identifier of evaluated teacher bytes in probe or analysis reports. Null if the analysis lacked weights. |
| D205 | **resume / atomic save** | protocol | Restore policy, optimizer, world, RNG, history and optional discriminator. Replace a temporary file after writing. Last saved block sets recoverable work. |
| D206 | **profiling_note** | annotation | Historical caveat about missing timing coverage. Carry into interpretation. |
| D207 | **manifest_verified** | flag | Analysis found a manifest and verified tracked hashes and required entries. Absence leaves historical results unverified. |
| D208 | **verified_against_weights** | flag | Probe digest was compared to actual available checkpoint bytes. A JSON ID alone is insufficient. |

[Back to index](#stridecheck-definitions)

## 08 Parity and invariants

parity.py · replay, divergence / tests · test_physics, test_m1_workflow

| ID | Term or field | Unit or type | Definition |
|---|---|---|---|
| D209 | **open loop / action tape** | intervention | Feed identical policy offsets to each engine without a policy reacting to state. Inner PD still feeds back. The tape continues past falls. |
| D210 | **closed loop** | intervention | Recompute each decision from new observations. Solver discrepancy and controller response interact. |
| D211 | **ticks** | intervals | 250 recorded post-control states in the parity diagnostic. |
| D212 | **dt_seconds** | s/tick | Control period on the relevant body. Parity uses 0.020 s, archived Gym 0.015 s. |
| D213 | **qpos_error** | mixed L2 | Per-tick norm of native minus MJX qpos. Combines m, quaternion and rad. This norm mixes units. |
| D214 | **height_error_m** | m | Signed native pelvis z minus MJX z per tick. |
| D215 | **max_height_error_m** | m | Maximum absolute height difference across the tape. |
| D216 | **first_contact_tick** | index | Earliest interval with native contact during any substep, indexed from zero. Both free and contact phases are required. |
| D217 | **pre_contact_max** | mixed L2 | Maximum qpos_error strictly before first native contact. |
| D218 | **position_limit** | mixed L2 | Strict upper bound 1e−4 for the preceding maximum. |
| D219 | **height_limit_m** | m | Absolute height divergence threshold 0.05. Equality does not cross it. |
| D220 | **tau_div / τ_div** | index | First zero-based interval with abs(height_error_m) > 0.05. Sentinel N when no crossing is observed in N intervals. |
| D221 | **censored** | flag | Tape ended before a threshold violation was observed. Also distinguish episode time censoring in task analysis. |
| D222 | **ticks_from_contact** | ticks | tau_div minus first_contact_tick. A lower bound when censored. Negative is possible for early divergence. |
| D223 | **minimum_ticks** | index | Earliest acceptable divergence index 25, measured from tape start. |
| D224 | **passed** | flag | pre_contact_max < position_limit and tau_div ≥ minimum_ticks on valid finite traces. Applies to this tape and these devices. |

[Back to index](#stridecheck-definitions)

## 09 Pairing and inference

analysis.py · paired_grid, _outcomes, _contrast, _recovery, analyze

| ID | Term or field | Unit or type | Definition |
|---|---|---|---|
| D225 | **training_seed / train_seed** | replicate | Independent teacher training identity. Reusing a checkpoint on new starts does not increase this sample size. |
| D226 | **reset_seed** | start | Episode initialisation within a fitted model. Repeated across policies and interventions to enable pairing. |
| D227 | **probe / development** | design | Fixed nominal neutral and teacher comparison before selecting a checkpoint. A probed seed is development data. |
| D228 | **nominal** | condition | Friction 0.8, 0 ms delay and push scale zero. Separate from a mean over all cells. |
| D229 | **paired grid / cell** | design | One outcome per policy at each reset × friction × delay × pulse scale. Match initial conditions. Check the entire planned axis list as well as the observed Cartesian product. |
| D230 | **evaluation_horizon** | ticks | Common episode cap in a report, recorded as a singleton list. Historical 0 denotes unknown when the receipt cannot restore it. |
| D231 | **n** | count | Episode count for one group or matched reset count for a probe. Always read the grouping. |
| D232 | **episodes** | count or rows | Number of reset outcomes in a summary. A probe also carries a list named episodes with raw records. |
| D233 | **endings** | events | Sum of terminated flags within a CLI summary cell. Excludes timeout-only endings. |
| D234 | **falls** | events | Number of terminated episodes in an analysis subgroup. |
| D235 | **survival_rate** | fraction | 1 − falls/n for valid native outcomes. The probability being estimated depends on the specified cap. |
| D236 | **mean_steps** | ticks | Arithmetic mean of completed lengths across episodes in the group. |
| D237 | **median_steps** | ticks | Middle ordered episode length, averaging the middle two for even counts. |
| D238 | **falls_per_100_ticks** | events/100 ticks | 100 × falls divided by total observed ticks. An exposure-normalised incidence rate. |
| D239 | **mean_return** | reward | Unweighted mean of episode return. Longer episodes can accumulate more positive credit. |
| D240 | **reward_per_tick** | reward/tick | Sum of returns divided by sum of observed ticks. Longer episodes contribute more. |
| D241 | **reach_m** | m | Unweighted mean of episode mean reach errors. Includes short episodes. |
| D242 | **tick_weighted_reach_m** | m | Sum of each mean reach times length divided by total length. |
| D243 | **pooled_tracking_rmse** | m/s | Square root of length-weighted mean of squared episode RMSEs. |
| D244 | **contrast / Δ** | metric units | Mean of signed first-minus-second differences across matched reset pairs within one fit. Termination flags give a risk difference. Improvement depends on the metric. |
| D245 | **sensitivity / minus_nominal** | paired change | Unpushed friction-delay cell minus same actor and reset at nominal. A multi-axis change cannot isolate either axis alone. |
| D246 | **assigned** | episodes | All pulse-enabled trials in the group including episodes ending before exposure. |
| D247 | **pre_push_dropped** | episodes | Assigned trials with length ≤ onset. Excluded only from conditional recovery. Can be timeouts or falls. |
| D248 | **exposed / push_exposed** | episodes | Enabled trials with steps > onset. CLI push_exposed counts rows with pulse_ticks_observed > 0. |
| D249 | **fully_exposed** | episodes | Enabled length at least onset + 3. This counts all force intervals even if the last ends in a fall. |
| D250 | **horizon_survivors** | episodes | Exposed rows with timeout. Conditional rate = survivors/exposed if exposed > 0. Report assigned losses separately. |
| D251 | **paired_controls** | pairs | Exposed trials with corresponding unpushed controls. Missing controls cannot support a causal contrast. |
| D252 | **push_minus_no_push** | paired change | Difference for the same policy and matched starts with and without force among exposed pairs. Report the eligibility count. |
| D253 | **push_ticks** | tick indices | Sorted unique enabled scheduled onsets in a summary. Scheduling alone gives no exposure count. |
| D254 | **round_comparison** | optional record | Same-teacher nominal aggregate versus one-round BC. Null when no comparator supplied. Inspect budgets before drawing conclusions. |
| D255 | **matched_training_budgets** | flag | Both teacher_queries and student_grad_steps must exist and match in the two fits. Also check collection volume and all other design choices. |
| D256 | **bootstrap / resamples** | draws | Resample whole fitted-seed deltas with replacement 10,000 times using RNG 42 and compute the median each time. |
| D257 | **unit** | label | Unit resampled in the bootstrap, here training seed. |
| D258 | **per_training_seed** | mapping | One mean paired delta per independent fitted seed for one nominal contrast and metric. |
| D259 | **median** | metric units | Median over per-training-seed mean paired changes. No pooling all the episodes. |
| D260 | **ci95** | metric units | 2.5th and 97.5th percentiles of bootstrap medians. Null with one fit. Very few fits give coarse exploratory uncertainty. |
| D261 | **worst_nominal_pair / delta_ticks** | ticks | Minimum student minus teacher duration over nominal train/reset pairs. A positive minimum still favours the student in duration. |
| D262 | **minimal_results** | text | Generated summary of nominal design, deltas, failures and counterexample. Add a specific limitation and next intervention before publication. |

[Back to index](#stridecheck-definitions)

## 10 Gym reference

control.py · train, rollout / policy.py · distill

| ID | Term or field | Unit or type | Definition |
|---|---|---|---|
| D263 | **env_id** | identifier | Gymnasium task Humanoid-v5. Its actions, body and clock differ from the custom biped. |
| D264 | **algorithm** | name | Baseline learning method, Stable-Baselines3 PPO. Distinct training code and observation space. |
| D265 | **model** | filename | Saved Gym policy archive for deterministic evaluation. |
| D266 | **n_envs** | slots | Number of synchronous Gym environments providing PPO data. |
| D267 | **n_steps** | ticks per slot | Gym rollout per environment per update. Multiply by n_envs for full collection size. |
| D268 | **requested_steps** | transitions | Requested Gym learning budget before completing batches. |
| D269 | **actual_steps** | transitions | Gym policy’s reported completed transitions. May exceed requested budget when batches must finish. |
| D270 | **reason** | label | Gym ending source, terminated, time_limit from the environment or eval_limit from evaluation cutoff. Both limits count as truncation. |
| D271 | **samples** | labels | Gym demonstration rows. In biped CLI --samples is new rows per round. |
| D272 | **epochs** | passes | Gym clone passes over fixed examples. Archived clone uses five. |
| D273 | **holdout_seed** | RNG start | Initial Gym seed for the held-out demonstration stream. Later resets advance its RNG. The training stream begins at the preceding integer. |
| D274 | **holdout_samples** | rows | Gym action evaluation examples. One quarter of 1,024 gives 256. |
| D275 | **action_mse** | action² | Gym clone error against deterministic PPO on teacher visits, averaged across rows and action coordinates. |
| D276 | **zero_action_mse** | action² | Mean squared Gym demonstration action, the error of predicting all zeros. |

[Back to index](#stridecheck-definitions)

## 11 Proposed comparisons and boundaries

Study designs only · see architecture and scope

| ID | Term or field | Unit or type | Definition |
|---|---|---|---|
| D277 | **analytic CPG** | proposed controller | Central pattern generator producing phased joint offsets through the same PD loop. Verify joint names, axis signs, travel and forward movement before using it as a walking baseline. |
| D278 | **blind PPO** | proposed control | Remove privileged information from both actor and critic. Match optimisation and report capacity. Direct comparison with the privileged teacher tests access during RL. |
| D279 | **MLP / memoryless student** | proposed control | Multilayer perceptron seeing one current public vector. Match parameter budget where possible. Previous issued action is still in the observation. |
| D280 | **clean oracle / delay-aware DAgger** | proposed control | Vary executed delay support while holding the chosen teacher label rule fixed. A zeroed private delay input does not undo delayed dynamics. |
| D281 | **load / payload** | proposed N | Sustained world-frame downward force −147 N at the right hand beginning at zero-based tick 150. This proxy omits object inertia. |
| D282 | **wrench / moment arm** | N and N m | Resultant force and torque. At body centre the equivalent moment is (hand − centre) × force. Recompute as pose changes. |
| D283 | **load exposure / load recovery** | proposed counts | Enabled length >150 for exposure. Among exposed, report paired survival, posture and task change against matched unloaded cases. Keep early endings visible. |
| D284 | **torque saturation rate** | proposed fraction | Share of motor-substep pairs hitting control magnitude 1. Requires substep instrumentation. Episode effort cannot recover this count. |
| D285 | **contact_penalty / survival_reward** | absent | Candidate reward terms for adverse contact or remaining upright. Neither is present in the six-term task. No such log should be inferred. |
| D286 | **held-out / freeze** | design | Lock model, settings, thresholds, primary contrasts and failure handling before viewing untouched reset outcomes. Changing a choice makes those starts development data. |
| D287 | **ablation / confound** | design | An ablation varies a specified component. Any co-varying cause, such as extra labels, can also explain an observed effect. |
| D288 | **sim-to-sim / sim-to-real** | scope | Comparing simulated backends or drift conditions measures sensitivity in simulation. Physical validation needs independent hardware evidence. |
| D289 | **sensor bias / noise** | excluded | Persistent offset versus transient measurement error. Neither follows from an action FIFO. A future single-variable intervention could isolate one. |
| D290 | **LIPM / MPC** | excluded | Linear inverted pendulum model for simplified balancing and model predictive control by receding-horizon optimisation. Neither is the planned oscillator baseline. |
| D291 | **motion capture / retargeting** | excluded | Measured human movement and its mapping to another skeleton with constraints. File shape suffices for neither provenance nor biomechanical validity. |
| D292 | **exteroception / proprioception** | scope | External scene sensing versus the body’s internal motion signals. The public vector also uses goal and simulator-derived cues, with no camera pipeline. |
| D293 | **hardware-in-the-loop** | excluded | A physical component closes part of a test loop. Native replay with exported inference is entirely software. |

[Back to index](#stridecheck-definitions)

## 12 Artifacts and decision rules

cli.py · main / scripts · run_m1, check_smoke, analyze_audit

| ID | Term or field | Unit or type | Definition |
|---|---|---|---|
| D294 | **run / stage / invocation** | scope | A run is a collection of related evidence. A stage is one operation such as fitting or probing. Each invocation is one process call with specific arguments and a clock. |
| D295 | **CLI / entry point** | interface | The stridecheck command or python -m stridecheck selects baseline, teacher, probe, student, audit, video or verify. The stage determines what the output directory must contain. |
| D296 | **smoke test** | purpose | A small end-to-end exercise of data flow, numerical sanity and receipt generation. Short time limits can hide later failure. |
| D297 | **audit / sweep** | purpose | An evaluation of frozen actors over a declared Cartesian grid with one row per actor and start. Replaying an old model does not produce a new fitted model. |
| D298 | **parity** | purpose | Agreement under a specified input, output, tolerance and time horizon. Distinguish observation parity, backend dynamics, exported outputs and budget parity. |
| D299 | **replay / reproducibility** | purpose | Replay applies fixed weights or offsets again. Independent reproduction also requires the source version, software, seeds, configuration and matching inputs. |
| D300 | **seed schedule / split** | design | Names the independent training streams, development starts used during selection and untouched final starts. Reuse within a matched pair is intentional. |
| D301 | **checkpoint snapshot / msgpack** | state file | A binary serialisation of configuration, trainer parameters and optimiser slots, random key, integration state, history and optional discriminator. Load only trusted inputs. |
| D302 | **in_progress.msgpack / checkpoint.timing** | files | Nonfinal save at every tenth completed update. A digest-bound sidecar can restore elapsed write time on resume. The final save uses teacher.msgpack. |
| D303 | **probe_N.msgpack** | snapshot | Copy of the evaluated teacher bytes at update N. Identical weights can be reused for measurement, but cannot become an independent training seed. |
| D304 | **NPZ / student.npz** | archive | NumPy archive containing Gym clone weights, biases, observation mean and scale, action limit and schema metadata. The external prior uses a different NPZ with transitions. |
| D305 | **normalisation / standardisation** | transform | Gym clone subtracts its training mean and divides by training standard deviation floored at 1e−5. Its two tanh layers use 32 hidden units. Biped observation drift is descriptive. |
| D306 | **ELU / tanh** | activation | ELU returns x for positive inputs and exp(x)−1 otherwise at unit scale. Tanh squashes to (−1,1) and can attenuate gradients at large magnitude. |
| D307 | **KL divergence** | nats | Expected log-density ratio under a specified reference distribution. A finite minibatch proxy can disagree with the full-distribution quantity. |
| D308 | **atol / rtol** | thresholds | Absolute and relative error allowances. For a finite reference b require abs(a−b) ≤ atol + rtol × abs(b). Maximum absolute difference alone omits the relative allowance. |
| D309 | **float32 / float64** | precision | 32- and 64-bit floating point representations. The public CPU observation is cast to float32 even when native simulation state uses higher precision. |
| D310 | **finite / NaN / Inf / null** | validity | NaN and infinities are invalid numerical outcomes. Null represents a deliberately unavailable measurement. Absent means the producer may lack that field. |
| D311 | **median / percentile** | statistic | An ordered quantile. The sample median is p50. A percentile of inference times describes calls, while a percentile of bootstrap statistics describes an estimator. |
| D312 | **CI / uncertainty** | estimate | An interval from a declared sampling scheme. Here the nominal paired median uses a training-seed bootstrap. No uncertainty over new robot designs is estimated. |
| D313 | **estimand** | target | The specific quantity a comparison is intended to estimate, including population, event, horizon, conditioning, direction and unit. Write it before inspecting outcomes. |
| D314 | **conditioning / selection** | design | Restricting to eligible observations changes the population. Surviving to an intervention can depend on the policy, so report who was lost. |
| D315 | **right censoring** | boundary | Only a lower bound on time to an event is observed when the observation window ends first. Episode time caps and divergence tape ends are separate examples. |
| D316 | **negative control** | design | A condition that should remove an effect. A zero issue sequence is invariant to FIFO delay if the queue is properly reset. |
| D317 | **positive control** | design | A known signal that should appear, such as a nonzero tagged offset reaching PD at exactly its scheduled interval. |
| D318 | **counterexample** | case | Specific condition that challenges a claim. Preserve the rule used to choose it, the exact start, model IDs and matched reference. |
| D319 | **convergence / gate** | decision | A declared operational criterion for accepting a model or advancing a study. Reaching a transition count or an apparent plateau cannot establish it alone. |
| D320 | **on-policy / off-policy visits** | sampling | On-policy states arise under the acting policy. Examples collected by an older or different actor may have another visitation distribution. |
| D321 | **support / out-of-distribution** | design | Support is the set covered by a training distribution. A parameter value outside it is a deliberate extrapolation. An in-range value can still occur in an unfamiliar state. |
| D322 | **task delta / effect direction** | interpretation | More duration and usually less tracking or reach error favour the first policy. Report signs and units before combining evidence. A change in reward can hide a task regression. |
| D323 | **unconditional / conditional recovery** | estimands | An all-assigned success fraction includes early losses. Conditional survival divides exposed horizon survivors by exposed count. No exposure means no conditional estimate. |
| D324 | **VRAM / OOM / headroom** | memory | GPU-resident storage, failure to allocate requested memory and remaining capacity for fluctuations. A sampled device total minus use differs from a process allocator peak. |
| D325 | **throughput / latency** | time | Throughput measures completed work per interval. Latency measures elapsed time for an individual request. Vectorisation can improve throughput without reducing batch-one latency. |
| D326 | **synchronisation / host transfer** | execution | Waiting for accelerator work or fetching metrics materialises pending results. Without a synchronisation point, elapsed time can reflect only dispatch. |
| D327 | **CI workflow / Ruff / unittest** | checks | Continuous integration automates verification in a clean environment. Ruff checks source conventions. Unit tests check specified behaviour. CI here also abbreviates a statistical interval in other contexts. |
| D328 | **video / frames** | file and count | Comparison MP4 presents three policies side by side at 25 frames/s. Alternate ticks are sampled and short clips hold the last frame. Frame count cannot substitute for duration records. |
| D329 | **static plot / dashboard** | presentation | A PNG or SVG summarises a versioned snapshot. A live dashboard refreshes with incoming data. A figure needs its underlying run identity, denominator and axes in either form. |
| D330 | **artifact manifest coverage** | scope | Stage receipts hash selected current model, array, archive, video and JSON files. Unlisted logs, monitor CSV, notebook source and later plots are outside that check. |
| D331 | **student_budget / bc_budget** | comparison | Original training counters for the aggregated student and one-round clone. Compare actual labels, updates, collection volume and teacher snapshot. |
| D332 | **aggregation_minus_bc** | comparison | Mean nominal paired differences of aggregated student minus single-round clone, conditional on matching teacher identity and design. Check budget flag separately. |
| D333 | **ep_len / duration** | ticks | Alias for episode steps. Multiply by the correct body’s tick period to obtain simulated seconds. Not a measure of elapsed computation time. |
| D334 | **COM / centre of mass** | position | Mass-weighted body position. Gym x_velocity refers to interval COM movement. Native dx_m measures the pelvis origin. |
| D335 | **teacher_queries per second** | derived rate | Supervision calls divided by a declared collection time. Neither full-command seconds nor teacher training SPS is automatically a collection-only clock. |
| D336 | **simulation real-time factor** | derived ratio | Simulated seconds advanced divided by measured wall seconds. Aggregate vectorised rate times tick period counts parallel worlds, not one controller’s deadline. |

[Back to index](#stridecheck-definitions)

## Failure concepts

See the [full differential diagnosis](diagnosis.md). Each link names a possible explanation and the observation that would distinguish it.

- [F01 · Static local optimum](diagnosis.md#f01)
- [F02 · Heading drift](diagnosis.md#f02)
- [F03 · Inverted reach feature](diagnosis.md#f03)
- [F04 · Frame mismatch](diagnosis.md#f04)
- [F05 · Joint permutation or polarity](diagnosis.md#f05)
- [F06 · Double gear or ineffective actuation](diagnosis.md#f06)
- [F07 · Torque saturation](diagnosis.md#f07)
- [F08 · Delay phase lag](diagnosis.md#f08)
- [F09 · Queue leakage](diagnosis.md#f09)
- [F10 · History leakage](diagnosis.md#f10)
- [F11 · Insufficient excitation](diagnosis.md#f11)
- [F12 · Privilege leakage](diagnosis.md#f12)
- [F13 · Weak teacher](diagnosis.md#f13)
- [F14 · Covariate shift and compounding error](diagnosis.md#f14)
- [F15 · Normalisation mismatch](diagnosis.md#f15)
- [F16 · Critic failure](diagnosis.md#f16)
- [F17 · Trace contamination](diagnosis.md#f17)
- [F18 · Exploration collapse](diagnosis.md#f18)
- [F19 · Oversized update](diagnosis.md#f19)
- [F20 · Style shortcut](diagnosis.md#f20)
- [F21 · Off-axis load response](diagnosis.md#f21)
- [F22 · Mixed JAX runtimes](diagnosis.md#f22)
- [F23 · Memory pressure or OOM](diagnosis.md#f23)
- [F24 · Cold compilation or retracing](diagnosis.md#f24)
- [F25 · Asynchronous timing](diagnosis.md#f25)
- [F26 · Host or I/O bottleneck](diagnosis.md#f26)
- [F27 · Contact solver divergence](diagnosis.md#f27)
- [F28 · Parity false reassurance](diagnosis.md#f28)
- [F29 · Non-finite propagation](diagnosis.md#f29)
- [F30 · Export discrepancy](diagnosis.md#f30)
- [F31 · Tail latency](diagnosis.md#f31)
- [F32 · Checkpoint discontinuity](diagnosis.md#f32)
- [F33 · Artifact drift](diagnosis.md#f33)
- [F34 · Incomplete grid](diagnosis.md#f34)
- [F35 · Unequal budgets](diagnosis.md#f35)
- [F36 · Informative censoring](diagnosis.md#f36)
- [F37 · Exposure bias](diagnosis.md#f37)
- [F38 · Pseudoreplication](diagnosis.md#f38)
- [F39 · Selection leakage](diagnosis.md#f39)
- [F40 · Misleading visual evidence](diagnosis.md#f40)

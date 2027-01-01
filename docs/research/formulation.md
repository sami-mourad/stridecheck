# A biped that walks and reaches

[Documentation](../README.md) / [Research](README.md)

The equations below describe the original general-command teacher and student. For the fixed straight-motion objective see [phase PPO](../experiments/m2-phase.md), [delay-aware PPO](../experiments/m2-delay.md) and the [interface comparison](../engineering/README.md#three-control-paths).

## 1. The question

When a simulation-trained controller must infer physics from its own recent observations, how much of its balance and tracking ability survives a change in friction or action delay? A high imitation score can coexist with falling. We measure both.

The test object is an original, synthetic 17-hinge biped. It has no vendor body dimensions, embedded controller or corresponding physical robot. This is a whole-body **task** in simulation. A moving hand target does not amount to grasping or load-bearing manipulation.

## 2. From state to motor commands

The configuration is $q=(p,Q,q_j)$, comprising a pelvis position in $\mathbb R^3$, a unit quaternion and 17 hinge angles. Hence $n_q=24$. Generalised velocity $v$ has 23 components because orientation has only three local angular rates. The first six velocity coordinates are unactuated. Joints cover the torso (3), arms (3 each) and legs (4 each).

$$M(q)\dot v+h(q,v)=S^\top\tau+J_c(q)^\top\lambda+f_{\mathrm{ext}},\qquad \dot q=N(q)v.$$

Here $S$ selects actuated coordinates. Contact reactions $\lambda$ arise from MuJoCo's compliant contact solver. The benchmark keeps four spherical sole contacts against a plane and omits self-collisions. This limits both cost and physical fidelity. A pitched foot need not behave like a real shoe. The motor model has no electrical or thermal dynamics.

A normalised policy command $u_k$ selects $q^*=q_0+0.38u_k$ in radians. Hold that target for ten integration steps at 2 ms. At **each** step recompute

$$c_j=\mathrm{clip}([g_p K_{p,j}(q^*_j-q_j)-g_d K_{d,j}v_j]/L_j,-1,1),\qquad \tau_j=L_j c_j.$$

$L$ is both the per-hinge torque limit and the motor gear. This prevents accidental double multiplication by gear. Rate is 50 Hz for policy decisions and 500 Hz for feedback. A 500 Hz policy-inference claim would be wrong. At delay $d$ apply the command issued $d$ control steps ago. Before time zero use neutral commands. A queue of exactly $d$ zero vectors implements this rule.

The teaching simulator draws friction from 0.55–1.20, chest capsule mass factors from {0.8, 1, 1.2}, and independent PD gain factors from 0.85–1.15. A horizontal force in each axis drawn from ±65 N lasts three control steps starting at tick 20–79. This is a 60 ms pulse. Any episode ending first has no pulse exposure. A force setting alone is not evidence of successful recovery.

## 3. Information boundary

Let $R$ rotate pelvis coordinates to world coordinates. The public vector contains angular velocity (3), projected gravity (3), planar velocity and yaw commands (3), pelvis-frame hand error (3), hinge deviations (17), hinge speeds (17), and the previous issued command (17). Total **63**. The target is a pelvis-relative point, not a fixed point in the room. The named right-hand site is transformed by $R^\top(p_{hand}-p)$ so that walking does not pull the target out of reach.

Teacher-only input $e$ contains friction, mass factor, two gain factors, two currently applied force components divided by 65, delay in ticks and pelvis height. Eight numbers. At training time delay is zero. CPU replay at positive delay is a deliberate shift. A privileged teacher is a comparator, not an oracle for every shift.

Actor $a=\tanh(\mu(o,z)+\sigma\epsilon)$ with learned $z=f(e)\in\mathbb R^{16}$. The critic reads $(o,e)$. The student observes just the last 16 public frames, including the present frame, in chronological order, zero-padded at episode start. Its one-dimensional convolutions predict both the latent and action. Even perfect training cannot guarantee exact identification of a mass from an unexcited static history. The first step has particularly little information. An interface test checks the student graph has one input and the source code constructs it without privileged variables.

## 4. Objective and learning

With local planar velocity error $e_v$, yaw error $e_\omega$, hand error $e_h$, and $R_{33}$ the upright cosine, the reward per control interval is

$$1.5e^{-\|e_v\|^2/0.25}+0.75e^{-e_\omega^2/0.25}+1.25e^{-\|e_h\|^2/0.10}
-0.10\,\mathrm{mean}[(u_k-u_{k-1})^2]-0.08\,\mathrm{mean}[c^2]-0.5(1-R_{33}).$$

The effort term is dimensionless mean squared normalised torque over all motors and substeps. It is not energy in joules. Terminate below 0.55 m pelvis height or upright cosine below 0.45. The 500-step training cap truncates a surviving episode. The reward coefficients and thresholds define this experiment. They are tunable hypotheses.

Before reset, form $\delta_t=r_t+0.99(1-T_t)V(s_{t+1})-V(s_t)$. Then $A_t=\delta_t+0.99(0.95)(1-D_t)A_{t+1}$, where $T$ is true termination and $D$ is either boundary. A timeout bootstraps from the final physical state. Neither boundary propagates a trace from the next episode. For reward 1, next value 2 and current value zero, targets are 1 at termination and 2.98 at timeout. The test suite checks this explicitly.

[PPO](https://arxiv.org/abs/1707.06347) uses ratios at the stored pre-tanh sample. The change-of-variables determinant cancels in a ratio at the same sample. Four optimisation passes reuse the rollout. They do not multiply the count of unique steps. Minibatches are shuffled each pass. The fixed learning rate is separate from the measured approximate KL.

Optional [AMP-inspired](https://arxiv.org/abs/2104.02180) training uses a least-squares discriminator on adjacent 41-dimensional states, an R1 penalty on reference samples and a bounded style bonus of at most 0.15. The supplied oscillator is a diagnostic signal only. It is not human motion capture. For real comparisons supply a licensed, retargeted NPZ array named **transitions** of shape (N,2,41), with 20 ms spacing and the same coordinate convention. Features are height, local linear velocity, angular velocity, 17 hinge offsets and 17 rates. A discriminator may exploit trivial discrepancies between sources.

[DAgger](https://arxiv.org/abs/1011.0686) changes which states get labelled. First collect teacher visits, then query the teacher on states reached by the student and refit on the growing dataset. The loss is action MSE plus half latent MSE. This is [RMA-inspired](https://arxiv.org/abs/2107.04034) adaptation with a separately trained student. Imitation error measures agreement on visited states, not performance on all states. CPU replay uses native MuJoCo with the same geometry and objectives. It tests implementation transfer and distribution shift, never physical deployment.

## 5. Decision rule

Compare the neutral posture, teacher and exported student on exactly the same initial conditions per seed, delay, friction and pulse multiplier. Keep failures. Report time to termination, horizon survival, velocity error, reach error and effort. Short episodes can hide bad tracking. Inspect duration before interpreting tracking error, and repeat on a fixed early window for any substantive claim.

Treat each independent training seed as a unit. Reset seeds and friction cells within a trained model are repeated measures. Before examining held-out evaluation, specify a duration and a task-error tolerance. Retain a change only if it improves the declared outcome without an unacceptable degradation in the other. Publish per-seed differences and failure counts. Small pilots establish software operation only.

# What this experiment leaves out

[Documentation](../README.md) / [Research](README.md)

The [phase](../experiments/m2-phase.md) and [delay](../experiments/m2-delay.md) experiments change the observation and objective. Their full-state predictors are research controllers. Read [M3](../experiments/m3-access.md) before comparing them with a policy limited to public observations.

[Guide](../README.md) · [Architecture](../engineering/README.md) · [Diagnostic index](../reference/diagnosis.md)

StrideCheck studies what happens when a simulated controller must act with less information than its teacher. The evidence comes from a synthetic biped and a separate Gym reference. The useful claims are about these bodies, these policies, these operating conditions and their measured failure modes.

| Boundary | What is actually represented | Why the boundary matters and what would reopen it |
|---|---|---|
| Physical robot and commercial morphology | Original 17-hinge body with a free base | A real platform requires identified inertias, joint limits, sensors and independent hardware validation. No named vendor system is evaluated. |
| Electrical and thermal behaviour | Bounded geared torque, PD gains, passive damping and armature | Heating, current limits, battery sag, backlash and elasticity can reduce authority. Reopen with measured actuator curves. |
| Contact and terrain | Planar floor, four sole spheres total and a simplified friction cone | No self-collision, compliant toe-off, irregular terrain or calibrated shoe. Reopen with alternative geometry and contact validation. |
| Sensing | Simulated body motion, gravity direction, command and pelvis-relative site error | No camera, depth, LiDAR, terrain estimator or noisy IMU and encoder pipeline. The public vector still assumes derived task cues. |
| Manipulation and load | Hand point tracking. The development rehearsal adds a simulated hand wrench. | No human hand, object inertia, grasp, contact force closure or dropped-object dynamics. A downward force alone cannot demonstrate carrying. |
| Algorithms outside the core comparison | Neutral PD, fixed oscillator and a separate offline trajectory demonstration. | Whole-body MPC, inverse-kinematic footstep planning and LIPM introduce separate modelling and tuning decisions. They would answer different baseline questions. |
| Human motion and AMP | Optional synthetic diagnostic and an input contract for already prepared adjacent transitions | No human source, licensing evidence or retargeting pipeline is supplied. Keep stylistic credit separate from task progress. |
| Broad tuning | Fixed starting architectures and small staged probes | Variant-specific search introduces unequal development budgets. A new sweep needs a declared selection split and comparable search cost. |
| Hardware and cloud scale | Isolated worker path, single-device teacher and batch-one CPU student | No distributed training benchmark, device fleet, guaranteed GPU allocation, ROS integration, bus clock, RTOS or deadline guarantee. |
| Causal and statistical certainty | Paired simulated starts with one current M1 teacher | Repeated episodes cannot establish variation across trained models. Current runs cannot attribute a benefit to privilege, history, aggregation or delay training. |
| Safety and generalisation | Finite simulation settings and explicit failures | Simulation agreement alone cannot authorise physical deployment or establish reliability beyond the conditions tested. |

After the planned frozen study, a useful next controlled question would vary one persistent joint encoder offset while keeping observation noise unchanged. Distinguish this from adding stochastic noise, changing transport delay or altering the true posture.

## What the existing tests can tell a reader

This is a reading guide to the tests, without a new execution claim.

| Contract and test location | Positive control and negative case | Still outside the check |
|---|---|---|
| [Gym control](../../tests/test_control.py) | Centre-of-mass reporting, snapshot queue, ending flags, invalid actions, duplicate seeds, student schema and short training path | Correctness of a learned gait or a detailed failure trajectory |
| [Biped physics](../../tests/test_physics.py) | Gear/order, effective friction, exact FIFO, boundaries, shared observations, reward identity, action deltas, exposure, parity tape, manifest mutation and GAE | All contact modes, every device or real-world dynamics |
| [Teacher restart](../../tests/test_restart.py) | Recovered budget, fixed-input actions, incompatible settings and process-local cold timing on a substitute environment | Interrupted long real MJX training and remote storage behaviour |
| [Student](../../tests/test_student.py) | Causal history, labels on learner visits, reset, invalid action, export and grid shape | Task competence, causal gain from history or target-device deadlines |
| [Analysis](../../tests/test_analysis.py) | Training-seed deltas, same-checkpoint requirement, onset eligibility, bad pairs, nonfinite values and probe identity | Power with three seeds or a protocol axis missing entirely from recorded data |
| [Hosted workflow](../../tests/test_m1_workflow.py) | Package-family mismatch, absent plugin, clean notebook and explicit opt-in | A live GPU runtime, driver compatibility or sufficient memory |

## Evidence language

A pilot reports that a particular path executed. Agreement reports parity under named tolerances and inputs. A conditional outcome reports what happened to eligible trials. A causal comparison also needs matching budgets and a defensible intervention. Each claim should state the smallest unit it actually supports.

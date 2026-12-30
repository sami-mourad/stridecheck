# What changed from the proposed design

> **Historical proposal.** [Current study guide](../../README.md) · [Design archive](README.md). The statements below describe the planning snapshot.

| Proposed assumption | Consequence | Replacement |
|---|---|---|
| Unspecified third-party humanoid XML and a generic download URL | No repeatable asset or actuator map | Original in-package MJCF generator, dimensions and motor order checked at load |
| Last body ID is the hand | An arm, leg or foot can silently be selected | Named right-hand site |
| Random numbers appended as physics | The purported teacher may see irrelevant noise | Sampled parameters change the compiled mass model, friction, substep feedback and external force |
| Torque values assigned directly to arbitrary controls | Gear and actuator semantics change torques | Normalised motors with explicit per-hinge gears |
| A buffer with d+1 initial values | Wrong experimental delay | Exactly d initial neutral vectors tested at 0, 1 and 2 |
| The step computes new metadata but omits it from the returned state | Counters, action history and resets cannot advance consistently | Explicit post-state, final value before reset and separate boundary masks |
| Teacher-only rollouts called DAgger | Student errors never influence the training distribution | Later rounds run the student and query the teacher |
| CPU replay mostly fills observations with zeros | The comparison changes inputs and physics simultaneously | Shared public vector construction, same target, PD and reward |
| Synthetic joint oscillations called motion capture | A style reward may reinforce an artefact | Optional diagnostic prior, provenance and external reference support |
| 4,096 environments, 50M steps in 15–20 minutes and sub-1.5 ms inference | Targets misread as measured outcomes | Log actual steps, stage wall time and separate ONNX inference percentiles |
| Counting only time upright as return | A stationary pose can look successful | Report true task reward and track motion, reach and episode length separately |

4,096 × 24 × 200 = 19,660,800 environment steps. With that batch shape 509 complete updates are needed to exceed 50 million. At 15–20 minutes the claim requires roughly 41,667–55,556 steps/s end to end. Check throughput on the actual accelerator and model. Compile overhead, contact constraints and available device memory dominate small runs.

A single-agent policy with extra training information is an asymmetric actor–critic. There is no need to call it multi-agent centralised training. No robot hardware, company model, captured gait, true object manipulation or sim-to-real result is included.

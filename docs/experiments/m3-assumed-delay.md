# M3 · What happens when the walking controller assumes the wrong delay?

[Documentation](../README.md) / [Experiments](README.md)

[Walking study](m4-walking.md) · [Controller intervention](../../src/stridecheck/walking/information.py) · [Original teacher audit](m3-access.md) · [Gait screen](m2-gait.md)

The M2 walking actor uses a full simulated pose and velocity, a clock and calibrated dynamics. Its predictor advances those quantities through pending commands. The actor weights stay frozen. This M3 experiment asks how much the **controller** depends on the supplied queue length. In the earlier general-command teacher, the delay label was one network input. Here the supplied value controls the forecast horizon and the phase at which the actor is evaluated.

## Two independently assigned delays

Each physical delay of 0, 20 or 40 ms is crossed with each supplied value of 0, 20 or 40 ms on the same reset seeds. The native simulator applies commands according to the physical delay, measured in 20 ms ticks. The scorer checks the applied command against the issued history at every step. There is no external pulse. The straight command stays at 0.5 m/s, friction at 0.8 and the horizon at five seconds.

For an assumed delay of two ticks, the predictor uses the last two issued commands, oldest first. It uses zero commands before the first issue and predicts forward by two ticks even if the physical actuator has already applied those commands. For an assumed delay of zero, it uses the current state. Only the controller's private copy of the delay changes. The physical queue and model stay intact.

## Read the paired evidence

1. **Fixed-input sensitivity.** On each correctly informed rollout, query both alternative assumptions at every decision. All three queries see exactly the same physical state, tick and prior issued commands. Only the correctly informed command goes to the body. Reconstructing that command from issued history must match the original M2 controller exactly. A failure stops the experiment.
2. **Closed-loop effect.** Run each wrong assumption from reset, now issuing its own commands and allowing the body to evolve. Every cell uses the same gait screen. Read the diagonal first. Within a physical delay, count which reset seeds gained or lost a pass relative to the diagonal. A trial may last all five seconds and still fail a gait criterion.
3. **Interpret jointly.** A changed command can preserve walking. A lost walk can result from a small change accumulating over many ticks. Neither outcome establishes that PPO inferred delay. The intervention changes both the state forecast and the phase clock. It leaves access to calibrated dynamics intact.

In `walking/information.json`, `delay_ms` is physical and `assumed_ms` is supplied. Each row's gait and `trace_sha256` belong to its own closed loop. Its `probes` use the same reset's **diagonal** trajectory, identified by `reference_trace_sha256`. That trajectory may last longer than the misinformed rollout. Tick and motor indices for the peak absolute action change start at zero. Normalized actions lie in [−1, 1], so the largest possible component change is 2.

In `walking/report.json`, inspect the nine cells. Each mean absolute action difference averages all 17 motors and all factual ticks within one reset, then weights resets equally. The maximum uses any motor, tick and reset in that cell. The tick contrast is the assumed-delay episode length minus the correctly informed length. Intervention counts exclude the exact reconstruction check. Ticks sharing one policy and trajectory are repeated measurements. They do not increase the number of independently fitted actors.

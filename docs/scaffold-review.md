# Design review · What could pass for the wrong reason?

[Earlier scaffold assumptions](archive/design/scaffold-review.md) · [Architecture](architecture.md) · [Debug walkthrough](debugging.md) · [Run the checks](release.md)

A software test can verify a mechanism at a fixed state. A scientific comparison needs a second result generated under a controlled change. This page pairs them. For each proposed change, write the expected failure before inspecting the numbers.

| Suspicious result | Mechanism to check first | Experiment that changes the interpretation |
|---|---|---|
| “The delayed robot moved immediately.” | [Native queue](../tests/test_physics.py) holds exactly the requested number of zero-offset targets. The body can move under gravity and PD before the new target arrives. | Hold the start and action sequence fixed. Record both issued and applied commands, then measure when their traces first diverge. |
| “Both solvers finished, so their behavior matches.” | [M1 parity](../src/stridecheck/parity.py) checks pre-contact disagreement and time to a height discrepancy. [Delay backend checks](mjx.md) cover a different interface. | Feed both solvers identical states and applied actions. Then repeat closed-loop tests where small contact differences can influence future requests. |
| “PPO made the biped walk.” | The [phase controller](phase.md) starts at zero mean and can use a full reference motion plus model-based corrections. | Compare initialization, playback, fixed gains, learned amplitude alone, task-only training and the final policy, with the same starts and screen. |
| “It learned to compensate for delay.” | Inspect [forecast and queue](../src/stridecheck/delay/control.py) separately. A prediction may use already committed requests. It must never see a future measured state. | Compare a frozen policy with the new prediction procedure against a newly trained policy using that procedure. Keep zero delay as a retention check. |
| “The policy learned physics.” | [M3](milestone-3.md) changes a private feature while holding public observations fixed. A change in value alone can be consistent with a blinded actor. | Compare independent training fits. A fixed-input response is evidence of a path through the network. Its effect on return is a separate question. |
| “A longer history improved the student.” | [M4 frame probes](milestone-4.md) test whether every frame reaches each output. In the M1 encoder, one interior frame cannot. | Hold architecture size fixed and compare full histories with repetitions of the latest frame. Include closed-loop effects as well as label error. |
| “The controller recovered from a load.” | [M5](milestone-5.md) distinguishes assignment, onset and full exposure. A controller can fall before the intervention. | Compare matching trials including early failures, then report the conditional result among actual recipients with its denominator. |

## Budget check

A batch of 4,096 worlds, a rollout of 24 decisions and 200 updates generates 19,660,800 transitions. Reaching at least 50 million at that shape takes 509 complete updates. A 15–20 minute projection would require roughly 41,667–55,556 transitions per second end to end. This is an arithmetic requirement. Determine actual throughput from a [calibration run](notebook-audit.md), including compilation, snapshot cost and peak memory scope. Prediction-model calls, optimization passes and student labels have different denominators.

## Counterexample to keep in the report

The earlier phase tracking seed 0 had 20 clean passes and seven at 20 ms delay. Five delayed failures still lasted all 250 ticks. A duration-only plot would count those five among the successes. [Recompute the paired cases](reading-order.md) and identify which additional quantities the [gait test](gait.md) uses.

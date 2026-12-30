# M2 · Distinguishing a longer fall from walking

**Walking extension.** Follow the [phase teacher through information, transfer and load tests](walking.md). The extension keeps its own student models and results, separate from the original general-command study.

The per-episode screen also applies to [phase PPO](phase.md) and [delay-aware PPO](delay.md). The three-fit general-command qualification at the end of this page belongs to the original no-prior teacher family.

A trial can travel forward while the feet remain planted. The pelvis travels as the body topples. Film a matched start and read its contact record alongside the duration. The [evaluator](../src/stridecheck/gait.py) measures motion without changing rewards or training.

## Reproduce a development probe

From the repository root, use a trusted checkpoint directory with `teacher.msgpack` and its `teacher.json`. The example reads an M1 teacher without changing it. When present, the manifest is checked before loading. Run the same function on each subsequent frozen checkpoint. Record its digest, training budget, raw episodes and failures together.

~~~bash
JAX_PLATFORMS=cpu python - <<'PY'
import json
from stridecheck.gait import evaluate
report = evaluate("runs/m1/teacher")
print(report["nominal"]["teacher"])
print(report["checks"])
with open("development-gait.json", "x") as f:
    json.dump(report, f, indent=2, allow_nan=False)
PY
~~~

Each checkpoint gets 30 native MuJoCo trials. Seeds 81–85 generate five development starts, each with three controllers and two command settings. The nominal command comes from the original reset. The straight comparison overrides only the command to 0.5 m/s forward, zero lateral speed and zero yaw rate. Both use friction 0.8, no pulse, no actuator delay and a 250-tick cap at 50 Hz. The heading cosine relative to world +x gates only the straight task. The nominal trial also reports yaw-rate RMSE against the requested rate so turning can be inspected separately.

Neutral holds rest angles through proportional and derivative feedback. The fixed oscillator (`cpg`) uses the same feedback loop. Each hip traverses a 1 Hz cosine trajectory with 0.12 rad amplitude. The legs are half a cycle apart. During the forward swing the knee flexes by up to 0.24 rad along a squared half-sine. The hip subtracts half that flexion to compensate for the bent leg. The ankle cancels the combined pitch offsets. A half-second linear ramp starts from rest. The [tests](../tests/test_gait.py) check axis signs, torque direction, travel, rod geometry, target limits, cadence and heel/toe contact detection. This is an open-loop target generator. Actual dynamics can prevent foot lift even when the target poses imply clearance. The third controller uses the checkpoint's deterministic mean action followed by tanh.

## What counts as walking

At each post-tick state, the evaluator finds active floor contacts by foot body. The stored mask is 0 for neither, 1 for right, 2 for left and 3 for both. Require at least three consecutive samples of the same single-foot contact. A change of side between such bouts is one switch, timestamped from one at the start of the new bout. Brief chatter, double contact and flight add no switches. A mask describes contact geometry. It does not measure the percentage of body weight supported per foot.

Tangential slip uses the horizontal norm of the contact-point Jacobian times generalized velocity, in m/s. Average across contacting points, then across ticks with contact. With no observations the value is null. This 50 Hz proxy can miss brief slips between samples. Progress adds each horizontal displacement projected onto the requested forward direction, integrating commanded yaw from zero and sampling that direction at interval midpoints. Straight progress therefore equals signed world x displacement.

The per-episode `walking` flag requires survival for five seconds, at least four switches with one in each half, at least 90% of ticks in contact, mean contact slip at most 0.15 m/s, planar tracking RMSE at most 0.30 m/s and forward progress at least half of requested travel. For the straight setting that is at least 1.25 m. These project thresholds are conservative screening choices for this simulator. They can reject other useful gaits. Report the continuous measurements and review the film even when the flag passes.

## Interpreting a checkpoint

For each controller use equal weights across the five starts. Average within-start teacher-minus-control changes separately against neutral and oscillator. Duration, reach and tracking use full episodes including the final tick. An earlier fall changes the observation window, so read these measurements together. A tied duration at the cap cannot show a duration advantage.

A single-fit `screen_pass` requires nominal mean duration above 220 ticks, mean planar RMSE at most 0.30 m/s and mean hand distance at most 0.15 m. The teacher must have strictly longer mean duration, lower mean tracking error and lower mean reach error than each control. The separate straight trials must have mean heading cosine above 0.8 and at least four of five walking flags. Show which individual checks failed. In particular, a good heading score alone can coexist with no stepping.

Call `stridecheck.gait.qualify([report0, report1, report2])` on the three full trusted reports at the same planned checkpoint. This rechecks the grids and summaries and reports median nominal paired changes across fits. Qualification requires distinct checkpoints from training seeds 0, 1 and 2 with matching setup, no prior, privileged inputs, 24-tick blocks and one common 2M, 10M or 20M transition target rounded up to a complete batch. All three fits must pass. Evaluate budgets in ascending order and retain failed checkpoints. A positive result is development evidence for this simulated body and tested conditions. It gives no held-out result, physical robot validation or guarantee under changed delay, load or friction.

# A two-week study of information loss in control

**Walking extension.** Follow the [phase teacher through information, transfer and load tests](walking.md). The extension keeps its own student models and results, separate from the original general-command study.

Use this sequence for learning the original transfer question. For a single end-to-end execution use the [release procedure](release.md). For days 5–7 also compare [phase PPO](phase.md), [delay compensation](delay.md) and [information access](milestone-3.md) on their own terms.

The [notebook catalogue](../notebooks/README.md) maps each day and the two reporting requirements to demonstrations and open evidence. See the [definitions](definitions.md) for measurement conventions.

**Working hypothesis.** Even a close imitation of the teacher’s actions may accumulate errors when the student controls which states it visits. A history encoder and student-driven data collection may help. A less successful teacher makes this test inconclusive.

## Before running

Choose three training seeds (for example 0, 1 and 2). Keep a development set of reset seeds and a different final set. Log each model in its own folder. Select an evaluation horizon, walking command range and reach tolerance before inspecting final trials. Keep numerical failure cases. The neutral controller is a feedback controller with zero position offsets, not zero torque.

| Day | Work | Stop when |
|---|---|---|
| 1 | Trace the 17 motors, three rotations and reference posture. Run native tests. | Predict exactly when a queued action first takes effect. |
| 2 | Rerun Humanoid-v5. Read five individual failure traces. | Reconcile action error, signed displacement and survival. |
| 3 | Run a tiny MJX teacher and resume one checkpoint. | An update completes with finite losses and a matching budget. |
| 4 | Test 16, then 64 environments. Separate compilation from steady-state time. | Select the largest comfortable batch with spare memory. |
| 5 | Train a no-prior teacher. Use a fresh directory per seed. | Inspect command tracking and reach error next to duration. |
| 6 | Compare with neutral at matched starts. Inspect early falls. | If teacher fails, investigate reward, action scaling and contact assumptions before treating it as a teacher. |
| 7 | Repeat training, keeping total steps fixed. | Two or more independent training seeds have comparable logs. |
| 8 | Train a one-round clone, then a second student on its own visits. | Match total teacher labels per variant and report optimiser work separately. |
| 9 | Check export parity and instruction-to-action latency. | All outputs are finite and ONNX agrees with PyTorch on held-out histories. |
| 10 | Sweep 0/20/40 ms and friction 0.4/0.8/1.2. | Every seed has three controller outcomes per cell. |
| 11 | Repeat with the force pulse disabled and enabled. | Check the pulse occurs before any claimed recovery. |
| 12 | Optional prior comparison. Use the same number of transitions. | Separate synthetic style score from task reward and human-motion claims. |
| 13 | Freeze the choices. Run new reset seeds. | Record raw results, failure rates, uncertainty and one unfavourable video. |
| 14 | Publish a short methods note and reproducible commands. | Another reader can reproduce a single cell and explain one failure. |

A small GPU pilot is enough to learn the mechanics. Training a reliable walking policy is open-ended. If the teacher never beats neutral on held-out task performance, a careful account of that negative result is the deliverable.

## Keep three budgets separate

Training volume is environments × rollout length × completed updates. Report teacher calls used for student supervision separately. At 50 Hz one control step advances ten physics substeps. Wall throughput must include a stated timing interval, hardware and batch shape. A first JIT call includes compilation. Do not multiply by the optimisation epoch count.

## Minimal results paragraph

State the model and training budget, the paired evaluation design, median per-training-seed changes, termination count, and largest counterexample. Close with one limitation and the next single-variable intervention. A simulator comparison gives no physical reliability guarantee.

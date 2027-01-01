# How to audit a result

[Documentation](../README.md) / [Engineering](README.md)

[Teacher and student](../research/teacher-to-student.md) · [Seed sensitivity](../../results/uncertainty/README.md) · [Five experiments](../experiments/README.md) · [Architecture](README.md) · [Local rehearsal](reproduce.md) · [Colab T4 measurements](../../results/hosted/README.md)

Pick a question and follow it from the claim to the recorded observation. The detector, controller and physics engine can each succeed while the end-to-end task fails.

| Review | First artifact | Try to disprove the claim |
|---|---|---|
| Software engineering | [Release runner](../../scripts/release.py) · [restart tests](../../tests/test_release.py) | Change a completed log in the disposable test fixture. Resuming should fail before another stage runs. |
| ML systems | [Batch dynamics](../../src/stridecheck/delay/mjx.py) · [CPU measurements](../../results/research/cpu.json) | Compare the first update with the next 511. Check what each timer includes. |
| Robotics and controls | [Actuation](../../src/stridecheck/world.py) · [queue and prediction](../../src/stridecheck/delay/control.py) | Keep physical delay at two ticks. Shorten only the controller's assumption and observe the same starts. |
| Research and evaluation | [M3 interventions](../experiments/m3-access.md) · [recovery protocol](../experiments/m5-pushes.md) | Test a channel that was constant during training. Compare returning to the target band under a push and under sham. |

## Follow a command for 40 ms

A controller issues a 17-component target every 20 ms. The queue begins with two zero commands. The PD controller continues correcting toward the rest pose while the first target waits. The pulses in the stress experiments enter the physical body separately.

~~~mermaid
sequenceDiagram
    participant S as State and history
    participant C as Controller
    participant Q as Two pending commands
    participant B as PD motors and body
    S->>C: Tick 0, standing reset
    C->>Q: Issue u0
    Q->>B: Apply zero for 10 physics steps
    B-->>S: Tick 1, 20 ms
    S->>C: Observe again
    C->>Q: Issue u1
    Q->>B: Apply zero for 10 physics steps
    B-->>S: Tick 2, 40 ms
    S->>C: Observe again
    C->>Q: Issue u2
    Q->>B: Apply u0 for 10 physics steps
    B-->>S: Tick 3, 60 ms
~~~

The calibrated teacher propagates the observed state through already committed commands, then chooses a target for the predicted state at delivery. The student never receives true delay. Early joint velocities select a feedback rule, and a reset clock indexes the rule over time. Both students selected the right rule in every measured trial. The shared failure at reset 51004 therefore deserves a feedback or stability analysis. The logs alone cannot identify its cause.

A hardware test would also need sensor noise and delay, clock drift, varying motor response, saturation, nonempty queues and moving starts. This experiment simulates a deterministic command delay. It cannot establish safe hardware operation or a sim-to-real transfer result.

## Which device did what?

~~~mermaid
flowchart TD
    A["Frozen protocol, seeds and starts"] --> B["Clean or mixed delay training"]
    B --> N["Native MuJoCo CPU"]
    B --> J["MJX on CPU or GPU"]
    N --> P["Phase PPO on CPU"]
    J --> P
    F["Committed commands and native CPU forecasts"] --> P
    P --> W["Freeze update 640"]
    W --> E["Matched native CPU evaluation"]
    E --> T["Per-start gait and trajectory digests"]
    T --> D["Compare seeds, backends and zero-delay controls"]
    H["Earlier phase teacher at update 480"] --> I["Information interventions"]
    H --> S["Two sensor-based students"]
    S --> L["Native replay and matched force branches"]
    I --> L
~~~

The upper path is the paired M2 training comparison. The update-480 path starts from a different frozen controller. The [original general-command study](../experiments/m3-access.md) has a separate JAX teacher, AMP-style arm and exported students.

![Medians across three CPU fits with seven general-command student latency measurements](../figures/systems-evidence.png)

**Where time went.** At equal physical experience the median mixed fit cost 88.3 s on native CPU and 415.0 s on MJX CPU. The native clean fit took 48.8 s. Mixed training adds 409,600 forecast ticks. These are fit-loop measurements, excluding setup and scoring. They conflate the work added by prediction with any other implementation differences. [Rebuild the plot](../../scripts/plot_systems.py) from the fit plans and runtime receipts.

In the separate [general-command CPU experiment](../../results/research/cpu.json), a 384-transition update took 12.65 s on first use for the privileged teacher and 52.83 s for its AMP variant. Across the next 511 updates, the medians were 240.55 and 254.12 ms. A first update includes startup costs. Extrapolating it across the run would misrepresent throughput.

The seven ONNX students had fixed-input p99 latencies of 24.2–81.5 microseconds. The wider observation-to-validated-command measurement ranged from 200.6 to 341.1 microseconds. Both exclude the physics step and teacher queries. All 81 closed-loop trials including the controls ended in falls. Low latency and successful control require different tests.

## Read the T4 result in context

The [three T4 pairs and restart investigation](../../results/t4/README.md) cover later experiments. Ubuntu reproduced all 1,080 records with those actors fixed. Changing the training backend changed 170 decisions versus MJX CPU and 177 versus native CPU. [Post hoc push trials](../../results/t4/push/README.md) test another disturbance with the same frozen actors.

The [hosted evidence](../../results/hosted/README.md) covers the default notebook pass. The JAX GPU check and the anchored MJX comparison ran on a T4. The M1 teacher ran on GPU. CPU work includes the separate Gym pilot, exported student evaluation and three-delay walking demonstration.

* **Agreement.** Across 324 M1 records, push timing, duration, fall status and delivered pulse counts matched the CPU reference. This does not establish equality of every floating-point state or weight.
* **Disagreement.** Both Gym repeats produced 1,171 ticks on the hosted CPU versus 2,504 locally. The zero-action trajectories accounted for 603 ticks on each host. All 30 learned-policy durations changed. Python and Torch versions differed too. Isolating the cause would require changing one factor at a time.
* **Scope.** The T4 physics check compared 2,250 fixed-input transitions. The [CPU training audit](backends.md) found 23 velocity discrepancies in 24,576 exploratory one-step comparisons despite a passing fixed tape. Training can encounter states outside that tape. Scoring the [six T4-trained policies](../../results/t4/README.md) on the same native evaluator changed 170 of 1,080 gait decisions relative to MJX CPU training. The separate T4 restart trial did not pass.

## What counts as evidence?

| Question | Unit | Strongest check | Limit |
|---|---|---|---|
| Did a run finish? | Command and receipt | [Source and file identity](../../scripts/release.py), host metadata, completed stages, preserved failures | Recounting a stored result reuses its data. |
| Did training change? | Paired fit by seed | [Update histories and paired outcomes](../../results/paired/backends/report.json) | Three seeds per recipe and backend. Repeating a seed on a GPU adds a device comparison. |
| Did privileged information help? | Action at fixed state, then paired rollout | [3,200 probes](../../results/accountability/probes.json), optimizer activity and [6,000 walking contrasts](../../results/walking/information.json) | A sensitivity test measures dependence. It does not estimate mutual information or prove learned compensation. |
| Did transfer work? | Start and fitted student | [Teacher, students and ablations](../../results/walking/transfer.json) | Original grid of one teacher and two fits. [Follow-up](../../results/replication/README.md) uses three teachers and six fits on eight new development starts. |
| Did a push cause recovery? | Pre-load history paired to sham | [Eligibility and load telemetry](../../results/walking/recovery.json) | Six eligible histories recovered under both sham and short push. A specific recovery benefit is unresolved. |

## Inspect without spending a GPU hour

From the checkout, use Python 3.11–3.13 for the first two commands. The rest use the [research environment](reproduce.md#environment). These commands read stored evidence or use temporary test fixtures.

~~~bash
python3 -I -B -S results/hosted/check.py
python3 -I -B -S results/accountability/check.py
python scripts/run_walking.py results/walking --verify
python scripts/audit_backends.py results/paired/backends --verify
python -m unittest discover -s tests -p 'test_release.py'
~~~

For deeper review, choose a fresh output path and compare a newly generated [walking study](../experiments/m4-walking.md) or [release rehearsal](reproduce.md). Review the diff even when the process exits successfully.

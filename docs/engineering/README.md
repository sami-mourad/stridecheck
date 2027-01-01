# Architecture · From experiment to checked result

[Documentation](../README.md)

[Release procedure](reproduce.md) · [Milestone runbooks](../experiments/README.md)

StrideCheck has two decisions to make. Did the software execute the protocol it declared? What does the resulting comparison show about the controller? A successful software check can establish the integrity of a negative result. It cannot turn that result into a capable policy.

## Repository responsibilities

| Location | Owns | Change rule |
|---|---|---|
| [Root README](../../README.md) | Research question and current result | Link to the actual comparison, its command and the strongest surviving limitation. |
| [Package](../../src/stridecheck) | Plant, policies, replay, training and metrics | Keep simulator state transitions and estimator definitions here. Test inputs, outputs and failure behavior. |
| [Scripts](../../scripts) | Stage boundaries, protocols, checks, plots and orchestration | Make decisions from saved receipts. State which parameters are fixed and which are swept. |
| [Tests](../../tests) and [CI](../../.github/workflows/checks.yml) | Numerical and workflow contracts | Cover invalid and incomplete evidence as well as nominal outcomes. Record which environment actually ran each check. |
| [Notebooks](../../notebooks/README.md) | Execution front ends and worked examples | Reuse the CLI. Separate the installed host, training worker and saved output. |
| [Results](../../results) | Reviewed, compact evidence | Keep the schema, exact input identity, denominator, operating point and known gaps with each result. |
| `runs/` and evidence archives | Generated trials, model bytes, logs and recoverable state | Use a fresh path. Preserve the original receipt when comparing reruns. Keep private exports outside version control. |

## Dependency direction

~~~mermaid
flowchart TD
    User["Terminal, VS Code or notebook"] --> Runner["Release runner or stage CLI"]
    Runner --> Train["Fit under a named protocol"]
    Runner --> Read["Recount or validate existing evidence"]
    Train --> Controller["Saved controller"]
    Train --> Plant["Body and solver"]
    Controller --> Replay["Native replay on matched starts"]
    Replay --> Plant
    Replay --> Evidence["Episode rows and provenance"]
    Evidence --> Read
    Read --> Decision["Comparison and scientific decision"]
~~~

The [release entry point](../../scripts/release.py) coordinates work across studies. The [older study runner](../../scripts/study.py) owns its original staged research protocol. The file-based boundary lets a later stage inspect model identity and budget even when Python, JAX and Torch run in different processes. Preserve the matching checkout when resuming an earlier study. Changing orchestration or package metadata can invalidate its recorded source fingerprint.

## Three control paths

| Path | Inputs and learned quantity | Inspect these files | Most informative failure |
|---|---|---|---|
| Gym pilot | Separate body, clock and commands. PPO and a feed-forward clone. | [control.py](../../src/stridecheck/control.py), [policy.py](../../src/stridecheck/policy.py), [historical episodes](../../results/baseline_episodes.json) | Small clone error with poor signed travel. |
| General walk and reach | A teacher can receive private physics features. Its exported student consumes public history. | [world.py](../../src/stridecheck/world.py), [teacher.py](../../src/stridecheck/teacher.py), [experiment.py](../../src/stridecheck/experiment.py), [distillation.py](../../src/stridecheck/distillation.py) | A weak teacher can be imitated accurately. Check capability separately from access, label error and runtime parity. |
| Time-aligned straight motion | Known finite reference and full simulated state. PPO chooses motion amplitude and feedback coefficients. Delay variants additionally model the action queue. | [phase trainer](../../src/stridecheck/phase/ppo.py), [scoring](../../src/stridecheck/phase/evaluation.py), [delay control](../../src/stridecheck/delay/control.py), [delay trainer](../../src/stridecheck/delay/train.py) | A clean walk can disappear when the same correction reaches the plant one or two ticks later. |

The synthetic biped shares [motor order and geometry](../../src/stridecheck/body.py) across the final two paths. Learn the important differences before reusing a component.

* **Time.** M1's teacher uses a continuing task with a timeout bootstrap and a trace break at reset. The 250-tick phase objective has a finite end. Intermediate collection cuts can bootstrap. Using the same termination mask for all three events changes the objective.
* **State.** M3 masks the eight private teacher features. The phase controller can see generalized positions and velocities plus a reference clock. Its successful walking policy cannot be substituted for the original teacher in a public-history transfer result.
* **Latency.** The simulator applies the committed action. A forecast can propagate known queued commands but cannot observe future disturbances. Count prediction work separately from real plant transitions and check for queue leakage after a reset.
* **Solver.** [M1 parity](../../src/stridecheck/parity.py) plays one prescribed motor sequence. The [MJX delay path](mjx.md) exercises a different interface. Distinguish a successful compilation, a one-step numerical comparison, a closed-loop test, and a cross-device reproduction.
* **Artifacts.** The original teacher checkpoint includes optimizer state, a random key and simulator state. The [phase snapshots](../experiments/m2-phase.md#what-actually-learns) support deterministic action replay. Check the actual saved fields before promising restart equivalence.

## Handoff by evidence gate

| Handoff | What to check | If it fails |
|---|---|---|
| M1 → M2 | Inspect [matching horizons](reconciliation.md), actuator timing and solver agreement. Confirm the budgets in the manifests. | Diagnose mismatches before attributing a difference to learning. |
| M2 → M3 | Identify the comparison family, command, prior, available state, physical starts and independent fits. | Keep unlike interventions in separate tables. State which access effects can still be measured. |
| M3 → M4 | [Check access](../experiments/m3-access.md) and identify a frozen teacher. Confirm which labels and visits use private information. | A pipeline rehearsal can test exports and history without demonstrating transfer of walking. |
| M4 → M5 | Verify each [student](../experiments/m4-distillation.md), matched training budgets, condition roster and perturbation schedule. | Retain all intended cells and state which comparisons are incomplete. |
| M5 → publication | Check [exposure](../experiments/m5-stress.md), selection, paired losses, held-out status, artifacts and external replication. | Publish the bounded development finding only when the [release checks](reproduce.md) support it. Keep held-out claims separate. |

For the earlier, more demanding three-fit no-prior decision see [gait qualification](../experiments/m2-gait.md#interpreting-a-checkpoint).

## What would falsify a result?

| Suspicious result | Mechanism to check first | Experiment that changes the interpretation |
|---|---|---|
| “The delayed robot moved immediately.” | [Native queue](../../tests/test_physics.py) holds exactly the requested number of zero-offset targets. The body can move under gravity and PD before the new target arrives. | Hold the start and action sequence fixed. Record both issued and applied commands, then measure when their traces first diverge. |
| “Both solvers finished, so their behavior matches.” | [M1 parity](../../src/stridecheck/parity.py) checks pre-contact disagreement and time to a height discrepancy. [Delay backend checks](mjx.md) cover a different interface. | Feed both solvers identical states and applied actions. Then repeat closed-loop tests where small contact differences can influence future requests. |
| “PPO made the biped walk.” | The [phase controller](../experiments/m2-phase.md) starts at zero mean and can use a full reference motion plus model-based corrections. | Compare initialization, playback, fixed gains, learned amplitude alone, task-only training and the final policy, with the same starts and screen. |
| “It learned to compensate for delay.” | Inspect [forecast and queue](../../src/stridecheck/delay/control.py) separately. A prediction may use already committed requests. It must never see a future measured state. | Compare a frozen policy with the new prediction procedure against a newly trained policy using that procedure. Keep zero delay as a retention check. |
| “The policy learned physics.” | [M3](../experiments/m3-access.md) changes a private feature while holding public observations fixed. A change in value alone can be consistent with a blinded actor. | Compare independent training fits. A fixed-input response is evidence of a path through the network. Its effect on return is a separate question. |
| “A longer history improved the student.” | [M4 frame probes](../experiments/m4-distillation.md) test whether every frame reaches each output. In the M1 encoder, one interior frame cannot. | Hold architecture size fixed and compare full histories with repetitions of the latest frame. Include closed-loop effects as well as label error. |
| “The controller recovered from a load.” | [M5](../experiments/m5-stress.md) distinguishes assignment, onset and full exposure. A controller can fall before the intervention. | Compare matching trials including early failures, then report the conditional result among actual recipients with its denominator. |

# StrideCheck · Study guide

[Offline walkthrough](../notebooks/00_Start_Here.ipynb) · [Teacher and student](teacher-to-student.md) · [Review by discipline](evidence.md) · [Walk through M1–M5](experiment-guide.md) · [Verify the first T4 evidence](../results/hosted/README.md)

**Walking extension.** Follow the [phase teacher through information, transfer and load tests](walking.md). The extension keeps its own student models and results, separate from the original general-command study.

**Paired studies.** [Equal-budget clean and mixed PPO](paired.md) and [controlled hand-load response](recovery.md) extend the development evidence. [Release checks](release.md) cover both studies.

**Start with the failure.** [One second or five?](../results/m1/StrideCheck_M1.png) The same controllers can all finish one test and all fall in another. A longer run can expose a failure, a different reward can teach a policy to walk, and a two-tick queue can undo the gain. Each requires its own comparison.

[Reading order](reading-order.md) · [Debug one run](debugging.md) · [Run the release checks](release.md) · [Notebook chooser](../notebooks/README.md) · [Personal reproduction tally](../results/research/tally.csv)

## Choose a question

| Milestone | Experiment and decision | Evidence to open first |
|---|---|---|
| **M1 · Measurement** | [Which outcomes change with the time limit?](milestone-1.md) Audit solver agreement, controller identity and exposure. | [Paired horizons](../results/m1/README.md) and [repeat on another host](reconciliation.md) |
| **M2 · Walking** | [Does the controller actually walk?](gait.md) Progress from the [phase objective](phase.md) to [delay-aware control](delay.md) and [native/MJX agreement](mjx.md). | [Nine checkpoints per fit](../results/phase/learning.csv) and [paired controls](../results/phase/README.md) |
| **M3 · Accountability** | [Who can use hidden information?](milestone-3.md) Keep the actor, critic and privileged labels distinct. | [Recount the comparison](../results/accountability/check.py) and [inspect the matched arms](../results/research/access.csv) |
| **M4 · Transfer** | [Does imitation survive closed-loop control?](milestone-4.md) Vary history, visitor and collection delay while auditing labels and export. | [Frame interventions](../results/research/frames.json) and [student outcomes](../results/research/students.png) |
| **M5 · Stress** | [Who reached the disturbance?](milestone-5.md) Count assignments, recipients, recoveries and early failures separately. | [Exposure](../results/research/exposure.png) and [paired decision](../results/research/decision.json) |

M1–M5 are research questions. A run can exercise every stage while failing a scientific criterion. The full-state phase controller in M2 and the teacher behind the seven M4 students have different input contracts. A passing M2 walk cannot retroactively qualify those students. Check the [release procedure](release.md) before choosing the scope of a public claim.

## Find the right reference

| Goal | Read in this order |
|---|---|
| Explain the experiment aloud | [First principles](first-principles-companion.md) → [a motor command through to a claim](appendix.md) → [review questions](exam.md) |
| Read the equations and units | [Original task formulation](formulation.md) → [definitions](definitions.md) → [field paths](fields.csv). For phase PPO use the [specific policy and reward](phase.md#what-actually-learns). |
| Trace Python or inspect a model failure | [Breakpoint guide](debugging.md) → [architecture and source owners](architecture.md) → [40 competing explanations](diagnosis.md) |
| Design your own study | [Two-week exercises](study.md) → [comparison with the literature](literature.md) → [critique prompts](critique.md) → [scope limits](scope-and-exclusions.md) |
| Reproduce an earlier release | [M1 and initial progression](reproduce.md) → [multi-stage research study](research.md) → [phase PPO](phase.md) → [film contracts](film.md) |
| Inspect execution costs and provenance | [Notebook and profiling audit](notebook-audit.md) → [training counters](definitions.md#07-compute-and-provenance) → [original design decisions](archive/design/README.md) |

## Four observability layers

Read any result from four angles. **Systems** separates cold compilation, warm steps, snapshots and replay. **Optimization** counts simulator transitions, labels and optimizer work. **Control** follows issued commands through the queue, motion, score and termination. **Parity** puts the same declared inputs through two implementations and checks a stated tolerance. Pair by the [physical start and treatment](definitions.md#09-pairing-and-inference), then report variation across independently trained policies.

## Updating the reference

Each release needs a navigation entry, a reproducible command and a record of what the result permits. Keep measurements with their study. Preserve older definitions when the units, policy or observation boundary change. Add the new field, its producer and a verification example to the relevant runbook. The [field map](fields.csv) is a snapshot of the original records.

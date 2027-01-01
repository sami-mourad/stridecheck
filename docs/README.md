# StrideCheck documentation

[Project](../README.md) · [Results and checks](../results/README.md) · [Notebooks](../notebooks/README.md)

## Choose a starting point

| Section | What you can do |
|---|---|
| [Experiments](experiments/README.md) | Follow one command through the simulator, then see how the failures changed the next experiment. |
| [Engineering](engineering/README.md) | Locate the implementation, [run it on Ubuntu](engineering/reproduce.md), [step through Python](engineering/debugging.md) or [compare backends](engineering/backends.md). |
| [Research](research/README.md) | Compare the method with prior work, [derive the objectives](research/formulation.md) and [inspect the teacher–student gap](research/teacher-to-student.md). |
| [Reference](reference/README.md) | Look up [measurement definitions](reference/definitions.md), [data fields](reference/fields.csv) and [diagnostics](reference/diagnosis.md). |

## Follow one experiment family

The **general-command** task combines locomotion and reaching. Its teacher failed the gait screen. The **straight-walking** work narrows the command and stabilizes a planned walk. The two families share tools and measurement conventions. Their trial counts and conclusions stay separate.

| Milestone | General commands | Straight walking |
|---|---|---|
| M1 · Define success | [Horizon, replay and controls](experiments/m1-measurement.md) | [Why surviving is insufficient](experiments/m2-gait.md) |
| M2 · Train | [PPO, motion priors and failed controls](../results/research/README.md) | [Tracking](experiments/m2-phase.md) → [delay prediction](experiments/m2-delay.md) → [paired fits](experiments/m2-paired.md) |
| M3 · Intervene | [Policy and critic access](experiments/m3-access.md) | [Physical and assumed delay](experiments/m3-assumed-delay.md) |
| M4 · Transfer | [Seven students and two controls](experiments/m4-distillation.md) | [Closed-loop students](experiments/m4-walking.md) → [three teachers](../results/replication/README.md) |
| M5 · Disturb | [Stress grid](experiments/m5-stress.md) → [controlled hand loads](experiments/m5-hand-loads.md) | [Matched recovery branches](experiments/m5-pushes.md) and [exploratory push comparison](../results/t4/push/README.md) |

For a first check, [recount the saved trials](../README.md#check-the-headline-result). To train on a GPU, read the [T4 failure record](../results/t4/README.md#what-stopped-the-larger-study) before choosing a [Colab pass](../notebooks/README.md#run-the-public-study-on-colab).

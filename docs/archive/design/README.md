# Earlier design records

[Current guide](../../README.md) · [Current architecture](../../architecture.md) · [Release procedure](../../release.md)

These planning extracts preserve earlier alternatives, unfinished items and performance hypotheses. Use them to explain a design change. For the status of a result, use the tracked evidence and its own runbook.

| Earlier document | What changed | Current source of evidence |
|---|---|---|
| [Scaffold review](scaffold-review.md) | Named geometry, actual queue lengths and paired controls replaced provisional assumptions. | [Design checks](../../scaffold-review.md) |
| [Original milestone plan](milestones.md) | The project gained additional control experiments and an end-to-end runner. The no-prior qualification rule remains separate. | [Gait screen](../../gait.md), [release coverage](../../release.md) |
| [Original notebook coverage](notebook-coverage.md) | Several comparisons that were awaiting implementation now have CPU evidence. | [Notebook catalogue](../../../notebooks/README.md) |
| [Phase tracking proposal](phase-proposal.md) | The style arm's limited displacement led to an explicit time-aligned reward and a feedback ablation. | [M2 results](../../../results/phase/README.md) |

Earlier notebook filenames, M1 data and original result snapshots stay at their cited paths. A later run that changes a model, solver, observation contract or training budget needs a separate record.

# Writing a defensible research critique

**Walking extension.** Follow the [phase teacher through information, transfer and load tests](walking.md). The extension keeps its own student models and results, separate from the original general-command study.

[Reading order](reading-order.md) · [Literature](literature.md) · [Scope](scope-and-exclusions.md) · [Findings to reproduce](../results/research/tally.csv)

Choose a prediction **before** opening a plot. Record the comparable rows, write the observed result, then state one plausible rival explanation and one measurement that could distinguish it. Keep a failed replication with the same level of detail as a successful one.

## What changes when the observer waits?

Start from [the paired M1 horizons](../results/m1/m1_pairs.csv). Find the same reset and controller under both caps. If a pulse is scheduled at tick 53 and a trial ends at tick 50, how much force was applied? Explain how the longer recording changes the opportunity to observe both a pulse and a fall. Identify one claim about causality that neither recording can establish.

## What qualifies as a step?

Choose a frame with positive forward travel and both feet planted. Follow the support masks into the next interval. Compare with the [offline plan](../results/development/steps) on starts 81 and 82. Separate commanded velocity, realized progress, support switches, slip and time upright. How many apparent successes would a duration-only criterion add? Try the [matched CSV exercise](reading-order.md).

## Is the objective aligned?

Read the body-frame velocity and reach terms in [the task score](../src/stridecheck/world.py). Find a checkpoint with lower hand error yet shorter survival. The [phase study](../results/phase/README.md) changes a group of training rewards. Which contribution remains unidentified? Design a comparison that changes exactly one reward, including how you will measure motion when the controller falls early.

## Did training or prediction recover the delay loss?

Name the baseline weights and the lag supplied to the actor. Use [the delay experiment](delay.md) to separate at least three possible interventions. The controller can advance its clock, forecast a future state from queued requests, or change its weights through learning. What happened with fixed weights? If the trained policy walks at 40 ms, does it retain its clean starts, velocity tracking and hand accuracy? Include training transitions, forecast calls and per-decision compute cost.

## What information mattered?

Follow one [M3 intervention](milestone-3.md). Hold the public vector fixed and perturb a private coordinate. Predict the action, latent and critic responses for each access mask. An intervention can expose an information path even when the vector does not correspond to a physical rollout. Which follow-up would measure whether the actor actually needed that path?

## What did the student copy?

Compare teacher-visited holdout error, action changes, command error and signed displacement under student control. In the [seven-arm design](milestone-4.md), separate history length, caller and sample reuse. If an exported policy agrees with PyTorch but fails sooner than its teacher, which implementation failures become less plausible? Which learning differences remain?

## Who actually received the intervention?

Report [assigned, exposed and surviving trials](../results/research/exposure.png) at load onset. Propose a test of recovery that includes pre-onset falls in the assignment-level result. Explain when a conditional contrast is undefined. Check the [held-out rule](milestone-5.md) before choosing any new starts.

## A concise results paragraph

Write five sentences. Name the body, task, observation contract and simulation host. State the number of independent fits, the paired starts and the planned budget. Give absolute outcomes with denominators, including the clean control. Describe the strongest counterexample. Close with the unresolved mechanism and a single-variable next test. Keep the run digest, calculation and adverse example beside the paragraph for review.

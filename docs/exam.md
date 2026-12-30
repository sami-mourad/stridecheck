# Sixteen questions for a closed-book review

[Definitions](definitions.md) · [Worked derivations](appendix.md) · [Failure mechanisms](diagnosis.md) · [Short M1 review](first-principles-companion.md)

For each answer give the mechanism, a quantity with units or a declared dimensionless value, and a diagnostic that could change your conclusion. The design questions do not imply the experiment has been implemented.

## A. Mechanics

1. An offset is issued at tick 0 with d=2. At which physics index and wall-clock equivalent does it first reach PD? What can still move before that instant?
2. Derive the right-knee torque at q=0.20 rad, v=0.4 rad/s, u=0.5 and unit gains. Recompute for u=0. Explain the difference from Gym zero.
3. A previous episode ends with two offsets in flight. Predict the first three applied vectors after a correct reset. How would you reveal a queue alias?
4. For a proposed 147 N downward hand force, choose a centre, give the moment formula and explain what disappears if the line of action passes through it.

## B. Systems

5. Two worker invocations each record two updates. Which timings enter steady throughput? Why does a device label fail to determine the safe batch?
6. What does an action tape hold constant? What does a censored divergence value of 250 establish? Which feedback still operates?
7. Explain exactly how batch-one p99 is measured. What else must be timed to compare a real control cycle with 20 ms?

## C. Learning

8. Reconstruct the public and private widths. Which branches receive each? How would you detect leakage into a blind critic?
9. Give two independent reasons for low action MSE and early falls. Describe the distributions involved and one discriminating test for each.
10. Derive both convolution output lengths and the sampled indices available to z_hat. Under what circumstances can two friction values remain indistinguishable?
11. Compute labels and gradient calls for one 4,096-row round with 15 epochs versus three rounds of 1,365 with five epochs. Propose an exactly matched alternative.
12. State which contrast isolates privilege, prior history, learner visits and training delay. What does adding an oscillator establish?

## D. Inference

13. Why can a controller that falls at tick 15 look better on reach? Explain the 25-tick eligibility rule, its remaining bias and one alternative summary.
14. At onset 53, classify lengths 53–56. Define conditional recovery and identify a case where no rate exists.
15. Distinguish three independent fits from three evaluation starts. What is resampled for an interval? Why are 162 archived M1 rows insufficient?
16. Suppose every final simulated condition succeeds. Give three physical failure modes still untested and design one new single-variable intervention.

## Self-marking key

Award one point for a correct mechanism and one for a test, calculation or precise boundary. A suggested strict threshold is 29/32. Review any missed units, denominator or leakage issue even if the total passes.

| Q | Minimum content for both points |
|---|---|
| 1 | 2 ms × 20 = 40 ms, substep 20. Neutral PD and contact can already act. |
| 2 | 0.33 rad desired, c=1/9, 15 N m versus −13.5 N m. Gear enters once. |
| 3 | 0, 0, new a₀. Mutating an enqueued input must leave the queued copy unchanged. |
| 4 | r × F in N m vanishes on-axis. The force remains. Test at two lever arms. |
| 5 | Two warm observations if both second updates are warm. Inspect shape, synchronisation and actual memory headroom. |
| 6 | Identical target sequence, live PD. No threshold crossing within that tape. Check contact and free-flight error separately. |
| 7 | Single-thread action call, fixed CPU input, 50 warmups and 1,000 timed calls. Add sensing, scheduling, transport and control in a separate measurement. |
| 8 | 63 and 8, actor 63+16, critic 63+8. Hold public data fixed while varying private values at each blind branch. |
| 9 | Examples include weak demonstrator, distribution shift and preprocessing error. Pair neutral probes with visit-specific losses or exact input replay. |
| 10 | 7 then 2, effective spans 0–9 and 4–13. Latest frame bypasses the encoder. Unexcited contacts may encode no friction difference. |
| 11 | 4,096 and 480 versus 4,095 and 325. The appendix gives a 3,840-label, 300-call design. |
| 12 | Privileged versus blind PPO, temporal versus H=1, BC versus aggregation, and zero-only versus mixed delay, holding other causes fixed. The oscillator supplies a dynamic reference. |
| 13 | Late errors disappear. The 15-tick case contributes no 25-tick value. Report eligibility, survival and pooled versus episode weighting. |
| 14 | 0, 1, 2, 3 intervals. Exposed survivors divided by exposed, undefined for zero exposed. |
| 15 | Resample paired fit-level changes. M1 has one independent teacher and therefore no between-fit interval. |
| 16 | Examples include backlash, calibration drift and variable bus latency. Change only one measured factor, predeclare the outcome and retain failures. |

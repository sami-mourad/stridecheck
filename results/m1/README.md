# M1 · Same weights, different time limits

**All 162 trials reached one second. All 162 fell before five seconds.** The earliest fall occurred on transition 102. The short exercise verifies the software path. A controller with that outcome has yet to demonstrate sustained balance.

![Survival over time and the control diagnostics](audit.png)

## Method

One no-prior PPO teacher trained on MJX using CPU, seed 0, four environments, sixteen ticks and two updates. The history student used seed 11, two rounds of 64 labels, two epochs per round, four optimizer steps and 16 separate holdout labels. The source protocol already samples delays during collection. This run cannot identify a causal benefit of delay training or DAgger.

Native MuJoCo compared neutral posture feedback, the teacher and the ONNX student. Each policy saw the same 54 conditions drawn from resets 201–203, friction 0.4/0.8/1.2, delays 0/20/40 ms and pulse off/on. The two audits used identical weight hashes. The replay comparison checks durations and boundary flags for each pair of horizons. Repeated trials of the same checkpoint cannot establish training-seed uncertainty.

| Controller | Mean duration at 250-tick cap | First 25 ticks, mean hand error | Whole-episode mean tracking RMSE |
|---|---:|---:|---:|
| Neutral feedback | 126.22 ticks | 141.90 mm | 0.620 m/s |
| Teacher | 113.59 ticks | 140.86 mm | 0.665 m/s |
| Student | 108.07 ticks | 144.67 mm | 0.692 m/s |

The pulse began at ticks 29, 53 and 57 for the three reset seeds. Of 81 pulse assignments, only 27 received a pulse at the 50-tick cap. The other 54 timed out before onset. At 250 ticks all 81 received the full pulse. All eventually fell. The unpushed controls also fell. This alone cannot attribute the falls to the perturbation.

For the nominal cell, student duration averaged 4.33 ticks less than the teacher and mean hand error was 5.71 mm greater. The smallest student-minus-teacher duration difference in this cell was −10 ticks at reset 202. Report both the paired error and duration because short trajectories can hide later tracking failures.

## What the instruments established

![Nominal development probes on five reset seeds](teacher_probes.png)

- Paired development starts 81–85 gave the teacher 18.4 fewer ticks and 0.0500 m/s worse tracking than neutral on average. This teacher fails the learning criterion.
- Maximum ONNX discrepancy was 1.04 × 10⁻⁷ on the tested histories. Single-thread, batch-one CPU p50/p95/p99 were 0.0361/0.0420/0.1257 ms. Held-out action MSE was 0.0003181 versus 0.0002616 for the zero predictor. Export success and predictive accuracy are different properties.
- Update one including compilation took 59.213 s. Update two took 0.0802 s, giving a single warm observation of 798.34 transitions/s. The final checkpoint write took 7.38 ms. These are local CPU observations, with no GPU memory estimate or reliable scale-up forecast.
- Native MuJoCo and MJX on CPU first contacted the ground at native tick 5 in the prescribed replay. The native contact detector supplies the timestamp. Maximum pre-contact position error was 2.35 × 10⁻⁷. The maximum absolute base-height difference was about 0.0301 mm. The 50 mm crossing was unobserved through 250 ticks. This is one deterministic input sequence.

![Native and CPU MJX height gap by control tick](parity.png)

See the [protocol and commands](../../docs/milestone-1.md), [calculation guide](../../docs/first-principles-companion.md) and [machine-readable measurements](measurements.json). Local figures used Matplotlib. The optional Seaborn renderer and hosted GPU execution remain unverified. The next hardware check is the same parity and smoke protocol on an isolated GPU worker.

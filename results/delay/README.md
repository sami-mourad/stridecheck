# M2 · Delay results

[How to run](../../docs/experiments/m2-delay.md) · [Protocol](protocol.md) · [Prior phase results](../phase/README.md) · [Interpretation and literature](../../docs/research/README.md)

Run `python -I -S results/delay/check.py` from the root. The checker recounts the tables, verifies recorded digests and matches the earlier actor's outcomes. This checks the supplied evidence. Simulating the trajectories requires the [replay workflow](../../docs/engineering/reproduce.md).

![Walk counts for the delay experiment](delay.png)

## Compare the policies at the fixed last update

Each cell lists the number of walks at **0 / 20 / 40 ms**, each out of **20**. The first three columns use the same resets 1001–1020. The fourth uses 1101–1120, drawn from the same simulated distribution. The fifth adds an external pulse on the matched grid. A dash marks a treatment omitted by design.

| Training plant and mode | Earlier phase actor | Earlier actor with predictor | New policy | New on additional starts | New with pulse |
|---|---|---|---|---|---|
| Native calibrated 0 | 20 / 7 / 0 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| Native calibrated 1 | 20 / 4 / 0 | 20 / 20 / 20 | 15 / 18 / 16 | 18 / 18 / 16 | 11 / 12 / 11 |
| Native calibrated 2 | 20 / 5 / 0 | 20 / 20 / 20 | 11 / 11 / 14 | 13 / 11 / 8 | 6 / 6 / 4 |
| Native unaware 0 | — | — | 12 / 0 / 0 | 15 / 2 / 0 | — |
| Native unaware 1 | — | — | 17 / 11 / 0 | 17 / 11 / 0 | — |
| Native unaware 2 | — | — | 20 / 9 / 2 | 20 / 7 / 0 | — |
| MJX CPU calibrated 0 | 20 / 7 / 0 | 20 / 20 / 20 | 18 / 18 / 18 | 19 / 19 / 19 | 17 / 16 / 16 |

The earlier actor uses the corresponding clean training seed. At zero delay the predictor does nothing, so that row is shared. The repeated baseline in the MJX comparison reuses seed 0. Do not add those entries as independent trials. The unaware arm trains with physical delays but acts on the present clock and state. Every evaluation uses the native simulator. A training seed identifies an optimization replicate. A reset identifies a repeated measurement within that replicate.

### Does learning explain the difference?

At 40 ms on seed 0, the mixed fit passed **20** with calibrated forecasting, **18** with nominal parameters, **0** with only a clock advance and **0** with the unadjusted controller. Muting learned feedback passed **0**. Yet the earlier clean actor with the same predictor already achieved **20**. This intervention shows that the known queue and physics were sufficient to recover the measured loss. No incremental pass-rate advantage from retraining was observed over that baseline.

At 20 ms, the seed-1 fit gained 15 starts and lost one relative to the original uncorrected policy. Seed 2 gained nine and lost three. Both improved in aggregate and failed starts they previously passed. Clean starts lost by the three native fits numbered zero, five and nine. Equal walk counts alone cannot establish identical trajectories.

### Can we retain the original clean trajectory?

After seeing those results we tested a second rule. Leave seed 0 frozen at zero delay and average the three new calibrated coefficient matrices at nonzero delays. In the [follow-up](retention.csv), the frozen clean branch reproduced all 70 clean traces. The average alone passed 48/50 new clean starts. On resets 1201–1250 the combined rule passed **50 / 48 / 48**, losing 1221 and 1250 at both delays. It also lost reset 1020 at 40 ms on the matched grid. The simpler earlier seed-0 actor with prediction passed **50 / 50 / 50** on the new grid. This exploratory comparison favors keeping that controller for the demo. The added starts remain development data.

### Where did numerical agreement stop?

The [one-step MJX check](parity.json) passed on 2,250 anchored transitions. After training seed 0 separately on the two backends, [389 of 565 trace hashes differed and 49 walk decisions changed](backends.json). That total includes checkpoint probes and controls. On the primary grid the MJX fit lost two clean passes. The [physics note](../../docs/engineering/mjx.md) explains why a transition check and a training comparison answer different questions.

## Read the records

* [Learning](learning.csv) contains 49 checkpoints from seven fits. Compare setup, rollout seconds, plant ticks, forecast ticks, optimizer calls, falls and horizon completions separately.
* [Episodes](episodes.csv) contains 2,935 scored trajectories. Each calibrated fit contributes 565 and each unaware fit 225. Select one fit, split, policy, update, lag, pulse and start. Pair on the initial state and treatment. A trace digest identifies a trajectory, while the walk flag summarizes a threshold decision.
* [Support switches](support.json) maps each distinct trace digest to its sustained single-foot switch ticks. The checker recomputes all 3,425 main and follow-up walk labels, including failures. Four or more switches must span tick 125. Identical traces share an entry. These events come from the replay logs. Reconstructing them from raw contacts requires simulation.
* [Plans](plans.json) and [earlier weights](previous.json) identify the experiments and frozen comparison. [Design pilots](pilots.csv) use resets 81–85 and are excluded from the primary counts.
* [Retention summary](retention.json) and [490 follow-up rows](retention.csv) record the second rule. [File checks](sha256.json) cover the evidence. [Plot source](plot.py) renders the figure.

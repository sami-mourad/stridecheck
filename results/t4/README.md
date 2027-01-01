# How much did delay training help on a Tesla T4?

**One extra walk at 40 ms across 60 matched trials.** The three seed pairs finished. A later checkpoint experiment stopped before its larger study could run. These two outcomes refer to different experiments.

## Recount the recorded decisions

From the repository root, run `python3 -I -B -S results/t4/check.py`. The checker uses the Python standard library. It verifies the public extract, checks starts against both Ubuntu references and counts decisions. It performs no training.

| Training simulator and device | 0 ms | 20 ms | 40 ms | Change in margin from 0 to 40 ms |
|---|---:|---:|---:|---:|
| Native MuJoCo CPU | 55 / 46 | 56 / 49 | 53 / 50 | +6 |
| MJX CPU | 51 / 57 | 54 / 57 | 52 / 57 | −1 |
| MJX T4 | 53 / 53 | 50 / 54 | 51 / 52 | +1 |

Each cell gives clean / mixed gait passes out of 60. For each delay, subtract clean passes from mixed passes. The last column subtracts that margin at 0 ms from the one at 40 ms. On native CPU the gap narrowed from nine losses to three losses. Mixed still trailed clean.

| T4 training seed | 0 ms | 20 ms | 40 ms | Change in margin |
|---|---:|---:|---:|---:|
| 0 | 20 / 20 | 20 / 20 | 20 / 20 | 0 |
| 1 | 19 / 20 | 20 / 20 | 20 / 20 | −1 |
| 2 | 14 / 13 | 10 / 14 | 11 / 12 | +2 |

Each seed reused 20 starts. Without seed 2, clean and mixed each pass 40/40 at 40 ms. At zero delay they pass 39/40 and 40/40. Only the **baseline-adjusted** contrast reverses sign, from +1/60 (+1.67 percentage points) to −1/40 (−2.5 points). Seed 2 also supplies the four extra mixed passes at 20 ms. Three training seeds provide limited evidence for a delay-specific advantage. The separate [fixed-weight prediction experiment](../../README.md) asks whether forecasting at inference helps.

## What changed across hosts?

The T4 executed MJX physics during training. Optimization, native forecasts and native evaluation ran on CPU. Each update-640 fit used 327,680 physical transitions. The mixed arm also used 409,600 forecast steps. Physical budgets matched while compute differed.

The [episode table](episodes.csv) covers three seeds, two arms, nine delay and inference conditions, and 20 resets. Every row has the same initial state digest as its two CPU comparisons. Across 1,080 matched decisions, T4 training changed 170 gait outcomes versus MJX CPU training and 177 versus native training. Replaying the six fixed T4 actors on Ubuntu reproduced all 1,080 hosted native episode records. Hardware, package versions and numerical execution can all affect training. This comparison cannot assign a cause to a specific operation.

The [M1 follow-up](../hosted/README.md) agreed on 324 endpoints. In the [connected walking study](../../docs/experiments/m4-walking.md), both hosts used native CPU. The information, transfer and recovery files matched byte for byte across 36, 84 and 108 trials. The checker compares the recorded hosted hashes against those three Ubuntu files and their report. The private rerun contains the full traces and checkpoints. The [public receipt](evidence.json) identifies the historical source and return by digest.

## What changed under a push?

A [post hoc Ubuntu replay](push/README.md) reused the six fixed actors. On the calibrated 40 ms grid, clean passes dropped from 51 to 32 and mixed passes from 52 to 48 under the pulse. A similar difference in penalties occurred at zero delay. The comparison motivates a robustness hypothesis. It cannot establish a delay-specific mechanism or substitute for the separate M5 recovery protocol.

## What stopped the larger study?

* The first T4 attempt passed physics parity. Two nominally identical fits differed at update 1, before restoration. At update 2 the random keys matched and 55 arrays differed. Ubuntu passed the exact two-update comparison.
* A single retry requested deterministic GPU operations, disabled autotuning and specified a cuBLAS workspace. The GPU matrix check passed. The 250-tick native versus MJX replay raised `Invalid parity trace` before the restart fit. The guard checks array shape and finiteness. The run saved no trace values or offending tick, so a specific cause remains unknown.
* The larger study finished 28 of 46 stages across the cumulative campaign. No new general-command teachers, students, controlled recovery or 3,179-condition comparison came from this retry. The [general-command results](../research/README.md) remain Ubuntu evidence.

A follow-up should log both array shapes, first nonfinite coordinate and tick, and compare fresh workers under each setting separately before scaling up. Keep the original parity and exact restart criteria.

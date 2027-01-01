# Does a mixed training advantage survive the zero-delay control?

**At 40 ms, the mixed policy passed more starts after MJX CPU training. It already had a larger advantage at zero delay.** Native training showed the reverse pattern. Its mixed policy passed fewer starts at 40 ms, but the deficit narrowed relative to zero delay.

Each cell below uses calibrated prediction and the same 20 starts per training seed. The first three numbers are mixed minus clean passes out of 20. Multiply each by five to obtain percentage points (pp). The last column spans the three means obtained by dropping one entire training seed at a time.

| Training simulator | Delay comparison | Seeds 0, 1, 2 | Mean (pp) | Sample SD (pp) | Omit one seed (pp) |
|---|---|---:|---:|---:|---:|
| Native | 0 ms | 0, −3, −6 | −15.00 | 15.00 | −22.5 to −7.5 |
| Native | 20 ms | 0, −1, −6 | −11.67 | 16.07 | −17.5 to −2.5 |
| Native | 40 ms | 0, −2, −1 | −5.00 | 5.00 | −7.5 to −2.5 |
| Native | 40 minus 0 ms | 0, +1, +5 | +10.00 | 13.23 | +2.5 to +15 |
| MJX CPU | 0 ms | +3, +1, +2 | +10.00 | 5.00 | +7.5 to +12.5 |
| MJX CPU | 20 ms | +3, −1, +1 | +5.00 | 10.00 | 0 to +10 |
| MJX CPU | 40 ms | +3, 0, +2 | +8.33 | 7.64 | +5 to +12.5 |
| MJX CPU | 40 minus 0 ms | 0, −1, 0 | −1.67 | 2.89 | −2.5 to 0 |
| MJX CPU minus native | 40 minus 0 ms | 0, −2, −5 | −11.67 | 12.58 | −17.5 to −5 |

**Why keep the control?** Native seed 2 went from 17 clean and 11 mixed passes at zero delay to 15 clean and 14 mixed at 40 ms. Its gap narrowed by five passes. This one seed contributed five of the six passes of improvement in the native contrast. Omitting it lowers the mean change from +10 to +2.5 pp. MJX seed 0 gained three passes at both delays, leaving zero change. Without prediction or clock correction, every actor failed at 40 ms. This floor masks differences between fits.

[All 33 contrasts](sensitivity.csv) include the nominal, clock-only and unaware controls. The rows marked `40-0` or `20-0` subtract the zero-delay gap within each training seed. The `mjx-minus-native` rows subtract matched native contrasts before computing spread. Each seed receives equal weight. Sample SD uses two degrees of freedom. Omission ranges describe sensitivity to these particular seeds and carry no confidence level.

**Scope.** These are three matched training seeds, with 12 fitted policies and 2,160 evaluations on 20 reused development starts. Native MuJoCo scored every policy. Repeated starts, the nine evaluation settings and the two training simulators do not expand the number of training seeds. The [equal plant budgets](../../docs/experiments/m2-paired.md) allow extra forecast work for mixed training. Ceiling effects, the reused grid and the [training simulator discrepancy](../../docs/engineering/backends.md) limit causal interpretation. A confirmatory study should freeze the zero-delay and delayed outcomes, checkpoint, forecast rule, seeds and fresh starts before fitting. This recount adds no new runs or GPU evidence.

## Recount from the repository root

```bash
python3 -I -B -S results/uncertainty/check.py
python3 -I -B -S results/uncertainty/test_check.py
```

The standard-library checker verifies six [pair manifests](../paired), CPU settings, budgets, common starts, no pushes, endpoint gait decisions and the published paired gains and losses. It regenerates the CSV in memory and compares its bytes. Add `--emit` to the first command to print the CSV. The tests include a changed budget, altered reset, invalid gait flag, push, duplicate and missing trial.

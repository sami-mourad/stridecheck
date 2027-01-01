# M2 · Where native MuJoCo and MJX CPU diverge

[Documentation](../README.md) / [Engineering](README.md)

[Training design](../experiments/m2-paired.md) · [Physics gate](mjx.md) · [Six comparisons](../../results/paired/backends/report.json) · [Update histories](../../results/paired/backends/training.csv) · [Release](reproduce.md)

**The ranking depends on the training simulator.** At 40 ms, native training favored the clean recipe by three passes across the three seeds. MJX CPU training favored mixed by five. The mixed advantage on MJX was already six at zero delay. These results support keeping the predictor as a control and reporting both training backends. They give little evidence that exposure to delay during training was the reason for the higher MJX score.

For the [later Tesla T4 comparison](../../results/t4/README.md), the same native scorer recorded 51 clean passes and 52 mixed passes at 40 ms. All three T4 pairs finished before the separate restart experiment.

## What actually changed

The physical transition inside the training loop uses native MuJoCo or MJX on CPU. Both use the same motion, seeds, 64 lanes, eight ticks per update, 640 updates, 327,680 physical transitions per fit and 5,120 optimizer steps per network. Torch optimization and native queue prediction stay on CPU. The mixed recipe spends another 409,600 forecast transitions per fit. Every reported walk uses the same independent native MuJoCo evaluator, frozen update 640 and the same 20 initial conditions. A GPU played no part in these measurements.

Each cell shows **clean-trained / mixed-trained** gait passes with calibrated prediction. At zero lag both controllers use the current state. The last column subtracts the zero-lag mixed advantage from the 40 ms advantage, in passes per 20. Negative values mean that the mixed advantage shrank or its deficit grew.

| Training plant | Seed | 0 ms | 20 ms | 40 ms | Change in advantage |
|---|---:|---:|---:|---:|---:|
| Native | [0](../../results/paired/seed-0/report.json) | 20 / 20 | 20 / 20 | 20 / 20 | 0 |
| Native | [1](../../results/paired/seed-1/report.json) | 18 / 15 | 19 / 18 | 18 / 16 | +1 |
| Native | [2](../../results/paired/seed-2/report.json) | 17 / 11 | 17 / 11 | 15 / 14 | +5 |
| **Native total** | | **55 / 46** | **56 / 49** | **53 / 50** | **+6 across 60** |
| MJX CPU | [0](../../results/paired/mjx-seed-0/report.json) | 15 / 18 | 15 / 18 | 15 / 18 | 0 |
| MJX CPU | [1](../../results/paired/mjx-seed-1/report.json) | 18 / 19 | 20 / 19 | 19 / 19 | −1 |
| MJX CPU | [2](../../results/paired/mjx-seed-2/report.json) | 18 / 20 | 19 / 20 | 18 / 20 | 0 |
| **MJX CPU total** | | **51 / 57** | **54 / 57** | **52 / 57** | **−1 across 60** |

Read seed 2 carefully. On native the deficit narrowed from six to one. This gives a positive interaction even though mixed still lost at 40 ms. On MJX, mixed walked on all 20 starts at every delay and gained two at both endpoints. A high absolute score can coexist with zero interaction. The 20 starts share one set of weights. There are only three training seeds per recipe and backend, with a reused development grid and possible ceiling effects.

Across both arms, zero lag and four inference rules at each nonzero lag, each seed contributes 360 matched comparisons. All 1,080 trajectory digests differed between training backends. **187 gait decisions changed** (58, 44 and 85 by seed). Some failures reach the time cap and miss a gait criterion. At 40 ms with calibration the MJX seed-0 clean actor had three falls and two further misses. Count the [gait conditions](../experiments/m2-gait.md) separately. At 40 ms with no correction, both training recipes on both simulators passed **0/60**. The mixed recipe alone did not solve that setting.

## Trace the first difference

The [original gate](../../results/paired/backends/parity.json) asks how well the two engines reproduce a prescribed action tape. It passed 2,250 identical-input steps with a maximum generalized velocity difference of 3.64 × 10⁻¹³. A policy exploring during training visits other states.

The [training probe](../../src/stridecheck/delay/prefix.py) replays the first eight real updates of each fit. It checks those metrics against the 12 recorded histories. It also calls native MuJoCo on **each MJX state, applied action and dynamics tuple**, even after the two learning trajectories separate. Of 24,576 such one-step checks, **23** exceeded the same 10⁻⁶ velocity tolerance. None changed a foot-contact flag in the identical-input check. The largest velocity gap among all 23 was 0.10003. The counts below refer to the first crossing within each pair.

| Seed and recipe | First tick / lane | Velocity gap | First actor difference, update | First difference in falls per update |
|---|---:|---:|---:|---:|
| 0 clean | 43 / 22 | 0.023625 | 6 | 17 |
| 0 mixed | 16 / 57 | 0.001639 | 2 | 26 |
| 1 clean | 21 / 35 | 0.006501 | 3 | 25 |
| 1 mixed | 27 / 7 | 0.002846 | 4 | 26 |
| 2 clean | 31 / 60 | 0.014393 | 4 | 14 |
| 2 mixed | 16 / 28 | 0.000752 | 2 | 18 |

**Follow seed 0, mixed.** In [train.py](../../src/stridecheck/delay/train.py), find `z = simulator.step(x, applied, p)`. At tick 16 of the run, lane 57, the two applied commands still agree. The velocity difference coincides with a reward difference of about 0.000221. The return estimator works backwards through the eight-tick batch. That change affects the recorded advantage as far back as tick 9. No command at tick 9 used future information. PPO fits shared parameters to the collected batch, and the first actor difference appears at update 2. At tick 17 the first differing applied command is in lane 0. Other lanes can respond because the weights are shared. See [recorded examples and event order](../../results/paired/backends/prefix.json). Ticks start at 1 and lanes at 0.

## Test a mechanism

The constraint solver repeatedly chooses a direction and searches for a step length along it. The model gives each process a separate iteration limit. The [solver experiment](../../scripts/sweep_solver.py) selected the first crossing in each of the six pairs and replayed it under four settings. Each row uses the same six inputs.

| Outer iterations | Line-search iterations | Above 10⁻⁶ | Largest velocity gap |
|---:|---:|---:|---:|
| 5 | 5 | 6/6 | 0.023625 |
| 25 | 5 | 6/6 | 0.023625 |
| 5 | 25 | 0/6 | 3.94 × 10⁻¹⁴ |
| 25 | 25 | 0/6 | 3.94 × 10⁻¹⁴ |

In the [replays](../../results/paired/backends/solver.json) the native velocities changed with the longer search and MJX velocities stayed fixed. This identifies a sensitivity to the line-search budget for these six selected inputs. The first crossings are a diagnostic sample. The remaining 17 crossings, later solver paths and final gait decisions need their own controls. Agreement alone cannot establish which trajectory is more accurate.

For a second check, [six short native fits](../../scripts/probe_linesearch.py) changed only the training plant's line-search limit to 25. Relative to standard MJX, the first difference in mean training reward moved from updates **6, 2, 3, 4, 4, 2** to **12, 9, 24, 20, 13, 12** in table order. All six update-80 actor archives still differed from MJX. These [80-update diagnostics](../../results/paired/backends/longer.json) leave the full fits and the scorer untouched. A follow-up could cross solver budgets and backends through update 640 on new seeds, with the scorer and fixed checkpoint specified beforehand.

## Verify or reproduce

With the [research environment](reproduce.md) active, check the shipped histories, probe manifests, 2,160 evaluations and recomputed summaries. The first command is a recount. The second shows every changed decision for one pair.

~~~bash
python scripts/audit_backends.py results/paired/backends --verify
python scripts/pair_ppo.py results/paired/mjx-seed-2 --verify --reference results/paired/seed-2
~~~

For an independent CPU rerun of the diagnostics, use a fresh directory. The gate and probes take compilation time. The original fits can be inspected separately.

~~~bash
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=runs/diagnosis-01
python scripts/check_delay_mjx.py "$D/parity"
python scripts/probe_backends.py "$D/probe" --parity "$D/parity" --execute
python scripts/sweep_solver.py "$D/probe/prefix.json" "$D/probe/solver.json" --execute
python scripts/probe_linesearch.py "$D/probe/longer.json" --execute
~~~

For a fresh MJX CPU pair use that same gate and change `s` for each seed. Use the corresponding [native procedure](../experiments/m2-paired.md) for a local native replication.

~~~bash
s=1
F="$D/mjx-$s"
for arm in clean mixed
do
  python scripts/run_delay.py fit "$F/$arm" --backend mjx --parity "$D/parity" --regime "$arm" --seed "$s" --threads 4 --execute || break
done
python scripts/pair_ppo.py "$F/comparison" --clean "$F/clean" --mixed "$F/mixed" --workers 2 --execute
python scripts/pair_ppo.py "$F/comparison" --verify --reference "results/paired/mjx-seed-$s"
~~~

The [full release plan](../../scripts/release.py) runs all twelve fits and joins them to their own probes and gate. A different machine can yield different metrics. Preserve divergences and check the versions, gate, seed and source before interpreting them. On Colab, compare MJX GPU to MJX CPU first, then compare against native CPU. Device, driver and package variation can all contribute. The solver diagnostics above use CPU training states. The [T4 comparison](../../results/t4/README.md) covers training and native evaluation separately.

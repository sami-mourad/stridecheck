# Can the student walk when the donor changes?

[Protocol frozen before fitting](protocol.md) · [Measured changes by donor](paired.csv) · [Execution times](receipt.json) · [Source and runtime](plan.json)

**Every teacher passed all eight starts at every delay. The students matched them at 20 ms but lost seven passes at 40 ms.** The largest loss came from donor 1. At 40 ms its two students passed five and six starts, a mean deficit of 31.25 percentage points. The other two donors each showed a 6.25-point deficit. Playback never passed. A fixed zero-delay head passed only once across the delayed conditions.

The [original transfer study](../walking/report.json) used one teacher and four starts. This extension uses three archived native PPO teachers at update 480. It refits two public-observation students per teacher and scores seven arms on the same eight new development starts at each motor delay. There are **three donors, six student fits and 504 evaluations**. The two fit seeds share their training reset schedules across donors. The eight evaluation starts recur throughout.

## Gait passes per eight starts

Pairs list student fit 11 then fit 29. The last three columns are the mean difference in pass rate between each student and the named control, in percentage points. Compute changes within a donor and delay, then average the two fits equally. Each teacher is evaluated once per start and delay. Its count is repeated across the two paired comparisons in the CSV.

| Donor | Delay | Teacher | Students | Playback | Fixed head | Δ teacher | Δ playback | Δ fixed head |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 ms | 8 | 8 / 8 | 0 / 0 | 8 / 8 | 0 | +100 | 0 |
| 0 | 20 ms | 8 | 8 / 8 | 0 / 0 | 1 / 0 | 0 | +100 | +93.75 |
| 0 | 40 ms | 8 | 7 / 8 | 0 / 0 | 0 / 0 | −6.25 | +93.75 | +93.75 |
| 1 | 0 ms | 8 | 8 / 8 | 0 / 0 | 8 / 8 | 0 | +100 | 0 |
| 1 | 20 ms | 8 | 8 / 8 | 0 / 0 | 0 / 0 | 0 | +100 | +100 |
| 1 | 40 ms | 8 | 5 / 6 | 0 / 0 | 0 / 0 | −31.25 | +68.75 | +68.75 |
| 2 | 0 ms | 8 | 8 / 7 | 0 / 0 | 8 / 7 | −6.25 | +93.75 | 0 |
| 2 | 20 ms | 8 | 8 / 8 | 0 / 0 | 0 / 0 | 0 | +100 | +100 |
| 2 | 40 ms | 8 | 7 / 8 | 0 / 0 | 0 / 0 | −6.25 | +93.75 | +93.75 |

The [student](../../src/stridecheck/walking/student.py) fits a separate affine map at each tick for each lag. It uses 57 public sensor features and a clock. A detector uses early joint velocities to select the response head. The calibrated teacher sees the queue and model. Playback retains the detector and emits the selected head’s mean action with the feedback correction removed. The fixed-head control keeps feedback and always uses the zero-delay head.

**One failure to inspect.** On [donor 0](episodes-0.json), start 61007 at 40 ms, fit 11 picked the correct head and still fell at tick 144. It progressed 1.188 m with tracking RMSE 0.528 m/s. The teacher and fit 29 passed that same start. Across the 144 full-student episodes, the final head matched the delay every time. Four episodes ended early and four more missed the gait screen at the time cap. [Donor 1](episodes-1.json) and [donor 2](episodes-2.json) retain every failure too.

The [gait screen](../../docs/experiments/m2-gait.md) requires sustained alternating support, progress, low slip, tracking and survival. These straight-line episodes use one surface and no push. The experiment tests transfer across three existing policies under a fixed development protocol. It adds no new PPO training seeds, external test set, hardware results or recovery measurements.

## Verify or repeat

From the repository root, the independent standard-library checker verifies source and input hashes, trial coverage, shared reset identities, budget records, endpoint decisions and the paired table. The tests also compare both refit ledgers for donor 0 with their [original measurements](../walking/training.json).

```bash
python3 -I -B -S results/replication/check.py
python3 -I -B -S results/replication/test_check.py
```

To refit and score with the [Ubuntu research environment](../../docs/engineering/reproduce.md), choose a fresh destination. The runner writes measurements and model fingerprints only. The final check compares every episode and training ledger with this run. On another CPU use `--emit` on the checker to inspect recomputed contrasts if exact reproduction fails.

```bash
D=runs/transfer-replication-01
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B results/replication/run.py "$D"
python3 -I -B -S results/replication/check.py "$D"
```

On Linux x86-64 with Python 3.12.3, MuJoCo 3.3.7 and NumPy 2.2.6, elapsed time was **249.3 s** after setup of the output directory. The six sequential fits took 159.4 s in total. Scoring took 86.5 s. The remainder covers loading the donors, constructing the shared basis and recording evidence. These timings exclude installation and imports.

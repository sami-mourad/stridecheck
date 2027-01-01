# M2 · Does training with delayed actions help at equal budget?

[Documentation](../README.md) / [Experiments](README.md)

[Rehearsal](../engineering/reproduce.md) · [Gait rule](m2-gait.md) · [Forecast mechanics](m2-delay.md) · [M5 controlled response](m5-hand-loads.md)

**Decision.** Keep the clean-trained phase actor with calibrated prediction as the comparison to beat. With the predictor fixed at test time, changing training from zero delay to mixed delays gave no net gain on the three native fits at 40 ms. There were individual gains and regressions. The earlier 480-update clean actor remains a separate reference.

## The question and the intervention

Take the same planned trajectory, local response geometry and policy family. Draw a training seed. Initialize the 5 × 5 deterministic schedule at zero. Run the same PPO loop twice with the same rollout length, learning rate, initialization, reward, exploration and minibatch schedule. In one run every target reaches the motor immediately. In the other the controller must issue targets for three queues while using the same calibrated predictor available at evaluation. No pushes occur in this comparison. Freeze update 640 regardless of the training curve. Evaluate each actor with *each* inference rule on the same 20 starts at each lag.

| Budget per model | Clean training | Mixed training |
|---|---:|---:|
| Parallel lanes at 0 / 20 / 40 ms | 64 / 0 / 0 | 16 / 16 / 32 |
| Plant ticks at those lags | 327,680 / 0 / 0 | 81,920 / 81,920 / 163,840 |
| Updates × lanes × ticks | 640 × 64 × 8 | 640 × 64 × 8 |
| Adam calls per network | 5,120 | 5,120 |
| Additional forecast ticks during training | 0 | 409,600 |

The forecast consumes the 16 one-tick and 32 two-tick queues each physical tick. Its cost is 80 × 8 × 640. Both recipes also use 250 reference ticks and 31,500 linearization steps. Matching experience leaves compute unequal. Different failures trigger different resets. Identical seeds align initialization and sampling rules without guaranteeing identical training trajectories.

**Inspect the implementation.** In [train.py](../../src/stridecheck/delay/train.py), `Immediate.project` returns current state and tick. `Immediate.issue` returns the sampled command. In [control.py](../../src/stridecheck/delay/control.py), `Lanes.project` advances a copy through already committed commands. `Lanes.issue` advances the real queue. Both return to the same `simulator.step`, reward, advantage and optimizer code. Seven checkpoints save training accounting. [pair_ppo.py](../../scripts/pair_ppo.py) loads and verifies both fits before [paired.py](../../src/stridecheck/delay/paired.py) evaluates the final schedules with independent native MuJoCo simulation.

## Matched outcomes

Each entry gives **clean-trained / mixed-trained** pass counts out of 20. The unit of training replication is a seed. Starts 1001–1020 are reused across arms, conditions and seeds. They are a development grid. This comparison was designed after seeing the earlier results.

| Inference at test time | Delay | [Seed 0](../../results/paired/seed-0/report.json) | [Seed 1](../../results/paired/seed-1/report.json) | [Seed 2](../../results/paired/seed-2/report.json) |
|---|---:|---:|---:|---:|
| Shared zero-lag control | 0 ms | 20 / 20 | 18 / 15 | 17 / 11 |
| Calibrated forecast | 20 ms | 20 / 20 | 19 / 18 | 17 / 11 |
| Nominal model | 20 ms | 20 / 20 | 19 / 17 | 18 / 10 |
| Advance clock only | 20 ms | 3 / 8 | 0 / 3 | 2 / 0 |
| No correction | 20 ms | 2 / 6 | 1 / 3 | 0 / 0 |
| Calibrated forecast | 40 ms | 20 / 20 | 18 / 16 | 15 / 14 |
| Nominal model | 40 ms | 18 / 18 | 15 / 15 | 12 / 9 |
| Advance clock only | 40 ms | 0 / 0 | 0 / 0 | 0 / 0 |
| No correction | 40 ms | 0 / 0 | 0 / 0 | 0 / 0 |

The four rules coincide at zero lag. Scoring that control once gives 9 settings × 20 resets × 2 fits × 3 training seeds = **1,080 native evaluation episodes**. Calibrated prediction gets the true simulated mass and gains. Nominal prediction uses defaults. Both use full pose, velocity, phase and the known queue. Clock advance changes only the phase. The unaware controller uses neither adjustment.

At 40 ms with calibration, mixed training gained three and lost six of the paired successes. A net change of −3/60 hides those nine reversals. On seed 2, for example, starts 1006, 1014 and 1018 passed only under mixed training. Starts 1001, 1004, 1011 and 1016 passed only under clean training. At 0 ms mixed training gained none and lost nine. At 20 ms with calibration it gained one and lost eight. Read the full [seed-2 episodes](../../results/paired/seed-2/episodes.json) for support events, falls, progress and tracking error. A tie in the binary gait flag can conceal a large difference in progress.

The 40 ms failure without a forecast is consistent across the six fits. This result supports the value of the supplied state predictor under these assumptions. It leaves open the value of a mixed training distribution under lag uncertainty, changes in gains or imperfect observation. At 20 ms some gains under weaker inference are worth testing on an independently chosen grid. Three learning seeds make a poor basis for a population-level robustness claim.

## Reproduce one pair

Use [the Ubuntu research environment](../engineering/reproduce.md). Leave off `--execute` to preview. Use a fresh path for every independent pair.

~~~bash
D=runs/pair-0
python scripts/run_delay.py fit "$D/clean" --regime clean --seed 0 --threads 4 --execute
python scripts/run_delay.py fit "$D/mixed" --seed 0 --threads 4 --execute
python scripts/pair_ppo.py "$D/comparison" --clean "$D/clean" --mixed "$D/mixed" --workers 2 --execute
python scripts/pair_ppo.py "$D/comparison" --verify --reference results/paired/seed-0
~~~

Use seeds 1 and 2 with their corresponding paths for the other pairs. For MJX, run [the parity gate](../engineering/mjx.md) and pass `--backend mjx --parity PATH` to both fits. On a GPU worker also supply `--gpu` to the gate and both fits. The pair must share the seed, backend, source, host, parity receipt and optimization schedule. The two-update `--smoke` is excluded. The public reference can be recounted with `python scripts/pair_ppo.py results/paired/seed-0 --verify`. Verification checks recorded endpoints, pairing, source and summaries. Training is a separate operation.

The older seven delay receipts retain their original trainer digest. All 21 mixed native checkpoint archives regenerated for this study matched those earlier actors byte for byte. The current clean control has a distinct protocol label. Never pair a cached earlier release fit with a new clean fit.

## Backend check

The [full seed-0 MJX CPU pair](../../results/paired/mjx-seed-0/report.json) adds two fresh fits and 360 native evaluation episodes. The one-step physics gate passed 2,250 comparisons, with no contact or fall mismatches. The mixed actor file matched the earlier MJX seed-0 reference. With calibrated prediction the new clean-trained actor passed **15/20** and the mixed-trained actor passed **18/20** at each of 0, 20 and 40 ms. The three gains were starts 1001, 1004 and 1008 at every lag. The 40 ms gain minus the clean gain is zero. A better overall seed-0 fit can explain these results without a specific improvement in delay handling.

At the same seed, changing the training simulator from native MuJoCo to MJX on CPU changed all 360 trajectory digests and 58 gait classifications across the comparison. All evaluations still used the native simulator. Recount that difference with `python scripts/pair_ppo.py results/paired/mjx-seed-0 --verify --reference results/paired/seed-0`. Seeds 1 and 2 changed another 44 and 85 gait decisions. [All three CPU pairs and the solver diagnostics](../engineering/backends.md) are available. The [three T4 pairs](../../results/t4/README.md) added one mixed pass at 40 ms. Seed 2 accounted for both the positive adjusted margin and the entire gain at 20 ms.

Compare input identities and device first, then trajectory digests, walking flips, matched gains and losses. The optimizer, prediction and all final scoring run on CPU in both paths. Floating-point differences can change contact and learning trajectories. A matched one-tick physics test cannot guarantee identical trained weights.

# Do mixed-delay policies lose fewer walks under a push?

**An exploratory result from six frozen policies.** At 40 ms, clean training passed 51/60 walks without a push and 32/60 with one. Mixed-delay training went from 52/60 to 48/60. Its smaller loss also appeared at zero delay. This suggests a question about disturbance tolerance, with little evidence that the advantage depends on actuator delay.

## Compare the same starts

The [original T4 study](../README.md) trained three pairs of PPO policies with MJX physics on GPU. Neither arm trained with pushes. For this follow-up, native MuJoCo on Ubuntu evaluated the same update-640 policies with calibrated prediction. We used two existing conditions from the [evaluation schedule](../../../src/stridecheck/delay/evaluate.py) after inspecting the original results. We added no training seeds.

Each entry shows **clean / mixed** out of 60, using the same 20 resets across three training seeds. The last column uses a different set of starts.

| Delay | Matched, no push | Matched, pushed | Survived all five seconds when pushed | Additional, no push |
|---|---:|---:|---:|---:|
| 0 ms | 53 / 53 | 35 / 50 | 49 / 50 | 52 / 54 |
| 20 ms | 50 / 54 | 33 / 53 | 46 / 53 | 50 / 57 |
| 40 ms | 51 / 52 | 32 / 48 | 46 / 51 | 51 / 52 |

**Matched pushes.** For resets 1001–1020, compare each pushed walk with the calibrated unforced [original episode](../episodes.csv) under the same training seed, arm, delay and start digest. The [simulator](../../../src/stridecheck/world.py) samples a horizontal pelvis force per reset, each component between −65 and +65 N. On this grid the first affected tick ranged from 27 to 76 counting from zero. All 360 pushed trials received the full three ticks (60 ms). The directions, onset and magnitude vary across resets and repeat across arms. The impulse magnitude ranged from 0.675 to 4.628 N·s. The task was a 0.5 m/s straight command with friction 0.8.

For each arm, subtract pushed passes from unforced passes. At 40 ms this gives a net loss of 19 for clean and four for mixed. Subtracting the losses gives **15/60**, or 25 percentage points. The three seed pairs contributed 3, 6 and 6 passes out of 20. The same contrast gave 15/60 at zero delay and 16/60 at 20 ms. A delay-specific benefit would need to explain why the advantage already appears without delay.

**What explains the 16 extra passes at 40 ms?** Mixed training yielded five more survivors and eleven fewer survivors who missed the gait screen. Among survivors, 14 clean and three mixed trials exceeded the planar velocity error limit. All met the other gait criteria. Rescoring the same pushed trials with every other rule fixed gives this post hoc sensitivity check.

| Velocity RMSE limit | Clean passes | Mixed passes | Mixed minus clean |
|---|---:|---:|---:|
| 0.29 m/s | 8/60 | 26/60 | +18 |
| 0.30 m/s (original) | 32/60 | 48/60 | +16 |
| 0.31 m/s | 38/60 | 50/60 | +12 |

The direction persists across these limits, while the number of passes changes substantially. This experiment measures five-second gait after a disturbance. The [separate M5 protocol](../../../docs/experiments/m5-pushes.md) measures return to a tracking band after a fixed 45 N push.

**Additional starts.** Resets 1101–1120 test the two policies without pushes. At 40 ms the arms again differed by one pass. These starts cannot substitute for the matched unforced controls because their initial conditions differ. All starts remain development data. A confirmatory study should predefine the comparison and use fresh training seeds, starts, push timings and directions.

## Verify the comparison

From the repository root, use Python 3.11–3.13.

~~~bash
python3 -I -B -S results/t4/push/check.py
~~~

The [checker](check.py) reads [720 episode summaries](episodes.csv) and 360 existing controls, validates trial coverage, recomputes gait from recorded measurements and checks paired starts and pulse schedules. The CSV includes recorded impulse and duration. Force components and onset were reconstructed from the seeded simulator parameters during extraction. The [receipt](receipt.json) identifies the source returns, model files, training plans and tables by digest.

The 720 rows include 240 previously inspected seed-0 episodes. Of those, 120 mixed episodes also appear in the earlier hosted benchmark. The other two pairs contribute 480 further evaluations. A second Ubuntu replay of all six frozen actors reproduced all 720 local episode records exactly. The public checker recounts the extract. Replaying those actors requires the original checkpoints, which are excluded from the release.

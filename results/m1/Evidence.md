# StrideCheck M1 · What the time limit concealed

![All 162 trials reached one second upright. With a longer limit the last fall occurred at 3.34 seconds.](StrideCheck_M1.png)

The custom biped made one decision every 20 ms. In the 50-tick evaluation, all 162 trials reached the cap upright. In the 250-tick evaluation, every trial reached the fall criterion. The first fall was on transition 102 and the last on transition 167. Both runs used the same learned weights.

## Reproduce the numbers

Download [check_horizons.py](check_horizons.py) and [m1_pairs.csv](m1_pairs.csv) into one folder and run the following command there. Python 3.11 or later is sufficient. No ML packages, network access or simulator are required.

~~~bash
python check_horizons.py
~~~

The checker validates the prespecified grid, unique keys, ending flags, exposure windows and agreement of observed durations up to the short cap. It reports 162/162 and 0/162 reaching the two caps upright, and 27/81 and 81/81 scheduled pushes beginning. Counts can be recomputed from the extract. Checking the underlying archive requires the original files.

If you have both original evidence directories under one root, supply its path as an argument. The checker then verifies the two episode-file digests, the teacher and student identities in both manifests and the extracted fields against both raw records. This option targets the exact archived run. A newly trained model can have different bytes.

~~~bash
python check_horizons.py /path/to/M1_verified
~~~

## Read one row

Each row pairs a short and a long trial by controller, reset seed, friction, added delay in milliseconds and push multiplier. There are 3 controllers × 3 resets × 3 friction settings × 3 delays × 2 push settings = 162 rows. Repeated evaluations of the same fit do not provide independent training replications.

| Field | Meaning |
|---|---|
| policy | Neutral posture feedback, PPO teacher or exported temporal student |
| seed | Reset 201, 202 or 203. The PPO training seed was 0. |
| friction | Ground friction coefficient 0.4, 0.8 or 1.2 |
| delay_ms | Added action queue of 0, 20 or 40 ms |
| push_scale | 0 disables the pulse. 1 assigns it. |
| push_tick | Zero-based onset tick or −1 if disabled |
| steps_50, steps_250 | Number of completed control intervals at each cap |
| fell_50, fell_250 | 1 if the fall condition fired, 0 for a time limit |
| push_ticks_50, push_ticks_250 | Number of observed push intervals, from 0 to 3 |

For example, onset tick 53 starts at 1.06 seconds. The 50-tick run ends before that time. A trial assigned that push contributes to the assigned count but cannot tell us whether the controller could recover from it.

The curve shows the number of five-second trials whose fall time is strictly later than each plotted time. All three controllers are pooled to illustrate the effect of the observation window. A fall is recorded when pelvis height drops below 0.55 m or pelvis upright alignment drops below 0.45. The chart does not attribute the falls to the push. Every unpushed trial also fell.

The no-prior teacher used a single short CPU fit, four simulated environments, 16 ticks per rollout and two updates. The student used 128 training labels. These results establish a limitation of a short evaluation on those controllers. They cannot establish the performance of a converged walking policy or transfer to physical hardware.

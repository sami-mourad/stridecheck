# M2 results · Learning a five-second walk

[Reproduce and debug](../../docs/phase.md) · [Per-reset results](episodes.csv) · [Learning curves](learning.csv) · [Offline check](check.py) · [Personal tally](../research/tally.csv)

**Three PPO fits each passed 20/20 additional nominal starts.** All three started at zero deterministic command and learned to activate and stabilize a known motion. This conclusion applies to a full-state controller on the synthetic StrideCheck body. The offline motion, clock and model-based corrections carry much of the structure of walking.

![Pass counts at nine checkpoints and five evaluation conditions](phase.png)

## Matched comparison

The final checkpoint was fixed at update 480 for all six fits before the additional grid was scored. Each row uses the same twenty starts, 1001–1020. The training seeds index three repetitions. The matched task-only arm has the same reference, physics features, optimizer and budget. It omits all tracking bonuses together. This comparison cannot isolate the contribution of a single bonus.

| Training reward and seed | Clean | Pulse | 20 ms | 20 ms + pulse | 40 ms |
|---|---:|---:|---:|---:|---:|
| Tracking 0 | 20 | 20 | 7 | 4 | 0 |
| Tracking 1 | 20 | 19 | 4 | 1 | 0 |
| Tracking 2 | 20 | 17 | 5 | 6 | 0 |
| Task only 0 | 0 | 0 | 0 | 0 | 0 |
| Task only 1 | 0 | 0 | 0 | 0 | 0 |
| Task only 2 | 0 | 0 | 0 | 0 | 0 |

The clean start set also gave **0/20** at initialization, with neutral targets, with the simple gait oscillator, with the planned commands, and with each final policy reduced to its learned amplitude schedule. A fixed controller using full motion amplitude and −0.25 on each of the four physical response features passed **9/20**. Each tracking fit retained those nine passes and gained eleven. A pulse applies external force over three ticks. Delay queues commands for one or two ticks. Neither stress was used for training.

The [existing screen](../../src/stridecheck/gait.py) requires surviving 250 ticks, at least four sustained support switches spanning both halves, forward travel ≥1.25 m, foot contact on ≥90% of ticks, mean slip ≤0.15 m/s and planar velocity RMSE ≤0.30 m/s. Across all three clean tracking fits, travel ranged from 1.588 to 1.646 m, with 9–10 switches, contact fractions of 0.992–0.996 and slip of 0.024–0.045 m/s. RMSE ranged from 0.2823 to 0.2922 m/s. A post hoc tighter cutoff of 0.29 would retain 49 of the 60 paired measurements. The official cutoff stayed at 0.30. Mean forward displacement per second was 0.319 m/s against a requested 0.50 m/s. These policies walk but still undershoot the command.

## Learning and limitations

* On development starts 81–85, tracking seeds 0, 1 and 2 first passed all five at saved updates 320, 480 and 240. Seed 2 dropped to four at 320 before recovering. All task-only fits stayed at zero. Start 81 generated the motion. The additional starts vary reset pose, target and dynamics within the same distribution. This is a development probe. The separate review starts 301–303 remain unused.
* Each final tracking actor used mean motion amplitude between 0.994 and 1.000 over 250 ticks. The feedback-off comparison matters because the prior itself already contains a walk. These results support learning to use the prior and stabilize it, without any PPO-from-scratch or arbitrary-command claim. The four direction features come from linearizing the simulator around this particular motion. Their construction costs 31,500 simulator transitions and the prior was obtained by an earlier search. Training-step totals exclude both costs.
* An exploratory [motor-space fit](direct.json) also improved from zero to twenty clean passes at update 1200. That fit kept the planned command fixed and learned 11 motor corrections using 45 phase and balance features, without the four response matrices. It used 2,457,600 training ticks and one training seed. This follow-up was chosen after observing development performance. It cannot establish which policy class is more efficient.
* [All 13 pilot fits](pilots.csv) retain 97 checkpoints × five starts, including failures and reversals. Together the pilots allocated 13,844,480 training ticks, including padding in two trials with held actions. The final design follows pilot 13. The main seed-0 tracking fit repeats that pilot design and seed. It is not an additional independent confirmation. No gain from these experiments qualifies the original MJX teacher, student distillation, hardware transfer or indefinite walking.

## Recount and repeat

Run `python -I -S results/phase/check.py` to verify the six-fit grid and recount the recorded labels. The compact CSV omits contact traces. The underlying 1,740 labels were also checked from the switch lists in the full episode JSON. Run `python scripts/plot_phase.py` to regenerate the figure. For activation, controls, scoring, films and cross-host comparison see the [runbook](../../docs/phase.md).

[Plans](plans.json) capture code versions and settings. [Learning records](learning.csv) show cumulative training falls and caps, setup and elapsed time, checkpoints and actor digests. The primary fits each took about 29–38 s of training plus 4–7 s of setup on this CPU under concurrent load. These are local observations. The [four-thread repeat](repeat-diff.json) of the original six-thread tracking seed 0 matched all 290 scored CSV rows, including the action and state trace digests. This checks one local environment. GPU and hosted Colab agreement remain untested.

The companion evidence archive contains the original manifests, actor snapshots, scored JSON, films, exploratory sources and `pilots.md`. Use `direct_probe.py` from that archive with an unused output path to replay the motor-space check. The [tally](../research/tally.csv) leaves personal receipt fields empty.

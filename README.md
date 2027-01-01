# StrideCheck

**Can training with motor delays help a simulated biped withstand a push?** In an exploratory replay at 40 ms of delay, PPO policies trained without delay passed 51/60 walks. Policies trained with mixed delays passed 52/60. A 60 ms push widened that one-walk gap to 16, with **32/60 vs. 48/60** gait passes.

[**Download the 19-second replay (MP4)**](https://github.com/sami-mourad/stridecheck/releases/download/v0.1.1/StrideCheck-Push.mp4) · [Full comparison (PNG)](docs/figures/push-comparison.png) · [Trials and methods](results/t4/push/README.md)

<p align="center">
  <a href="https://github.com/sami-mourad/stridecheck/releases/download/v0.1.1/StrideCheck-Push.mp4">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/figures/push-comparison.png">
      <img src="docs/figures/push-replay.gif" width="640" alt="With a 40 ms motor delay, the same push makes the policy trained without delay fall at 2.68 s. The mixed-delay policy completes the five-second walk.">
    </picture>
  </a>
</p>

*One selected example, training seed 1 and start 1015.* Both policies finish without a push. The preview pauses to show the force, then holds the left policy’s final pose after its fall. The full video includes the unforced walks and the results across three training seeds and 20 shared starts.

[Experiments M1–M5](docs/experiments/README.md) · [Engineering](docs/engineering/README.md) · [Research](docs/research/README.md) · [Reference](docs/reference/README.md) · [Results](results/README.md)

## Check the headline result

Run these checks from a checkout with Python 3.11–3.13. They read stored trials and require no installation or GPU.

~~~bash
python3 -I -B -S results/t4/push/check.py
python3 -I -B -S scripts/first_result.py
~~~

The first command recounts the push comparison, including how sensitive the scores are to the velocity threshold. The second checks a **separate experiment** with three frozen walking policies. At 40 ms, forecasting the body state at command delivery raised gait passes from **0/60 to 60/60**. The forecast uses calibrated simulator state. How much can a student recover with sensors and a clock?

To generate new data, follow the [Ubuntu recipe](docs/engineering/reproduce.md) or [Colab instructions](notebooks/README.md#run-the-public-study-on-colab).

## What the controller learned

StrideCheck uses a synthetic 17-joint biped, a 50 Hz controller and five-second trials. A two-tick queue delays a motor command. An external force pushes the body. We can change either independently.

| Milestone | Experiment | Finding |
|---|---|---|
| M1 · Measurement | Extend the same 162 trials from one second to five | All survived one second. All fell before five. |
| M2 · Learning | Give PPO a planned motion, clock and feedback features. Add a phase-aligned tracking reward | At update 480 the task reward alone gave 0/60 walks and tracking gave 60/60 without delay. Playing the plan alone gave 0/20. |
| M3 · Information | Change the assumed delay while holding the physical delay at 40 ms | One frozen walking teacher passed 4/4 with the correct assumption and 0/4 under either shorter assumption. |
| M4 · Distillation | Fit two sensor-based students per teacher, then let each control the body | At 40 ms, six students passed 41/48. Playback without feedback and routing locked to zero delay each gave 0/48. |
| M5 · Recovery | Branch the same states into sham, brief and sustained 45 N lateral loads | Gait passes were 34, 33 and 0 out of 36. Only six starts qualified for the stricter recovery test. All six returned to the target band under both sham and brief force. |

![Survival at two horizons, the effect of forecasting, and clean versus mixed training on native and MJX CPU](docs/figures/horizon-and-delay.png)

Walking requires distance, alternating support, contact, slip and velocity checks. The successful tracking policies averaged **0.319 m/s** against a 0.50 m/s target. The [earlier walk-and-reach study](results/research/README.md) used a different teacher. It failed gait screening and all nine arms fell in all 81 transfer trials.

## Where the students still fail

The [teacher](docs/research/teacher-to-student.md) forecasts from simulator state. The students use 57 sensor channels and a reset clock, starting from standing with an empty motor queue. The first two students each passed 11/12 trials and fell on the same start. The replay shows that start alongside the teacher.

![Matched 40 ms replay from start 51004. The teacher finishes five seconds. The two students fall at 2.58 and 4.44 seconds.](docs/figures/transfer-replay.png)

![The original walking study varies the delay estimate, closes the feedback loop and branches the same starts under force](docs/figures/walking-transfer.png)

The [three-teacher follow-up](results/replication/README.md) used eight fresh starts and 504 evaluations across seven arms per teacher. Students selected the correct delay on **144/144** trials, yet eight walks failed. Four ended in falls and four missed gait criteria at the time limit. Five of the seven misses at 40 ms came from one teacher’s students. A next test would change only the earliest routing decisions to isolate the cost of identifying the delay.

## Does training with delay help?

The experiment in the opening video trained clean and mixed-delay PPO policies for 640 updates, with 327,680 physical transitions per fit. Mixed training spent another 409,600 simulator ticks forecasting. The table gives **clean / mixed gait passes out of 60**, using the same native MuJoCo evaluator, three training seeds and 20 starts per seed.

| Training backend | 0 ms | 20 ms | 40 ms |
|---|---:|---:|---:|
| Native MuJoCo CPU | 55 / 46 | 56 / 49 | 53 / 50 |
| MJX CPU | 51 / 57 | 54 / 57 | 52 / 57 |
| MJX Tesla T4 | 53 / 53 | 50 / 54 | 51 / 52 |

The advantage depends on the backend and seed. On T4, omitting seed 2 leaves a tie at 40 ms and reverses the change in margin relative to zero delay. [Inspect the paired counts](results/t4/README.md) and [CPU sensitivity analysis](results/uncertainty/README.md).

**What changed under a push?** In an [exploratory Ubuntu replay](results/t4/push/README.md), the same six T4-trained policies used a calibrated predictor. Neither group trained with pushes. At 40 ms, the push cost the clean group 19 gait passes and the mixed group four. The same difference of 15 appeared at zero delay. This suggests testing disturbance tolerance on fresh training seeds before attributing the effect to delay.

<p align="center">
  <img src="docs/figures/push-comparison.png" width="480" alt="At 40 ms, gait passes out of 60 drop from 51 to 32 under force for training without delay, and from 52 to 48 for mixed-delay training.">
</p>

## What reproduced across machines?

![Training time for paired PPO fits and CPU latency for ONNX student inference with observation handling](docs/figures/systems-evidence.png)

StrideCheck combines Python, MuJoCo, MJX, JAX/Flax, PyTorch and ONNX Runtime. The [engineering guide](docs/engineering/performance.md) separates training throughput, policy inference and command delivery.

* Replaying the six frozen T4 actors on Ubuntu reproduced **1,080/1,080** episode records. Retraining with MJX CPU changed 170 gait decisions relative to T4.
* All three T4 training pairs finished. A **separate, larger study stopped at 28/46 stages**. Two fits differed before checkpoint restoration. A deterministic retry stopped earlier at physics parity. [Failure record and next diagnostic](results/t4/README.md#what-stopped-the-larger-study).

These are simulation results for one planned motion, fixed delays and a narrow set of starts. Generalization to unseen commands, moving starts, changing latency and physical hardware remains open.

[Documentation map](docs/README.md) · [Offline walkthrough](notebooks/00_Start_Here.ipynb) · [MIT License](LICENSE)

# StrideCheck

**Can a simulated biped walk when its motor commands arrive 40 ms late?** Three trained policies failed all 60 trials. Forecasting the body state at command delivery raised that to **60/60 walks with the same frozen weights**. The forecast needs a calibrated simulator. How much of that behavior can a student recover with sensors and a clock?

![Matched 40 ms replay from start 51004. The teacher finishes five seconds. The two students fall at 2.58 and 4.44 seconds.](docs/figures/transfer-replay.png)

[Experiments M1–M5](docs/experiments/README.md) · [Engineering](docs/engineering/README.md) · [Research](docs/research/README.md) · [Reference](docs/reference/README.md) · [Results](results/README.md)

## Check the headline result

From a checkout with Python 3.11–3.13, run this command. It needs no installation or GPU.

~~~bash
python3 -I -B -S scripts/first_result.py
~~~

The checker matches training seed, reset and initial state across the recorded trials. It recounts the **0/60 → 60/60** change and the two student failures shown above. To generate new data, follow the [Ubuntu recipe](docs/engineering/reproduce.md) or [Colab instructions](notebooks/README.md#run-the-public-study-on-colab).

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

The [teacher](docs/research/teacher-to-student.md) forecasts from simulator state. The students use 57 sensor channels and a reset clock, starting from standing with an empty motor queue. The first two students each passed 11/12 trials and fell on the same start. The figure shows this first study.

![The original walking study varies the delay estimate, closes the feedback loop and branches the same starts under force](docs/figures/walking-transfer.png)

The [three-teacher follow-up](results/replication/README.md) used eight fresh starts and 504 evaluations across seven arms per teacher. Students selected the correct delay on **144/144** trials, yet eight walks failed. Four ended in falls and four missed gait criteria at the time limit. Five of the seven misses at 40 ms came from one teacher’s students. A next test would change only the earliest routing decisions to isolate the cost of identifying the delay.

## Does training with delay help?

A separate experiment trained clean and mixed-delay PPO policies for 640 updates, with 327,680 physical transitions per fit. Mixed training spent another 409,600 simulator ticks forecasting. The table gives **clean / mixed gait passes out of 60**, using the same native MuJoCo evaluator, three training seeds and 20 starts per seed.

| Training backend | 0 ms | 20 ms | 40 ms |
|---|---:|---:|---:|
| Native MuJoCo CPU | 55 / 46 | 56 / 49 | 53 / 50 |
| MJX CPU | 51 / 57 | 54 / 57 | 52 / 57 |
| MJX Tesla T4 | 53 / 53 | 50 / 54 | 51 / 52 |

The advantage depends on the backend and seed. On T4, omitting seed 2 leaves a tie at 40 ms and reverses the change in margin relative to zero delay. [Inspect the paired counts](results/t4/README.md) and [CPU sensitivity analysis](results/uncertainty/README.md).

**A stronger lead is disturbance tolerance.** In an [exploratory Ubuntu replay](results/t4/push/README.md) of the six T4-trained policies, a short push reduced the 40 ms counts from 51 / 52 to **32 / 48**. Mixed training lost 15 fewer walks out of 60. The same difference appeared at zero delay. This motivates a fresh test across independent training seeds before attributing the effect to delay.

## What reproduced across machines?

![Training time for paired PPO fits and CPU latency for ONNX student inference with observation handling](docs/figures/systems-evidence.png)

StrideCheck combines Python, MuJoCo, MJX, JAX/Flax, PyTorch and ONNX Runtime. The [engineering guide](docs/engineering/performance.md) separates training throughput, policy inference and command delivery.

* Replaying the six frozen T4 actors on Ubuntu reproduced **1,080/1,080** episode records. Retraining with MJX CPU changed 170 gait decisions relative to T4.
* All three T4 training pairs finished. A **separate, larger study stopped at 28/46 stages**. Two fits differed before checkpoint restoration. A deterministic retry stopped earlier at physics parity. [Failure record and next diagnostic](results/t4/README.md#what-stopped-the-larger-study).

These are simulation results for one planned motion, fixed delays and a narrow set of starts. Generalization to unseen commands, moving starts, changing latency and physical hardware remains open.

[Documentation map](docs/README.md) · [Offline walkthrough](notebooks/00_Start_Here.ipynb) · [MIT License](LICENSE)

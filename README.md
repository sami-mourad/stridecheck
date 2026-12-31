# StrideCheck

**Can a simulated biped walk when its motor commands arrive 40 ms late?** Three PPO controllers each tried the same 20 starts with two ticks of delay. Together they passed **0/60**. Predicting where the body would be when each command arrived raised that to **60/60**, with the weights frozen. The predictor had access to the simulator. Could a student do the same using sensors and a clock?

Two students each walked on **11/12** development trials. Both inferred the correct delay and fell on the same start. The comparison below uses one frozen teacher.

![Matched 40 ms replay at reset 51004. The teacher finishes five seconds. The students fall at 2.58 and 4.44 seconds.](docs/figures/transfer-replay.png)

[Evidence by discipline](docs/evidence.md) · [Experiment guide](docs/experiment-guide.md) · [Walking data](results/walking/report.json) · [Reproduce locally](docs/release.md) · [Notebooks](notebooks/README.md) · [Research context](docs/literature.md)

## Get the first result

From the checkout, use Python 3.11–3.13. This reads the recorded trials without installing any packages or using a GPU.

~~~bash
python3 -I -B -S scripts/first_result.py
~~~

Look for **0/60 without prediction → 60/60 with prediction**. The checker matches each training seed, reset and initial state. It also reports the student failures in the replay above.

[Walk through all five milestones](notebooks/00_Start_Here.ipynb) · [How the teacher and student differ](docs/teacher-to-student.md) · [Test sensitivity to the training seed](results/uncertainty/README.md)

**Run your own experiment** with the [Colab study](notebooks/README.md#run-the-public-study-on-colab) or the [Ubuntu training recipe](docs/release.md). The offline walkthrough is a recount. A new run produces its own timing, version and result records.

## What the repository demonstrates

StrideCheck trains controllers, replays their decisions in an independent evaluator and tests which parts of the system explain a successful walk. The stack combines **Python, MuJoCo, MJX, JAX/Flax, PyTorch and ONNX Runtime**. The walking experiments use one synthetic 17-joint biped and local CPU evaluation. A trial lasts at most five seconds. Training seeds, starts and repeated branches count different things.

| Milestone | Experimental question | Implementation and evidence |
|---|---|---|
| M1 · Evaluation | Can a short test conceal a fall? | [Paired time limits](results/m1/README.md) and [simulator checks](docs/milestone-1.md) |
| M2 · Learning | What does PPO learn from a planned motion? | [Tracking controls](results/phase/README.md), [motor delay](docs/delay.md) and [matched training budgets](docs/paired.md) |
| M3 · Information | Did the policy learn to use the delay signal? | [Input interventions and optimizer state](docs/milestone-3.md) and [physical versus assumed delay](docs/walking-information.md) |
| M4 · Transfer | Does imitation work when the student controls the body? | [Seven exported policies](docs/milestone-4.md) and [two walking students](docs/walking.md) |
| M5 · Recovery | Who received the load and who recovered? | [Exposure audit](docs/milestone-5.md), [hand loads](docs/recovery.md) and [pelvis pushes](docs/walking-recovery.md) |

## How fast, and how reproducible?

[Follow a command through the queue](docs/evidence.md#follow-a-command-for-40-ms) · [Inspect the device boundaries](docs/evidence.md#which-device-did-what) · [Audit the T4 run](results/hosted/README.md)

![CPU performance of paired PPO fits and ONNX student inference including observation handling](docs/figures/systems-evidence.png)

The [Colab T4 run](results/hosted/README.md) matched **324/324 M1 endpoints** and passed the **2,250-step MJX physics check**. The separate Gym pilot repeated exactly on its host, yet 30 of 45 episode durations differed from local CPU. The tested claims cover specific outputs. The [three paired T4 runs](results/t4/README.md) completed. A separate general-command study stopped at the physics check on retry.

## From surviving to walking

In M1 every trial survived one second. Extending the same 162 trials to five seconds exposed 162 falls. The [gait test](docs/gait.md) therefore checks distance, alternating support, contact, slip and velocity error as well as survival.

M2 gives PPO a clock, a planned motion and four model-based feedback features. The actor learns how strongly to use them. At update 480, the task reward alone yielded **0/60** walks. Adding phase-aligned tracking rewards gave **60/60** across three fits and 20 matched starts. Playing the plan alone gave **0/20**. The successful policies averaged 0.319 m/s against a 0.50 m/s target. The controller still needs full state and calibrated dynamics for delay prediction.

![M1 survival, fixed-controller delay responses and clean versus mixed PPO under two training simulators](docs/figures/horizon-and-delay.png)

A separate update-640 experiment asks whether adding delays to training helps. Each fit received 327,680 physical transitions. Mixed training also spent 409,600 simulation ticks on forecasts. At 40 ms, clean versus mixed training scored **53 vs 50** passes with native MuJoCo and **52 vs 57** with MJX CPU, each out of 60. Both used the same native evaluator. The MJX CPU mixed advantage was already six passes at zero delay. MJX on a Tesla T4 yielded **51 vs 52** at 40 ms and **53 vs 53** at zero delay. Omitting one training seed reversed the T4 result. [Inspect all three seeds](docs/backends.md) before attributing a gain to delay exposure.

**How sensitive is this to a single fit?** Subtracting the zero-delay gap from the 40 ms gap gives +10 percentage points on native CPU. One seed accounts for five of the six net gains. Omitting it drops the estimate to +2.5 points. The [seed-by-seed analysis](results/uncertainty/README.md) reports all 33 contrasts and their leave-one-seed-out ranges.

## Can the walk transfer?

The [walking study](docs/walking.md) freezes one update-480 teacher and varies actual and assumed delay separately. At 40 ms, the teacher passed 4/4 when correctly informed and 0/4 under either shorter assumption. Two students learned time-indexed feedback from noisy demonstrations. They use 57 sensor channels, an internal clock and a standing reset with an empty queue. Removing continuous feedback yielded **0/24** walks.

![Assumed-delay interventions, two students and matched sham, transient and sustained load branches](docs/figures/walking-transfer.png)

A 45 N sideways push lasted 60 ms. **33/36** trials passed the gait screen after that push, compared with **34/36** under sham and **0/36** under sustained force. Only six starts met the stricter pre-load recovery criterion. All six returned to the target band under both sham and the short push. That comparison leaves a push-specific recovery advantage unproven.

## Does the result depend on which teacher trained the student?

A [follow-up experiment](results/replication/README.md) reused all three archived update-480 teachers and refitted two students for each. Eight fresh development starts replaced the original four. We kept the rules and thresholds fixed. The counts below are from **504 new CPU evaluations** across seven experimental arms per teacher.

| Motor delay | Teachers | Students | Students without feedback | Students locked to zero delay |
|---|---:|---:|---:|---:|
| 0 ms | 24/24 | 47/48 | 0/48 | 47/48 |
| 20 ms | 24/24 | 48/48 | 0/48 | 1/48 |
| 40 ms | 24/24 | 41/48 | 0/48 | 0/48 |

The students selected the correct delay on all 144 trials. Four failures were early falls. Four reached the time cap and missed the gait criteria. Five of seven misses at 40 ms came from students of the same teacher. The [paired table](results/replication/paired.csv) preserves the individual losses. The three teachers share the same planned motion, and the evaluation reuses eight starts.

A [proposed experiment](docs/teacher-to-student.md#a-testable-next-paper-question) would change only the earliest routing decisions to test whether the first two commands explain some of the remaining gap.

## What failed in the original study?

The original general-command experiment used a different teacher. Changing its private delay label changed a normalized action by up to 0.17827, even though that input was always zero during training. [The weights and optimizer moments](docs/milestone-3.md) explain why a visible response alone cannot establish learned delay compensation.

![General-command study showing action and value sensitivity, fall times for all nine arms and how few hand loads began](docs/figures/general-command.png)

That teacher failed gait screening. Its seven students, the teacher and a neutral control fell in all 81 transfer trials. Just 42 of 540 assigned hand loads began. The [controlled branches](docs/recovery.md) and later walking study address this missing exposure. Neither gives the original teacher credit for the new teacher's results.

## Verify the evidence

From the repository root, recount the stored tables using Python 3.11–3.13 and the standard library.

~~~bash
python3 -I -B -S results/replication/check.py
python3 -I -B -S results/uncertainty/check.py
python3 -I -B -S results/hosted/check.py
python3 -I -B -S results/t4/check.py
python3 -I -B -S results/m1/check_horizons.py
python3 -I -B -S results/phase/check.py
python3 -I -B -S results/delay/check.py
python3 -I -B -S results/accountability/check.py
python3 -I -B -S results/research/check.py
~~~

With the [Ubuntu environment](docs/release.md#environment) active, inspect the walking evidence, run the checks or rehearse a release. Choose a fresh directory per run.

~~~bash
python scripts/run_walking.py results/walking --verify
python scripts/release.py runs/review-01 --check-only --execute
python scripts/release.py runs/release-01 --execute
~~~

The 17-stage rehearsal includes an MJX physics check, a fresh PPO fit, a 565-episode comparison and two films. The [walking recipe](docs/walking.md) fits and replays both students separately. Rebuild the charts with [plot_readme.py](scripts/plot_readme.py) and the time sequence with [plot_transfer.py](scripts/plot_transfer.py) using a local walking fit that reproduces the recorded traces.

**Limits.** The walking results cover one motion, fixed delays and a narrow set of starts. Establishing generalization requires fresh donors, changing delays, moving starts and unseen commands. The [GPU checkpoint test](results/t4/README.md#what-stopped-the-larger-study) remains unresolved. We have no physical robot measurements.

[Reading order](docs/reading-order.md) · [Code architecture](docs/architecture.md) · [VS Code workspace](StrideCheck.code-workspace) · [Reproduction tally](results/research/tally.csv) · [Earlier baselines](docs/archive/design/earlier-release.md)

## License

StrideCheck is available under the [MIT License](LICENSE). The Colab source ZIP includes the same notice. Dependencies retain their own licenses.

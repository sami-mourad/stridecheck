# Can a student walk without the teacher's simulator access?

[Results](../results/walking/report.json) · [Delay experiment](walking-information.md) · [Recovery](walking-recovery.md) · [Run the experiment](../scripts/run_walking.py) · [Reproduction tally](../results/research/tally.csv)

**Two students each walked on 11 of 12 development trials.** They used the same four new starts and three fixed delays. Both fell on reset 51004 at 40 ms despite choosing the correct delay. The teacher walked on all 12. The students succeeded on 21 of 24 short-push trials. A sustained lateral force toppled every controller.

## The question and its limits

The successful [phase-tracking controller](phase.md) learned to stabilize a planned motion. Its [predictor](delay.md) can inspect the complete physical state, calibrated dynamics and commands waiting in a known actuator queue. Can an imitator retain the gait when all it receives during execution is a public sensor stream? A clock synchronized to reset is allowed. Choose a fixed five-second task, measure behavior when the teacher has the wrong delay, remove simulator access for the students, then perturb a walk and inspect the resulting motion.

The donor for `phase-transfer-v1` is the frozen seed-0 tracking actor at update 480 with calibrated prediction. It has 25 learned phase coefficients. The three-seed [update-640 comparison](backends.md) asks about PPO training. The earlier [general-command teacher](milestone-4.md) has separate students, hand loads and [qualification requirements](gait.md). Their original failures remain in the record. This study uses one donor, two independently sampled imitation datasets and four common development resets. None of the new outcomes qualifies the original task.

## Reproduce on Ubuntu

Use the [editable CPU environment](release.md) from the checkout root. The first two commands recount the public record and preview the new run. The remaining commands fit both students, evaluate all arms, replay the saved policies and print a structured comparison. The output directory must be fresh. A local native CPU run took about 71 seconds for the measured stages before verification. Allow additional time for replay and film rendering. Hardware and library choices affect runtime.

~~~bash
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN="runs/walking-$(date +%Y%m%d-%H%M%S)"
python scripts/run_walking.py results/walking --verify
python scripts/run_walking.py "$RUN"
python scripts/run_walking.py "$RUN" --execute
python scripts/run_walking.py "$RUN" --verify --replay --reference results/walking > "$RUN-diff.json"
python scripts/film_walking.py "$RUN" "$RUN-film-51001" --seed 51001
python scripts/film_walking.py "$RUN" "$RUN-film-51004" --seed 51004
~~~

Inspect `verified`, `comparison.changed_models`, `comparison.changed_traces`, `comparison.walking_flips` and individual changes. A successful replay reproduces one's own saved trajectories. Comparison against another host can still show differences. The public tables contain no fitted student arrays. Keep your private run if you want to replay it. Do not load untrusted checkpoints. The experiment fits no new PPO actors.

## M3. What does knowing the delay buy the teacher?

Each entry is a five-second gait pass count out of four. Each physical queue is held fixed across its row.

| Physical delay | Assume 0 ms | Assume 20 ms | Assume 40 ms |
|---|---:|---:|---:|
| 0 ms | 4 | 4 | 3 |
| 20 ms | 0 | 4 | 3 |
| 40 ms | 0 | 0 | 4 |

[Information probes](walking-information.md) also hold each observed state and issued history fixed while changing the assumed delay. This produces 6,000 paired action interventions along 12 factual trajectories. At 40 ms, assuming zero delay changed actions by about 0.10 on average in normalized motor units and lost all four walks. At zero delay, assuming 20 ms changed actions too, yet all four still walked. Access, sensitivity and behavioral necessity are distinct. This intervention changes forecast and clock together.

## M4. Learn feedback from the teacher

1. **Collect labels.** [student.collect](../src/stridecheck/walking/student.py) simulates 256 native lanes per delay and fit, with the same starts across delays. For each active state, forecast through the already-issued commands. Query the frozen policy at the projected state and phase. Save the clean target. Add independent Gaussian motor noise with standard deviation 0.014 and clip to [−1, 1] before adding the command to the physical FIFO. Future teacher queries use the perturbed history. Mask all examples after termination. The two fits retain 191,892 and 191,625 labels from 192,000 slots each.
2. **Fit the controller.** At each of the 250 ticks and for each of three training delays, regress 17 commands on deviations from the mean sensor vector. The fitted intercept is the mean target. Scale angular velocity, gravity, joint position, joint velocity and last command by 1, 30, 20, 0.5 and 5. With centered scaled inputs X and centered targets Y, solve (XᵀX + 0.0001 I) W = XᵀY. Fold scaling into the exported gain. This is supervised imitation with a time-indexed table of feedback gains. It encodes a particular motion and costs considerably more storage than the teacher's 25 coefficients.
3. **Infer the response time.** Two supervised linear classifiers use the 17 joint velocities. Training pairs distinguish immediate response from one tick of waiting and one tick from two. The first action uses the immediate head. After one tick the student can advance to the one-tick head. If it did, one further decision can advance it to the two-tick head. The choice then stays fixed. The detector assumes a reset from rest with an empty queue, a fixed lag, and this motion's characteristic first action. Test moving starts and varying lag before generalizing.
4. **Deploy using public inputs.** `Student.step(public)` accepts one float32 sensor vector with 63 entries. It uses 57 entries, indexed `[0:6]` and `[12:63]`. The clock counts calls since reset. No simulation step, teacher weights, queue length, true delay, state vector, mass or gains enter this decision. True lag supervises the classifiers during training. The detector's head is an estimate at runtime. [transfer.py](../src/stridecheck/walking/transfer.py) creates a fresh controller for every reset. All trials use the existing [gait screen](gait.md).

| Controller | 0 ms | 20 ms | 40 ms |
|---|---:|---:|---:|
| Frozen teacher | 4 | 4 | 4 |
| Student 11 | 4 | 4 | 3 |
| Student 29 | 4 | 4 | 3 |
| Mean commands only, each fit | 0 | 0 | 0 |
| Immediate head only, fit 11 | 4 | 1 | 0 |
| Immediate head only, fit 29 | 4 | 0 | 0 |

The mean-command control retains the two initial routing decisions but suppresses continuous feedback. The immediate-head control retains feedback and disables routing. Both full students selected the correct head on all 12 starts per fit. Watch the two 40 ms films together. Reset 51001 gives three successful walks. On 51004 the teacher finishes, student 11 falls after 129 ticks and student 29 after 222. Correct delay identification alone cannot account for transfer quality.

The exploratory starts 41001–41004 informed the imitation recipe. In pilot work unperturbed demonstrations, stronger regularization and one round of pooled student visits often destabilized the controller. The final two fits passed 12/12 and 11/12 exploratory trials before scoring the separate 51001–51004 grid. This development grid can now inform future design. Reserve new data for confirmation.

## M5. What changes after a delivered force?

Each controller faces 12 starts, each replayed three times. At 2.5 seconds, apply no load, a three-tick +45 N lateral pelvis force or the same force until the end. The [branch protocol](walking-recovery.md) requires identical histories before onset within each controller. Every sham matches the corresponding M4 trace exactly. All 72 assigned loads started.

| Controller | Sham gait | Short-push gait | Sustained gait | Eligible prefixes |
|---|---:|---:|---:|---:|
| Teacher | 12 | 12 | 0 | 2 |
| Student 11 | 11 | 10 | 0 | 1 |
| Student 29 | 11 | 11 | 0 | 3 |

Only **6 of 36 prefixes** met the pre-load screen. The recent velocity window is demanding even for nominal walks. All six returned to the band under the short pulse and all six also did so under sham. Under sustained load, even a temporary return ended in a fall. There is no reliable estimate of a recovery advantage here. Keep the assigned and eligible denominators separate. A future experiment should freeze multiple push phases and strengths, monitor the complete post-load gait, expand the starts and replicate with independent donors.

## Evidence and hosted reproduction

[study.py](../src/stridecheck/walking/study.py) binds the source and donor, checks the training ledger, reconstructs reports and rejects changed history across stages. The [public measurements](../results/walking/) include full recovery telemetry. The 228 recorded rows include diagonal and sham repeats. They are not independent samples. CPU durations in `training.json` exclude the separate verification pass.

The [hosted CPU replay](../results/t4/README.md) matched all 228 trial records in this study. The earlier general-command GPU experiment has a separate status.

For the private Colab companion, pair **Colab-Walking.ipynb** with **StrideCheck-Walking.zip**. The preflight checks the original response-basis identity and demo before starting expensive work. Different CPU math kernels can fail this exact identity test. Keep the diagnostic and software versions if it stops. Do not edit the expected hash. After the default pass, rerun section 3 onward with `WALKING=True`, `PAIRED_SEEDS=()`, `FULL_STUDY=False`, `DELAY_FIT=False` and `FILMS=True`. Inspect `walking-vs-native.json` before expanding. This part uses CPU on both hosts. The optional three-seed GPU experiment trains other actors. Record each personal observation under the WC rows in the [tally](../results/research/tally.csv).

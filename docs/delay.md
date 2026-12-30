# M2 · Learn with a delayed actuator

**Walking extension.** Follow the [phase teacher through information, transfer and load tests](walking.md). The extension keeps its own student models and results, separate from the original general-command study.

**Paired studies.** [Equal-budget clean and mixed PPO](paired.md) and [controlled hand-load response](recovery.md) extend the development evidence. [Release checks](release.md) cover both studies.

[Results and ablations](../results/delay/README.md) · [Phase equations](phase.md#what-actually-learns) · [MJX contract](mjx.md) · [Notebook](../notebooks/05_Delay_and_release.ipynb) · [Tally](../results/research/tally.csv)

Start with a practical question. If the controller orders a correction now and the ankle responds 40 ms later, which pose should the correction use? For a fixed, known delay, the two commands that will move the body over the next 40 ms have already been issued. They can be simulated before choosing the next correction. This works only as well as our state estimate and model.

## Reproduce one result in Ubuntu

Activate the [research environment](release.md), start in the checkout root and keep one terminal open. All commands use a fresh folder. The first demo uses the archived clean seed-0 actor. The later fit starts from zero.

~~~bash
export PYTHONPATH="$PWD/src"
export JAX_PLATFORMS=cpu OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
R=$(mktemp -d runs/delay-XXXXXX)
echo "$R"
python scripts/run_delay.py demo "$R/demo" --film
python scripts/run_delay.py fit "$R/fit"
python scripts/run_delay.py fit "$R/fit" --execute
python scripts/run_delay.py verify "$R/fit"
python scripts/run_delay.py score "$R/fit" "$R/score" --workers 2
python scripts/compare_delay.py native-calibrated-0 "$R/score" > "$R/diff.json"
python scripts/run_delay.py film "$R/fit" "$R/score" "$R/learn40" --seed 83 --delay-ms 40
python scripts/run_delay.py film "$R/fit" "$R/score" "$R/learn20" --seed 83 --delay-ms 20
python scripts/run_delay.py film "$R/fit" "$R/score" "$R/compare" --seed 1001 --controls
~~~

Open `demo/film/progression.mp4` to see the effect of changing only prediction. In `learn40/progression.mp4`, watch the same development start under six snapshots. At update 0 it falls on tick 139. At update 160 it falls earlier, on tick 110. At update 240 it reaches 250 ticks with ten sustained support switches. At update 640 the measured forward progress is 1.599 m and the velocity RMSE is 0.2914 m/s, near the 0.30 limit. Improvement was uneven. In `compare/progression.mp4`, compare the earlier policy, its forecast variant and the mixed fit on one matched start. All films include a final hold. Use the episode counters for elapsed physical time.

The [comparison script](../scripts/compare_delay.py) pairs rows before reporting changes in trace hashes, fields and pass decisions. Check source, versions, fit, seed and device first. `--require-exact` fails on changed episode fields. Keep any differences, even with the same number of passes. A local independent retrain reproduced all 565 seed-0 rows exactly. Timings and optimizer internals are outside that equality claim.

## Trace the decision

1. In [the trainer](../src/stridecheck/delay/train.py) stop at `future, lead = fifo.project(x, tick, p)`. Watch `tick[[0,16,32]]`, `fifo.lag[[0,16,32]]` and `fifo.pending[32,:,11]`. Lane 32 has a two-tick queue. Its first two applied targets are zero. After that the oldest pending target moves the robot. A reset clears only the finished lanes.
2. Step into [the controller](../src/stridecheck/delay/control.py). The calibrated forecast applies the queued offsets in chronological order to a copy of the current state with known mass and gains. For delay d the decision phase is min(t + d, 249). Future measured poses, pushes and the command being chosen are unavailable. At d = 0 the state and phase are unchanged.
3. The actor samples five Gaussian coefficients from a common 5 × 5 learned phase matrix. Four weight the motion's local response features evaluated at the predicted pose. The fifth scales the planned command. The resulting 17 offsets are bounded. The fitted numerical schedule is shared across all three delays. Prediction and timing are supplied by the controller. The critic uses the current physical features and clock. It does not see a simulated future return.
4. At `applied = fifo.issue(actions)` inspect `actions[32,11]` and then `applied[32,11]`. Only the latter enters the physical transition. The reward compares the actual state after that transition with reference t + 1. A separate pulse treatment applies a force over three physical ticks during evaluation. A delay changes command timing even when no force is present.
5. Stop at `delta = gae(...)` then the actor optimizer step. A completed trajectory stops bootstrapping. The eight-tick rollout boundary alone does not. The PPO density ratio uses the sampled five-dimensional variable before conversion to motor commands. Read [the objective and feedback construction](phase.md#what-actually-learns) for the inherited scales.

## Budget and decision rule

Each update collects 64 lanes × 8 ticks. Slots 0–15 have no delay, 16–31 have one tick, and 32–63 have two. At update 640 that gives 81,920 clean, 81,920 one-tick and 163,840 two-tick transitions. There are **327,680 plant transitions and 5,120 optimizer calls per network**. A calibrated fit also uses 409,600 forecast transitions plus 250 reference and 31,500 linearization steps. Motion search and scoring are additional work. These counts explain why calibrated and unaware fits have equal data budgets and different compute costs.

The [scorer](../src/stridecheck/delay/evaluate.py) uses independent native replay and checks the actuator history at every tick. Each walk must reach the five-second cap, show at least four sustained support switches spanning both halves, progress at least 1.25 m for the 0.5 m/s command, have contact on at least 90% of ticks, mean slip at most 0.15 m/s and velocity RMSE at most 0.30 m/s. Read the [implementation](../src/stridecheck/gait.py) and [fixed design](../results/delay/protocol.md). A survivor can miss this screen.

## Repeat across seeds and backends

Use the [full campaign](release.md) for all fits. For a direct follow-up to the commands above, retain seed 0 and add two fresh native fits. Run the physical gate before training with MJX. A mismatch stops the run.

~~~bash
python scripts/run_delay.py fit "$R/fit1" --seed 1 --execute
python scripts/run_delay.py fit "$R/fit2" --seed 2 --execute
python scripts/run_delay.py retention "$R/retained" "$R/fit" "$R/fit1" "$R/fit2"
python scripts/check_delay_mjx.py "$R/parity"
python scripts/run_delay.py fit "$R/mjx" --backend mjx --parity "$R/parity" --execute
python scripts/run_delay.py score "$R/mjx" "$R/mjx-score" --workers 2
python scripts/compare_delay.py mjx-calibrated-0 "$R/mjx-score" > "$R/mjx-diff.json"
python scripts/compare_delay.py native-calibrated-0 "$R/mjx-score" > "$R/plant-diff.json"
~~~

MJX runs the batched physical transitions. The calibrated prediction, NumPy exchange, PyTorch update and native evaluation remain on the host. On another device, check the [MJX receipt](mjx.md) before allocating a long run. For the next scientific test, freeze the clean actor and compare nominal, estimated and calibrated models under separately varied gain error and delay jitter. Report the clean losses alongside the delayed gains. Keep the reserved M5 test unopened.

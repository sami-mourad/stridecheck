# Reproduce M1 and the original progression study

**Walking extension.** Follow the [phase teacher through information, transfer and load tests](walking.md). The extension keeps its own student models and results, separate from the original general-command study.

For the broadest current workflow start with the [release run](release.md). The sequence below preserves the original M1, four-checkpoint teacher and four-student study. Later comparisons have separate runbooks for [M3 accountability](milestone-3.md), [seven students and M5](research.md), [phase PPO](phase.md), [delay-aware control](delay.md) and [MJX checks](mjx.md).

[Start page](../README.md) · [CPU results](../results/development/README.md) · [Review questions](critique.md)

Keep each run under a different root. All commands below start at the repository root with the research environment active. Only load trusted ZIPs and model files. An intact old run can remain readable even when the source evolves. Use the source digest map in the receipts when comparing the implementations.

## 1 · VS Code

Use [the debugger walkthrough](debugging.md) for exact breakpoints and expressions.

Open the local workspace or the portable [StrideCheck workspace](../StrideCheck.code-workspace) and select your installed research interpreter. In Run and Debug choose **04 TRAIN** with a fresh slot such as 05. Then run **05 SMOKE** with that **same slot**. If a previous 04 has already produced a teacher and you just want to complete it, select its slot for 05. A clean same-version comparison requires a new pair. Do not reuse an existing smoke folder. The profile number selects the operation. The slot identifies the evidence directory.

04 produces parity, two PPO updates, a checkpoint and ten nominal trials. 05 copies the teacher, distils a student and runs 162 episodes at each of two time limits. It verifies both model identities and writes a machine-readable receipt at the root. Pauses can dominate timing. Compare simulated outcomes and accounting before clocks.

For the later stages keep one fresh slot for profiles 12–21. Run 12–14 first, then go straight to 18–21 for the student study if you wish. Profiles 15–17 add the blind control. Profile 22 independently replays the planned motion. Long fits are faster without interactive pauses.

## 2 · Ubuntu without a debugger

~~~bash
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
R=runs/ubuntu-01
python scripts/run_m1.py "$R" --stage teacher --plots
python scripts/run_m1.py "$R" --stage smoke --plots
python scripts/compare_m1.py runs/wsl-debug-05 "$R" --output runs/local-pair.json
~~~

Omit the first run argument in the last command if only one complete run exists. Change 05 to your chosen slot. The comparison requires a fresh output filename. The earlier [M1 reference](milestone-1.md) explains the individual CLI commands. The reference's small manual example uses fewer trials. Use the driver for full comparisons.

## 3 · M1 on Colab

Open [Start_here.ipynb](../notebooks/Start_here.ipynb) in a new GPU runtime. Upload the source ZIP when prompted. Leave the top-level stridecheck folder in the ZIP. Pick an unused NAME and run the checks and teacher cells. Read the parity and paired charts before enabling RUN_STUDENT_SMOKE in section 4. Set RENDER_VIDEO if you also want the original three-controller replay. Run section 5 to download the evidence ZIP before the VM is discarded.

~~~bash
python scripts/compare_m1.py runs/wsl-debug-05 runs/ubuntu-01 /path/to/colab.zip --output runs/three-runs.json
~~~

The [reader](../src/stridecheck/reproduction.py) checks manifests against bytes inside each root, the physical replay decision, the two teacher updates and eight optimizer steps, all five probe pairs, export and student budgets, all expected cells, matched horizon endings and pulse exposure. A GPU run must also carry matching preflight evidence. Check the per-policy duration, paired teacher changes and exposures in the report. Distinct operating systems and GPU arithmetic can change numeric results. The checkpoints also contain elapsed times. Cross-run byte equality is unnecessary. Verification does not authenticate who created a bundle.

## 4 · Check restart before scaling

[02_Progression.ipynb](../notebooks/02_Progression.ipynb) runs this study on a GPU worker. The default is a **development run**. M3 can be skipped when concentrating on M4. To do the same locally, use the following commands on CPU. Add --gpu to the calibration and training commands on an isolated accelerator worker. Native scoring, replay films and M4 run on CPU.

~~~bash
D=runs/development-01
python scripts/calibrate.py "$D/restart" --stage restart --execute
python scripts/calibrate.py "$D/size" --stage size --batch 16 --execute
python scripts/plot_calibration.py "$D/restart" "$D/size" --output "$D/calibration"
~~~

A split run of one update followed by a second after restart must reproduce the uninterrupted two-update control to pass this strict diagnostic. The state comparison includes optimizer moments, world leaves, policy, discriminator and PRNG state. It excludes elapsed times. A discrepancy merits investigation, especially on GPU. The five-update measurement gives four warm observations. Larger batches change the minibatch schedule.

## 5 · Privileged PPO, the matched blind control and the film

~~~bash
python scripts/run_m2.py "$D/privileged" --execute
F="$D/privileged/fit"
T="$F/u000512"
python scripts/score_m2.py --fit "$F" --output "$D/scores"
python scripts/plot_m2.py "$D/scores" --output "$D/curve"
python scripts/film.py --teachers "$F/u000002" "$F/u000128" "$T" --straight --seed 81 --output "$D/film"
python scripts/run_m2.py "$D/blind" --blind --execute
python scripts/score_m2.py --fit "$D/blind/fit" --output "$D/blind-scores"
python scripts/plot_m2.py "$D/scores" --blind "$D/blind-scores" --output "$D/paired"
~~~

The default records updates 2, 32, 128 and 512. B = 16 and H = 24 imply 768, 12,288, 49,152 and 196,608 transitions. Each saved directory contains a frozen teacher, optimizer state and metric history. The rolling state lives separately in fit/state. To resume an interrupted fit with an existing rolling checkpoint repeat its training command with --resume on the same device, versions, source and schedule. After completion, verify the requested directories before scoring. Interrupted score and movie jobs require new destinations.

The blind actor and critic both receive a constant zero vector in place of the eight physics inputs. Both architectures have 55,635 parameters. Random keys, observations available to the public controller, optimizer, dynamics and rollout budgets match. This is an information ablation. It does not test student distillation.

For larger work, inspect this plan first. Without --execute it creates no run. Set a different root and --seed for each of 0, 1 and 2. Calibrate the chosen batch and calculate the compute cost before executing. The 2M, 10M and 20M targets are cumulative within each fit. Save the schedule in advance. A smaller rehearsal is useful even when the extended runs are unaffordable.

~~~bash
python scripts/run_m2.py runs/scale-0 --seed 0 --batch 64 --targets 2000000 10000000 20000000 --gpu
~~~

Use the [walking criteria](gait.md) and the command below after matching all three fits. The example selects the first target at B = 64, where ceil(2,000,000 / 1,536) = 1,303. No development outcome on this page opens the final test set.

~~~bash
python scripts/score_m2.py --qualify runs/score-0/u001303.json runs/score-1/u001303.json runs/score-2/u001303.json --output runs/decision-2m
~~~

## 6 · Four students and load rehearsal

~~~bash
python scripts/run_m4.py "$T" "$D/students" --full --seed 11
python -m stridecheck verify "$D/students"
python scripts/plot_m4.py "$D/students" "$D/student-figures"
python scripts/film_m4.py "$T" "$D/students" "$D/nominal" --seed 201
python scripts/film_m4.py "$T" "$D/students" "$D/delayed" --seed 202 --delay-ms 40 --policies teacher temporal delay
python scripts/run_m5.py "$T" "$D/stress" --students "$D/students"
python -m stridecheck verify "$D/stress"
~~~

The [M4 protocol](milestone-4.md) explains the label mask and equal gradient budgets. The [M5 rehearsal](milestone-5.md) counts exposure separately. For a smaller exercise use an M1 teacher directory as T. Each new T requires new student models and a fresh output directory.

## 7 · A separate test of whether the body can step

~~~bash
python scripts/plan_steps.py --replay results/development/steps --output "$D/planned-film"
python scripts/plan_steps.py --search --output "$D/replanned"
python scripts/plan_steps.py --replay "$D/replanned" --output "$D/replanned-film"
~~~

The first command reproduces the supplied 17-dimensional target sequences and checks all five starts. The second repeats the offline trajectory search. Candidate ranking can be sensitive to floating-point changes. The third checks your own solution. Read [the selection and transfer limitations](../results/development/README.md) before using the film. The planning objective differs from the PPO reward.

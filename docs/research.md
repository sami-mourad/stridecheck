# Reproduce the four-arm teacher study and its transfer audit

**Walking extension.** Follow the [phase teacher through information, transfer and load tests](walking.md). The extension keeps its own student models and results, separate from the original general-command study.

[Current release route](release.md) · [M2 delay study](delay.md) · [M3 accountability](milestone-3.md)

This page follows the earlier staged experiment in `scripts/study.py`. It includes full-state imitation, four teacher objectives and access treatments, students and a development stress audit. For the newer phase-aligned actor use [the separate trainer](phase.md).

[Findings and limitations](../results/research/README.md) · [Tracking sheet](../results/research/tally.csv) · [Colab notebook](../notebooks/03_Learn_and_audit.ipynb) · [VS Code](../StrideCheck.code-workspace)

Use one **fresh run directory per route** and keep the original evidence read-only. Record the checked CPU reference, your own local run and the hosted GPU reproduction separately.

## Start with the evidence

From the repository root, run the dependency-free checks.

~~~bash
python3 -I -S results/research/check.py
python3 -I -S results/m1/check_horizons.py
~~~

For experiments, use Python 3.12 with the research, dev and plots extras in a clean environment. On a configured Ubuntu machine, activate the existing environment. Verify the editable package resolves to this checkout. If testing a second extracted copy, set `PYTHONPATH` explicitly.

~~~bash
export PYTHONPATH="$PWD/src"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c 'import stridecheck, sys; print(sys.executable, stridecheck.__file__)'
python -m pip check
python -m unittest discover -s tests -v
~~~

**VS Code.** Select the research Python interpreter. Run 04 TRAIN, 05 SMOKE and 25 M1 RECEIPT in that order, using the same fresh slot. Older 04 runs have different package digests. Profile 24 runs the full-state walking study directly, including films. Profile 23 runs any individual stage below with a separate `runs/study-XX` root. Profile 26 resumes an interrupted teacher in that root. The older profiles remain available for the historical experiments.

**Ubuntu.** To see the command set without launching, omit `--execute`. For a complete independent terminal run, run each block once in the same shell. The loop stops on an unsuccessful stage. Substitute a new path before repeating. The four PPO arms each take 196,608 transitions. The mixed coverage study has separate simulator and query costs.

~~~bash
R=runs/reproduction-001
study_stage() { python scripts/study.py "$R" "$1" --execute; }
for stage in m0 m1 restart size; do study_stage "$stage" || break; done
~~~

Inspect `m1-ubuntu.json`, `restart/prep.json` and `size/prep.json`. Compare the debugger with the independent run, substituting the actual slot.

~~~bash
python scripts/compare_m1.py runs/wsl-debug-02 "$R/ubuntu" --output "$R/debug-vs-ubuntu.json"
for stage in prior walk challenge walk-stress; do study_stage "$stage" || break; done
~~~

Watch both `tracker/film-83/progression.mp4` and `tracker/film-82/progression.mp4`. Inspect `walk-plot/paired.csv`. All fitted controllers here have access to the absolute pelvis position, full velocities and clock. The PPO branch starts from a fresh network.

~~~bash
for stage in full amp critic-only blind access; do study_stage "$stage" || break; done
~~~

Read `access/access.csv` before continuing. Use the unqualified teacher only to rehearse M4 and M5. Keep the release assessment closed even when all software checks pass.

~~~bash
for stage in students stress films receipt; do study_stage "$stage" || break; done
~~~

The CLI records the tree hashes, package versions, UTC timestamps, arguments, exit status and private logs. An incomplete event lacks a final exit code. For a dropped training process use the same environment and source, for example `python scripts/study.py "$R" critic-only --resume --execute`. The CLI quarantines unverified rolling bytes. It checks the published checkpoint prefix and falls back to a committed point if necessary. A missing initial point can mean training starts over. If only scoring failed, keep the fit, preserve the partial score folder under a new name and rerun the scorer command recorded under `events/`. A strict restart mismatch needs investigation before scaling.

## Colab

1. Use [03 Learn and audit](../notebooks/03_Learn_and_audit.ipynb) with **StrideCheck-Control.zip** for a fresh run. To resume the earlier release, use its own **StrideCheck-Research.zip**. Supply the source archive with a single `stridecheck/` root. Keep the private evidence ZIP and Windows handoff off Colab.
2. Select a GPU runtime. Set `USE_DRIVE = True` before starting if persistence is desired. Run through M1, then through `size`. Confirm the recorded backend, masked package checks, restart and actual device capacity. The notebook rebuilds an isolated worker. Package and CUDA availability on the assigned runtime remain live checks.
3. Change `THROUGH` to `walk-stress`, `amp`, `access`, `students`, `stress`, then `receipt`. Rerun from Settings in the same runtime. A completed stage has an event marker. To reconnect, repeat setup with the same archive and persistent directory. Use `RESUME_ARM` only for a genuinely interrupted fit. All four teachers must share device type, packages, seed, training shape and underlying training code. Keep failed attempts and changes in hardware visible.
4. The notebook can download the evidence after any stop. Save the final ZIP privately. Keep the full raw data and note any failed jobs. A new backend can change weights, trajectories, timings and even scientific decisions. Cross-device numerical equality is a measurement, never an acceptance requirement. A complete but negative experiment is useful.

**GPU scope.** MJX parity and PPO training require a recorded GPU when requested. Gym, native MuJoCo replay, tracker learning, ONNX, stress scoring and films stay on the host CPU, including within Colab. CPU fallback for a required GPU stage is an error. A Colab result cannot establish on-robot latency.

### Compare two independently collected runs

Extract your own trusted notebook ZIP to a new folder outside the checkout, preserving the folder structure. Use the same package as the run. Pass the inner directory containing `study.json` and `ubuntu/`. The optional second command uses the terminal receipt as the reference.

~~~bash
C=/path/to/extracted-run
python scripts/study_receipt.py "$C" runs/gpu-vs-reference --require-gpu --reference results/research/cpu.json
python scripts/study_receipt.py "$C" runs/gpu-vs-mine --require-gpu --reference "$R/receipt/receipt.json"
~~~

`receipt/status.json` shows coverage, `differences.csv` reports changed fields including continuous outcomes, survival, gait, exposure and timing, and `systems.json` retains the two training systems separately. There are 3,179 keyed records, including 448 collection attempts, repeated controls and evaluations at multiple budgets. Treat 3,179 as a reconciliation count. It conveys no independent sample size. An exported ZIP can contain paths, package metadata, logs and weights. Publish only reviewed extracts.

## Before paying for longer training

The two straight survivors in the motion-pair prior arm stayed almost still. The [original proposal](archive/design/phase-proposal.md) led to a [separate phase-aligned comparison](../results/phase/README.md). That experiment gives both arms the same time-indexed reference, full state and response features. It compares reward packages under a fixed straight command and tests what changes when feedback is disabled. The [delay-aware study](delay.md) then asks what is gained by forecasting, queue exposure during learning and information access. These are distinct from scaling the original AMP recipe.

Use the small paired pilot as a stop rule. Before further scale, require evidence of forward travel, sustained alternation in both halves and tolerable slip on multiple starts. Continue to report hand error, heading, tracking and delay failures. Changing to a fixed command, adding a clock or changing observations creates a separate study. Qualification for the original task remains [the existing three-fit no-prior rule](gait.md). Preserve the original negative result even if a subsequent experiment succeeds.

The larger size sweep is optional. Use `python scripts/calibrate.py runs/size-64 --stage size --batch 64 --gpu --execute` in the isolated GPU worker. Available shapes are 16, 64, 128, 256, 512, 1024, 2048 and 4096. Stop before the agreed time or memory cap. Each changes PPO minibatch semantics. Report failures, all four warm observations, cold cost and device memory availability. Run once more at the selected fixed shape. A variable shape is a new treatment. Save the complete setup and a forecast based on measured training, checkpoint and evaluator costs.

The existing `run_m2.py --targets 2000000 10000000 20000000` schedule is cumulative within a fit. Each update contains 24B transitions. Round up to a full block and score every point on each of seeds 0, 1 and 2. With B16 an unchanged 20M plan would write very large histories. Profile storage and checkpoint time first. Passing the original gate requires every fit at the same point. Follow the [M4](milestone-4.md) and [M5](milestone-5.md) rules for matched cohorts. The held-out roster remains a proposal pending contamination review and explicit freeze.

## Publication boundary

A reproducibility release can publish negative and positive findings together. Keep the software checks, skill decision and publication decision separate. Before publishing, review licensing of code and inputs, test the source ZIP in a fresh hosted environment, compare every reported result, choose a license, check privacy, and attach the source identity to the evidence. Keep the handoff, workspaces with personal paths, run logs and private checkpoints outside the public package. A paper would also require independent fits, a fresh literature and novelty review, and a clear separation between this synthetic simulator, external benchmark reproduction and hardware validation.

For the critique, start from the two straight survivors that barely moved. Then ask why the clock fails where the fitted model succeeds, how retention changes the population, why 20 ms helped but 40 ms failed, and why the nine-controller M5 comparison has so few load recipients. Keep a separate note of which claims would change if the hosted run differed.

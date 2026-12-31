# Rehearse a StrideCheck release

**Walking transfer.** The [new CPU experiment](walking.md) has a standalone fit and replay route, two matched films and a public recount. The full campaign includes the fit and replay. The 10-stage checks recount the public walking measurements in the test suite.

[Reading order](reading-order.md) · [Release runner](../scripts/release.py) · [Tally](../results/research/tally.csv) · [Notebook guide](../notebooks/README.md) · [Research context](literature.md)

Use **profile 39** or the 17-stage route for a first reproducible public demonstration. It includes training and two films. Use **the full campaign** for the broadest end-to-end CPU run. It adds the other training seeds, three MJX pairs and solver controls, original teacher and student training, the M3 checkpoint audit and M5 development stress. Reproduction, scientific qualification and publication are separate decisions.

## Environment

Work in the repository root in Ubuntu or WSL. Use the existing research interpreter if it is ready. For a clean checkout use Python 3.12, GCC with OpenMP, a Linux MuJoCo wheel and an editable installation. This preserves the file layout needed for the motion prior. The local tests use Python 3.12.3, NumPy 2.2.6, Torch 2.15.0+cpu, MuJoCo and MJX 3.3.7 and JAX 0.6.2. The package declares ranges for some dependencies. Save the resolved versions for every run.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.5,<3'
python -m pip install -e '.[research,plots,dev]'
python -m pip check
python -c 'import stridecheck, sys; print(sys.executable, stridecheck.__file__)'
~~~

## Inspect the host before a long run

[Recount the T4 comparison](../results/hosted/README.md) with the standard library, then check the research environment on a fresh output path.

~~~bash
python3 -I -B -S results/hosted/check.py
python -m pip check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/run_delay.py demo runs/demo-host-01
~~~

If the demo reports “Previous motion used a different basis or checkpoint”, keep the original source and hashes. The controller rebuilds a floating-point sensitivity table before accepting the saved weights. One Colab host reproduced the exact basis only after using the reference CPU kernels. On Linux x86-64 **only if all cores expose AVX2 and FMA**, the following mirrors the numerical settings in CI and the recovered T4 session. Use a new terminal session for the comparison and retain the environment for every child process.

~~~bash
if [ "$(uname -sm)" = "Linux x86_64" ] && awk '/^flags[[:space:]]*:/ {n++; if (!/ avx2 / || !/ fma /) bad=1} END {exit !(n && !bad)}' /proc/cpuinfo; then
  export OPENBLAS_CORETYPE=Haswell
  export NPY_DISABLE_CPU_FEATURES=AVX512F,AVX512CD,AVX512_KNL,AVX512_KNM,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/run_delay.py demo runs/demo-host-02
fi
~~~

Check all three screen outcomes and the trace comparisons. A persistent identity mismatch needs investigation. Never edit the reference digest. The release runner records CPU features, GCC version and numerical settings in the rehearsal ledger. Changing those inputs invalidates a resume. Keep the original checkout with any older run and use a fresh path for this version.

## Choose one output directory per route

Preview any plan by removing `--execute`. A preview lists arguments without creating the run. The launcher sets the child processes to CPU and limits thread pools. The full campaign contains the shorter routes, so select the scope you need before starting.

~~~bash
python scripts/release.py runs/review-01 --check-only --execute
python scripts/release.py runs/release-01 --execute
python scripts/release.py runs/campaign-01 --full
python scripts/release.py runs/campaign-01 --full --execute
~~~

| Route | What finishing establishes | What to review |
|---|---|---|
| 10 checks | Recounts M1, historical research, phase, M3 and delay evidence. Runs lint, format checks, tests and the M3 public recount and verification. | Look at the first failing log. These stages do not refit the published policies. |
| 17 stages | Adds the frozen forecast demo, an MJX CPU gate, a fresh native seed-0 fit, 565 episodes, a diff and two verified films. | Inspect `events/14-diff-native-calibrated-0.log`, `learning40/progression.mp4` and `control40/progression.mp4`. |
| 106 stages | Adds walking transfer and closed-loop replay, eight more mixed-delay fits, six clean controls, [equal-budget comparisons](paired.md), [M5 controlled recovery](recovery.md), retention checks, [the backend comparison and solver experiments](backends.md), six earlier phase fits and the [staged study](research.md) through its development receipt. Measures M3 from the fresh four-arm archive before M4 and M5. | Keep every training seed. Compare the new M3 pairs, seven student arms, exposure counts, restart checks and study receipt with their matching evidence. |

The illustrated CPU rehearsal completed all 17 stages. A fresh 640-update native fit reproduced the recorded scalar fields and all 565 trace hashes, with zero gait flips. The comparison also reported a source difference in `delay/train.py` relative to the historical fit. This is outcome agreement across revisions. The new paired measurements were run as individual experiments. The extended plan was checked for command compatibility. Its component experiments have separate records. A single uninterrupted 106-stage reproduction is outstanding. A full campaign uses substantial CPU time and disk. It reuses the supplied planned motion where applicable. The optional historical Gym baseline, hosted GPU runs, manual debugger exercises and exploratory design pilots have separate procedures.

## Protect the record

Each run writes `rehearsal.json`, one log per stage and fresh output folders. The ledger records the commands, source hashes, software versions, times and file hashes. Use `--resume` with the same arguments only between completed stages when the ledger is ready and all files match. Preserve failed and partial stages and choose a fresh run. Older studies bind their own source and packaging revisions. Use their original bundles to resume old receipts. Delay and phase actor snapshots are evaluation checkpoints.

Inspect changes even after a successful command. The runner allows a completed comparison with numerical differences. To require exact paired fields for the default local seed, run the following from the repository root.

~~~bash
python scripts/compare_delay.py native-calibrated-0 runs/release-01/delay/native-calibrated-0-score --require-exact
~~~

Read each comparison in order of environment, inputs, reset pair, termination, trace digest and decision. For M3 use [its own three routes](milestone-3.md) to separate a table recount, fixed-input model measurements and retraining. For the original teacher, use [the receipt procedure](reconciliation.md). For M5 record who reached the disturbance. Do not substitute a development grid for the sealed evaluation.

## Run the two new experiments

The ten-stage preflight now includes equal-budget learning checks, paired gait recounts and recovery telemetry tests. For a targeted additional replay, use `python scripts/run_recovery.py results/recovery --verify`. For fresh training, follow [paired PPO](paired.md) or [controlled recovery](recovery.md). The full campaign reuses each newly trained mixed actor and both new student exports. Check the paired results in `paired/seed-*/report.json` and `recovery/report.json` beside the original assignments. Comparison logs live under `events/`. Keep all failed conditions and logs. A successful verifier can still report scientific differences.

## Record your own repetition

Use a copy of the [CSV](../results/research/tally.csv) or the companion offline HTML tally. Import the JSON exported by a previous tally before entering new work. Keep backups of your export. Each personal entry should identify the command, release digest, host, seed, output path, date, observed value and any discrepancy. A local reference result belongs in the expected column until you generate your own receipt.

In VS Code choose **31** for the earlier actor with prediction, **32 → 33 → 34 → 35** for fit, score, film and diff, **36 → 37** for the MJX gate and fit, **38** for M3 and **39** for the 17-stage run. Reuse a slot within a sequence and start a fresh slot when repeating it. The [debugging guide](debugging.md) covers the original M1 profiles.

For the earlier single-arm workflow in Colab open [05 Delay and release](../notebooks/05_Delay_and_release.ipynb) with the matching **StrideCheck-Control.zip**. The default checks are CPU-only. To measure a GPU select a GPU runtime, set `GPU = True` and leave `RUN_FIT = False` for the first check. Inspect the reported device, errors and latency. If justified, enable `RUN_FIT` before the training cell and retain both backend diffs. Save the personal ZIP before the runtime expires. Only MJX physical transitions use that device. The [notebook catalogue](../notebooks/README.md) covers the separate M1, phase and M3–M5 paths. The [verified T4 default pass](../results/hosted/README.md) covers M0, M1, the MJX physics check and a CPU demo in the walking notebook. The [three T4 pairs](../results/t4/README.md) have a separate extract. The general-command GPU run remains incomplete. Keep earlier bundles pinned to their own receipts.

## Public scope

Stage only the reviewed source bundle, compact tables, tests, figures and notebooks with cleared outputs. Keep the personal workspace, tally exports, backups, raw checkpoints, event logs and runs private. A package listing may contain local paths. Check the source archive, choose repository metadata and review the public diff. Run the checks on the proposed revision. Save the revision and environment with the published results. Tag only the version actually tested. The runner does not contact GitHub, open the reserved evaluation or post to LinkedIn.

A defensible public summary after local reproduction is “I tested a simulated biped under 0, 20 and 40 ms motor delays. A queue predictor restored 20/20 delayed walks for an existing PPO actor. Only one of three retrained policies kept all clean passes. I checked where simulator agreement stopped predicting training agreement.” Include the [study limits](../results/delay/README.md), a comparison film and the actual rehearsal command. Limit GPU claims to the measurements in the hosted receipt. Hardware performance and student robustness require separate evidence.

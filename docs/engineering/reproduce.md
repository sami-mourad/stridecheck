# Reproduce StrideCheck on Ubuntu

[Documentation](../README.md) / [Engineering](README.md)

For a quick check of recorded results, use [the evidence index](../../results/README.md). For GPU experiments use the [current Colab workflow](../../notebooks/README.md#run-the-public-study-on-colab). The CPU recipes below can run new experiments.

Use **profile 39** or the 17-stage route for a first reproducible public demonstration. It includes training and two films. Use **the full campaign** for the broadest end-to-end CPU run. It adds the other training seeds, three MJX pairs and solver controls, original teacher and student training, the M3 checkpoint audit and M5 development stress. The [three-teacher follow-up](../../results/replication/README.md) and [post hoc T4 comparison](../../results/t4/push/README.md) have separate checks.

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

[Check the hosted baseline](../../results/hosted/README.md) and [paired T4 results](../../results/t4/README.md) with the standard library, then check the research environment on a fresh output path.

~~~bash
python3 -I -B -S results/hosted/check.py
python3 -I -B -S results/t4/check.py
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
| 106 stages | Adds walking transfer and closed-loop replay, eight more mixed-delay fits, six clean controls, [equal-budget comparisons](../experiments/m2-paired.md), [M5 controlled recovery](../experiments/m5-hand-loads.md), retention checks, [the backend comparison and solver experiments](backends.md), six earlier phase fits and the [staged study](general-commands.md) through its development receipt. Measures M3 from the fresh four-arm archive before M4 and M5. | Keep every training seed. Compare the new M3 pairs, seven student arms, exposure counts, restart checks and study receipt with their matching evidence. |

The illustrated CPU rehearsal completed all 17 stages. A fresh 640-update native fit reproduced the recorded scalar fields and all 565 trace hashes, with zero gait flips. The comparison also reported a source difference in `delay/train.py` relative to the historical fit. This is outcome agreement across revisions. The new paired measurements were run as individual experiments. The extended plan was checked for command compatibility. Its component experiments have separate records. A single uninterrupted 106-stage reproduction is outstanding. A full campaign uses substantial CPU time and disk. It reuses the supplied planned motion where applicable. The optional historical Gym baseline, hosted GPU runs, manual debugger exercises and exploratory design pilots have separate procedures.

## Protect the record

Each run writes `rehearsal.json`, one log per stage and fresh output folders. The ledger records the commands, source hashes, software versions, times and file hashes. Use `--resume` with the same arguments only between completed stages when the ledger is ready and all files match. Preserve failed and partial stages and choose a fresh run. Older studies bind their own source and packaging revisions. Use their original bundles to resume old receipts. Delay and phase actor snapshots are evaluation checkpoints.

Inspect changes even after a successful command. The runner allows a completed comparison with numerical differences. To require exact paired fields for the default local seed, run the following from the repository root.

~~~bash
python scripts/compare_delay.py native-calibrated-0 runs/release-01/delay/native-calibrated-0-score --require-exact
~~~

Read each comparison in order of environment, inputs, reset pair, termination, trace digest and decision. For M3 use [its own three routes](../experiments/m3-access.md) to separate a table recount, fixed-input model measurements and retraining. For the original teacher, use [the receipt procedure](reconciliation.md). For M5 record who reached the disturbance. Do not substitute a development grid for the sealed evaluation.

## Inspect the paired training and recovery runs

The ten-stage preflight now includes equal-budget learning checks, paired gait recounts and recovery telemetry tests. For a targeted additional replay, use `python scripts/run_recovery.py results/recovery --verify`. For fresh training, follow [paired PPO](../experiments/m2-paired.md) or [controlled recovery](../experiments/m5-hand-loads.md). The full campaign reuses each newly trained mixed actor and both new student exports. Check the paired results in `paired/seed-*/report.json` and `recovery/report.json` beside the original assignments. Comparison logs live under `events/`. Keep all failed conditions and logs. A successful verifier can still report scientific differences.

## Debugging profiles

In VS Code choose **31** for the earlier actor with prediction, **32 → 33 → 34 → 35** for fit, score, film and diff, **36 → 37** for the MJX gate and fit, **38** for M3 and **39** for the 17-stage run. Reuse a slot within a sequence and start a fresh slot when repeating it. The [debugging guide](debugging.md) covers the original M1 profiles.

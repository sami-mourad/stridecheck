# Milestone 1 · Measurement and parity

[Reading route](reading-order.md) · [04 TRAIN and 05 SMOKE breakpoints](debugging.md) · [Cross-host receipts](reconciliation.md) · [Release checks](release.md)

This gate answers two questions. Can both simulation paths replay the same targets for long enough to compare policies? Can the records distinguish a short successful program run from a controller that can balance?

## Reproduce the local check

Use a fresh Python 3.12 environment in the repository root. The reference Windows run used a local dependency cache. The commands below use ordinary package installation.

~~~bash
python -m pip install -e ".[research,dev,plots]"
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
python scripts/run_m1.py runs/m1 --plots
~~~

The driver writes a native/MJX trace, a no-prior teacher, the five paired probes and their figures. It stops here. Inspect the differences in duration, tracking and reach. A single checkpoint cannot show a learning trend. To exercise the data path through ONNX and the audit, run the disposable smoke stage explicitly.

~~~bash
python scripts/run_m1.py runs/m1 --stage smoke --plots
python scripts/check_smoke.py runs/m1/smoke runs/m1/parity.json
python -m stridecheck verify runs/m1/teacher
python -m stridecheck verify runs/m1/smoke
python -m stridecheck verify runs/m1/replay250
~~~

Use a fresh root for a repeat. Add `--video` to the smoke command for the existing three-controller rendering. Omit `--plots` if only the research and development extras are installed. A CPU run cannot validate the hosted GPU environment.

## Colab

Upload the single [notebook](../notebooks/Start_here.ipynb) in a fresh GPU runtime. Select the matching ZIP containing the top-level `stridecheck/` directory in section 1. The installer uses an isolated environment with JAX 0.6.2, one CUDA 12 plugin family and CPU PyTorch. It leaves the hosted kernel’s installed packages intact. Expect installation and compilation time on a fresh VM.

1. Set `USE_DRIVE` and a fresh `NAME` before section 2. Drive persistence requires mounting your Drive. Local VM output disappears when the runtime is discarded.
2. Section 3 checks package metadata before importing JAX, requires a synchronized GPU calculation, runs the parity tape on that backend, then trains the teacher. The test suite and native evaluation explicitly select CPU. A CPU result cannot pass the GPU gate.
3. Inspect the teacher probe. For a full M1 integration check, set `RUN_STUDENT_SMOKE = True` and run section 4. This copies the teacher before fitting a student. To check the teacher alone, leave it false.
4. Section 5 packages this run alone, including logs and models. Return the ZIP privately. If a stage fails, preserve its original stderr and exit status. Do not retry over the same completed evidence.

The earlier notebook reported a duplicate CUDA registration on a successful diagnostic retry. The original aborted subprocess had no captured stderr. The new isolation and preflight address that conflict. A live Colab run is required to confirm compatibility.

## Equivalent individual commands

The first sequence below is a smaller CPU check for one disposable directory, independent of the driver. It uses the exact 4 × 16 × 2 teacher budget. One audit reset tests all delays and friction cells. The driver uses three resets so it can exercise both exposed and unexposed rows at 50 ticks.

~~~bash
python scripts/check_parity.py runs/manual/parity.json
python -m stridecheck teacher runs/manual/test --batch 4 --horizon 16 --updates 2 --seed 0
python -m stridecheck probe runs/manual/test --seeds 81 82 --horizon 50
python -m stridecheck student runs/manual/test --rounds 2 --samples 64 --epochs 2
python -m stridecheck audit runs/manual/test --seeds 201 --horizon 50 --pushes 0 1
python -m stridecheck verify runs/manual/test
python scripts/analyze_audit.py runs/manual/test --output runs/manual/analysis.json
python scripts/check_smoke.py runs/manual/test runs/manual/parity.json
~~~

For the completed driver layout, regenerate the figures and reports without training.

~~~bash
python scripts/analyze_audit.py runs/m1/replay250 --output runs/m1/audit_250.json
python scripts/plot_m1.py --probe runs/m1/teacher --audit runs/m1/replay250 --short runs/m1/smoke --parity runs/m1/parity.json --output runs/m1/figures
python notebooks/plot_report.py runs/m1/replay250/episodes.json runs/m1/teacher/teacher.json runs/m1/diagnostics.html
~~~

For independent training seeds, pass multiple run directories together. If corresponding one-round BC runs exist, provide them after `--round1`. The reader pairs on training seed and requires matching teacher digests for that contrast.

~~~bash
python scripts/analyze_audit.py runs/s0 runs/s1 runs/s2 --round1 runs/b0 runs/b1 runs/b2 --output runs/paired.json
~~~

## Reading the evidence

| Where | What to inspect |
|---|---|
| parity.json | Free-motion error, first contact, height error per tick, first crossing and censoring. Thresholds are fixed before replay. |
| teacher/teacher.json | Per-update task terms, unnormalized public observation moments, first-update drift, optimizer diagnostics, cold flags, allocator peak when available and timing. |
| teacher/probe_2.json and probe_2.msgpack | Identical starts, nominal conditions and an exact copy of the evaluated weights. The probe series rejects duplicate and missing pairs. Historical JSON without weights is marked unverified. |
| smoke/student_metrics.json | Cumulative training queries, transitions and actual optimizer calls. Evaluation calls are separate. The last epoch’s loss is weighted by minibatch size. The older metric names remain readable. |
| smoke and replay250 | Frozen identical weights. Each folder has its own 162-row grid, cell summaries and manifest. Only the evaluation horizon changes. |
| audit_50.json and audit_250.json | Nominal contrasts, optional BC analysis, unpushed sensitivity and exposed pulse outcomes. Inspect the counts, prior, horizon and pairing before comparing results. |
| logs | Separate command, output and return code for each subprocess. GPU logs include one-second device-wide samples if nvidia-smi is available. |
| figures | Probe differences, replay curves, parity and editable SVG equivalents. Seaborn is optional. Local CPU rendering never occupies the training accelerator. |

### Integrity and failure behaviour

- A SHA-256 receipt detects changes to listed files. It does not authenticate an author or cover arbitrary extra files. Keep source and evidence bundles together. The Git revision is null in an unversioned ZIP. Python source digests remain recorded.
- Fit and audit commands refuse to overwrite a completed result. Keep the parent teacher available for future cumulative training. The teacher format remains version 1.
- For a regular CLI resume, keep the source, seed, shape, prior, device and dependencies fixed. A fresh process can compile again. Every first update in a process is excluded from the warm median. With no warm sample the rate is null.
- A checkpoint cannot include its own write time. A small digest-bound timing receipt preserves it across resume. A missing measurement is distinct from an update without a checkpoint. This timing sidecar is operational metadata.
- Missing comparisons, unobserved fixed windows and unavailable hardware metrics use null. Invalid numerical values or inconsistent exposure, shape, pairing or receipt checks fail explicitly. One training seed produces no training-seed interval.
- The CPU smoke checks the implementation. It grants no evidence of walking convergence or physical transfer. Calibration, classical controllers, changed training variants, hand loads and the held-out grid remain outside this milestone.

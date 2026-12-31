# Choose a notebook by the result you need

**First visit?** Open [00 Start Here](00_Start_Here.ipynb) for a three-minute walk through M1–M5. Read the illustrated results in place or run the cells on a local checkout with a Python kernel. The examples use only the standard library and read the versioned CPU measurements. [Start_here.ipynb](Start_here.ipynb) is the earlier hosted M1 workflow.

## Run the public study on Colab

**Start with a fresh run name.** The new upload includes the [MIT License](../LICENSE) and has a different digest from the historical source. Its packaging has been checked locally. Hosted execution of this exact ZIP remains unverified. The [three T4 training pairs](../results/t4/README.md) finished under the historical source. The larger GPU study stopped at the restart check, then at physics parity on retry. Keep those checks enabled and preserve partial returns.

[Colab Study](Colab_Study.ipynb) runs the current experiment from this checkout. The [three-minute walkthrough](00_Start_Here.ipynb) works offline if you only want to read and recount the measurements.

1. Build the upload **locally** from a clean checkout with Python 3.11–3.13. From the repository root run `python3 -I -B -S scripts/prepare_colab.py`. No package installation or network connection is needed for this step. The [builder](../scripts/prepare_colab.py) reads an [explicit file list](colab-inputs.txt), preserves the recorded CPU references and checks the archive digest against the notebook. It skips your local runs and refuses to replace a different archive.
2. Open `notebooks/Colab_Study.ipynb` in Colab, select a GPU runtime and choose **Run all**. When prompted for source, upload only `runs/StrideCheck-Study.zip`. Temporary storage is the default. Set `USE_DRIVE = True` before setup if you want to resume from Drive. Start with the baseline, then review the [previous hosted comparison](../results/hosted/README.md). If CPU preflight cannot reproduce the saved motion after the guarded retry, keep the traceback and versions. Leave the verification checks intact.
3. Download each return ZIP and copy its printed SHA-256. Replace both placeholders below. The checker validates the returned bytes and source identity before publishing a fresh extraction folder.

```bash
python3 -I -B -S scripts/unpack_colab.py RETURN.zip --into runs/returns --source runs/StrideCheck-Study.zip --sha256 PRINTED_SHA256
```

4. For [walking transfer and recovery](../docs/walking.md) set `WALKING = True` in section 3 and run sections 3–4 in the same session. Review the two films and gait results. Select `PAIRED_SEEDS` and `FULL_STUDY` separately for longer experiments. Compare each archive’s `PASS.json` with your intended settings. The public bundle has its own source digest. Existing historical sessions and archives retain their original source identity.

**Paired studies.** [Equal-budget clean and mixed PPO](../docs/paired.md) and [controlled hand-load response](../docs/recovery.md) extend the development evidence. [Release checks](../docs/release.md) cover both studies.

[Reading order](../docs/reading-order.md) · [Release procedure](../docs/release.md) · [VS Code walkthrough](../docs/debugging.md) · [Training receipts](../results/research/tally.csv)

## Earlier notebook editions

Use [05 Delay and release](05_Delay_and_release.ipynb) for the earlier single mixed-fit workflow. Use [03 Information](03_Information.ipynb) if your main question is accountability. Use [S1 Control](S1_Control.ipynb) to understand a delayed motor command without training anything.

The numbers describe notebook editions and study routes. They are independent of the milestone numbers. The two 03 notebooks serve different purposes. Choose by title. Each study has its own evidence contract, expected workload and source revision. Start a new output directory for a new run. Retain the original source bundle with every receipt.

### Milestone notebooks

| Goal | Notebook and environment | What to check before continuing |
|---|---|---|
| **M1 · Measurement** | [Start here](Start_here.ipynb), hosted GPU worker with native CPU checks | A 128-transition teacher and five paired starts. Set `RUN_STUDENT_SMOKE = True` for export and both audit caps. Check [the M1 contract](../docs/milestone-1.md) and [receipt](../docs/reconciliation.md). |
| **M2 · General command baseline** | [02 Progression](02_Progression.ipynb), isolated GPU worker and CPU replay | Sections 3–5 check restart, sizing and teacher checkpoints. Sections 6–8 are optional blind, four-student and stress comparisons. Use [the gait criteria](../docs/gait.md) before interpreting a film. |
| **M2 · Learn the planned walk** | [04 Phase PPO](04_Phase_PPO.ipynb), CPU runtime | Compare tracking and task-only fits under [the same motion prior](../docs/phase.md). Preserve the clean, delay, pulse and combined results. This is the original phase comparison. |
| **M2 · Learn with a queue** | [05 Delay and release](05_Delay_and_release.ipynb), historical workflow | Read [the delay protocol](../docs/delay.md) and [MJX checks](../docs/mjx.md). Record the plant, prediction model, actual backend and retained clean results with each delayed comparison. |
| **M3 · Audit private inputs** | [03 Information](03_Information.ipynb), [M3 CLI](../scripts/run_m3.py) | Check training identity, actor access and critic access separately. The [M3 runbook](../docs/milestone-3.md) distinguishes a public recount, model checks and retraining. |
| **M4 · Compare students** | [03 Learn and audit](03_Learn_and_audit.ipynb), stages through `students` | [Seven arms](../docs/milestone-4.md) test public frame coverage, caller, assignment of delay, label budget and behavior after export. The earlier four-arm design lives in 02. |
| **M5 · Rehearse a stress audit** | [03 Learn and audit](03_Learn_and_audit.ipynb), stages through `stress`, `films` and `receipt` | Compare the roster, exposure counts and matched adverse film. Read [the held-out boundary](../docs/milestone-5.md) before describing generalization. This route also includes earlier M1–M3 experiments. |

Use the matching **StrideCheck-Control.zip** for the earlier notebooks. The paired experiments have standalone commands in the linked guides. For exact historical comparison keep the original archives named by older notebook instructions. The [research runbook](../docs/research.md) describes the multi-stage 03 study with 3,179 comparison records. The [phase runbook](../docs/phase.md) describes 290 scored episodes per complete fit with stress enabled. Different row counts reflect different designs. Record your fresh host and numerical differences separately. A local syntax check cannot certify a hosted GPU run.

## Five supplementary notebooks

These are read-only worked examples. Open them in the checkout so the relative figure paths resolve. Their optional Python cells read saved data or use illustrative inputs. They do not require a training run.

| File | Question | Worked evidence |
|---|---|---|
| [S1 Control](S1_Control.ipynb) | When can the right knee respond? | [Delay drawing](figures/S1.svg), 17-motor table and a sample torque calculation |
| [S2 Gym](S2_Gym.ipynb) | Can a close clone finish behind its starting point? | [Signed displacements](figures/S2.svg) for five Gym resets |
| [S3 Recovery](S3_Recovery.ipynb) | Can a checkpoint resume training? | [Counters](figures/S3.svg) for a tiny fit and a profiling worksheet |
| [S4 Prior](S4_Prior.ipynb) | Which part of the score came from the synthetic prior? | [Style contribution](figures/S4.svg) for the historical diagnostic |
| [S5 Report](S5_Report.ipynb) | Can another reader recalculate an unfavorable contrast? | [Duration changes](figures/S5.svg) from [nine nominal trials](../results/m1/nominal/README.md) |

## All 16 study obligations

The [two-week protocol](../docs/study.md) has 14 exercises plus budget and reporting requirements. This table replaces the [proposal-era coverage list](../docs/archive/design/notebook-coverage.md). The [closed-book review](../docs/exam.md) is a separate study aid. The [tally](../results/research/tally.csv) records the individual results you have personally checked.

| Day | Inspect | What the available evidence covers and where it stops |
|---|---|---|
| 1 | M1 + S1 | Predict the right-knee response at each lag. Test the [actual queue](../tests/test_physics.py) as well as the paper example. |
| 2 | S2 + [Gym trace](../results/research/gym.json) | Compare five signed displacements. A later local rerun differed from the historical environment. Keep the environment version with each trace. |
| 3 | S3 + [restart](../docs/notebook-audit.md) | Compare the small continuous and interrupted CPU runs. Hosted restart and replay-only actors have separate contracts. |
| 4 | [Profiling](../docs/notebook-audit.md) | Inspect cold and warm work in the [local measurements](../results/research/systems.png). Budget GPU shapes from measured device headroom. |
| 5 | 02 + [baseline curves](../results/development/README.md) | Follow tracking, reach and duration versus training steps on the general task. Qualification still has its own three-fit requirement. |
| 6 | 02 + [gait screen](../docs/gait.md) | Reconcile the neutral and oscillator controls with support switches and early falls. |
| 7 | 04 + 05 | Review three matched seeds for [phase tracking](../results/phase/README.md). Repeat at zero, one and two queued ticks with the delay protocol. Keep the general command qualification separate. |
| 8 | 03 Learn and audit | Check [student comparisons](../docs/milestone-4.md) with one frozen teacher. Separate caller changes from differences in sample reuse. |
| 9 | M1 + M4 | Verify action and latent export. Inference-only latency omits sensing, scheduling, command transfer and plant dynamics. |
| 10 | M1 + [audit grid](../results/m1/m1_pairs.csv) | Check three controllers × three starts × three frictions × three delays × two pulse assignments at each cap. |
| 11 | M1 + S5 | Compare assigned, started and completed pulses. Revisit [M5 exposure](../results/research/exposure.png) for the delayed hand load. |
| 12 | S4 + 03 + 04 | Separate the old synthetic diagnostic, the motion-pair discriminator and a phase-aligned tracking reward. Each comparison changes a different training signal. |
| 13 | M5 + S5 | Development failures and stress assignments are available. The independent holdout requires a frozen roster and separate decision. |
| 14 | 05 + [release](../docs/release.md) | Re-run a chosen comparison and retain any discrepancy, including a failed gate. Record which artifacts were checked and which were regenerated. |
| Budget | [Measurement reference](../docs/definitions.md#07-compute-and-provenance) | Keep plant transitions, model predictions, label queries, gradient steps, wall time and device identity in separate columns. |
| Report | [Critique](../docs/critique.md) | Include the design, fit counts, paired changes, early failures, limitation and a proposed intervention. |

## Historical origin

[00 Pilot](00_Pilot.ipynb) preserves the 16-cell M0 notebook without executed outputs. It assumes the earlier installation and CLI. Use the [pilot results](../results/README.md) and [CPU diagnostic](../results/diagnostics.html) for provenance. Notebook SHA-256 `1edbcbfb5e445bddc2f6225f06929d447f3304cb1e2e8999f77920d70936f793`. Original ZIP SHA-256 `c18bb180cd71ba5c0d8a1c58b93371900be02245d77230ca0691196443c8eda2`.

## Contract for the next notebook

State one question and a comparison that could change the answer. Delegate experimental work to a checked command. Declare the input archive and operating environment, keep expensive stages opt-in and write evidence to a new location. Report raw denominators and failures. Link the result and its remaining limitations here and in the [study guide](../docs/README.md).

# StrideCheck notebooks

[Project](../README.md) · [Results](../results/README.md) · [Run on Ubuntu](../docs/engineering/reproduce.md)

**Read or recount.** Open [00 Start Here](00_Start_Here.ipynb) for the illustrated M1–M5 walkthrough. Run it with a Python kernel inside a checkout to inspect the recorded CPU measurements. Its examples use only the standard library.

**Train or replay.** [Colab Study](Colab_Study.ipynb) is the GPU entry point. The notebook delegates experiments to the checked Python commands. The historical notebooks below preserve earlier methods.

## Run the public study on Colab

The [three historical T4 pairs](../results/t4/README.md) completed. A separate larger campaign reached **28/46 stages**. Two fits differed before a restart, and a deterministic retry stopped earlier at physics parity. Leave both checks enabled. The public source bundle includes the MIT notice and differs from the historical T4 upload. Its packaging is checked locally and in CI. Hosted execution of this exact ZIP remains unverified.

### Get a matched pair

From the [GitHub release](https://github.com/sami-mourad/stridecheck/releases/latest), download `Colab_Study.ipynb`, `StrideCheck-Study.zip` and `SHA256SUMS` into one directory. Use the two named assets for the same version. GitHub’s automatic source archives have a different layout and digest.

~~~bash
sha256sum -c SHA256SUMS
~~~

Alternatively, from a clean checkout run `python3 -I -B -S scripts/prepare_colab.py`. The [builder](../scripts/prepare_colab.py) reads an [explicit file list](colab-inputs.txt), verifies the notebook’s digest and writes `runs/StrideCheck-Study.zip`. Use that file with `notebooks/Colab_Study.ipynb` from the same checkout.

### Choose the budget

1. Open the notebook in a GPU runtime. In section 1 choose a fresh `NAME`. Temporary storage is the default. For persistence set `USE_DRIVE = True` before setup and authorize the mount. Keep historical runs separate.
2. Upload only `StrideCheck-Study.zip` when prompted. Run setup and preflight. Confirm the worker, CPU motion checks and GPU calculation. If the guarded CPU retry fails, save its traceback and versions. Stop before training.
3. In section 3 keep `DELAY_FIT = False` and `FILMS = True`. Start with the first row and run section 4. Save each return before increasing the budget. Reuse the same name and source for compatible passes. After a runtime restart, rerun setup and preflight first.

| Pass | `WALKING` | `PAIRED_SEEDS` | `FULL_STUDY` | Additional evidence |
|---|---|---|---|---|
| Baseline | `False` | `()` | `False` | M1, both 162-trial grids, 2,250-step check and forecast |
| Connected walking | `True` | `()` | `False` | Frozen teacher, students and force branches |
| First pair | `True` | `(0,)` | `False` | Clean and mixed GPU training for one seed |
| All pairs | `True` | `(0, 1, 2)` | `False` | Two additional seed pairs and comparison with both CPU backends |
| Optional larger campaign | `True` | `(0, 1, 2)` | `True` | General-command experiments subject to the [known failure gates](../results/t4/README.md#what-stopped-the-larger-study) |

`()` requests no paired fits. `(0,)` requests **both** training arms. The walking study uses an update-480 teacher and native CPU evaluation. The paired experiments train through update 640. Neither the [three-teacher replication](../results/replication/README.md) nor the [later exploratory replay](../results/t4/push/README.md) is a required output of this notebook.

### Verify a return

Download each ZIP and retain its printed SHA-256. In a local checkout, substitute the actual return, original upload path and printed digest.

~~~bash
python3 -I -B -S scripts/unpack_colab.py RETURN.zip --into runs/returns --source runs/StrideCheck-Study.zip --sha256 PRINTED_SHA256
~~~

Check `PASS.json` for **the selected settings and completion status**. The archive may contain older passes. For a partial return inspect `steps/` and `study/events/` and keep the first error. A lost VM can prevent packaging. If the session is still connected, `download()` retries a blocked download. Compare the [hosted baseline](../results/hosted/README.md) and [T4 records](../results/t4/README.md) separately. Keep raw checkpoints and logs outside version control.

## Historical notebooks

Earlier workflows may assume superseded archives or settings. Use these for reading and protocol history.

* **Pilot and early M1** · [Original pilot](00_Pilot.ipynb) · [Earlier hosted M1](Start_here.ipynb) · [Pilot results](../results/README.md#early-pilots)
* **Worked examples** · [Control](S1_Control.ipynb) · [Gym](S2_Gym.ipynb) · [Recovery](S3_Recovery.ipynb) · [Prior](S4_Prior.ipynb) · [Reporting](S5_Report.ipynb)
* **Earlier experiment versions** · [Progression](02_Progression.ipynb) · [Information](03_Information.ipynb) · [Learning and audit](03_Learn_and_audit.ipynb) · [Phase PPO](04_Phase_PPO.ipynb) · [Delay and release](05_Delay_and_release.ipynb)

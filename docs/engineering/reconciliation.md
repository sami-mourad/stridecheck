# What repeated on a second machine?

[Documentation](../README.md) / [Engineering](README.md)

The same experimental protocol produced two distinct outcomes. For the custom biped, all **324 episode endpoints** matched the historical reference. On Gymnasium Humanoid-v5, **30 of 45 durations changed**. These are historical CPU observations. For accelerator runs see [the hosted baseline](../../results/hosted/README.md) and [three T4 training pairs](../../results/t4/README.md).

## M1 · Verify a fresh run or a Colab return

For the compact historical check, run `python -I -B -S results/m1/check_horizons.py`. For fresh evidence, use Python 3.11 or newer in this checkout. The [portable auditor](../../scripts/audit_m1.py) uses the standard library, reads fixed names and never loads a model for inference. Each receipt must have a fresh filename outside the run.

[Verify and extract the return](../../notebooks/README.md#verify-a-return) first. Replace the example path below with the extracted directory. The current multi-study ZIP contains a nested M1 run. Only the older M1-only archives can be read directly as ZIPs by these two commands.

~~~bash
M1=/path/to/extracted-run/study/ubuntu
python -I -B -S scripts/audit_m1.py runs/m1 --self-test --require-current --output runs/m1-cpu.json
python -I -B -S scripts/audit_m1.py "$M1" --self-test --require-current --require-gpu --reference runs/m1-cpu.json --output runs/m1-gpu.json
python scripts/compare_m1.py runs/m1 "$M1" --output runs/m1-trusted.json
~~~

Use the exact source archive that produced the evidence for `--require-current`. This option compares the Python package recorded at each stage to the auditor's package. Additional scripts, notebooks and local settings lie outside that comparison. Keep the source ZIP and dependency list. Omit the option for historical runs and inspect `identity` to detect source changes. The last command uses Flax to verify the optimiser counter. Only use trusted inputs there. See the [two-stage protocol](../experiments/m1-measurement.md) for training and export.

* `--require-gpu` checks for a CUDA 12 JAX preflight and agreement between the recorded parity and training backends and devices. The actor evaluation and ONNX path still use CPU. A metadata check cannot independently establish the execution hardware.
* `vs_published` pairs all cells against [the historical CSV](../../results/m1/m1_pairs.csv), listing differences in assigned pulse tick, duration, fall flag and inferred pulse exposure. `changes` reports differences against a supplied receipt, including signed numeric differences. The supplied historical M1 receipt is compatible. The run can pass the design checks with a changed score.
* `--self-test` removes an entire friction level, duplicates a row, corrupts pulse exposure, breaks endpoint flags, changes return, and perturbs the neutral control. The changes are in memory. The unit suite also exercises a single nonzero command at 0, 1 and 2 queued ticks through the actual native simulator.
* The full M1 roster is three controllers × starts 201–203 × three frictions × three delays × two pulse assignments at **each** cap. Single-start manual diagnostics remain available in the general analysis tool with their declared CLI manifest. They cannot pass the M1 receipt.
* The full run includes ten nominal probe episodes, a 128-transition teacher, 128 training labels, 16 separate validation labels, four student gradient calls, two frozen audit caps and eight named files per audit manifest. A teacher-only session stops short. Use the same run root and source for the second stage.

### What the earlier CPU receipts establish

The archived Windows reference agreed with all 159 declared digests in the private handoff, including 75 archived source files. All 61 files in the archived M1 run matched the independent local copy. The four separately supplied documents and checker files matched their bundled copies. The then-current Linux development checkout had seven changes among those 75 paths, including the teacher and M1 driver. The older Ubuntu run's source manifest also recorded earlier rendering and search code. Neither receipt certifies the newest checkout. SHA-256 checks establish byte agreement within their stated scope.

| Historical M1 record | Windows CPU | Earlier Ubuntu CPU |
|---|---:|---:|
| Teacher minus neutral, mean ticks on starts 81–85 | −18.4 | −18.4 |
| Student holdout action MSE | 0.000318077742 | 0.000318077713 |
| Zero predictor MSE | 0.000261584617 | 0.000261584995 |
| Maximum reported export discrepancy | 1.04 × 10⁻⁷ | 8.94 × 10⁻⁸ |
| Maximum open-loop root height gap, mm | 0.0301 | 0.757 |
| Upright through 50 / 250 ticks | 162 / 0 | 162 / 0 |
| Pulses begun among 81 assigned at 50 / 250 | 27 / 81 | 27 / 81 |

The two long grids shared the same means of 126.22, 113.59 and 108.07 ticks for neutral, teacher and student. At tick 150 only 6 of 54 neutral trials and zero learned trials could begin a new load. This is a retrospective eligibility calculation. M1 applied no hand load. All 72 neutral comparisons against zero delay matched within their respective runs except delay and timing fields. The two machines produced different checkpoint and export bytes. Equality of durations does not establish equal state trajectories, identical policies or skill.

## M0 · Trace the Gymnasium comparison separately

~~~bash
python scripts/trace_m0.py runs/gym-a
python scripts/trace_m0.py runs/gym-b
~~~

Each call trains CPU PPO for 4,096 steps, fits a clone with 1,024 training labels and 256 held-out examples, evaluates the 45 original cells and repeats the same evaluation with per-tick recording. The traced replay must agree with its own fit's episode durations, endings, returns and velocities. The recorder checks commands entering Gym against the FIFO and reconciles the integrated centre-of-mass velocity at 0.015 s per decision with mass-weighted displacement. Inspect `traces.json` for requested and applied vectors, reward, displacement endpoints, velocity and flags. `receipt.json` gives every change against [the archived rows](../../results/baseline_episodes.json). The original custom 16-transition synthetic-prior pilot is a different experiment.

| Delay | Archived zero / PPO / clone, ticks | Ubuntu zero / PPO / clone, ticks | Ubuntu mean signed displacement, m |
|---|---|---|---|
| 0 ms | 40.2 / 35.2 / 34.8 | 40.2 / 61.6 / 59.6 | +0.083 / +0.391 / +0.380 |
| 15 ms | 40.2 / 37.4 / 42.2 | 40.2 / 61.4 / 61.8 | +0.083 / +0.406 / +0.424 |
| 30 ms | 40.2 / 29.6 / 48.6 | 40.2 / 64.4 / 71.4 | +0.083 / +0.442 / +0.495 |

The two new local seed-0 fits yielded byte-identical 2,504-tick traces, SHA-256 `dc2de1c5130a85fdeae283f22f947e29f0cc3c594be283b244c64e6fde92904a`. Both used Python 3.12.3, NumPy 2.2.6, Torch 2.15.0+cpu, MuJoCo 3.3.7, Gymnasium 1.2.3 and Stable-Baselines3 2.7.1. Maximum displacement reconciliation error was 1.67 × 10⁻¹⁶ m. The fresh clone's MSE was 0.002754 versus 0.024872 for the zero predictor. All 45 episodes terminated in each run.

For a concrete comparison, inspect the new undelayed PPO traces from starts 101 through 105. They ended at ticks 59, 61, 63, 59 and 66 after advancing 0.389, 0.417, 0.349, 0.400 and 0.403 m. Forward motion into a fall is compatible with those distances. The same 15 zero-control durations repeated across systems. Every learned duration changed. The archive lacks the original restorable Gym policy and complete build record. It is impossible to assign that difference uniquely to training randomness, dependency versions or platform. Repeating the same seed tests local repeatability. Independent training seeds are required for a claim about the algorithm.

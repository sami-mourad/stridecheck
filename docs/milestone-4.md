# M4 · Does imitation survive closed-loop control?

**Walking extension.** Follow the [phase teacher through information, transfer and load tests](walking.md). The extension keeps its own student models and results, separate from the original general-command study.

[Information access before transfer](milestone-3.md) · [Seven-arm evidence](../results/research/README.md) · [Stress and exposure](milestone-5.md)

The teacher in this comparison comes from the general-command experiment. A successful full-state phase controller has a different policy interface and a different input contract.

A low action error is useful evidence about matching a teacher. To test control, let each exported network move the biped and measure the states it reaches. The extended study fits seven students of a **single frozen privileged teacher**. The four-arm version below remains available for reproduction. A smoke teacher is suitable for testing the comparison. A weak teacher limits conclusions about transferring a walking skill.

## Reproduce the encoder and seven-arm comparison

Use the research environment from the repository root. The example assumes the default privileged M2 checkpoint. The M3 teacher masks test access to hidden inputs. This companion test asks which **public** frames a student can use. Run it before collecting new labels.

~~~bash
python scripts/audit_m4.py runs/encoder-check
python scripts/run_m4.py runs/m2/fit/u000512 runs/m4-study --extended --full --seed 11
python scripts/audit_m4.py runs/m4-audit --students runs/m4-study
python scripts/plot_m4.py runs/m4-study runs/m4-plot
python scripts/film_m4.py runs/m2/fit/u000512 runs/m4-study runs/m4-film \
    --policies temporal mlp single --seed 202 --delay-ms 40
~~~

The first command perturbs each of 16 synthetic frames in isolation at fixed random initialization. Read the action and latent changes in `history.json`. In M1, two valid width-four convolutions with stride two reduce the sequence from 16 to 7 to 2. The two latent windows cover indices 0–9 and 4–13. The actor also sees frame 15 directly. Frame 14 reaches neither output. This negative control uses the archived architecture with 63,649 parameters. The M4 temporal model responds at all 16 indices. Its repeated-frame control and the one-frame MLP respond only at 15. Perturbation shows a path for information. Useful memory during control requires a separate test.

The audit with `--students` opens trusted ONNX files locally, checks the manifest, recomputes the paired comparisons and probes the actual fitted networks. For the extended protocol it also reconstructs the scheduled resets, attempts, delays, visitor, example reuse, optimizer work, holdout separation and query totals. It saves each export's measured response even if a trained model ignores a frame. Keep the ONNX files and raw evidence for review. Each command writes a fresh directory. See [negative tests](../tests/test_m4_controls.py).

### What the extra controls buy

The extended protocol retains the four original names and adds three controls. It accepts a privileged teacher trained with the supplied motion prior or with the prior disabled. Keep these as separate studies, with one frozen teacher per fit. A failed teacher can exercise the pipeline and cannot establish successful transfer.

| Comparison | What changes |
|---|---|
| `temporal − single` | Earlier frames become available at fixed parameter count. Both models have 67,745 parameters. |
| `temporal − mlp` | History and encoder both change. The MLP has 55,713 parameters and feeds only the latest 63 public entries to a 128, 128, 16 encoder. This is the handoff's one-frame C arm. |
| `temporal − staged` | The learner drives visits in rounds two and three. The staged teacher-only control shares the same three collection and optimization rounds, cumulative replay and shuffle schedule. |
| `temporal − bc` | The visitor, training schedule and age-dependent reuse change together. |
| `delay − temporal` | The aggregation schedule stays fixed while the physical queue varies during collection. |
| `delay_bc − bc` | The same delay intervention applies to one-round teacher visits. |
| `delay_by_recipe` | Subtract the preceding BC contrast from the aggregation contrast at each evaluation delay. This is an interaction with the whole learning procedure. |

For a full run each of seven students receives 3,840 training queries, 300 gradient updates and 38,400 presentations. The first, second and third aggregation cohorts get 15, 10 and 5 uses per row. All one-round rows get 10. Each episode logs its assigned delay, applied queue setting and number of initial zeros. Every delivered command is checked against the earlier issued command at the assigned tick offset. The teacher sees zero in its private delay slot for all labels and teacher visits. The teacher comparator in the evaluation grid sees actual delay. A separate fixed-state check changes only this private slot. All students get raw public frames with zeros on the left at reset.

Version 2 uses a dedicated shuffle generator with seed `student_seed + 1000`. This decouples the order of examples from the number of trainable weights. Shared and on-policy evaluation streams use 414000001 and 414000002. Each stream generates three blocks of 128 visits with delays of 0, 20 and 40 ms. All seven share one teacher-driven holdout. Each export also visits a fresh 384 states with an equal teacher-query budget. These latter states depend on the student, so compare errors on the shared split first. Version 1 uses a different shuffle and holdout stream. Compare treatment arms within a single version.

Read `query_ledger` to separate 26,880 training queries from 384 shared labels, 2,688 student-driven labels, five teacher sensitivity calls and the variable-length teacher comparator. `arms.*.action_latency` covers a fixed input on CPU using 50 warmup and 1,000 timed calls. During student visits, `arms.*.on_policy.observation_to_command` measures native observation, stack update, ONNX action and validation. `env_step` covers the native step including dynamics and scoring. Both exclude the teacher query and use 50 warmup and 334 timed calls. Each exposes the p50, p95, p99 and count over 20 ms. These synchronous CPU measurements omit physical sensors, transport and actuation. A Colab GPU can train the teacher while this deployment check remains on CPU.

### Example from the extended CPU comparison

The no-prior teacher below used seed 0 and 196,608 transitions. All **81 of 81** rolls fell by the five-second cap. At 40 ms, delay-trained aggregation averaged 131.33 ticks versus 145.00 for undelayed aggregation. Delayed BC averaged 148.33 versus 124.67 for BC. Using unrounded values gives a difference of −37.33 ticks between the two delay effects. The survival contrast was zero throughout. Duration rewards slower failure, so these observations cannot establish robustness.

At reset 201, changing only the teacher's private delay from zero to 40 ms changed at least one normalized action component by 0.1488 in absolute value. Masking the delay restored the original label exactly. The delayed BC arm had the smallest shared action MSE (0.000948). At zero delay it fell after 93.67 ticks on average, earlier than ordinary BC at 103.33. Recompute these values from `teacher_delay_sensitivity`, `arms`, `paired_by_delay_ms` and `episodes.json` in the extended run. Keep timing differences distinct from endpoint differences.

## Reproduce the original four-arm version

Use the research environment in the repository root. Choose a verified teacher directory containing `teacher.msgpack`, `teacher.json` and `manifest.json`. Either an M1 teacher or a saved no-prior M2 checkpoint works. Use a fresh output directory for each run.

~~~bash
python scripts/run_m4.py runs/m1/teacher runs/m4-check
python -m stridecheck verify runs/m4-check
~~~

For the larger comparison, replace the first argument with the chosen checkpoint directory if needed.

~~~bash
python scripts/run_m4.py runs/m1/teacher runs/m4-full --full --seed 11
python -m stridecheck verify runs/m4-full
~~~

The [runner](../scripts/run_m4.py) selects CPU for the teacher and PyTorch student. The [implementation](../src/stridecheck/distillation.py) checks the input manifest and records the teacher digest before fitting. Output includes four ONNX models, `episodes.json` with all 54 native rolls, `report.json` with exposure, budgets and paired effects, and a digest manifest. Keep model files private. Use the [tests](../tests/test_m4.py) to inspect the information boundary and failure cases.

## What changes across the four arms?

| Export | Input | Who advances training states? | Applied delay at collection |
|---|---|---|---|
| `bc.onnx` | 16 frames | Teacher throughout one collection | 0 ms |
| `temporal.onnx` | 16 frames | Teacher first round, student next two | 0 ms |
| `single.onnx` | One frame | Teacher first round, student next two | 0 ms |
| `delay.onnx` | 16 frames | Teacher first round, student next two | 0, 20 and 40 ms |

The shared observation has 63 public values, including the previous issued action. The single-frame input shape is [1,1,63]. The encoder repeats the current frame internally, so it cannot recover earlier observations through the input. The other three inputs have shape [1,16,63], with zeros on the left at reset. A width-four stride-two convolution followed by a width-five stride-two convolution covers all 16 frames. This addresses the M1 frame-14 blind spot without changing M1. Each model has 67,745 trainable scalars. Repeating one frame still reduces the effective information and number of distinct patterns the first layer can receive.

One query returns action and 16-dimensional latent targets. During **all labelling**, the teacher sees zero in its private delay slot. The student sees public frames only. The only executed delay is the native command queue. Masking the label input cannot undo an action that was already delayed. During **evaluation**, the teacher comparator gets its actual privileged observation including delay. Its behaviour at positive delay can therefore differ from that of the masked label provider.

The [dataset aggregation](https://proceedings.mlr.press/v15/ross11a.html) comparison repeatedly collects states the current student visits, labels them with the same teacher, then trains on the union. Mean squared action error plus half the latent MSE is minimized with AdamW at 0.001, global gradient clipping at 1 and 128 examples per update. Earlier rows receive more reuse in aggregation. Temporal minus BC compares the entire training procedure, including when data enter the fit. Temporal minus single tests access to earlier frames. Delay minus temporal tests varied executed delays under a fixed label rule.

## What is matched?

In the short check BC uses 384 labels for ten epochs. Aggregation adds 128 labels per round, training on 128, 256 and 384 for five epochs each. Both use 30 optimizer steps and 3,840 row presentations per arm. With `--full`, those totals become **3,840 labels, 3,840 physical decisions, 300 optimizer steps and 38,400 row presentations per arm**. Four arms make 15,360 training queries in the larger comparison. An additional 384 teacher-driven rows are shared across the four models for action-error and export checks.

Collection runs in 128-step blocks. A fall starts a fresh episode to fill the remaining budget. Block and attempt determine each reset seed and friction draw, independently of earlier blocks. Friction varies from 0.6 to 1.2. Pushes are disabled. The delay arm cycles the three assignments by block, giving equal total ticks per delay. In the small check each round receives a single delay, so round and delay are confounded. The larger run cycles assignments within each round. Read `arms.*.rounds[].collection` for per-episode delay, duration and fall, and `ticks_by_delay` for assigned ticks. Early ticks can include initial zero commands from the queue.

The separate holdout draws from a different reset stream and the program checks that training reset seeds do not overlap it within this comparison. It is teacher-driven under the same masked label rule and three delays. Compare `arms.*.holdout_action_mse` with `shared_holdout.zero_mse`. Both ONNX outputs are checked on all 384 frames against PyTorch with relative and absolute tolerance 0.00002. CPU inference p50, p95 and p99 use a fixed batch-one input, one thread, 50 warmup calls and 1,000 timed action calls. They exclude history construction, sensing, transport, actuation and physics.

## Read the evidence before making a claim

At friction 0.8 with no pulse, each controller sees development starts 201–203 at 0, 20 and 40 ms. For each delay compare neutral, privileged teacher and all four students. The horizon is 250 control ticks, or five seconds. All assignments must be present, including failures. Read the mean paired differences in `paired_by_delay_ms` first. A positive step difference favors the first arm. A negative tracking or hand error difference favors the first arm. Zero duration difference can hide two early falls. Compare `means`, individual endings and the first 25 ticks alongside whole-episode RMSE.

One fitted teacher and three repeated starts provide a development observation. For a transfer claim, preselect teachers and evaluation criteria, repeat across independent training seeds, report the per-fit differences, retain failed cases and assess whether the baseline teacher can walk. Keep the final stress-test reset set untouched. No observation here establishes physical robot performance.

## Original four-arm example · CPU, 196,608 teacher transitions

One privileged no-prior teacher used seed 0, 16 environments, 24 ticks per rollout and 512 updates. Training resumed from a saved checkpoint. The final teacher file had SHA-256 `6b820282744837ed9f11869e837163e3b9d256df48dc164d66dbb4a5e2b7551e`. The four-arm run used `--full --seed 11` with this checkpoint. Reproduction should compare measurements and within-run identities. Saved timing fields can change the digest.

The table gives mean ticks until termination across the three starts at each delay. The last column counts trials with negative **world x** displacement across all nine starts and delay assignments for that controller. The action MSE column uses the same 384 masked teacher-visited samples across students.

| Controller | Action MSE | 0 ms | 20 ms | 40 ms | Negative x / 9 |
|---|---:|---:|---:|---:|---:|
| Neutral | 0.274731 | 124.00 | 124.00 | 124.00 | 0 |
| Teacher | — | 99.33 | 79.33 | 76.67 | 1 |
| BC | 0.002994 | 102.67 | 118.00 | 118.33 | 1 |
| Temporal | 0.002295 | 112.33 | 113.67 | 136.00 | 6 |
| Single | 0.002142 | 137.00 | 125.33 | 144.33 | 6 |
| Delay | 0.001095 | 110.67 | 126.33 | 119.00 | 7 |

**All 54 episodes ended in falls.** Across the four exports the largest absolute disagreement with PyTorch was 5.37 × 10⁻⁷ or less. The delay-trained student had the lowest holdout error. At 20 ms it lasted 12.67 ticks longer than the other temporal learner on average. At 40 ms it lasted 17 ticks less. On reset 202 at 40 ms the individual difference was 96 versus 142 ticks. Both ended at negative x. The single-frame student lasted longest on average, yet six of its nine net x displacements were negative. Net displacement includes the fall, and world x differs from pelvis-frame velocity. Neither survival alone nor a good imitation score establishes a forward gait.

To check these numbers in your run, read `arms.*.holdout_action_mse`, `shared_holdout.zero_mse` and `means` in `report.json`. Recount negative displacements directly from `episodes.json`. The three reset seeds are repeated observations of one fit. The example is useful for studying failure, and leaves the relative merits of the four training procedures open.

# M3 · Which information can change an action?

**Walking extension.** Follow the [phase teacher through information, transfer and load tests](walking.md). The extension keeps its own student models and results, separate from the original general-command study.

[Notebook](../notebooks/03_Information.ipynb) · [Runner](../scripts/run_m3.py) · [Independent recount](../results/accountability/check.py) · [Measurements](../results/accountability/probes.json) · [M4](milestone-4.md)

Change the delay label from zero to two ticks while holding the public observation fixed. The original privileged PPO actor changed its normalized action by up to **0.17827**. Yet the weights attached to that input stayed identical at all four saved checkpoints, with zero Adam second moments. How can both observations be true?

A randomly initialized input weight can affect inference even when its input was always zero in training. The earlier [MJX environment](../src/stridecheck/world.py) sampled physics and a pulse but set delay to zero. Surrounding layers still trained. A nonzero response to an unfamiliar delay label tells us the channel is connected. To establish compensation we need a **real delayed command queue**, matched policy rollouts and a clean control. M3 checks this distinction in the original general-command study. The newer phase controller is a separate, full-state straight-walk experiment.

## Run at three levels

Use the repository root. The public route uses the Python standard library. It validates the supplied measurements and recomputes differences without loading weights.

~~~bash
python -I -S results/accountability/check.py
python scripts/run_m3.py runs/m3-public --execute
python scripts/run_m3.py runs/m3-public --verify
~~~

For a trusted study, use the research environment with the original `prior`, `full`, `critic-only`, `blind`, `amp` and corresponding `*-eval` directories. These are at the root of the extracted **StrideCheck-Research-Private.zip** or in a completed four-arm study. Keep the output outside this input directory.

~~~bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_m3.py runs/m3-measured --study "$STUDY" --execute
python scripts/run_m3.py runs/m3-measured --verify
diff -u runs/m3-public/paired.csv runs/m3-measured/paired.csv
~~~

The study route verifies training plans, motion identity, parity, optimizer budgets, checkpoint digests, common controls, replay summaries and contact switches. It runs the fitted networks on fixed inputs and repeats the encoder and physical delay interventions. It reads the stored rollouts for outcome comparisons. To regenerate those rollouts and their source fits, run the training route. Set `STUDY` to the trusted directory before the second block. Exact local agreement was measured against the archive. A new seed or software stack can give different numbers.

~~~bash
python scripts/run_m3.py runs/m3-smoke --train --smoke --execute
python scripts/run_m3.py runs/m3-full --train --seed 0
python scripts/run_m3.py runs/m3-full --train --seed 0 --execute
python scripts/run_m3.py runs/m3-full --verify
~~~

Use a fresh directory per execution. Without `--execute`, the training command previews the jobs. The smoke route takes 768 transitions and 32 policy optimizer calls per arm. The full development run takes 196,608 and 8,192 per arm. For other independent fits change both seed and path. Add `--gpu` for GPU training or to require an existing GPU study. Scoring runs on CPU. Hosted GPU agreement remains open.

**Local replication.** The fresh CPU smoke test matched all 40 update-two teacher outcomes and the 800 private intervention pairs when compared with the archived training seed 0. Checkpoint file digests differed. Comparing the decoded message packs across all four arms located differences only in the recorded update duration and throughput. Keep those hashes as provenance. Check values, masks and paired outcomes separately when judging reproduction. The remaining 510 updates per arm were audited from the archived study.

Every completed run produces `report.json` with the audit and paired summaries, `paired.csv` with one direction of subtraction per row, `evidence.json` with the inputs and `manifest.json` with the digests. The verifier reconstructs the aggregate report and all CSV cells. A training run additionally retains the commands, per-stage logs and its fits. Keep logs and weights private. A command interrupted before its manifest was written leaves an incomplete run.

## One variable at a time

The original [ActorCritic](../src/stridecheck/teacher.py) has 55,635 trainable parameters across the actor, private embedding and critic. All arms retain the same widths and public observation. The observation has 63 entries. The eight extra entries are friction, torso mass scale, two motor gains, two active force components, delay in ticks and pelvis height.

| Arm | Actor sees private input | Critic sees private input | Training reward |
|---|---|---|---|
| full | Yes | Yes | Task |
| critic-only | No | Yes | Task |
| blind | No | No | Task |
| amp | Yes | Yes | Task and style |

The actor uses a 16-dimensional encoding of private values. The critic takes the uncompressed vector. Blinding sets the relevant private entries to zero before the branch sees them. The critic does not issue actions, yet its estimates affect the advantages used to train the actor. The actor and critic have separate input layers. The style arm also trains a discriminator with one update per PPO block. It is an objective comparison with additional compute.

The same training seed and 16 environments × 24 ticks per update give matched budgets. Policies can fall at different times, so their visited training states can differ. Evaluation matches the starts exactly. The **24 ticks** in a PPO rollout, **16 frames** in a temporal student and **250 ticks** in a scoring episode are separate quantities.

### Can private information leak?

At each saved update 2, 32, 128 and 512, [the probes](../src/stridecheck/accountability/probes.py) sample five neutral rollouts at public ticks 0, 10, 20, 30 and 40. They vary one private entry between two prescribed levels with all other entries held fixed. Four arms × four checkpoints × 25 states × eight variables give **3,200 paired interventions**. The study checks the Gaussian mean before the action transform, the bounded mean, the latent and the value. The log standard deviation is a shared 17-vector, independent of the input. Some interventions are outside the training distribution.

| Final actor and critic | Max change in bounded action | Max change in latent | Max change in value |
|---|---:|---:|---:|
| full | 0.27636 | 1.22230 | 13.31476 |
| critic-only | 0 | 0 | 16.24696 |
| blind | 0 | 0 | 0 |
| amp | 0.16241 | 1.27359 | 19.74509 |

The [earlier report](../results/research/access.json) used the five reset states only. The larger panel includes movement, so peak values can increase. For each exposed and masked branch, M3 also inspects the eight private rows in the first input kernel and their Adam second moments. The detector rejects residual sensitivity in a masked output, optimizer activity on a masked or always-zero channel, and movement of those rows across saved checkpoints. A finite probe does not prove invariance at every possible input. The explicit mask in the model supplies the design argument.

### Did access help the task?

The five nominal starts use the original commands. For each statistic compute the difference within a reset, then average the five differences. Larger tick counts mean longer survival. Smaller tracking and hand errors are preferable. Progress is accumulated displacement projected along the commanded heading. It can get worse while an episode lasts longer.

| First arm minus second, update 512 | Longer / tied / shorter | Ticks | Velocity RMSE, m/s | Hand error, m | Progress, m |
|---|---:|---:|---:|---:|---:|
| full − blind | 3 / 0 / 2 | +11.4 | +0.0561 | −0.0583 | +0.0015 |
| full − critic-only | 0 / 0 / 5 | −100.0 | +0.2917 | −0.0322 | +0.3329 |
| critic-only − blind | 5 / 0 / 0 | +111.4 | −0.2356 | −0.0261 | −0.3313 |
| amp − full | 5 / 0 / 0 | +88.8 | −0.3125 | −0.0013 | −0.5822 |

Each arm was fitted once at training seed 0. The recorded grid contains 160 teacher episodes and 160 differences from those same episodes. A reset is a repeated measurement. The four contrasts share policies. Neither is an independent training replication. Critic-only access coincided with better tracking and longer survival on these starts, while forward progress regressed. None of the four final fits passed the separate straight gait screen on any of the five starts. The information audit is complete for this development study. Teacher qualification and transfer remain separate decisions.

## Can a public student observe delay?

The [FIFO check](../src/stridecheck/accountability/probes.py) changes actual delivery time across 0, 20 and 40 ms. At the first decision it sends opposite ±0.15 normalized hip pitch targets, then zero. It checks that the public last-action channel reports what the policy issued, while the actuator receives the delayed command. For each of the five starts, public vectors match exactly at reset. Zero delay first differs from both delayed conditions at tick 1. The delayed conditions first differ from each other at tick 2. This experiment identifies the first observable response to one chosen command. A passive or noisy trajectory may reveal much less.

The [encoder check](../src/stridecheck/m4_audit.py) changes one public frame at a time. Frame 15 is the most recent of 16. These tests use fixed initialization and intervene at the input. They measure connectivity, independently of student training quality.

| Encoder | Parameters | Frames affecting the action | Frames affecting the latent |
|---|---:|---|---|
| Archived convolution | 63,649 | 0–13 and 15 | 0–13 |
| Revised temporal | 67,745 | 0–15 | 0–15 |
| Single frame, repeated internally | 67,745 | 15 | 15 |
| One-frame MLP | 55,713 | 15 | 15 |

In the archived design the two valid stride-two convolutions cover 0–9 and 4–13. The action branch also reads the current observation. Frame 14 therefore has no path. Compare temporal to repeated-current first to hold capacity fixed. Compare temporal to the MLP separately because both capacity and architecture change. The [M4 study](milestone-4.md) tests those public pathways after training.

## Relation to published work

[Pinto and colleagues](https://arxiv.org/abs/1710.06542) found benefits from giving a critic simulator state while an image-based actor operated on partial observations. The closest contrast here is critic-only minus blind. StrideCheck uses proprioceptive observations, a synthetic biped and a different objective. The decline in progress alongside better tracking is a reason to inspect task completion before inferring a benefit.

[Rapid Motor Adaptation](https://www.roboticsproceedings.org/rss17/p011.html) combines a base policy and an adaptation module for quadruped locomotion. [A-RMA](https://arxiv.org/abs/2205.15299) studies the effect of imperfect extrinsics estimates and fine-tunes the base policy in a biped setting. Those experiments motivate two separate checks here. Can a student observe a relevant change in its available history, and does control survive the resulting estimation error? A useful next test randomizes latency in a physical queue, hides the metadata from the actor, then compares true delay, an estimate from public history and a shuffled estimate on matching starts. Measure time to first distinguishable response, gait passes, tracking and progress before and after the disturbance. A hardware claim would need a separate study.

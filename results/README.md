# Pilot observations

[Walking transfer](../docs/walking.md) connects the update-480 M2 controller to new M3–M5 tests. Inspect [the report](walking/report.json) and use the WC entries in the reproduction tally.

**Neither experiment established a walking controller.** Both are short CPU runs. The useful result is a concrete example of why copying action vectors and controlling a body require separate tests. All comparisons below have one training seed. Repeated starts and perturbations are paired measurements, not independent training replications.

## Gymnasium Humanoid-v5

[Settings and scores](baseline.json) · [All 45 episodes](baseline_episodes.json)

PPO received 4,096 environment steps. A feed-forward student fitted 1,024 examples from that teacher. On 256 held-out examples its mean squared action error was 0.00255, compared with 0.01852 for predicting zero. Now let each policy control the body from the same five reset seeds (101–105). Mean duration in 15 ms control steps was:

| Added delay | Zero command | PPO | Clone |
|---|---:|---:|---:|
| 0 ms | 40.2 | 35.2 | 34.8 |
| 15 ms | 40.2 | 37.4 | 42.2 |
| 30 ms | 40.2 | 29.6 | 48.6 |

Every episode terminated. In the first row the clone approximately reproduced a weak teacher's duration. In the last row it lasted longer. This small sample cannot tell us whether delay helps. A policy can survive longer by moving less. Inspect signed speed and return for the same seed before interpreting duration.

## Custom walk-and-reach model

[Teacher](teacher.json) · [Student and export](student_metrics.json) · [162 episodes](episodes.json) · [Condition means](summary.json)

This is a checkpoint and integration test. We ran two environments for four steps per update and two updates, reloading after update one. That gives **16 training transitions**. The optional discriminator saw synthetic motion. The student received 32 labels on teacher visits and 32 more on its own visits, with two epochs per round. Its held-out action MSE of 0.000565 was worse than the zero predictor's 0.000374. Export preserved the network to within 8.95 × 10⁻⁸ maximum absolute error on the checked inputs.

Three controllers × three initial seeds × three friction values × three delays × two pulse settings yielded 162 trials. Every controller hit a fall condition before the 250-step horizon. Mean lengths were 126.22 for neutral feedback, 119.56 for the teacher and 112.85 for the student. Each tick is 20 ms. Neutral feedback actively holds a posture. It differs from the zero command used in the first experiment.

A [separate development check](probe_2.json) on five further starts (81–85) held friction at 0.8 and removed latency and the pulse. The teacher lasted 122.0 steps versus 137.4 for neutral, with higher tracking RMSE (0.607 vs 0.589) and higher mean hand error (0.156 vs 0.150 m). This teacher fails the proposed criterion for investing in a larger student. Its slightly higher forward speed alone would have given a misleading impression.

Single-thread batch-one ONNX inference over 1,000 local CPU calls took 0.065 ms at the median and 0.121 ms at p95. These timings exclude observation construction, feedback, communication, physics and actuation. The measurements apply only to this small network on the test machine.

## Reproduce the check

Use the [installation instructions](../README.md). These commands recreate the short custom protocol. The notebook deliberately starts with a different, slightly larger no-prior run.

~~~bash
python -m stridecheck teacher runs/check --batch 2 --horizon 4 --updates 1 --amp
python -m stridecheck teacher runs/check --batch 2 --horizon 4 --updates 2 --amp --resume
python -m stridecheck probe runs/check --seeds 81 82 83 84 85 --horizon 250
python -m stridecheck student runs/check --rounds 2 --samples 32 --epochs 2
python -m stridecheck audit runs/check --seeds 201 202 203 --horizon 250 --pushes 0 1
python -m stridecheck video runs/check --seed 201 --horizon 250
python -m stridecheck verify runs/check
~~~

The initial Windows CPU runs used Python 3.12, MuJoCo 3.3.7, Gymnasium 1.2.3 and Stable-Baselines3 2.7.1. The first baseline ran with NumPy 2.5.5. The custom study used NumPy 2.2.6 and JAX 0.6.2. The shared install now constrains NumPy below 2.3. Different builds and hardware can change trajectories. The JSON files are selected measurements, not restorable models.

**Next decision.** Train without a motion prior. Check that the teacher beats neutral on command tracking and duration while staying within a predeclared reach tolerance on fresh starts. Only then spend a larger budget on distillation or reference motion.
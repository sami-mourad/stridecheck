# What reproduced on a hosted Tesla T4?

**All 324 M1 endpoint comparisons agreed with the local CPU record.** The separate Gymnasium baseline changed substantially. A hosted runtime can reproduce some measurements and diverge on others.

This is the default pass of the historical `StrideCheck-Walking` bundle. The [receipt](receipt.json) identifies the exact source ZIP, return ZIP, inner manifest, stage outputs, software and public extracts by SHA-256 where applicable. Later revisions have their own source digests. The four recorded stages took **342.54 seconds** in total, excluding setup, preflight, pauses and archiving.

| Stage | Seconds | Work measured |
|---|---:|---|
| M0 | 42.07 | Two CPU fits on Gymnasium Humanoid-v5 |
| M1 | 225.88 | GPU MJX teacher, student fitting, native CPU evaluations and audits |
| Phase physics gate | 64.57 | GPU MJX against native MuJoCo |
| Walking demo | 10.02 | Frozen controller on CPU |

## M0 · A repeatable discrepancy

Pair [the two hosted runs](m0.csv) with [local CPU cells](../research/gym.json) by policy, reset 101–105 and lag 0/1/2 ticks (0/15/30 ms). Each fit used 4,096 training transitions. Both hosted runs produced the same trace digest and 1,171 evaluation ticks each. The local run had 2,504.

| Policy | Local ticks | Hosted ticks per fit | Shorter hosted episodes |
|---|---:|---:|---:|
| Zero action | 603 | 603 | 0/15 |
| PPO | 937 | 269 | 15/15 |
| Imitator | 964 | 299 | 15/15 |

The [trace script](../../scripts/trace_m0.py) digest agrees across records. Python changed from 3.12.3 to 3.13.18 and CPU PyTorch from 2.15.0 to 2.16.0. Both report NumPy 2.2.6, MuJoCo 3.3.7, Gymnasium 1.2.3 and Stable-Baselines3 2.7.1. The records do not establish identical training source or isolate any cause. M0 ran on CPU on both hosts. A useful next test would replay one frozen policy across hosts before changing one training dependency at a time.

## M1 · Same endpoints, different weight hashes

[Hosted pairs](m1_pairs.csv) and [CPU pairs](../m1/m1_pairs.csv) agree on scheduled push tick, duration, fall and delivered pulse ticks for every controller × reset × friction × lag × push assignment at both horizons. The hosted teacher consumed 128 transitions and the student made four gradient updates. Each host reused its own weights at both caps. Teacher and student file digests differ across hosts.

All 162 episodes survived one second. All 162 fell between 2.04 and 3.34 seconds on the longer run. Of 81 assigned pushes, 27 started at the short cap and 81 at the long cap. Endpoint agreement leaves trajectory equality and walking ability unproven.

## Physics and walking controls

The [phase gate](gate.json) records 2,250 anchored steps over nine lanes. [Each row](gate.csv) compares one GPU step from a native state against the native result. Maximum absolute velocity error was 3.64 × 10⁻¹³ against a 10⁻⁶ limit. Seven error channels passed. Free-running height drift and fall disagreements are separate diagnostics. This finite check cannot establish matching PPO training across simulators.

The [CPU demo](demo.json) matches the three [reference trace hashes](../delay/retention.csv) for the calibrated seed-0 update-480 controller on start 1001 at 0, 20 and 40 ms. All three pass the gait screen. This pass excludes new phase training, paired seeds, the extended study and the M3–M5 walking experiments.

## Recount and reproduce

From the checkout root, use Python 3.11–3.13 with the standard library.

~~~bash
python -I -S results/hosted/check.py
~~~

The checker verifies public digests, pairs M0 and M1 outcomes, recomputes gate maxima and checks reported demo hashes and gait measurements. It runs no training. With the original private return, first verify its ZIP digest against the receipt. Supply the unpacked directory containing `SHA256SUMS` as the sole argument to check all 101 payload hashes and regenerate every extract in memory. [extract.py](extract.py) also accepts that directory and a fresh output directory. The public gate CSV uses LF line endings. The checker reconstructs the original CRLF digest.

For a new comparison, use the [current notebook and matching source bundle](../../notebooks/README.md#run-the-public-study-on-colab) on a fresh GPU runtime. Enable only the default stages above and keep the [recorded settings](receipt.json). For a different revision, compare by condition and preserve the new version and hashes separately. The original archive, trained models and raw traces remain private.

# M5 · What happens after both students feel the same load?

[Documentation](../README.md) / [Experiments](README.md)

[Original assignment test](m5-stress.md) · [Protocol](../../src/stridecheck/recovery/protocol.py) · [Paired reductions](../../src/stridecheck/recovery/experiment.py) · [Reference report](../../results/recovery/report.json)

**Development result.** After a 60 ms hand load at 40 ms motor delay, the delay-trained student returned to the tracking band on all six prepared stance states. Only one lasted through the two-second window. Even that survivor ended outside the band. Short recovery, sustained tracking and survival answer different questions.

## Why change the start?

In the [original M5 grid](../../results/research/stress.csv), a hand load starts at tick 150. At 40 ms, the ordinary temporal student B reached two of twelve assigned loads and the delay-trained student D reached one. They shared zero exposed conditions. Comparing those three survivors would confound the effect of a load with who happened to stay upright. Keep that assignment study for the end-to-end question.

The new experiment first obtains a state, then branches the same state six ways. Both students get control, a short load and a sustained load. Keep the two sources of states separate.

* **Stance** uses starts 201–203 × friction 0.4 or 0.8 × delay 0 or 40 ms. Preserve the randomized body and reach target. Set velocity and yaw commands to zero and turn off the pelvis pulse. For 20 ticks command zero offsets except normalized right shoulder pitch −0.25. The resulting twelve postures are independent of student success. Zero speed and the scripted approach differ from these students’ training tasks. This tests a handoff from a prepared stance.
* **Mission** uses every original 40 ms prefix, including both pelvis pulse assignments. Either B or D drives to tick 150. Each reached state is a separate donor condition. Both students then take over from the same donor. Save all 24 attempted prefixes, including falls on the transition into tick 150. When none reaches onset, report zero states and null mean effects. A surviving donor can select unusually unstable or favorable states.

At the fork, copy the native MuJoCo data and control state, including the previous issued and applied actions, the complete FIFO and the previous 16 public observations. Check three hashes before every continuation. The next observation is appended exactly once. ONNX receives the resulting 16 × 63 public history. At 40 ms the first two delivered actions belong to the donor. Verify every subsequent applied action against the saved stream. Within each student the first issue must agree across all interventions. The two loaded branches must be identical through the first three ticks, or the end if they fall earlier.

## Define the intervention and endpoints

At decision time compute a world-frame downward force at the right hand and transfer the corresponding moment to the forearm centre. Hold it for ten 2 ms native physics steps. Read the applied vertical component after every control interval. The control receives zero force, the transient receives −147 N for three ticks and the sustained branch receives −147 N until termination or tick 100 of the response. Clear the wrench on release. A full transient delivers −8.82 N·s. Sum the measured force × 0.020 s for every branch, including shortened exposures. This is an external wrench with no object mass or grip dynamics.

Use the M5 band of horizontal tracking error ≤0.30 m/s, reach error ≤0.15 m and upright cosine ≥0.90 while standing. Require the ten consecutive pre-load ticks in band for eligibility. Each interval in [the episode table](../../results/recovery/episodes.csv) begins at the first branch action.

| Field or label | Meaning |
|---|---|
| `outside_before` | The student inherits an unstable start. Keep its force, duration and fall outcome. Exclude it from recovery rates. |
| `partial` | An eligible branch ended before the first three ticks were complete. |
| `maintained` | No loss through the initial three ticks and first ten following in-band ticks. Later instability is still possible. |
| `recovered` | Lost the band, then accumulated ten uninterrupted in-band ticks within the next 50 ticks after the initial three. The recorded time ends at completion of the dwell. |
| `unrecovered` | Eligible, complete initial interval, no qualifying return by the deadline or fall. |
| `survived`, `final_dwell` | Remained standing through 100 response ticks, and separately whether the last ten ticks were in band through that cap. A fall on the final tick counts as a failure. |

Use the same clock on controls and continuing loads. A `recovered` value on a sustained branch would mean regaining the band **under** the force. A control can lose the band during the handoff itself.

**Primary development contrast.** On each of the six 40 ms stance states, compute the number of observed response ticks up to 100, including the terminal transition. Subtract the no-force count from the transient count within each student. Subtract B’s change from D’s, then average across states. A positive value favors D in this contrast. It can also reflect worse no-force behavior. Always report the component counts.

## Inspect the measured CPU result

The [roster](../../results/recovery/plan.json) uses teacher seed 0 at 196,608 transitions and student seed 11, with 3,840 teacher queries and 300 optimizer steps per student. A scripted stance is a mechanism probe, separate from the phase-based walking policy. No new training was needed for this CPU measurement.

| State | Start | Friction | B control → transient | D control → transient | D minus B change | B / D dwell end, ticks after release |
|---|---:|---:|---:|---:|---:|---|
| p01 | 201 | 0.4 | 78 → 73 | 85 → 76 | −4 | no return / 14 |
| p03 | 201 | 0.8 | 100 → 86 | 91 → 91 | +14 | 41 / 25 |
| p05 | 202 | 0.4 | 87 → 83 | 100 → 81 | −15 | 25 / 14 |
| p07 | 202 | 0.8 | 100 → 91 | 100 → 89 | −2 | 25 / 43 |
| p09 | 203 | 0.4 | 93 → 81 | 79 → 84 | +17 | 41 / 20 |
| p11 | 203 | 0.8 | 100 → 96 | 90 → 100 | +14 | 25 / 24 |

Transient effects averaged −8 ticks for B and −4 for D. The contrast was **+4 ticks, or +80 ms**, split three positive and three negative. Both students maintained the band initially in six of six shams. After the pulse B recovered on 5/6 and D on 6/6. Survivors were 0/6 and 1/6, against 3/6 and 2/6 in the respective controls. At zero delay both recovered on 4/6 and neither survived a transient. The corresponding adjusted contrast was −1.5 ticks. With sustained load neither student recovered or survived in either stance group.

For p11, the delay-trained student reached the dwell criterion 24 ticks after release. By tick 100, horizontal error was 2.257 m/s and pelvis height was 0.587 m, just above the 0.55 m termination threshold. This explains why a nominal survivor can still fail the final tracking test.

Three mission donors reached onset. **None was in band beforehand.** The conditional mission recovery denominator is zero. All continued mission branches fell. In particular, p16 lasted only three more ticks in every branch. The six restored continuations per reached state produced **90 branches across 15 starts, 60 with measured hand force**. Taking the original donor through its own no-force and sustained branches recovered all 48 original assignment durations and exposure counts, including early failures.

## Reproduce or compare

Run from the repository root after [environment setup](../engineering/reproduce.md). Choose one local check. The first recomputes response endpoints from saved telemetry. The second also rebuilds the prefixes and forks and replays the recorded motor requests in native physics. Neither needs private weights.

~~~bash
python scripts/run_recovery.py results/recovery --recount
python scripts/run_recovery.py results/recovery --verify
~~~

To repeat with real models use the full M4 `students` directory from a new study. Use a fresh output folder and keep all inputs. The optional reference is checked against its saved telemetry. The observed run is checked in closed loop when you supply its own student directory. This is CPU work even on a Colab GPU runtime.

~~~bash
S=runs/study-01/students
OUT=runs/recovery-01
python scripts/run_recovery.py "$OUT" --students "$S" --execute
python scripts/run_recovery.py "$OUT" --verify --students "$S" \
  --reference results/recovery > runs/recovery-01-diff.json
~~~

Native and ONNX replay checks require exact traces. Run them on the producing host. For a downloaded run, use `--recount` when a different host cannot reproduce the same arithmetic. Preserve the original diff and disclose the mismatch. Omitting `--execute` on a new path previews the design.

1. Read [prefixes.csv](../../results/recovery/prefixes.csv) first for reach, eligibility and separate fingerprints. The manifest binds versions, source hashes, input identities and output digests.
2. Check [episodes.csv](../../results/recovery/episodes.csv) for measured exposure, dwell and fall counts. The [trace archive](../../results/recovery/traces.npz) uses one numeric array per prefix or branch, for example `p11_delay_transient`. The plan lists the columns. Load with `allow_pickle=False`.
3. Check [paired.csv](../../results/recovery/paired.csv) and [report.json](../../results/recovery/report.json). In the comparison JSON, inspect model identity, source, package versions, changed prefixes, extra or missing donor states and changed branch traces before interpreting changed metrics. Matching donor IDs can hide different physical states across fits.

There is one pair of student fits and only three distinct start seeds. Repeated conditions share parameters and initial states. The contrast describes this grid. A stronger test would repeat independent teacher and student fits, specify the minimum meaningful change in advance, hold out initial states, and test gait-specific recovery during validated walking. This experiment leaves the sealed evaluation untouched.

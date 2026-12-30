# Reading order · From a recorded fall to a release decision

[Offline walkthrough](../notebooks/00_Start_Here.ipynb) · [Teacher and student](teacher-to-student.md) · [Review by discipline](evidence.md) · [Walk through M1–M5](experiment-guide.md) · [Verify the first T4 evidence](../results/hosted/README.md)

**Walking extension.** Follow the [phase teacher through information, transfer and load tests](walking.md). The extension keeps its own student models and results, separate from the original general-command study.

**Paired studies.** [Equal-budget clean and mixed PPO](paired.md), [why native and MJX training differ](backends.md) and [controlled hand-load response](recovery.md) extend the development evidence. [Release checks](release.md) cover both studies.

[Study guide](README.md) · [Debugger](debugging.md) · [Notebook catalogue](../notebooks/README.md) · [Release run](release.md)

This is the portable successor to the earlier WSL `Reading_Order.md`. All links below resolve inside the source tree. The original illustrated assembly, recorded-tick viewer and local debug helpers remain optional. Choose an entry point below and finish its exercise before moving to another view of the same material.

## A first reading

1. **Look at the outcomes.** Open the [M1 figure](../results/m1/StrideCheck_M1.png), then [M1's paired rows](../results/m1/m1_pairs.csv). Pick one physical configuration. What stopped its first trial, and what stopped the second? Inspect `steps_50`, `fell_50`, `steps_250` and `fell_250`. Repeat the count with `python -I -S results/m1/check_horizons.py` from the repository root.
2. **Move one joint on paper.** Read [S1 Control](../notebooks/S1_Control.ipynb) and the first two sections of the [control appendix](appendix.md). An issued request is a target offset. The PD loop converts the applied request and current joint state into torque. Trace motor 11, the right knee. With a delay of two ticks, the tick-0 request first affects physics on tick 2, 40 ms later.
3. **Distinguish control from learning.** A frozen controller can issue thousands of commands with identical weights. Follow a tick through [CPUWorld.step](../src/stridecheck/world.py) and a PPO update through [the phase trainer](../src/stridecheck/phase/ppo.py). Where does the robot move? Where do its policy parameters change?
4. **Watch a result improve and then fail.** Open [the checkpoint and intervention plot](../results/phase/phase.png). Follow one row from left to right. The development grid has five starts, the intervention grid twenty. Each row belongs to one fit. Explain why the change from five to twenty passes cannot measure a fourfold improvement.

## Three ways to go deeper

The same numbers appear in different documents because the tasks differ. For example, the right-knee exercise asks for a torque, the implementation asks which torque reached the simulator, and the experiment asks whether that timing improved a walk.

| If you want to… | Path | Exit test |
|---|---|---|
| Reconstruct the method from an RL background | [First-principles narrative](first-principles-companion.md) → [equations and information](formulation.md) → [mechanics and budgets](appendix.md) → [phase policy](phase.md#what-actually-learns) | Draw separate loops for a control decision and a weight update. Mark where a real simulator transition is consumed. |
| Learn by stepping through Python | [Breakpoint route](debugging.md) → [M1 driver](../scripts/run_m1.py) → [native queue tests](../tests/test_physics.py) → [phase tests](../tests/test_phase_train.py) → [delay study](delay.md) | Change no state. Predict the next queue element, identify which model owns the action, and find the receipt written by the child process. |
| Audit a result or write a critique | [Worked comparison](../notebooks/S5_Report.ipynb) → [alternative diagnoses](diagnosis.md) → [M3 evidence](milestone-3.md) → [M5 decision](milestone-5.md) → [research context](literature.md) | Name a confounder, an intervention and a result that would reverse your conclusion. Keep negative cases in the denominator. |

For definitions, search [the glossary](definitions.md) or [field map](fields.csv) while reading. For repeated practice, use the [two-week protocol](study.md) and [self-marking exam](exam.md). The diagnostic index labels candidate explanations F01–F40. A matching symptom alone does not identify its cause.

## Rebuild the project in stages

| Stop | Material | Work to demonstrate |
|---|---|---|
| 1 · Separate the bodies | [Gym pilot](../results/README.md), [S2 Gym](../notebooks/S2_Gym.ipynb), [Gym trace](reconciliation.md) | Explain the 15 ms Gym clock versus the synthetic biped's 20 ms decision interval. Keep displacement, action error and time separate. |
| 2 · Measure an action | [Body](../src/stridecheck/body.py), [world](../src/stridecheck/world.py), [physics tests](../tests/test_physics.py) | Derive why 24 positions yield 23 velocity coordinates. Identify the 17 motors, 63 public values, eight extra teacher inputs and six signed reward terms in the original task. |
| 3 · Check a solver | [Parity](../src/stridecheck/parity.py), [M1 evidence](../results/m1/README.md), [MJX implementation](mjx.md) | Compare prescribed inputs before contact. Explain what agreement across a short open-loop trace leaves unresolved about learned behavior after contact. |
| 4 · Fit and resume | [M1 teacher](../src/stridecheck/teacher.py), [S3 Recovery](../notebooks/S3_Recovery.ipynb), [profiling audit](notebook-audit.md) | Recover 128 training transitions and eight optimizer steps. Identify the optimizer, random key and simulator state needed to continue the fit. A replay-only actor cannot supply these. |
| 5 · Challenge the baseline | [Gait screen](gait.md), [no-prior results](../results/development/README.md), [S4 Prior](../notebooks/S4_Prior.ipynb) | Compare a neutral feedback controller, an oscillator and an optimized policy. Keep task return, style bonus and walking classification in separate columns. |
| 6 · Track a motion | [Phase training](phase.md), [episode rows](../results/phase/episodes.csv), [delay study](delay.md) | Start with the old zero-delay fit and its measured loss under delay. Then compare each new intervention on matched starts. Identify what survives when feedback is muted and what happens to clean performance. |
| 7 · Test information access | [M3](milestone-3.md), [accountability notebook](../notebooks/03_Information.ipynb) | Change one private coordinate with the same public input. Separate action sensitivity from value sensitivity. Compare training fits separately from this fixed-state test. |
| 8 · Test transfer | [Student](../src/stridecheck/student.py), [M4 controls](milestone-4.md), [frame probes](../results/research/frames.json) | State who drives the body and who labels each round. Explain why a 16-frame history can omit frame 14 from a prediction. Check export error and closed-loop failures separately. |
| 9 · Test stress | [M5](milestone-5.md), [exposure counts](../results/research/exposure.png), [decision](../results/research/decision.json) | Calculate how many assigned loads started. Keep early falls when estimating risk. Specify which conditional recovery question becomes unanswerable if no one reaches onset. |
| 10 · Prepare a public result | [Release checks](release.md), [architecture](architecture.md), [limitations](scope-and-exclusions.md), [critique](critique.md) | Name the source, host, fit seeds, denominator, matched baselines, failure and unresolved gate. Save a personal receipt separately in the [tally](../results/research/tally.csv). |

## Worked check · Find the missing 13 starts

The earlier phase controller trained with tracking reward and seed 0 walked on 20 of 20 clean starts. At 20 ms it walked on seven. Which clean passes did it lose? Which delayed episodes reached five seconds but still failed the gait screen? From the checkout root the following uses only Python and the saved CSV.

~~~bash
python -I -S - <<'PY'
import csv
from collections import Counter
from pathlib import Path

with Path("results/phase/episodes.csv").open(newline="") as stream:
    rows = [
        r for r in csv.DictReader(stream)
        if r["fit"] == "tracking-s0" and r["policy"] == "ppo"
        and r["update"] == "480" and r["split"] == "transfer"
    ]

def select(c):
    selected = [r for r in rows if r["condition"] == c]
    by_seed = {int(r["seed"]): r for r in selected}
    assert len(selected) == len(by_seed) == 20
    return by_seed

clean, late = select("clean"), select("delay20")
assert clean.keys() == late.keys()
assert all(clean[k]["start_sha256"] == late[k]["start_sha256"] for k in clean)
print(Counter((clean[k]["walking"], late[k]["walking"]) for k in clean))
print("Lost", sorted(k for k in clean if clean[k]["walking"] == "True" and late[k]["walking"] == "False"))
print("Capped without walking", sorted(k for k, r in late.items()
      if r["truncated"] == "True" and r["walking"] == "False"))
PY
~~~

**Check your interpretation.** Five of the 13 lost passes still reached tick 250 on resets 1007, 1011, 1013, 1015 and 1017. The other eight ended early. Calling all thirteen losses falls would hide the distinction between staying upright and tracking the command.

The CSV records booleans as strings. In Python `bool("False")` is true, so compare the literal value. Pair with the start digest. A changed trace digest after the intervention is expected. Compare the [screen definition](../src/stridecheck/gait.py) with the available columns before deciding which gate failed. The small extract omits switch timing.

## Keep the units straight

One control tick on this biped is ten 2 ms integration steps. A three-tick pulse spans 60 ms. Four simultaneous worlds advancing for 16 ticks produce 64 transitions per rollout. Two M1 rollouts produce 128, regardless of optimizer passes. A 16-frame history spans 15 time gaps, or 300 ms, once filled. A 250-tick replay lasts at most five seconds. An independent fit requires training again with a different training seed. Replaying one fit on more starts helps characterize that fit.

**Final exercise.** Give a one-minute explanation in your own words. Start with one action and show where it waited. Explain one learning update and name its budget. Close with one matched comparison and the observation that would disprove your interpretation.

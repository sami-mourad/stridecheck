# M2 · Learning to use a motion prior

[Documentation](../README.md) / [Experiments](README.md)

[Results and limitations](../../results/phase/README.md) · [Source](../../src/stridecheck/phase/ppo.py) · [Comparison script](../../scripts/diff_phase.py)

## Reproduce the first training seed

Run from the repository root in Ubuntu or WSL. Use the existing StrideCheck environment. A fresh checkout needs Python 3.11–3.13, GCC with OpenMP and the Linux MuJoCo 3.3.7 wheel. Use an editable install so the verified motion CSV is available at its checkout path. A new environment can use `python -m pip install -e '.[research,plots,dev]'`. The local record uses Python 3.12.3, NumPy 2.2.6 and CPU Torch 2.15.0. Versions and source digests travel in the plan.

~~~bash
export PYTHONPATH="$PWD/src"
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p '*phase*.py'
python -I -S results/phase/check.py
slot=$(mktemp -d)
echo "$slot"
python scripts/run_phase.py "$slot/fit"
python scripts/run_phase.py "$slot/fit" --execute
python scripts/score_phase.py "$slot/fit" "$slot/score" --stress
python scripts/diff_phase.py tracking-s0 "$slot/score" > "$slot/diff.json"
cat "$slot/diff.json"
python scripts/film_phase.py "$slot/fit" "$slot/score" "$slot/learn" --seed 83 --updates 0 40 80 120 160 480
python scripts/film_phase.py "$slot/fit" "$slot/score" "$slot/control" --seed 1001 --policies tape clock ppo
~~~

The temporary directory is for a trial. For lasting local receipts substitute a fresh path under `runs/`. Keep the same shell or save its printed location. All training, scoring and film directories must be fresh. The first training command previews the budget. Add `--smoke` with `--execute` in a separate folder for a two-update installation check. A smoke run cannot be diffed against the full grid.

In the VS Code workspace use **27 PHASE FIT → 28 PHASE SCORE → 29 PHASE FILM → 30 PHASE DIFF**. Reuse the slot, reward and seed in each dialog. Start with tracking and seed 0. The original M1 profiles and original MJX training path are independent. For the earlier multi-stage research workflow, use a new slot with this release. An existing study.json binds the earlier checkout, including its packaging metadata and command scripts. For stepping, pause on `mu = inputs @ w`, `actions = command(...)`, `tick += 1`, `reward = ...`, `delta = gae(...)`, and `actor_opt.step()` in [ppo.py](../../src/stridecheck/phase/ppo.py). Use the Debug Console in the selected frame to inspect `tick[0]`, `coefficients[0]`, `terms[0]`, `balance[0]`, `w.detach().numpy()` or `ratio.min().item()` once assigned. In the [evaluator](../../src/stridecheck/phase/evaluation.py), stop at `row["walking"] = _walking(row)` and inspect `row["switch_ticks"]` alongside `row["tracking_rmse"]`.

## All six fits

~~~bash
mkdir -p runs
study=$(mktemp -d runs/phase-XXXXXX)
echo "$study"
(
  set -e
  for arm in tracking task; do
    for seed in 0 1 2; do
      key="$arm-s$seed"
      python scripts/run_phase.py "$study/$key" --arm "$arm" --seed "$seed" --execute
      python scripts/score_phase.py "$study/$key" "$study/$key-score" --stress
      python scripts/diff_phase.py "$key" "$study/$key-score" > "$study/$key-diff.json"
    done
  done
)
~~~

The scorer checks individual checkpoints. Default scoring produces 70 development episodes per fit. Adding `--transfer` gives 210 episodes with 20 additional starts. Using `--stress` gives 290, including four interventions. Diff requires the same grid, model settings, source and reset identities. It compares paired CSV fields, reports trace changes, maximum absolute deltas and flips in either direction. Add `--require-exact` to fail on any CSV discrepancy. Training speed and internal optimizer state are outside this comparison. Record discrepancies before considering any tolerance. Do not pool the same 20 starts across seeds as independent terrain samples.

The [earlier notebook](../../notebooks/04_Phase_PPO.ipynb) used a separate phase source ZIP. Use the checkout commands above for this experiment. The native integrator, training and replay here run on CPU even with a GPU attached. A hosted repeat is pending. A GPU port would need separate agreement checks on the motion, dynamics, coefficient map, returns and paired outcomes before a long run. The old MJX teacher uses different inputs and actions.

## What actually learns

1. **Clock and reference.** Read the digest-checked [plan](../../results/development/steps) and step native MuJoCo from start 81. Save 251 states around 250 issued 17-motor commands. A training reset draws new joint offsets, torso mass, proportional and damping gains, and hand target. It starts at tick zero. The controller sees the true simulated state. It never receives the next measured pose. At clock `t` it uses the current error and the planned command at `t`. The tracking reward compares the state after integration against reference `t+1`. There is no nearest-phase search, time warp, forced joint playback or rescue reset.
2. **Physics prior.** Offline central differences around the motion measure 46 state directions and 17 motor directions with two branches each at every tick. That is 31,500 extra simulator steps plus the 250 reference steps per fresh training process. A local upright quaternion chart gives small-angle coordinates. The motion index is exact even though the response estimate is linearized. `whiten` propagates the open-loop state response A and the response B to the first action. For 4, 10, 20 and 40 ticks ahead, it builds the feature matrix `B.T @ solve(C + diag(.02 / W**2), A)`. C accumulates how independent motor perturbations change predicted terminal state. Near the end, predictions stop at tick 250. These features encode substantial model-based control knowledge, including a direction for correcting terminal error. There is no learned expert, LQR gain file or supervised action target. The fixed equal-weight control measures part of this advantage.
3. **Actor.** Multiply the four matrices by the current error and bound each resulting 17-vector to ±3. A constant and two sine/cosine pairs at a 45-tick cycle project through a trainable 5 × 5 matrix. Its 25 entries begin at zero. A Gaussian draw supplies four signed response weights and a motion amplitude per tick. Clip amplitude to [0,1], multiply the planned command by it, add weighted response vectors, and bound all motor targets to ±1. The target is an offset around the rest pose. The physical PD loop at 500 Hz converts it into torques for ten substeps. With zero weights deterministic evaluation requests the rest pose. Training explores from the first draw. Evaluation uses the mean. A phase schedule plus measured state feedback forms the policy.
4. **Objective and update.** Both arms get one quarter of the original signed task reward. Tracking also gets pose × 0.40, velocity × 0.25, foot position × 0.25, contact agreement × 0.10 and balance × 0.50. Balance estimates horizontal centre-of-mass displacement plus 0.30 seconds of velocity with an angular momentum correction. The [trainer](../../src/stridecheck/phase/ppo.py) defines the scales in `rewards` and the balance bonus in `train` using `features`. These are training bonuses only. The logged evaluation return sums the original task reward. The control matches the policy class, reference access, initial conditions in distribution and budget. Different fall times change which random resets are active at a given training step.
5. **Optimization.** Each update collects 64 lanes × 8 ticks. PPO takes likelihood ratios in the sampled five-dimensional Gaussian before deterministic clipping, with fixed noise scale 0.27, clip 0.2, GAE λ 0.95 and discount 0.98. An independent two-layer value model sees 54 inputs. A fall or tick 250 ends the finite task with no bootstrap. An eight-tick batch cut still bootstraps. Four passes over two minibatches give eight optimizer calls per network per update. The full fit uses 480 updates, 245,760 training steps and 3,840 calls per network. Snapshots contain actor, cumulative metrics and hashes for replay. Reproduce a fit from seed to retrain it. These snapshots omit optimizer and simulator state.

## Interpreting a replay

The two film commands above write to `$slot/learn` and `$slot/control`. On development reset 83, seed 0 at update 120 covered 1.67 m with seven switches but fell on tick 159. Update 160 completed 250 ticks with ten switches. At update 480 it covered 1.60 m with nine switches and velocity RMSE 0.2903 m/s. In a separate probe on reset 1001, playback and the clock-only policy fell after 2.10 seconds. The final PPO policy finished. The renderer re-simulates, checks the recorded episode and trace hash before encoding, and holds the last pose for one extra second per page. Frozen frames do not count as steps.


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

The CSV records booleans as strings. In Python `bool("False")` is true, so compare the literal value. Pair with the start digest. A changed trace digest after the intervention is expected. Compare the [screen definition](../../src/stridecheck/gait.py) with the available columns before deciding which gate failed. The small extract omits switch timing.

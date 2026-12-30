# M5 · Can the controller stay up long enough to feel the load?

**Walking extension.** Follow the [phase teacher through information, transfer and load tests](walking.md). The extension keeps its own student models and results, separate from the original general-command study.

**Paired studies.** [Equal-budget clean and mixed PPO](paired.md) and [controlled hand-load response](recovery.md) extend the development evidence. [Release checks](release.md) cover both studies.

[Teacher and student provenance](milestone-4.md) · [Observed exposure counts](../results/research/exposure.png) · [Release boundaries](release.md)

The separate [delay-aware phase experiment](delay.md) uses a straight-motion task. Its walking results cannot replace the complete roster or the load and exposure endpoints in this study.

Use these CPU probes after a frozen M2 checkpoint and the matching M4 student exports. The paired endpoint is the difference in five-second survival between D (delay-trained aggregation) and B (temporal aggregation) on all 24 assigned 40 ms conditions in one fit. A fall on transition 250 counts as a failure. Early falls stay in the denominator even when an intervention never begins.

## Reproduce a development fit

Set the first two variables to the specific teacher checkpoint and matching M4 directory. Use fresh paths for all outputs. Run from the repository root with the research and plots extras.

~~~bash
T=runs/m2/fit/u000512
S=runs/m4
python scripts/run_m5.py "$T" runs/stress --students "$S" --sweep
python -m stridecheck verify runs/stress
python scripts/score_m5.py runs/stress-score runs/stress
python scripts/film_m5.py "$T" "$S" runs/stress runs/stress-film
~~~

Omit `--sweep` for the core grid alone. The training inputs to student labels hide the delay field. The privileged teacher comparator in M5 receives the actual delay, as in M4. Therefore teacher differences across delays combine a change in the FIFO with a change in private information. Omitting `--students` runs only neutral and teacher controls and produces no student contrast.

Each actor sees 48 core cells across starts 201–203, friction 0.4 or 0.8, command FIFO delay 0 or 40 ms, pelvis pulse off or on, and right-hand force 0 or −147 N. Each delay spans 24 assignments per actor. Four students plus controls give 288 episodes. Seven students plus controls give 432. The sweep adds 20, 60 and 80 ms for a total of 120 trials per actor, preserving the core once. The highest delay with at least half surviving at it and every lower tested delay is undefined if 0 ms fails. A pass through 80 ms is a lower bound. No interpolation occurs.

## Audit

The [runner](../src/stridecheck/stress.py) writes a prospective `plan.json`, then `episodes.json`, `traces.npz`, `report.json` and a manifest. The `samples` array concatenates episodes in JSON order. Split using cumulative step counts and read column names from the plan. The [scorer](../scripts/score_m5.py) rebuilds endpoints from those traces, checks exact levels, matching starts, model identities and budgets, and verifies neutral delay invariance and the pre-load state hash. Its CSV supports the fall curves, exposure counts and per-fit contrasts. The dotted lines show load onset and the proposed minimum gain. The adverse replay takes D failures at 40 ms, prioritizes B survival, then the smallest D minus B duration, shorter D, and condition order. Rendering requires exact agreement with saved rows including the trace digest. A run with no D failure has no adverse film.

The native simulator holds a downward wrench at the right forearm centre for ten 2 ms substeps from zero-based tick 150 onward. It recomputes (hand − centre) × force every control decision. The equivalent force test checks the instantaneous generalized force. A persistent world force omits object inertia and grip. At 150 transitions the episode has received zero loaded ticks. At 151 it has received one. Inspect assigned, reached, loaded duration and signed impulses separately. Loaded tracking and reach use only ticks with measured load. The matched exposed controls share the same pre-load trajectory within a policy. Different policies may reach different subsets.

A full pelvis pulse lasts three ticks. The proposed recovery screen requires ten consecutive preceding ticks with tracking error ≤0.30 m/s, reach error ≤0.15 m and upright cosine ≥0.90. The first ten consecutive in-band ticks in the 50 ticks after the pulse establish recovery if the band was lost. Remaining in band is reported separately. Pre-existing instability, absent or partial pulses and failures to recover remain visible. This is a short tracking test. It gives no guarantee of alternating gait.

## Interpretation and sealed proposal

The local screening rule requires at least three additional D survivors out of 24 (+12.5 percentage points) in each fit. Both B and D must survive all three nominal trials at 0 ms, friction 0.8 and no applied disturbances. Their mean episode tracking RMSE must stay ≤0.30 m/s and mean reach error ≤0.15 m. D may worsen those respective means by at most 0.03 m/s and 0.02 m. These proposed margins are development choices. Inspect first-25-tick paired differences and the number of complete pairs, restricted time upright, action changes and progress alongside survival. Among extended arms, the delay-by-aggregation contrast subtracts the delayed BC gain from the D minus B gain. This comparison also reflects differences in training schedules.

~~~bash
python scripts/score_m5.py runs/review runs/stress0 runs/stress1 runs/stress2 \
  --gait runs/eval0/u000204.json runs/eval1/u000204.json runs/eval2/u000204.json
~~~

Replace the illustrative checkpoint names with the same preselected qualifying M2 block. Three-fit scoring requires teacher seeds 0, 1, 2, student seeds 11, 12, 13 respectively, the full label budget, matched training configuration and package sources. Preserve missing and failed jobs separately. One fit is descriptive. Three provide three contrasts, their median and range. Conditions within a fit share weights. The scorer recomputes M2 qualification if all three gait reports are supplied. Its `sealed-proposal.json` keeps execution disabled even if every screen passes. Before any separate final test, audit previous use of proposed starts 301–303, replace contaminated starts, freeze the complete design and identities, and review the independent runner.

## Separate straight-task bridge

~~~bash
python scripts/stress_walk.py runs/tracker runs/walk-stress
python -m stridecheck verify runs/walk-stress
~~~

This exploratory probe fixes the command at +0.5 m/s, zero lateral velocity and zero turn. It evaluates the same fit-64 weights with and without full-state feedback across the 48 development cells each. The clock-only ablation retains the average action per tick and the PD loop. Compare walking, survival and actual load recipients, then loaded minus unloaded outcomes on exactly the matched exposed starts within each actor. No recipients means no conditional estimate. Keep this experiment separate from the random-command teacher/student comparison.

# One successful motion and several failed controllers

This CPU study asks three separate questions. Can the body take alternating steps? Can PPO learn to do it from a changing command? Does imitating its actions preserve control? Every result below is a development observation. [Reproduction instructions](../../docs/engineering/earlier-progression.md) cover all stages.

## A motion the simulator can execute

![Three stages of the offline target search on reset 81](steps.png)

On reset 81 a search over commanded joint offsets produced alternating steps for the full five seconds. The final tape moved the pelvis 1.599 m in world x and −0.102 m in y. It changed sustained single-foot support ten times. Mean sampled tangential contact speed was 0.0383 m/s, contact fraction 0.996 and tracking RMSE 0.2898 m/s. The reference command requested 0.50 m/s straight ahead. A successful five-second screen still leaves almost a metre between the measured displacement and ideal constant-speed travel.

The [search](../../src/stridecheck/planning.py) was exploratory. I selected this example after inspecting several unsuccessful rhythmic controllers and trajectory searches. A periodic leg target provides a starting point. At each 100 ms interval the solver branches over five-tick offsets, simulates 572 candidates and retains 52 prefixes using a discounted path cost. The cost uses full simulator state, foot position, a speed ramp towards 0.37 m/s, trunk alignment and angular momentum. The 50 Hz score still evaluates the 0.50 m/s command. No motion capture, manual pose animation or altered physics is involved.

| Planned prefix | Outcome on 81 | Forward displacement | Sustained switches |
|---|---|---:|---:|
| 50 ticks | Fell at 2.56 s | 0.505 m | 2 |
| 125 ticks | Fell at 3.58 s | 1.156 m | 5 |
| 200 ticks | Reached 5 s | 1.601 m | 9 |
| 250 ticks | Reached 5 s | 1.599 m | 10 |

Each [target file](steps/manifest.json) contains 250 rows of 17 normalized offsets in motor order. A partial plan uses the unoptimized periodic reference for its remaining ticks. Each snapshot chooses its own best surviving prefix. The motor feedback loop remains active. The target tape itself cannot adapt to disturbances. Replaying the complete tape on resets 82, 83, 84 and 85 led to falls at 90, 89, 96 and 85 ticks. The [20 replays](step_outcomes.json) include those failures. This establishes one physically simulated motion on an inspected start. It does not establish that PPO learned that motion.

## PPO and access to private observations

![Checkpoint-by-checkpoint comparison of the two PPO arms and controls](curve.png)

A real CPU restart passed exact policy, optimizer, world and random-state equality at update two for batch 16, horizon 24. A separate five-update timing check measured about 1,597 transitions/s across the median warm interval. Compilation caching and other processes affect wall time. For the development curves I ran the checkpoint training API on CPU and the separate native scoring command. The privileged run was interrupted after update 350 and continued from the saved state. The blind fit ran continuously. I inspected the development results while building the protocol. Treat the thresholds as proposed criteria for a prospective repeat.

| Transitions | Privileged duration | Blind duration | Privileged tracking | Privileged hand distance |
|---:|---:|---:|---:|---:|
| 768 | 143.2 ticks | 136.0 ticks | 0.623 m/s | 138.3 mm |
| 12,288 | 85.2 | 124.2 | 0.699 m/s | 73.6 mm |
| 49,152 | 101.8 | 129.6 | 1.029 m/s | 91.9 mm |
| 196,608 | 88.8 | 77.4 | 0.798 m/s | 79.5 mm |

Neutral posture feedback averaged 137.4 ticks. The fixed oscillator averaged 135.8. Neither PPO arm passed any of its five straight walking trials at any checkpoint. Decreasing hand error coexisted with earlier falls. The hand target moves with the pelvis, so its distance alone can improve while balance worsens. The difference between blind and privileged training changed sign across checkpoints. Neither a causal reward diagnosis nor an information advantage follows from one paired training seed. [All 240 episode measurements](checkpoints.csv) include both command protocols, the oscillator and neutral.

![Native replay on reset 81 after 768, 49,152 and 196,608 PPO transitions](checkpoints.png)

## Four ways to copy a teacher

![Holdout error, tracking, duration and displacement across four matched students](students.png)

For the final privileged checkpoint, each student used 3,840 labels and 300 gradient steps. All 54 trials ended in falls. The student trained across delays had the lowest held-out action MSE, 0.001095, yet lasted 17 fewer ticks on average than the temporal student at 40 ms. At 20 ms it lasted 12.67 ticks longer. The single-frame model lasted longest averaged across delays but ended behind the starting x coordinate on six of nine trials. Duration alone can reward falling backwards more slowly.

The [student extract](students.csv) includes a separate comparison using the earlier 128-transition teacher. Filter by teacher_transitions before summarizing. Each student MSE is one holdout statistic repeated across that model’s episode rows. The shared teacher is weak. Use the [full protocol](../../docs/experiments/m4-distillation.md) to interpret what these contrasts can test.

## Did the hand load happen?

Of 144 assigned-load episodes, only 15 reached a loaded interval. Of 24 assignments per controller, the counts were neutral 0, teacher 0, BC 4, temporal 1, single 7 and delay 3. All 288 loaded and paired control episodes eventually fell. Conditional survival for an unexposed group is undefined. The [exposure table](exposure.csv) and [force convention](../../docs/experiments/m5-stress.md) explain the denominator. The held-out starts remain sealed.

## What would strengthen external validity?

The [parallel locomotion study by Rudin et al.](https://proceedings.mlr.press/v164/rudin22a.html) evaluated a quadruped trained at a much larger simulation scale and transferred policies to hardware. The [RMA study by Kumar et al.](https://www.roboticsproceedings.org/rss17/p011.html) used an estimated environmental representation for adaptation on a physical quadruped. StrideCheck instead evaluates a synthetic biped, simplified actuation, a flat floor and fully simulated delays. Here the useful comparisons are the input channels, the actuator model, the reset distribution and how closed-loop failures are counted. Numeric benchmarks from the other bodies are inappropriate targets for this one.

The [dataset aggregation analysis by Ross et al.](https://proceedings.mlr.press/v15/ross11a.html) motivates labelling student visits. The [few-run evaluation study by Agarwal et al.](https://arxiv.org/abs/2108.13264) motivates reporting uncertainty at the level of independently trained models. A useful next experiment would first replicate the teacher decision across independent seeds, then freeze the learner and vary a single persistent sensor offset on new starts. Keep paired controls, displacements and failure times. More development episodes from these weights cannot establish real-world reliability.

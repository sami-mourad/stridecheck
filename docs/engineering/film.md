# Film the same start at successive checkpoints

[Documentation](../README.md) / [Engineering](README.md)

This page covers the original teacher and student. For the six-checkpoint phase replay and its paired control use [the phase film commands](../experiments/m2-phase.md#reproduce-the-first-training-seed). Match the study, condition and actor before comparing different films.

A checkpoint film answers a specific question. At the same reset and command, how does the controller’s motion change as training advances? A fall stays in the film. Each panel stops when its episode ends.

## Recreate a teacher trial

Use the research installation from the project root. Both film scripts select CPU for policy inference and native MuJoCo for dynamics. No GPU, display server or OpenGL context is needed. Use only trusted model files. Choose a new output directory for every export.

For a single teacher from the [M1 driver](../experiments/m1-measurement.md), replay the first development start.

~~~bash
python scripts/film.py --teachers runs/m1/teacher --seed 81 --output runs/film-m1
~~~

For a sequence, pass the checkpoint directories in increasing order. For example, after the default M2 schedule with root `runs/m2`, compare the first, third and final checkpoints. Add `runs/m2/fit/u000032` in second place to retain all four.

~~~bash
python scripts/film.py --teachers runs/m2/fit/u000002 runs/m2/fit/u000128 runs/m2/fit/u000512 \
    --seed 81 --straight --output runs/film-straight
~~~

The panel headings count *training transitions*, equal to the number of completed updates times training batch size times rollout length. The film checks each manifest, reconciles the training metadata with the MessagePack snapshot and requires matching configurations including training seed, prior and privileged input setting. Use directories from the same recorded fit. Matching configurations alone cannot prove that one checkpoint descended from another.

The default requests the seed’s sampled velocity and yaw rate. Adding `--straight` selects the M2 straight command of 0.5 m/s forward, zero lateral speed and zero yaw rate. All panels start with the same physical state, target, gains and mass, friction 0.8, zero delay and no pulse. The horizon defaults to 250 decisions. For a longer exploratory run use `--horizon 500` and interpret it separately from the five-second study. The allowed reset seeds are 81–85 and 201–203. Keep the final evaluation starts untouched.

## Compare the M4 students

Use the teacher directory that produced the four ONNX exports and the corresponding M4 output directory. For example, given `runs/m2/fit/u000512` and `runs/m4`, these commands recreate two different comparisons.

~~~bash
python scripts/film_m4.py runs/m2/fit/u000512 runs/m4 runs/film-m4 \
    --seed 201 --delay-ms 0 --policies teacher temporal single
python scripts/film_m4.py runs/m2/fit/u000512 runs/m4 runs/film-m4-delay \
    --seed 201 --delay-ms 40 --policies bc temporal delay
~~~

Choose any distinct subset of `neutral`, `teacher`, `bc`, `temporal`, `single` and `delay`. The policy named `delay` was trained with varied actuator delays. The `--delay-ms` argument sets the evaluation delay for *every* policy in the film. Select 0, 20 or 40 ms on reset 201, 202 or 203. The trial uses the measured M4 horizon of 250 ticks. The code verifies the M4 files, binds the teacher checksum, checks the expected evaluation grid and reconstructs each requested trial. Each ONNX network gets its own fresh public observation buffer.

## Inspect the evidence

Open `progression.mp4` for up to three simultaneous views per page. Additional checkpoints appear on subsequent pages starting from the same reset. Each frame represents the state after one completed 20 ms decision, including ten 2 ms integrations. The video runs at 50 frames per second. The page clock continues until the last trial ends. A finished panel freezes with its own timestamp and either FELL or CAP. The final image of each page is held for one extra second for reading. This pause adds no simulated time. `preview.png` shows the first ending on page one.

The camera follows each pelvis horizontally. Read X and Y travel as world-axis displacements from the initial pelvis position, and height as absolute pelvis height. The grid is fixed in the world. The orange ring marks the moving right-hand target. The body uses the simulator’s three-dimensional shape transforms, with a visual spine link and hand markers. Gold heel and toe spheres indicate active contact. The two bands record left and right foot contacts at the sampled end of each control interval. They can miss transient contacts between samples. Motion across the grid could come from slipping or falling. Check the gait measurements before claiming a walking improvement.

Keep `progression.json` alongside the video. It records the exact initial state, timing, checkpoint hashes, return, displacement, ending and contact counts. For a matching nominal M1 probe or M4 evaluation, the replay must agree on command, step count and ending, and numerically agree on return and displacement. Each contact mask uses bit 1 for a right foot and bit 2 for a left foot. A switch is a change between distinct single-foot supports that each lasted at least three consecutive ticks. The slip figure averages the horizontal speed of active contact points within each contact tick and then across eligible ticks. A false `matched_saved_probe` means there was no matching recorded episode to compare, as with a new straight-command replay. The JSON also stores hashes of the video and still. Different renderer, font or encoder versions can change the media bytes. Compare physical outcomes first.

For a new simulation-only controller, `stridecheck.film.render_actors` accepts a list of triples containing a short name, a fresh callable taking public and privileged inputs and returning the 17-component action, and the lowercase SHA-256 of the controller artifact. The caller supplies those identities. This helper checks initial-state equality and performs no fit. The M4 CLI adds its own recorded-episode and artifact checks.

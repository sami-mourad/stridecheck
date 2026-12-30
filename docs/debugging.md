# Debugging · Follow one command, one transition and one update

[Reading order](reading-order.md) · [Portable VS Code workspace](../StrideCheck.code-workspace) · [M1 commands](milestone-1.md) · [Phase training](phase.md) · [Delay study](delay.md)

The portable workspace runs the source directly. The earlier multi-folder WSL workspace also has **01 FOLLOW**, **02 KNEE**, **03 NATIVE** and **06–11**. Those profiles use local teaching helpers and old recordings kept outside the public source. All experiments below have a portable route. Preserve your selected interpreter, a fresh run slot and the receipt path when switching between the two workspaces.

## See the frame you actually paused in

Choose the checkout's research interpreter, open **Run and Debug**, and select a launch profile. A red breakpoint pauses **before** its highlighted line runs. Step over a new assignment once using F10. Select the desired process and function in **Call Stack**. Type an expression in the **Debug Console** input at the bottom of VS Code. The terminal that prints the program's logs is a different process. Use **Watch** for expressions you want to re-evaluate as you step. A name can disappear when you leave its function or switch processes.

The following four questions work in a normal Python stack frame.

| Question | Console input |
|---|---|
| Which process am I in? | `__import__('os').getpid()` |
| Which names containing “step” are in this frame? | `sorted(k for k in locals() if 'step' in k.lower())` |
| Does this module define a specific function? | `'train' in globals()` |
| What type and dimensions did an object acquire? | `type(action).__name__, getattr(action, 'shape', None)` when `action` is defined |

Use F11 to enter a Python function, Shift+F11 to finish it and F5 to continue. A conditional breakpoint such as `s.tick == 2` belongs on a line after `s` is assigned. For repeated checks, add one expression per Watch entry. Inspect small slices. Calling `env.step`, advancing a random generator or popping a queue from the console changes the experiment. Start a fresh run if you do so.

## 01 FOLLOW · A saved run across two processes

This optional local exercise verifies an existing audit and summarizes its rows. In the WSL helper `follow.py` pause on the first call to `launch(repo, ...)` in `main`. Inspect `str(repo), str(evidence), options.verify_only`. Enter `launch`, step past construction of `command` and `env`, then inspect `command`, `sys.executable` and `env["PYTHONPATH"]`. At `subprocess.run` record the process ID. A breakpoint in [cli.verify](../src/stridecheck/cli.py) catches the Python child when subprocess debugging is enabled. Check its process ID and compare `path` there with `evidence` in the parent. After verification, `result.returncode` in the parent belongs to that child. A second child runs [analyze_audit.py](../scripts/analyze_audit.py) unless verification alone was selected.

To reproduce that pair of operations with a fresh portable run, complete **04** and **05** below. With slot `01`, run these commands in the repository root.

~~~bash
python -m stridecheck verify runs/wsl-debug-01/replay250
python scripts/analyze_audit.py runs/wsl-debug-01/replay250
~~~

The study helper orchestrates those commands. It does not implement verification, train a teacher or grant access to the original private recordings. For a portable two-process trace start inside `run_m1.py` as described below. The curated [nine rows](../results/m1/nominal/README.md) are a teaching extract. They cannot replace a complete audit directory with its manifest and model bytes.

## 02 and 03 · Find the first delayed command

Use [S1](../notebooks/S1_Control.ipynb) for the paper calculation. For executable evidence start the single native test from the checkout root in the research environment. The `-m pdb` option opens the standard Python debugger before the unittest module runs.

~~~bash
PYTHONPATH="$PWD/src:$PWD/tests" python -m pdb -m unittest test_physics.Mechanics.test_reward_identity_and_delayed_action_changes
~~~

Set a breakpoint on `s = self.state` immediately after `self.applied = self.fifo.popleft()` in [CPUWorld.step](../src/stridecheck/world.py). In this version it is line 201. Use this sequence at the Pdb prompt. In VS Code you can use the same location and expression without the `p` prefix.

~~~text
break src/stridecheck/world.py:201
continue
p self.state.tick, u[11], self.applied[11]
continue
p self.state.tick, u[11], self.applied[11]
continue
p self.state.tick, u[11], self.applied[11]
continue
quit
~~~

[The test](../tests/test_physics.py) sets a delay of two ticks. Its action is a constant 0.1 on **all** 17 motors, different from S1's single-joint example.

| Before calling `step` at tick | New request `u[11]` | Applied `self.applied[11]` after `popleft` | Effect |
|---:|---:|---:|---|
| 0 | 0.1 | 0 | Rest target remains active |
| 1 | 0.1 | 0 | Second neutral request leaves the queue |
| 2 | 0.1 | 0.1 | First issued target reaches the PD loop |

Watch `self.state.tick`, `[x[11] for x in self.fifo]`, `self.applied[11]`, `d.ctrl[11]` and `d.qpos[18]` as they become available. The hinge is seven positions past the pelvis in `qpos`. The ten calls to `mujoco.mj_step` reuse the applied target and recompute torque at each 2 ms substep. Stop at `info.update` and compare `r` with `sum(info[k] for k in REWARD_KEYS)`. A zero offset can still produce torque.

## 04 TRAIN · Follow the teacher

Use slot `01` if it is free. Select **04 TRAIN** and set breakpoints by the expressions in this table. The portable launch enables subprocess debugging. For shell execution the equivalent command is `python scripts/run_m1.py runs/wsl-debug-01 --stage teacher`.

| Pause before | What to inspect |
|---|---|
| [run_m1.run → call](../scripts/run_m1.py), `result = subprocess.run(...)` | `name, command, log, env.get("JAX_PLATFORMS")`. First parity, then teacher, probe and verification. Output is redirected to the corresponding log. |
| [parity.replay](../src/stridecheck/parity.py), `diff = np.asarray(native) - accelerated` | `tape.shape, accelerated.shape, first_contact`. This is one prescribed 250-tick tape. Check the pre-contact tolerance and time of first excessive height discrepancy in `divergence`. |
| [cli.main](../src/stridecheck/cli.py), `out = a.out` | `a.stage, a.out`. Inside the teacher branch examine `a.batch, a.horizon, a.updates, a.seed`. |
| [teacher.train](../src/stridecheck/teacher.py), `host = jax.device_get(metrics)` | `number, batch, horizon`. After stepping, inspect `sorted(host)` and the loss and reward scalars. The first JIT call can compile. |
| [experiment.probe](../src/stridecheck/experiment.py), `label = load_teacher(out)` | `out, seeds, horizon`. Two controllers × five starts produce ten rows. No optimizer runs here. |
| [cli.verify](../src/stridecheck/cli.py), `for name, sha in doc["sha256"].items()` | `sorted(doc["sha256"])`. A file digest verifies a saved byte sequence. Reproducing an outcome requires a new fit or replay. |

Inside `teacher._kernel`, `advance` maps current observations to a Gaussian sample, transforms the raw action, and calls the batched [MJXWorld.step](../src/stridecheck/world.py). The inner `integrate` calls `mjx.step`. JAX can trace that function once while constructing a compiled loop. A breakpoint there may show abstract tracers instead of numerical arrays. Count transitions from the configured loop bounds and host receipt. For numerical single-tick inspection use the native queue test.

Four environments × 16 decisions × two updates gives **128 training transitions**. The optimizer makes four passes over one minibatch per update, **eight optimizer calls**. The parity tape and native probe consume additional physics steps outside that total. Check `parity.json`, `teacher/teacher.json`, `teacher/teacher.msgpack`, `teacher/probe_2.json` and `probe_series.json` in your chosen run folder.

## 05 SMOKE · Separate imitation from walking

Select the same slot. The terminal equivalent is `python scripts/run_m1.py runs/wsl-debug-01 --stage smoke`. The driver verifies the existing teacher, copies it to a new smoke directory, fits the student, and copies both models for the longer audit. In [student._collect](../src/stridecheck/student.py) pause on `action = label if policy is None else _action(policy(frames))`. Inspect `policy is None, frames.shape, label.shape, latent.shape`. The teacher labels all visits. The teacher drives round zero. The student drives the next round.

At `optim.step()` inspect `r, len(x), len(ids), problem.item(), aux.item()`. The two rounds collect 64 new labels each. Round two trains on all 128 rows. Each round uses two epochs and one minibatch per epoch, giving **four student optimizer steps**. The holdout needs 16 additional teacher queries with its own counters. Inspect `smoke/student_metrics.json` and keep the ONNX export comparison separate from imitation error.

In [experiment.sweep](../src/stridecheck/experiment.py) check three policies × three starts × three frictions × three delays × two pulse assignments. There are **162 rows at each cap**, stored separately in `smoke/episodes.json` and `replay250/episodes.json`. Profile **25 M1 RECEIPT** checks the completed pair. Read [identity and endpoint checks](reconciliation.md) before interpreting differences. As a manual cross-check, the [nine nominal rows](../results/m1/nominal/episodes.json) give student minus teacher durations of −2, −10 and −1 ticks. Their mean is −4.33 ticks across three starts of one fit.

## 27–30 · Follow the motion policy

Use [the phase guide](phase.md) for the full training, score, film and diff commands. This controller uses a separate Torch PPO loop. At `actions = command(...)` inspect `tick[0], coefficients[0]` and then `actions[0]`. At `reward = ...` inspect the post-state terms and the advanced tick. At `actor_opt.step()` compare the 5 × 5 trainable weight matrix before and after one update. During [episode scoring](../src/stridecheck/phase/evaluation.py) inspect the support-switch ticks and the velocity error together. For the [new delay experiment](delay.md), record the additional policy inputs and queue treatment before comparing these baselines. Use the [release route](release.md) when the objective is coverage across stages.

## Delay-aware PPO · Three different clocks

Choose a fresh local rehearsal from the [delay runbook](delay.md). Use the native backend for your first walkthrough. Stop in [delay/train.py](../src/stridecheck/delay/train.py) at the following statements. Use F10 once before inspecting a newly assigned variable.

| Assignment | Expression in the training frame | Question |
|---|---|---|
| `future, lead = fifo.project(x, tick, p)` | `fifo.lag[[0, 16, 32]], tick[[0, 16, 32]], lead[[0, 16, 32]]` | In the 64-lane design, compare the start of each lag group. Which reference index should a request address? |
| `actions = command(...)` | `fifo.pending[32, :, 11].copy(), actions[32, 11]` | Column 0 is the most recent previous request. For a two-tick delay, which earlier request must the plant receive now? |
| `applied = fifo.issue(actions)` | `applied[32, 11], fifo.pending[32, :, 11]` | Check that a single queue shift occurred. The newest request enters history while the oldest one is applied. |
| `z = simulator.step(x, applied, p)` | `type(simulator).__name__, z[32, :3]` | Which implementation integrated the actual state? Prediction and integration are different costs. |
| `task, track, up, terms = rewards(...)` | `tick[32], lead[32], terms[32]` | The reward compares the new physical state with its own time index. The reference used for command generation can be ahead. |

At the first decision of a two-tick lane, the nominal forecast integrates two neutral requests. The policy can target the motion at tick 2. The first real transition still ends at tick 1. At the next decision the pending history includes the previous request. Inspect [forecast](../src/stridecheck/delay/control.py) to check ordering and which physical parameters are available. Near the horizon the planned index saturates at 249. The final physical state has index 250. On a fall, the lane must begin again with an empty action history.

Compare this with [M3](milestone-3.md). Knowing the configured queue length, observing true joint state and knowing exact physical parameters are three different privileges. Record all three before claiming a controller could infer the delay from public observations.

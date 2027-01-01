# Notebook coverage and scale-up

[Documentation](../README.md) / [Engineering](README.md)

This historical audit covers [Start here](../../notebooks/Start_here.ipynb) and the M1 worker. Find the [notebook chooser](../../notebooks/README.md), [release checks](reproduce.md) and [MJX backend tests](mjx.md) for newer studies.

See the [M1 commands and evidence contract](../experiments/m1-measurement.md). That notebook has five stages. CPU checks and static cell compilation do not demonstrate hosted GPU compatibility.

| Stage | Assumption and boundary |
|---|---|
| Upload and install | A fresh GPU runtime with network access. Each upload is extracted into a new directory. An isolated worker keeps the kernel's existing CUDA plugins out of training. |
| Storage and checks | The default is transient VM storage. Drive is opt-in. The notebook checks Ruff and the CPU unit suite. The separate Gym example is optional. |
| Teacher and probe | A synchronized GPU operation and the native/MJX parity check precede the 128-transition teacher. Five development starts use friction 0.8, no pulse and zero delay. The default workflow ends training here. |
| Optional smoke | Two small student rounds, ONNX validation and native replay with identical weights at two time limits. The optional film shows one selected configuration. |
| Return evidence | Download only the selected run. Preserve the original subprocess log on a failure. |

## Paths to exercise explicitly

- Optional AMP uses a synthetic oscillator by default. Run a separately named teacher with `--amp` before using it in an ablation. A supplied motion reference follows the input contract in the formulation. The default notebook never exercises that reference path.
- Deliberately interrupt after update 10. Resume with the same config and compare final actions and completed control steps against an uninterrupted run. The fast unit test uses a simulator substitute. The [subsequent CPU comparison](../../results/research/README.md) also exercised a real two-update split. Repeat on the assigned GPU before relying on restart during a long allocation.
- Point the resumed run at a different seed or horizon and require rejection. Copy a finished run, append a byte to a manifest-tracked artifact and require `stridecheck verify` to fail. Do this on copies.
- Inject NaN or an out-of-range command through the tests. Confirm terminal bootstrap is zero and timeout bootstrap uses the last physical state. Review the FIFO reset test before interpreting delay curves.
- Run neutral, teacher and student under 0, 20 and 40 ms delay, low friction and pulse on/off. Verify pulse ticks were actually observed. A fall before pulse onset supplies no recovery evidence. Check that a longer-lived policy also followed the command and reached towards the target.
- Compare the native and MJX backend for a short prescribed action sequence. There is a shared-observation test, but no guarantee of long-trajectory agreement through contacts. State tolerance and compare errors at each tick. External motion, GPU parity, preemption, and 20–50M runs remain open.

## Profiling and a step budget

Teacher JSON records completed control steps and times each synchronised fused rollout/PPO update. The first update includes possible JIT compilation. Checkpoint time is recorded separately. Total command time in the manifest includes setup and I/O. The current fused kernel telemetry does not attribute time separately to physics, policy sampling and optimiser work. Use a short JAX profiler trace on a warmed run and GPU telemetry before attributing a bottleneck. The notebook separately samples device-wide GPU utilisation and memory once a second into a CSV for each teacher invocation. Those samples can miss transient peaks or include other allocations. The CPU pilot has no GPU telemetry.

The evaluation JSON records setup, observation assembly/history, actor and environment step time. The latter includes native physics, feedback and scoring. Per-episode means exclude rendering, and the teacher actor's first call can compile. Standalone ONNX latency excludes environment and observation work.

On a GPU, start with a fixed 24-step horizon and test batch 16, 64, 128, then 256 if memory permits. Compare the first update with the median of later updates and record allocated GPU memory. Repeat with enough updates to include checkpoint I/O. Reject configurations that run out of memory, record non-finite losses, or cannot resume. First run a shorter learning curve on at least three independent training seeds. Use the probe before budgeting tens of millions of steps.

At batch 4096 and horizon 24 each update produces 98,304 transitions. Use a cumulative target of 204 updates for at least 20M or 509 updates for at least 50M. At batch 128 and the same horizon those targets are 6,511 and 16,277 updates. Change only the target to extend the same run. Estimate elapsed time from measured steady-state throughput plus setup and checkpoint overhead.

Use the plot report alongside the raw JSON. A controller that falls after 100 ticks has about two seconds of observed control. High signed displacement or return in that window needs review against duration, tracking and the video.

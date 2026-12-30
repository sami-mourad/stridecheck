# Delayed walking comparison

Fixed after development on 81–85. No endpoint tuning on the new grid. One policy sees the reference clock and current simulated state. In the primary arm it forecasts the state after the committed command queue using known actuator gains and mass. The comparison arm trains on the identical 16/16/32 allocation across 0/20/40 ms with the same step budget, but ignores both the queue and the delay. Three native seeds per arm, one MJX repeat of calibrated seed 0. Use update 640, never a best-performing checkpoint. All training begins at zero. Physical time remains 250 ticks.

* Recount the old outcomes for 1001–1020. Compare final walks, per-start gains and losses and exact outcome changes. Success in retaining clean means no previously passing start becomes a failure. Keep this distinct from exact trajectory preservation.
* Score 1101–1120 as an additional check with no selection. These are simulated starts in the same distribution. They do not take the place of the reserved M5 evaluation.
* In the primary arm compare the original clean weights with and without an application-time forecast, forecast using nominal physics, phase advance alone, no compensation and muted feedback. Stress with a three-tick force pulse at each lag. Delay is a command FIFO initialized to zeros. It does not change the reference or the command speed.
* Treat design pilots, per-seed training replicates, the MJX rerun and repeated reset measures separately. Retain any failures and both directions of paired changes. No GPU claim follows from the CPU study.

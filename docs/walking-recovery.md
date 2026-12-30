# M5 · Can a walking policy absorb a sideways push?

[Walking study](walking.md) · [Response protocol](../src/stridecheck/walking/recovery.py) · [Gait screen](gait.md) · [Earlier hand-load study](recovery.md)

The physical question is whether an external push changes the outcome **from the same walk**. Every actor drives its own first half of the straight, five-second M2 task. The teacher and students may arrive in different states. Compare each actor with its own unforced continuation first. Keep the earlier general-command study separate. That experiment used a vertical hand load and included prepared stances.

## Three continuations

Each reset is repeated under 0, 20 and 40 ms physical motor delay. For each actor, reset and delay, replay the first 125 control ticks (2.5 s) from scratch with fresh action history. Starting at decision 125, after choosing the command, assign a world-frame lateral pelvis force.

| Branch | Force | Planned duration |
|---|---:|---|
| Sham | 0 N | No load |
| Transient | +45 N along y | Three ticks (60 ms), then release |
| Sustained | +45 N along y | Remaining 125 ticks or until termination |

The force acts over all ten physics steps per control tick. The simulator receives the intervention after the actor chooses its command. We restore the original parameters before the next observation. The actor sees the resulting motion and receives no experimental assignment. We record the force from the simulator, check the other horizontal component is zero, and integrate the measured force over 20 ms control intervals. A complete transient delivers 2.7 N·s. A fall can shorten any dose.

The prefix fingerprint covers issued commands, delivered actions, measured forces, pose and velocity. These histories determine the queued commands and public observations for each reset. The simulator's applied action is checked against the issued history every tick. All three branches must have identical prefixes and first intervention commands. The loaded branches must agree through the initial three response ticks or an earlier fall. Each sham trace uses the same byte convention as M2. These checks allow exact comparison without requiring a controller to expose its internal memory.

## Which starts count?

**All assigned starts** contribute to the gait and survival totals. Keep every early fall. Exposure requires at least one nonzero force measurement. Recovery has a narrower question and uses the pre-force state only.

A prefix qualifies if it reaches the decision at tick 125, has at least two sustained support switches, covers at least 0.625 m forward, touches the floor on at least 90% of ticks and has mean slip at most 0.15 m/s on contacts. It must also be in the tracking band at onset. Each band check uses the **last 25 ticks**, with planar velocity RMSE at most 0.30 m/s and minimum upright cosine at least 0.90. The rolling window deliberately includes recent pre-force observations early in the response. Its smoothing can delay detection. The full five-second gait screen uses a different window, so a passing gait can miss the pre-force band.

Every branch uses the same response clock. Allow three initial ticks and then 50 ticks (one second) to complete a dwell of ten consecutive in-band observations. Count a sustained response under continuing force. A sham may leave and re-enter the band through natural motion.

| Status | Interpretation |
|---|---|
| `not_reached` | Fell by the transition into tick 125. |
| `outside_before` | Reached the decision but missed a prefix criterion. |
| `partial` | Eligible but fell before completing three response ticks. |
| `maintained` | Stayed in band through the initial interval and first complete dwell. |
| `recovered` | Lost the band, then completed the dwell by the deadline. |
| `unrecovered` | Completed the initial interval but missed the dwell deadline or fell first. |

`return_ticks` ends at dwell completion and counts from the end of the common three-tick interval. Read `survived` (no fall in 250 ticks), `walking` (the complete M2 gait screen) and `final_band` (survival and the final ten observations in band) separately. A fall on tick 250 fails survival.

## Reading the evidence

In each row, `precheck` gives the onset measurements, or null if the actor fell too early. Each tick of `telemetry` contains contact mask, slip speed or null, forward position, planar tracking error, upright cosine, pelvis height and measured lateral force. Positions use metres, speeds use m/s and force uses newtons. The recount validates the delivered profile and termination and recomputes the endpoints. Replaying the actor is required to verify the raw state and command fingerprints independently.

Within each actor, physical delay and treatment, `starts`, `exposed`, `survived` and `walking` count assignments. `lost_walks` and `gained_walks` count **eligible** starts that change gait decision relative to sham. The paired mean step difference subtracts sham duration from treated duration on those eligible starts. Zero eligible starts yields a null duration contrast. The 250-tick cap can censor large differences in stability.

### Local seed-0 walking teacher

Across starts 51001–51004 and all three lags, the teacher walked in 12/12 shams and 12/12 transient branches. It fell in 12/12 sustained branches. All 24 assigned loads began. Only reset 51004 at 20 and 40 ms passed the onset screen. The other ten missed the recent RMSE threshold, ranging from 0.30034 to 0.31087 m/s. Both eligible shams lost and regained the band, as did the transient and sustained branches. The two sustained branches subsequently fell.

The response counts involve one eligible reset repeated under two lags. They support reporting the within-start outcomes. They cannot establish population recovery rates or identify an effect on recovery from the return count alone. Repeat at other gait phases, lateral directions and amplitudes on fresh starts before generalizing. Preserve this onset and these thresholds for direct replication.

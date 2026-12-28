# Request-clock session

One `MASTER_REQUEST_TELEMETRY` JSONL file per scheduler arm, 30 requests each,
from the loopback session (three actors, `NaiveFormulaSerialized` for
C2/RR/OH/PPO and `FusedNaiveFormulaSerialized` for FR). Each line is one
completed request measured on the master's monotonic clock: the interval from
the request's first sensory message to its final result, in milliseconds.

The master monotonic clock and the user client wall clock are separate
instruments and are never subtracted across one interval: the master clock has
microsecond resolution with no cross-host epoch meaning, while the client log
is wall time quantised to 1 ms by its formatter.

## Condition C, re-run

`C.jsonl` and `C-phase.json` record the telemetry-off standard control re-run
with the request clock enabled: thirty of thirty requests reached the client
(user median 17.0 ms) and the master's clock recorded all thirty (median
13.8 ms).

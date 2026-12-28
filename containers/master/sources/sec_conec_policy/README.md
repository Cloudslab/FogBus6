# FogBus6 Scheduler Plugin Guide — Your First Policy in 3 Steps

`sec_conec_policy` (module name retained from the SecConEC/ReinFog lineage) is
the **only** package a researcher needs to touch to add a new scheduling or
scaling policy in FogBus6. Scheduling assigns user DAG tasks to Edge, Fog, and
Cloud hosts (`Actor`s) and returns a `Decision`.

## Step 1 — copy the example

```bash
cp sec_conec_policy/policies/least_loaded.py sec_conec_policy/policies/my_policy.py
```

## Step 2 — implement `_schedule`

Edit `my_policy.py`. You implement **one method**:

```python
from sec_conec_policy.base import Decision, SchedulerPolicy
from sec_conec_policy.registry import register_scheduler


@register_scheduler("my_policy")
class MyPolicy(SchedulerPolicy):
    def _schedule(self, *args, **kwargs) -> Decision:
        user = kwargs["user"]  # the requesting user
        allActors = kwargs["allActors"]  # eligible hosts: list[Actor]
        tasks = user.application.taskNameList

        indexToHostID = {str(i): allActors[i].hostID for i in range(len(tasks))}
        return Decision(
            user=user,
            indexSequence=[str(i) for i in range(len(tasks))],
            indexToHostID=indexToHostID,
            schedulingTime=0.0,
        )

    def getBestMaster(self, *args, **kwargs):
        return None

    def prepareScaler(self, *args, **kwargs):
        return None
```

Key contract facts (verified against `scheduler/base.py`):

- `_schedule(*args, **kwargs) -> Decision` is the only abstract scheduling hook.
- Tasks come from `kwargs["user"].application.taskNameList`.
- Hosts come from `kwargs["allActors"]` — a `list[Actor]`; there is no
  `HostProfile` type.
- `Decision.indexToHostID` maps **`{task-position index: hostID}`**.
- The base class implements `schedule(...)` — the framework method that filters
  actors, calls your `_schedule`, pushes the `Decision` to a queue, and notifies
  the user. Don't override it.

## Step 3 — enable it

```
MASTER_SCHEDULER_NAME=my_policy   # or: --schedulerName my_policy
```

The registry auto-discovers `sec_conec_policy/policies/<name>.py`, so the file
you dropped in is found by name. No other code change.

## Scaling policies

`ScalerPolicy.scale(self, *args, **kwargs) -> Component` returns a picked
`Actor`. The scaling path in `scheduler/base.py` is currently gated behind a
commented block (`# TODO: Uncomment this`) — the interface exists; enabling
the path is a separate, deliberate change.

## Built-ins

`Random`, `RoundRobin`, `HEFT` (calibrated list heuristic), `OHNSGA` (with
domain-masked `OHNSGA-Masked` under Stage 1 residency/security masks), `NSGA2`,
`NSGA3` (in-house `numpy`-only evolutionary engine; no `pymoo` dependency),
`FixedHost`, and `ForcedPlacement` are registered in `builtin.py`. Online DRL
policies (`PPO`, digital-twin pre-trained `PPO-Warm`, `A2C`, `A3C`, `DQN`,
`IMPALA`, `APPO`, and generic `DRL`) live in
`sec_conec_policy/policies/online_drl.py`. `OHNSGA` is the default when no CLI
flag or environment variable overrides it.

# FogBus6 — Researcher Guide

FogBus6 is a lightweight **Python** container-orchestration framework for
Edge, Fog, and Cloud task placement with pre-dispatch admission control and
security shielding, consolidating the FogBus2, ReinFog, SecConEC, and Darpan
lineage. It schedules user DAG tasks onto distributed hosts via Docker or local
executors. This guide is written for researchers who want to **understand the
runtime plugin contract and plug in their own scheduling or scaling policies**
— no deep framework plumbing required.

> The scheduler plugin package retains its `sec_conec_policy` import name
> (inside the master container) for backward compatibility. Everything else is
> plumbing you can ignore when implementing a new placement policy.

---

## 1. The big picture

```
 User ──task request──▶ Master ──Decision (task→host)──▶ Actor (runs the task)
                         │  ▲
                         ▼  │
                      (writes SystemPerformance to the DB via RemoteLogger)
```

| Role | What it does |
|---|---|
| **master** | The orchestrator. Runs fast-plane admission (`PramanaGate`, `TwinShield`, and live dispatch revalidation in `fogbus6_core/`), invokes the **scheduler** policy, dispatches tasks to **actors** in fused or distributed mode, and records telemetry. |
| **user** | Submits composite DAG application requests (one-shot or persistent multiplexed sessions). |
| **actor** | An Edge/Fog/Cloud worker that verifies launch tokens and runs fused or per-task `taskExecutor` containers on a host. |
| **taskExecutor** | The unit that executes fused DAG waves or individual task computations. |
| **remoteLogger** | Periodically measures and logs system performance to the in-memory or MariaDB backend. |
| **SIEM** | Streams host threat telemetry, signature status, and quarantine alerts consumed by Stage 1 `TwinShield` and live dispatch/launch revalidation. |

Every component is a separate container; they talk over TCP messages.
The master keeps a **registry** of live actors, masters, and users.

## 2. Where the code lives

- **Shared library** — `shared/sources/utils/` is the single canonical copy of
  the common code (types, config, connection, resources, …). The five component
  containers mount it via symlinks, so a fix there applies everywhere.
- **Per-component code** — `containers/<component>/sources/` holds that
  component's own logic (e.g. `containers/master/sources/utils/master/scheduler/`).
- **Researcher touchpoint** — `containers/master/sources/sec_conec_policy/`.

## 3. The scheduling contract (the important part)

A *scheduling policy* answers one question: **which host runs which task?**

When a user requests tasks, the master:

1. finds the eligible hosts (`kwargs["allActors"]`, a list of `Actor`s),
2. asks your policy to produce a **`Decision`**,
3. sends each task to its chosen host.

The only method you implement is:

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

### Contract facts (verified against `scheduler/base.py`)

- `_schedule(*args, **kwargs) -> Decision` is the **only** abstract hook.
- Tasks come from `kwargs["user"].application.taskNameList`.
- Hosts come from `kwargs["allActors"]` — there is **no `HostProfile` type**;
  a host is an `Actor` with `.hostID` and `.actorResources`.
- `Decision.indexToHostID` maps **`{task-position index: hostID}`**.
- The base class already implements `schedule(...)` — the framework method that
  filters actors, calls your `_schedule`, queues the `Decision`, and notifies
  the user. **Do not override it.**
- `getBestMaster` / `prepareScaler` are only exercised when the optional
  "forward to a sub-master when busy" path is enabled; stub them with
  `return None`.

## 4. Add your own scheduler in 3 steps

**Step 1 — copy the example**

```bash
cd containers/master/sources
cp sec_conec_policy/policies/least_loaded.py \
   sec_conec_policy/policies/my_policy.py
```

**Step 2 — implement `_schedule`** (edit `my_policy.py`; the decorator
`@register_scheduler("my_policy")` must match the file name).

**Step 3 — enable it.** Either

```bash
MASTER_SCHEDULER_NAME=my_policy     # in the master's .env
```

or pass `--schedulerName my_policy` to `master.py`. The registry
auto-discovers `sec_conec_policy/policies/my_policy.py` — no other code change.

Precedence: explicit `--schedulerName` **>** `MASTER_SCHEDULER_NAME` **>**
default `OHNSGA`.

> Why it works without touching spawn paths: every way a master is started
> (directly, via the demo/experiment scripts, or initiated by an actor) ends in
> `master.py`, which applies that precedence. So config-only selection works
> everywhere.

## 5. Scaling policies

A scaling policy answers **"should the framework grow/shrink the actor pool?"**
The interface exists:

```python
from sec_conec_policy.base import ScalerPolicy


class MyScaler(ScalerPolicy):
    def scale(self, *args, **kwargs):  # -> a picked Actor (or None)
        ...
```

Note: the scaling path in `scheduler/base.py` is currently gated behind a
commented block (`# TODO: Uncomment this`). The interface is ready; enabling
the path is a deliberate, separate change.

## 6. Built-in policies

Registered in `sec_conec_policy/builtin.py` and `sec_conec_policy/policies/`:

| Name | Type | Notes |
|---|---|---|
| `Random` | scheduler | assign tasks to random actors (light) |
| `RoundRobin` | scheduler | round-robin across actors (light) |
| `HEFT` | scheduler | calibrated Heterogeneous Earliest Finish Time list heuristic |
| `OHNSGA` | scheduler | default; in-house numpy-only NSGA engine (with domain-masked `OHNSGA-Masked` under Stage 1 residency/security masks) |
| `NSGA2` / `NSGA3` | scheduler | in-house numpy-only NSGA engine |
| `PPO` / `DRL` | scheduler | online DRL policies (`PPO` + digital-twin pre-trained `PPO-Warm`, `A2C`, `A3C`, `DQN`, `IMPALA`, `APPO` in `online_drl.py`) |
| `FixedHost` / `ForcedPlacement` | scheduler | deterministic pinning policies used by single-host and paired benchmark harnesses |
| `least_loaded` | scheduler | example custom policy (the template to copy) |

The NSGA family lives in `utils/master/scheduler/policies/nsga/native/` — a
self-contained, numpy-only engine (population management, crossover/mutation,
survival selection, termination) that replaced the former pymoo dependency. No
external solver is required; the engine is deterministic when seeded.

## 7. Config / env keys

Configuration is dotenv (`.env`) per component. Relevant master keys:

| Key | Default | Purpose |
|---|---|---|
| `MASTER_SCHEDULER_NAME` | *(unset)* | select the scheduler by registry name |
| `MASTER_POPULATION_SIZE` | `200` | GA population (OHNSGA/NSGA*) |
| `MASTER_GENERATION_NUM` | `100` | GA generations |
| `MASTER_PORT_RANGE` | required | port range e.g. `1000-2000` |

Other components use `ACTOR_PORT_RANGE`, `USER_PORT_RANGE`, etc., plus the
database keys (`USER`, `HOST`, `PORT`, `PASSWORD`) used for MariaDB, and VPN
keys (`WG_*`). The demo and test suite use `--databaseType Memory`, which needs
no database server at all.
See `docs/Configs.md` and `docs/Messages.md` for the full protocol.

## 8. Run it

- **Local (no container, no database) — the supported quick start**:
  `scripts/run_demo.sh` boots master + actor(s) + user + remoteLogger as local
  processes on the in-memory database (`--databaseType Memory`), no Docker or
  MariaDB needed. See the README Quick Start.
- **Containers** (production-style): each component has a `docker-compose.yml`
  (images `cloudslab/fogbus2-*:1.0`); `docker compose up` per component, or
  `demo/demo.py --buildAll` to build the images.
- **Component directly (no container)**: `containers/<m>/run-<m>.sh` runs the
  component from its sources.
- **No-MariaDB demo (in-memory DB)**: pass `--databaseType Memory` to master
  (and optionally remoteLogger) to run without a database server. The app DB is
  seeded with two pure `NaiveFormula` applications; the logger DB is in-memory.
  Master still needs a key/cert (the Registry's Singer/Verifier) — generate with
  `openssl req -new -x509 -days 365 -nodes -out server.crt -keyout server.key
  -subj "/CN=demo"` and pass `--certFile server.crt --keyFile server.key`, and a
  non-empty `--remoteLoggerIP` so discovery is skipped.

## 9. Verification you can rely on

- `./scripts/reproduce_paper.sh --quick` — full offline suite: unit tests,
  in-process four-mechanism benchmark, committed-envelope verification, and
  figure regeneration.
- `bash scripts/sync_utils.sh` — confirms the shared-library symlinks are
  intact (run after touching `shared/sources/utils/`).
- `uv run pytest -q tests experiments/tests` — unit and integration tests
  (contracts, admission gate, shield, precommit security, registry, policies).

## 10. Further reading

- `containers/master/sources/sec_conec_policy/README.md` — the policy package
  quick-start (kept with the code).
- `examples/my_first_scheduler.py` — a complete ~20-line policy.
- `docs/ONLINE_DRL_SCHEDULING.md` and `docs/DIGITAL_TWIN_DRL.md` — online DRL
  and digital-twin rollout augmentation.
- `docs/Messages.md` — the TCP message protocol.
- `docs/Configs.md` — full configuration reference.
- `REPRODUCIBILITY.md` — hardware tiers, paper-to-artifact mapping, and
  evaluated DAG specifications.

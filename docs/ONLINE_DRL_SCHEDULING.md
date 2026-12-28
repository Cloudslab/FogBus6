# FogBus6 Real-System Online DRL Scheduling

This guide documents **online, self-improving DRL scheduling** in FogBus6
(building on the ReinFog and SecConEC Master policy modules, which retain their
`sec_conec_drl` and `sec_conec_policy` package names for compatibility). It
does not require a pre-trained model, a separate training script, Gym, or
Gymnasium, and also supports digital-twin pre-trained checkpoints (`PPO-Warm`).

When the Master starts with a DRL scheduler, the policy network is created
immediately. It makes the first real placement using the learned policy plus a
safe, decaying heuristic bias. Every real application result is correlated
with its placement, converted into a reward, queued to a background learner,
and used to publish a newer policy for subsequent scheduling events.

## Runtime loop

```text
User registration / new placement
        |
        v
Master reads the real DAG and current Actor state
        |
        v
Online DRL policy selects one Actor for each Task
        |
        v
FogBus6 placement dispatches TaskExecutors (after TwinShield + live revalidation when enabled)
        |
        v
User request receives a request_id + placement episode_id
        |
        v
TaskExecutors report actual processing, CPU and memory metrics
        |
        v
Final result returns to Master
        |
        v
Master computes reward from actual runtime measurements
        |
        v
Background learner updates the model
        |
        v
New policy version is atomically published and checkpointed
```

The scheduling thread does not perform backpropagation. Inference and learning
use separate model instances so a learner update does not block normal Master
message handling.

When the Digital Twin is enabled, each complete real trajectory first calibrates
an in-memory Twin. The current policy can then generate confidence-weighted
virtual trajectories in the background before the learner update. See
[Digital Twin-Accelerated Online DRL](DIGITAL_TWIN_DRL.md).

## Supported scheduler names

- `PPO`
- `A2C`
- `A3C`
- `DQN`
- `IMPALA`
- `APPO`
- `DRL` (generic entry; algorithm comes from `MASTER_DRL_ALGORITHM`)

All algorithms can start without a checkpoint. If a checkpoint exists and
auto-resume is enabled, the Master continues learning from the saved policy,
optimizer and update counters.

## Install

From the repository root:

```bash
uv sync --extra drl --dev
```

Or with pip:

```bash
python -m pip install -r containers/master/sources/requirements.txt
python -m pip install -r containers/master/sources/requirements-drl.txt
```

PyTorch is only needed by the Master. TaskExecutor already depends on `psutil`,
which is used to report real process and host resource measurements.

## Run directly — no training command and no checkpoint required

PPO example:

```bash
scripts/run_demo.sh \
  --scheduler PPO \
  --actors 2 \
  --application NaiveFormulaSerialized
```

APPO example:

```bash
scripts/run_demo.sh \
  --scheduler APPO \
  --actors 4 \
  --application NaiveFormulaSerialized
```

IMPALA example:

```bash
scripts/run_demo.sh \
  --scheduler IMPALA \
  --actors 4 \
  --application NaiveFormulaSerialized
```

The first scheduling decision is made immediately. As real results arrive,
training updates appear in the Master log:

```text
Online DRL feedback episode=... response=...ms reward=...
Online DRL PPO update=1 policy=1 episodes=... reward=...
```

## Generic DRL scheduler

Use `DRL` when the scheduler name should stay constant while the algorithm is
selected by configuration:

```dotenv
MASTER_SCHEDULER_NAME=DRL
MASTER_DRL_ALGORITHM=PPO
```

Then run:

```bash
scripts/run_demo.sh --scheduler DRL --actors 2 \
  --application NaiveFormulaSerialized
```

## Cold start behavior

A random neural network is unsafe as the only policy for the first real
request. Therefore the implementation combines two scores from episode zero:

1. the trainable neural-policy logits;
2. a constraint-aware heuristic score based on current resource pressure,
   parent-task locality, measured latency and processing estimates.

The neural policy is active and trained from the first trajectory. The
heuristic weight decays automatically as real feedback accumulates.

```dotenv
MASTER_DRL_HEURISTIC_START_WEIGHT=4.0
MASTER_DRL_HEURISTIC_END_WEIGHT=0.15
MASTER_DRL_HEURISTIC_DECAY_EPISODES=250
```

Setting both weights to `0` gives a pure randomly initialized learned policy.
That mode is valid for experiments but is not the safe default.

## Real measurements used for learning

Every request carries internal DRL correlation metadata through the FogBus6
data path. Each TaskExecutor reports:

- actual task processing wall time;
- process CPU time and process CPU utilization;
- process resident memory;
- host CPU and memory utilization;
- input and output payload sizes;
- Actor host ID, task name, executor ID and timestamps.

When the final result arrives, the Master calculates:

- end-to-end response time;
- total processing time;
- DAG critical-path processing time;
- estimated network/queue wait (`response - critical processing`);
- actual processing-load imbalance across Actors;
- overload ratio;
- success or failure.

The default reward is:

```text
success bonus
- response-time cost
- processing-time cost
- network/queue cost
- load-imbalance penalty
- overload penalty
- failure penalty
```

Time costs are log-scaled and the final reward is clipped. On the slow
specification plane, `fogbus6_core/pramana/certificate.py` audits these
physical and shaping weights under cluster-size-invariant eligible-host load
imbalance (`iota_elig`) to ensure shaping does not invert physical makespan
rankings (`kappa <= 1`, `rho >= 0.90`, `Regret_1 < MDD`). Every weight is
configurable:

```dotenv
MASTER_DRL_REWARD_RESPONSE_WEIGHT=1.0
MASTER_DRL_REWARD_PROCESSING_WEIGHT=0.15
MASTER_DRL_REWARD_NETWORK_WEIGHT=0.20
MASTER_DRL_REWARD_IMBALANCE_WEIGHT=0.25
MASTER_DRL_REWARD_OVERLOAD_WEIGHT=0.50
MASTER_DRL_REWARD_SUCCESS_BONUS=1.0
MASTER_DRL_REWARD_FAILURE_PENALTY=5.0
MASTER_DRL_REWARD_TIME_SCALE_MS=1000.0
MASTER_DRL_REWARD_CLIP=10.0
```

## Continuous learning configuration

The important defaults are:

```dotenv
MASTER_DRL_AUTO_RESUME=true
MASTER_DRL_DETERMINISTIC=false
MASTER_DRL_LEARN_EVERY_RESULT=true
MASTER_DRL_FEEDBACK_SAMPLES_PER_PLACEMENT=1
MASTER_DRL_METRIC_GRACE_SECONDS=1.0
MASTER_DRL_MAX_FEEDBACK_UPDATES_PER_PLACEMENT=0
MASTER_DRL_CHECKPOINT_INTERVAL_UPDATES=1
```

`MASTER_DRL_METRIC_GRACE_SECONDS` is a non-blocking collection window: the final
result is forwarded to the User immediately, while the learner briefly waits for
late TaskExecutor metrics arriving on other connections.

`MASTER_DRL_MAX_FEEDBACK_UPDATES_PER_PLACEMENT=0` means unlimited updates for an
active placement. A long-running User that sends repeated inputs therefore
keeps producing new real rewards and training updates.

PPO, APPO and IMPALA normally batch several completed trajectories, but the
learner does not wait indefinitely:

```dotenv
MASTER_DRL_BATCH_EPISODES=4
MASTER_DRL_MAX_BATCH_WAIT_SECONDS=5.0
```

A2C, A3C and DQN update from each completed trajectory by default.

## Persistence and automatic evolution

Default files are algorithm-specific:

```text
output/drl-online/ppo.pt
output/drl-online/experience.jsonl
output/drl-online/training.jsonl
```

For APPO, for example, the default checkpoint is
`output/drl-online/appo.pt`. The checkpoint is optional on first start and is
created automatically. On a later Master restart it is loaded automatically.

Custom paths:

```dotenv
MASTER_DRL_CHECKPOINT=/persistent/models/secconec-ppo.pt
MASTER_DRL_EXPERIENCE_LOG=/persistent/logs/experience.jsonl
MASTER_DRL_METRICS_LOG=/persistent/logs/training.jsonl
```

## Algorithm notes

### PPO

Uses clipped policy updates and GAE over real placement trajectories. It is a
stable default for online experiments.

### A2C

Updates synchronously from each completed real trajectory.

### A3C

Runs multiple background learner workers that consume independently completed
real trajectories. FogBus6 compute nodes remain named `Actor`; DRL-side
workers are learner threads and are not the same concept.

### DQN

Stores real placement transitions in replay memory and uses a target network.
It applies epsilon exploration only to valid actions.

### IMPALA

Accepts asynchronously produced behavior-policy trajectories and applies
V-trace correction for policy lag.

### APPO

Accepts asynchronously produced trajectories, rejects excessive policy lag,
and applies PPO-style clipped updates.

## Action constraints

The action is the FogBus6 Actor selected for the current Task. Actions are
masked before sampling (including Stage 1 `TwinShield` security/residency and
Stage 2 normalized load masks on distributed requests). In container mode, an
Actor that cannot run the task's image is invalid. Resource pressure is
included in both observations and the safe cold-start score.

The policy network scores Actors independently, so the number of currently
registered Actors can vary without retraining a fixed-size output layer.

## Important placement lifecycle detail

FogBus6 creates or reuses TaskExecutors when a User placement runs. Updating
the policy does not silently migrate an already-running TaskExecutor graph. The
new policy is used for the next placement event: a new User/application
registration, a persistent-session request, or a future explicit
rescheduling/migration event.

For a long-running existing placement, every result still trains the model;
the resulting policy improvement affects subsequent placements. Automatic live
migration is a separate orchestration feature and is not falsely simulated by
this implementation.

## Docker

Build the Master with DRL dependencies:

```bash
SECCONEC_DRL=1 \
  docker compose -f containers/master/docker-compose.yml build
```

Then start normally with one of the scheduler names and a persistent volume for
`output/drl-online` if learning must survive container recreation.

## Main implementation locations

```text
containers/master/sources/sec_conec_drl/
    algorithms.py       online PPO/A2C/A3C/DQN/IMPALA/APPO updates
    config.py           online learning and reward configuration
    features.py         DAG/Actor observation and action masking
    feedback.py         real request correlation and reward construction
    models.py           variable-Actor policy/value and Q networks
    runtime.py          background learner, policy publication, persistence
    types.py            placement and trajectory structures

containers/master/sources/sec_conec_policy/policies/online_drl.py
    integration with the existing Scheduler and Decision contract
```

The existing `HEFT`, `Random`, `RoundRobin`, and NSGA (`OHNSGA`, `NSGA2`,
`NSGA3`) schedulers remain available alongside the DRL family.

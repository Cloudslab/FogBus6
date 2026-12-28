"""GA-DRL: the external learned DAG placement policy.

A compact reimplementation of

    Z. Liu, L. Huang, Z. Gao, M. Luo, S. Hosseinalipour, H. Dai, "GA-DRL: Graph
    neural network-augmented deep reinforcement learning for DAG task scheduling
    over dynamic vehicular clouds," IEEE TNSM 21(4):4226-4242, 2024.

The published method embeds the DAG with a multi-head graph attention network
that aggregates from both predecessors and successors, then uses a double DQN to
assign ready subtasks to compute nodes.  This implementation keeps that
structure: a dense two-way GAT encoder, a DDQN over (ready task, allowed host)
pairs, a target network and a replay buffer.  The action is the pair, so the
policy chooses both *which* ready task to place next and *where* -- the
published subtask-to-node assignment.

Deliberate deviations, disclosed in every result row
----------------------------------------------------

* **No non-uniform neighbourhood sampling.**  The paper samples neighbours by
  scheduling priority to generalise to unseen topologies.  Our graphs have 4-13
  tasks, so dense attention is exact and cheaper; the sampling is a scalability
  device that changes nothing at this size.
* **Host features are the runtime snapshot, not a vehicular-cloud model.**
  Service rate, queue backlog, tier, cores and capacity come from
  ``NodeState``; there is no mobility, V2V link or churn, because the experiment
  is a static continuum.
* **Reward is ``-log1p(makespan)``, not the paper's completion-time reward.**
  The log keeps the scale comparable across the 3.5 ms micro chain and the
  160 ms medical pipeline; the sign and objective are the same.  No shaping term
  is added, so a difference between arms is a difference in policy.
* **Dense two-way GAT rather than a sparse scatter implementation.**  The same
  two-way attention at this graph size.

The arm is trained on the twin and evaluated on the twin; the driver must say
whether a cell is in-sample or held out.  It never sees the certificate's
candidate set or its makespans.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from external.base import (
    ArmDecision,
    ExternalArmError,
    timed,
    validate_placement,
)
from fogbus6_core.contracts import ControlSpec, TwinSnapshot
from fogbus6_core.pramana import feasible_hosts
from fogbus6_core.twin import (
    DEFAULT_PARAMS,
    ModelParams,
    TaskGraph,
    evaluate_makespan,
)

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GADRLConfig:
    """Small enough to train in a smoke run, faithful enough to be GA-DRL."""

    hidden: int = 24
    heads: int = 4
    layers: int = 2
    gamma: float = 0.95
    learning_rate: float = 1.0e-3
    batch_size: int = 32
    buffer_size: int = 4096
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.985
    target_sync_episodes: int = 10
    max_grad_norm: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.hidden < 4 or self.heads < 1 or self.layers < 1:
            raise ValueError("hidden/heads/layers must be positive")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must lie in [0, 1]")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.batch_size < 2 or self.buffer_size < self.batch_size:
            raise ValueError("batch_size must be >= 2 and <= buffer_size")


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DAGFeatures:
    """The tensors one request's placement episode runs on.

    ``task_x`` [T, Ft], ``host_x`` [H, Fh], ``allowed`` [T, H] bool,
    ``parent_mask`` [T, T] bool (row i: parents of i, no self-loop),
    ``in_adj``/``out_adj`` [T, T] float with self-loops for the GAT.
    """

    task_names: tuple[str, ...]
    host_ids: tuple[str, ...]
    task_x: torch.Tensor
    host_x: torch.Tensor
    allowed: torch.Tensor
    parent_mask: torch.Tensor
    in_adj: torch.Tensor
    out_adj: torch.Tensor
    host_rates: tuple[float, ...]
    task_compute: tuple[float, ...]

    def __post_init__(self) -> None:
        tasks, hosts = len(self.task_names), len(self.host_ids)
        if self.task_x.shape[0] != tasks:
            raise ExternalArmError("task_x and task_names disagree")
        if self.host_x.shape[0] != hosts:
            raise ExternalArmError("host_x and host_ids disagree")
        if tuple(self.allowed.shape) != (tasks, hosts):
            raise ExternalArmError("allowed must be [T, H]")
        if tuple(self.parent_mask.shape) != (tasks, tasks):
            raise ExternalArmError("parent_mask must be [T, T]")


def _normalise_columns(matrix: torch.Tensor) -> torch.Tensor:
    """Standardise each column; a constant column becomes zero, not NaN."""
    mean = matrix.mean(dim=0, keepdim=True)
    std = matrix.std(dim=0, keepdim=True, unbiased=False)
    std = torch.where(std > 1.0e-8, std, torch.ones_like(std))
    return (matrix - mean) / std


def build_features(
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    spec: ControlSpec,
    *,
    task_classes: Mapping[str, str] | None = None,
) -> DAGFeatures:
    """Encode the DAG and the candidate hosts for the policy.

    Task features are structural (compute, depth, degree, payload); host
    features are the snapshot's advertised state.  Neither includes the
    certificate's Delta, its candidate makespans or a security risk score -- a
    policy must not be handed the answer.
    """
    feasibility = feasible_hosts(
        graph, snapshot, spec, task_classes=task_classes
    )
    tasks = graph.task_names
    hosts = tuple(snapshot.state.host_ids)
    index_of = {host: index for index, host in enumerate(hosts)}
    max_depth = max(graph.depth(task) for task in tasks)
    payload_in = {task: 0.0 for task in tasks}
    payload_out = {task: 0.0 for task in tasks}
    for edge in graph.edges:
        payload_out[edge.src] += float(edge.bytes_uv)
        payload_in[edge.dst] += float(edge.bytes_uv)
    task_rows = [
        [
            math.log1p(float(graph.compute_ms[task])),
            graph.depth(task) / max(1, max_depth),
            float(len(graph.parents(task))),
            float(len(graph.children(task))),
            math.log1p(payload_in[task]),
            math.log1p(payload_out[task]),
            1.0 if not graph.parents(task) else 0.0,
            1.0 if not graph.children(task) else 0.0,
        ]
        for task in tasks
    ]
    task_x = _normalise_columns(torch.tensor(task_rows, dtype=torch.float32))

    parent_mask = torch.zeros((len(tasks), len(tasks)), dtype=torch.bool)
    child_mask = torch.zeros_like(parent_mask)
    position = {task: index for index, task in enumerate(tasks)}
    for edge in graph.edges:
        src, dst = position[edge.src], position[edge.dst]
        child_mask[src, dst] = True
        parent_mask[dst, src] = True
    eye = torch.eye(len(tasks), dtype=torch.float32)
    in_adj = parent_mask.float() + eye
    out_adj = child_mask.float() + eye

    host_rows = []
    for host in hosts:
        node = snapshot.state.node(host)
        capacity = node.capacity_ms
        capacity_feature = (
            0.0 if not math.isfinite(capacity) else math.log1p(float(capacity))
        )
        host_rows.append(
            [
                math.log(float(node.service_rate)),
                math.log1p(float(node.queue_backlog_ms)),
                float(node.cpu_cores) / 4.0,
                capacity_feature,
                1.0 if node.tier == "edge" else 0.0,
                1.0 if node.tier == "fog" else 0.0,
                1.0 if node.tier == "cloud" else 0.0,
            ]
        )
    host_x = torch.tensor(host_rows, dtype=torch.float32)
    host_x = torch.cat(
        [_normalise_columns(host_x[:, :4]), host_x[:, 4:]], dim=1
    )
    allowed = torch.zeros((len(tasks), len(hosts)), dtype=torch.bool)
    for task in tasks:
        for host in feasibility.hosts_by_task[task]:
            allowed[position[task], index_of[host]] = True
    return DAGFeatures(
        task_names=tasks,
        host_ids=hosts,
        task_x=task_x,
        host_x=host_x,
        allowed=allowed,
        parent_mask=parent_mask,
        in_adj=in_adj,
        out_adj=out_adj,
        host_rates=tuple(
            float(snapshot.state.node(host).service_rate) for host in hosts
        ),
        task_compute=tuple(float(graph.compute_ms[task]) for task in tasks),
    )


# ---------------------------------------------------------------------------
# network
# ---------------------------------------------------------------------------


class _TwoWayGATLayer(nn.Module):
    """Dense multi-head attention from parents and from children, separately."""

    def __init__(self, in_dim: int, hidden: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.hidden = hidden
        self.w_self = nn.Linear(in_dim, hidden * heads)
        self.w_in = nn.Linear(in_dim, hidden * heads)
        self.w_out = nn.Linear(in_dim, hidden * heads)
        self.a_in = nn.Parameter(torch.empty(heads, 2 * hidden))
        self.a_out = nn.Parameter(torch.empty(heads, 2 * hidden))
        nn.init.xavier_uniform_(self.a_in)
        nn.init.xavier_uniform_(self.a_out)
        self.norm = nn.LayerNorm(hidden * heads)

    def _attend(
        self,
        values: torch.Tensor,
        adjacency: torch.Tensor,
        attention: torch.Tensor,
    ) -> torch.Tensor:
        """One direction: values [T,H,D], adjacency [T,T], attention [H,2D]."""
        count, heads, hidden = values.shape
        scores = torch.einsum("jhd,hd->jh", values, attention[:, :hidden])
        scores = scores.unsqueeze(1) + torch.einsum(
            "ihd,hd->ih", values, attention[:, hidden:]
        ).unsqueeze(0)
        # scores[j, i, h]: j is the neighbour of i; adjacency[i, j] gates it.
        mask = adjacency.transpose(0, 1).unsqueeze(-1) > 0.0
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=0)
        weights = torch.where(mask, weights, torch.zeros_like(weights))
        return torch.einsum("jih,jhd->ihd", weights, values)

    def forward(
        self, x: torch.Tensor, in_adj: torch.Tensor, out_adj: torch.Tensor
    ) -> torch.Tensor:
        count = x.shape[0]
        heads, hidden = self.heads, self.hidden
        value_in = self.w_in(x).view(count, heads, hidden)
        value_out = self.w_out(x).view(count, heads, hidden)
        aggregated_in = self._attend(value_in, in_adj, self.a_in)
        aggregated_out = self._attend(value_out, out_adj, self.a_out)
        update = (
            self.w_self(x).view(count, heads, hidden)
            + aggregated_in
            + aggregated_out
        )
        return self.norm(update.reshape(count, heads * hidden))


class _GATEncoder(nn.Module):
    def __init__(self, in_dim: int, config: GADRLConfig) -> None:
        super().__init__()
        layers = []
        current = in_dim
        for _ in range(config.layers):
            layers.append(_TwoWayGATLayer(current, config.hidden, config.heads))
            current = config.hidden * config.heads
        self.layers = nn.ModuleList(layers)
        self.out_dim = current

    def forward(
        self, task_x: torch.Tensor, in_adj: torch.Tensor, out_adj: torch.Tensor
    ) -> torch.Tensor:
        hidden = task_x
        for layer in self.layers:
            hidden = torch.relu(layer(hidden, in_adj, out_adj))
        return hidden


class _QNetwork(nn.Module):
    def __init__(self, task_dim: int, host_dim: int, context_dim: int) -> None:
        super().__init__()
        self.task_proj = nn.Linear(task_dim, 24)
        self.host_proj = nn.Linear(host_dim, 12)
        self.context_proj = nn.Linear(context_dim, 8)
        self.value = nn.Sequential(
            nn.Linear(24 + 12 + 8, 48),
            nn.ReLU(),
            nn.Linear(48, 1),
        )

    def forward(
        self,
        task_emb: torch.Tensor,
        host_x: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        count, hosts = context.shape[0], context.shape[1]
        task_grid = self.task_proj(task_emb).unsqueeze(1).expand(count, hosts, -1)
        host_grid = self.host_proj(host_x).unsqueeze(0).expand(count, hosts, -1)
        context_grid = self.context_proj(context)
        return self.value(
            torch.cat([task_grid, host_grid, context_grid], dim=-1)
        ).squeeze(-1)


# ---------------------------------------------------------------------------
# agent
# ---------------------------------------------------------------------------


@dataclass
class _Transition:
    features: DAGFeatures
    placed: torch.Tensor
    ready: torch.Tensor
    host_load: torch.Tensor
    action_task: int
    action_host: int
    reward: float
    next_placed: torch.Tensor
    next_ready: torch.Tensor
    next_host_load: torch.Tensor
    done: bool


class GADRLPolicy:
    """A trained (or training) GA-DRL placement policy."""

    name = "GA-DRL"
    _CONTEXT_DIM = 6

    def __init__(
        self,
        config: GADRLConfig | None = None,
        *,
        params: ModelParams = DEFAULT_PARAMS,
    ) -> None:
        self.config = config or GADRLConfig()
        self.params = params
        self.device = torch.device("cpu")
        self.encoder: _GATEncoder | None = None
        self.q_network: _QNetwork | None = None
        self.target_network: _QNetwork | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.buffer: list[_Transition] = []
        self.epsilon = self.config.epsilon_start
        self.episodes_trained = 0
        self.history: list[dict[str, float]] = []
        self._rng = random.Random(self.config.seed)
        self._pending_state: Mapping[str, object] | None = None
        torch.manual_seed(self.config.seed)
        torch.set_num_threads(1)

    # -- network lifecycle -------------------------------------------------

    def _ensure_network(self, features: DAGFeatures) -> None:
        if self.encoder is None:
            self.encoder = _GATEncoder(features.task_x.shape[1], self.config)
            self.q_network = _QNetwork(
                self.encoder.out_dim,
                features.host_x.shape[1],
                self._CONTEXT_DIM,
            )
            self.target_network = _QNetwork(
                self.encoder.out_dim,
                features.host_x.shape[1],
                self._CONTEXT_DIM,
            )
            self.target_network.load_state_dict(self.q_network.state_dict())
            self.target_network.eval()
            self.optimizer = torch.optim.Adam(
                list(self.encoder.parameters())
                + list(self.q_network.parameters()),
                lr=self.config.learning_rate,
            )
        if self._pending_state is not None:
            assert self.encoder is not None and self.q_network is not None
            self.encoder.load_state_dict(self._pending_state["encoder"])  # type: ignore[index]
            self.q_network.load_state_dict(self._pending_state["q_network"])  # type: ignore[index]
            self.target_network.load_state_dict(self.q_network.state_dict())  # type: ignore[union-attr]
            self._pending_state = None

    # -- dynamic state -----------------------------------------------------

    @staticmethod
    def _initial_state(
        features: DAGFeatures,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        count = len(features.task_names)
        placed = torch.zeros(count, dtype=torch.bool)
        ready = (~features.parent_mask).all(dim=1)
        host_load = torch.zeros(len(features.host_ids), dtype=torch.float32)
        return placed, ready, host_load

    @staticmethod
    def _ready_after(
        features: DAGFeatures, placed: torch.Tensor
    ) -> torch.Tensor:
        # Row i is true when every parent of i is placed; ~parent_mask marks a
        # non-parent, so the disjunction lets non-parents pass.
        parents_done = (placed.unsqueeze(0) | ~features.parent_mask).all(dim=1)
        return (~placed) & parents_done

    @classmethod
    def _advance_state(
        cls,
        features: DAGFeatures,
        placed: torch.Tensor,
        host_load: torch.Tensor,
        task_index: int,
        host_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        placed = placed.clone()
        placed[task_index] = True
        host_load = host_load.clone()
        host_load[host_index] = host_load[host_index] + (
            features.task_compute[task_index] / features.host_rates[host_index]
        )
        return placed, cls._ready_after(features, placed), host_load

    @staticmethod
    def _context(
        features: DAGFeatures,
        placed: torch.Tensor,
        ready: torch.Tensor,
        host_load: torch.Tensor,
    ) -> torch.Tensor:
        count = len(features.task_names)
        hosts = len(features.host_ids)
        progress = float(placed.sum().item()) / max(1, count)
        context = torch.zeros((count, hosts, GADRLPolicy._CONTEXT_DIM))
        context[:, :, 0] = ready.float().unsqueeze(1)
        context[:, :, 1] = placed.float().unsqueeze(1)
        context[:, :, 2] = torch.log1p(host_load).unsqueeze(0)
        context[:, :, 3] = 1.0 - progress
        context[:, :, 4] = progress
        context[:, :, 5] = 1.0
        return context

    def _q_values(
        self,
        features: DAGFeatures,
        placed: torch.Tensor,
        ready: torch.Tensor,
        host_load: torch.Tensor,
        *,
        network: str = "online",
    ) -> torch.Tensor:
        self._ensure_network(features)
        assert self.encoder is not None
        task_emb = self.encoder(features.task_x, features.in_adj, features.out_adj)
        context = self._context(features, placed, ready, host_load)
        q_net = self.q_network if network == "online" else self.target_network
        assert q_net is not None
        return q_net(task_emb, features.host_x, context)

    @staticmethod
    def _valid_mask(
        features: DAGFeatures, placed: torch.Tensor, ready: torch.Tensor
    ) -> torch.Tensor:
        return ready.unsqueeze(1) & (~placed).unsqueeze(1) & features.allowed

    # -- acting ------------------------------------------------------------

    def _policy_action(
        self, q_values: torch.Tensor, valid: torch.Tensor, *, epsilon: float
    ) -> tuple[int, int] | None:
        if not bool(valid.any()):
            return None
        if self._rng.random() < epsilon:
            pairs = torch.nonzero(valid, as_tuple=False)
            choice = pairs[self._rng.randrange(pairs.shape[0])]
            return int(choice[0]), int(choice[1])
        masked = q_values.masked_fill(~valid, float("-inf"))
        flat = int(torch.argmax(masked).item())
        return flat // valid.shape[1], flat % valid.shape[1]

    def _episode(
        self,
        graph: TaskGraph,
        snapshot: TwinSnapshot,
        features: DAGFeatures,
        *,
        epsilon: float,
        learn: bool,
    ) -> tuple[dict[str, str], float, list[_Transition]]:
        placed, ready, host_load = self._initial_state(features)
        steps: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]
        ] = []
        while True:
            valid = self._valid_mask(features, placed, ready)
            if not bool(valid.any()):
                break
            q_values = self._q_values(features, placed, ready, host_load)
            action = self._policy_action(q_values, valid, epsilon=epsilon)
            if action is None:
                break
            task_index, host_index = action
            steps.append(
                (
                    placed.clone(),
                    ready.clone(),
                    host_load.clone(),
                    task_index,
                    host_index,
                )
            )
            placed, ready, host_load = self._advance_state(
                features, placed, host_load, task_index, host_index
            )
        placement = {
            features.task_names[task_index]: features.host_ids[host_index]
            for _, _, _, task_index, host_index in steps
        }
        if len(placement) != len(features.task_names):
            raise ExternalArmError(
                "the learned policy placed "
                f"{len(placement)}/{len(features.task_names)} tasks; this is an "
                "arm failure, not a placement to repair"
            )
        report = evaluate_makespan(
            graph, placement, snapshot.state, params=self.params
        )
        reward = -math.log1p(float(report.makespan_ms))
        transitions: list[_Transition] = []
        if learn:
            for index, (
                placed_before,
                ready_before,
                load_before,
                task_index,
                host_index,
            ) in enumerate(steps):
                if index + 1 < len(steps):
                    next_placed, next_ready, next_load = steps[index + 1][:3]
                    done = False
                else:
                    next_placed, next_ready, next_load = placed, ready, host_load
                    done = True
                transitions.append(
                    _Transition(
                        features=features,
                        placed=placed_before,
                        ready=ready_before,
                        host_load=load_before,
                        action_task=task_index,
                        action_host=host_index,
                        reward=float(reward),
                        next_placed=next_placed,
                        next_ready=next_ready,
                        next_host_load=next_load,
                        done=done,
                    )
                )
        return placement, float(report.makespan_ms), transitions

    # -- public API --------------------------------------------------------

    def _warm(self, graph: TaskGraph, snapshot: TwinSnapshot, spec: ControlSpec,
              task_classes: Mapping[str, str] | None) -> None:
        """Build the network and run one forward pass outside the timed path.

        The first torch forward on this CPU host costs ~0.6 s of lazy
        initialisation; charging that to the first request would make the
        decision-time comparison meaningless.  The warm-up is explicitly
        outside the measurement, exactly as the testbed runs warm up each arm
        before timing; per-request feature extraction and inference remain in
        the measured path.
        """
        features = build_features(
            graph, snapshot, spec, task_classes=task_classes
        )
        self._ensure_network(features)
        placed, ready, load = self._initial_state(features)
        self._q_values(features, placed, ready, load)

    def place(
        self,
        graph: TaskGraph,
        snapshot: TwinSnapshot,
        spec: ControlSpec,
        *,
        task_classes: Mapping[str, str] | None = None,
        deadline_ms: float | None = None,
    ) -> ArmDecision:
        if self.encoder is None or self._pending_state is not None:
            self._warm(graph, snapshot, spec, task_classes)

        def _solve() -> dict[str, str]:
            features = build_features(
                graph, snapshot, spec, task_classes=task_classes
            )
            placement, _, _ = self._episode(
                graph, snapshot, features, epsilon=0.0, learn=False
            )
            feasibility = feasible_hosts(
                graph, snapshot, spec, task_classes=task_classes
            )
            return validate_placement(graph, placement, feasibility)

        placement, elapsed = timed(_solve)
        return ArmDecision(
            arm=self.name,
            placement=placement,
            decision_ms=elapsed,
            notes={
                "episodes_trained": self.episodes_trained,
                "epsilon": 0.0,
                "adaptation": (
                    "dense two-way GAT; no non-uniform neighbour sampling; "
                    "snapshot host features; reward=-log1p(makespan)"
                ),
                "deadline_used": deadline_ms is not None,
            },
        )

    def train(
        self,
        workloads: Sequence[
            tuple[
                TaskGraph,
                TwinSnapshot,
                ControlSpec,
                Mapping[str, str] | None,
            ]
        ],
        *,
        episodes: int,
        seed: int | None = None,
    ) -> list[dict[str, float]]:
        """Train on a list of (graph, snapshot, spec, task_classes) requests.

        One episode is one request; the reward is the terminal
        ``-log1p(makespan)``.  A minibatch update runs after each episode,
        which is the cheapest schedule that still learns on graphs this small.
        """
        if not workloads:
            raise ExternalArmError("training needs at least one workload")
        if episodes < 1:
            raise ExternalArmError("episodes must be positive")
        if seed is not None:
            self._rng = random.Random(int(seed))
            torch.manual_seed(int(seed))
        self.history = []
        for episode in range(episodes):
            graph, snapshot, spec, task_classes = workloads[
                episode % len(workloads)
            ]
            features = build_features(
                graph, snapshot, spec, task_classes=task_classes
            )
            _, makespan, transitions = self._episode(
                graph, snapshot, features, epsilon=self.epsilon, learn=True
            )
            self.buffer.extend(transitions)
            if len(self.buffer) > self.config.buffer_size:
                self.buffer = self.buffer[-self.config.buffer_size :]
            loss = self._learn()
            self.episodes_trained += 1
            self.epsilon = max(
                self.config.epsilon_end,
                self.epsilon * self.config.epsilon_decay,
            )
            if (
                self.episodes_trained % self.config.target_sync_episodes == 0
                and self.target_network is not None
                and self.q_network is not None
            ):
                self.target_network.load_state_dict(self.q_network.state_dict())
            self.history.append(
                {
                    "episode": float(episode),
                    "makespan_ms": float(makespan),
                    "loss": float(loss),
                    "epsilon": float(self.epsilon),
                    "buffer": float(len(self.buffer)),
                }
            )
        return self.history

    def _learn(self) -> float:
        if len(self.buffer) < self.config.batch_size:
            return float("nan")
        batch = self._rng.sample(self.buffer, self.config.batch_size)
        assert self.q_network is not None and self.target_network is not None
        assert self.optimizer is not None
        losses = []
        for transition in batch:
            q_values = self._q_values(
                transition.features,
                transition.placed,
                transition.ready,
                transition.host_load,
            )
            q_sa = q_values[transition.action_task, transition.action_host]
            with torch.no_grad():
                next_valid = self._valid_mask(
                    transition.features,
                    transition.next_placed,
                    transition.next_ready,
                )
                if transition.done or not bool(next_valid.any()):
                    target = torch.tensor(
                        transition.reward, dtype=torch.float32
                    )
                else:
                    online_next = self._q_values(
                        transition.features,
                        transition.next_placed,
                        transition.next_ready,
                        transition.next_host_load,
                    )
                    masked_online = online_next.masked_fill(
                        ~next_valid, float("-inf")
                    )
                    best = int(torch.argmax(masked_online).item())
                    best_task = best // next_valid.shape[1]
                    best_host = best % next_valid.shape[1]
                    next_q = self._q_values(
                        transition.features,
                        transition.next_placed,
                        transition.next_ready,
                        transition.next_host_load,
                        network="target",
                    )
                    target = torch.tensor(
                        transition.reward
                        + self.config.gamma
                        * float(next_q[best_task, best_host]),
                        dtype=torch.float32,
                    )
            losses.append(nn.functional.mse_loss(q_sa, target))
        total = torch.stack(losses).mean()
        self.optimizer.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(
            list(self.encoder.parameters())  # type: ignore[union-attr]
            + list(self.q_network.parameters()),
            self.config.max_grad_norm,
        )
        self.optimizer.step()
        return float(total.item())

    def save(self, path: str) -> None:
        if self.encoder is None or self.q_network is None:
            raise ExternalArmError("no network to save; train or place first")
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "q_network": self.q_network.state_dict(),
                "config": self.config,
                "episodes_trained": self.episodes_trained,
                "history": list(self.history),
            },
            path,
        )

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        config = payload.get("config", self.config)
        if not isinstance(config, GADRLConfig):
            raise ExternalArmError("checkpoint does not carry a GADRLConfig")
        self.config = config
        self.episodes_trained = int(payload.get("episodes_trained", 0))
        history = payload.get("history")
        if isinstance(history, list):
            self.history = [dict(row) for row in history if isinstance(row, dict)]
        self._pending_state = payload


__all__ = ["DAGFeatures", "GADRLConfig", "GADRLPolicy", "build_features"]

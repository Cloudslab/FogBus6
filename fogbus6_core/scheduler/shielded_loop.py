"""Mask, then choose: the composition of the shield with an action policy.

Why this module exists
----------------------
The gate and the shield are two different mechanisms with two different jobs, and
composing them as *filters in series* is a design error that the end-to-end
experiment caught. The gate scores counterfactual placements and picks a mode; the
shield defines, per placement step, the set of actors an action may target at all.
If the gate constructs the placement and the shield is then asked to admit it, the
pipeline's final placement belongs to whichever stage ran last, and the two
disagree systematically: on a continuum whose fastest actor is also the one a
capacity rule excludes once it holds a request, every placement the gate prefers
is pruned. That is not a bug in either component. It is what happens when a
*preference* is composed with a *constraint* by ordering rather than by
restriction.

The correct composition is a constrained optimisation, and the contract already
says so. Blueprint Section 3.2 defines ``ActionPolicyPlugin.select_action(digest,
shielded_action_mask)`` to return an index into a mask the shield has already
built, and returning a masked index "is a contract violation the runtime is
expected to reject, not to repair" (that sentence is in
:mod:`fogbus6_core.intelligence.plugin`). This module is the loop that enforces it:

.. code-block:: text

    for each task in topological order:
        mask      = shield.decide(task, partial, demands).admissible
        index     = policy.select_action(digest, mask)
        if index not in mask: raise ShieldViolation
        partial[task] = index's host

Consequences a reader should expect, and which experiment E8 reports:

* The executed placement is admissible at every step **by construction**, so a
  "the shield pruned the pipeline's placement" statistic is identically zero and
  is no longer the interesting measurement. What the shield costs is measured
  against the *unconstrained* optimum instead --- see :func:`constraint_cost`.
* A policy that ignores the mask is a hard error. The loop never re-places a
  violating action, because silently repairing an untrusted proposer is the
  failure mode the architecture exists to prevent.

The fused arm is deliberately not routed through this loop: there is no placement
decision to mask when the whole request executes in one process on one actor, and
applying a capacity constraint to a single-actor placement would reject the fused
arm at every step after the first, since a fused placement is maximal imbalance by
construction. (:func:`capacity_mask_on_fused` measures that rejection rate rather
than asserting it.) The gate restricts the fused target to the security-verified
set and compares its predicted makespan against the best distributed one, so the
fused arm is screened by security and by the objective, not by the load bound.
Section 4.2 of the blueprint places the shield inside the ``TWIN_SHIELDED_DRL``
arm for exactly this reason.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from time import perf_counter
from typing import Any

from ..contracts import ContinuumDigest, ControlSpec, TwinSnapshot
from ..intelligence.plugin import ActionPolicyPlugin
from ..twin import DEFAULT_PARAMS, ModelParams, TaskGraph, TwinBackend
from .twin_shield import ARM_DISTRIBUTED, ARM_FUSED, TwinShield

__all__ = [
    "ConstraintCost",
    "LeastLoadPolicy",
    "ShieldViolation",
    "ShieldedLoop",
    "ShieldedPlacement",
    "StepRecord",
    "capacity_mask_on_fused",
    "constraint_cost",
    "reconcile_mode",
    "unconstrained_optimum",
]


class ShieldViolation(RuntimeError):
    """A policy returned an action the shield had masked out.

    The loop raises rather than repairing: an untrusted proposer that ignores its
    mask has violated the contract, and re-placing its action would make the
    shield advisory exactly where it is supposed to be binding.
    """


@dataclass(frozen=True, slots=True)
class StepRecord:
    """What the shield and the policy decided at one placement step."""

    task: str
    admissible: tuple[str, ...]
    security_admissible: int
    strict: bool
    chosen: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "admissible": list(self.admissible),
            "security_admissible": int(self.security_admissible),
            "strict": bool(self.strict),
            "chosen": self.chosen,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class ShieldedPlacement:
    """One placement produced through the shield, with its per-step record."""

    placement: Mapping[str, str]
    steps: tuple[StepRecord, ...]
    policy_name: str
    elapsed_ms: float

    @property
    def masked_steps(self) -> int:
        """Steps at which the shield left the policy fewer actors than it saw.

        This is the quantity that is *not* a defect: the mask shrank the action
        space and the policy chose inside the shrunken space.
        """
        return sum(
            1 for step in self.steps if len(step.admissible) < step.security_admissible
        )

    @property
    def single_actor_steps(self) -> int:
        """Steps at which only one actor remained --- a forced placement."""
        return sum(1 for step in self.steps if len(step.admissible) == 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "placement": dict(self.placement),
            "steps": [step.to_dict() for step in self.steps],
            "policy": self.policy_name,
            "elapsed_ms": float(self.elapsed_ms),
            "masked_steps": self.masked_steps,
            "single_actor_steps": self.single_actor_steps,
        }


class LeastLoadPolicy:
    """A demand-aware least-projected-load policy implementing the plugin contract.

    This is the reference fast-loop policy: it is what the runtime does when no
    learned policy is attached, and it is the honest baseline for "a policy the
    shield can mask". It consumes only the digest, the mask and the demand map it
    was constructed with, so it satisfies the contract's purity requirement (no
    live runtime objects) and is deterministic.

    Projected load is the shield's own statistic, ``(q_j + placed demand on j) /
    mu_j``, read from the digest's ``queue_backlog_ms`` and ``service_rate``. It is
    deliberately *not* the twin objective: a policy that scored makespan itself
    would duplicate the gate's counterfactual machinery on the fast path, and this
    one costs a few arithmetic operations per candidate.

    The policy accumulates its own choices, which is state the contract explicitly
    permits ("they may keep internal state ... but must not read live runtime
    objects"). The loop records the same choices, so the two views cannot diverge:
    the loop only ever executes the index this policy returned.
    """

    name = "least_load"

    def __init__(
        self,
        demands: Mapping[str, float],
        *,
        params: ModelParams = DEFAULT_PARAMS,
    ) -> None:
        self._demands = {str(k): float(v) for k, v in demands.items()}
        self._params = params
        self._placed: dict[str, str] = {}

    @property
    def placed(self) -> Mapping[str, str]:
        return dict(self._placed)

    def select_action(
        self, digest: ContinuumDigest, shielded_action_mask: Sequence[bool]
    ) -> int:
        hosts = digest.hosts
        if len(shielded_action_mask) != len(hosts):
            raise ValueError(
                f"mask has {len(shielded_action_mask)} entries for {len(hosts)} hosts"
            )
        placed_demand: dict[str, float] = {}
        for name, host in self._placed.items():
            placed_demand[host] = placed_demand.get(host, 0.0) + self._demands.get(
                name, 0.0
            )
        best_index = -1
        best_key: tuple[float, int] | None = None
        for index, host in enumerate(hosts):
            if not shielded_action_mask[index]:
                continue
            rate = float(host["service_rate"])
            if rate <= 0.0:  # pragma: no cover - the contract forbids non-positive rates
                continue
            host_id = str(host["host_id"])
            load = (float(host["queue_backlog_ms"]) + placed_demand.get(host_id, 0.0)) / rate
            key = (load, index)
            if best_key is None or key < best_key:
                best_index, best_key = index, key
        if best_index < 0:
            raise ShieldViolation(
                "the shield left no admissible actor, so no action can be chosen"
            )
        return best_index

    def choose(self, digest: ContinuumDigest, task: str, index: int) -> None:
        """Record a choice so the next step's projected loads include it."""
        self._placed[task] = str(digest.hosts[index]["host_id"])

    def observe_transition(self, transition: Any, is_virtual: bool) -> None:
        """No-op: the least-load policy is a function of the current state."""
        return None


class ShieldedLoop:
    """Runs a policy through the shield, one placement step at a time."""

    def __init__(
        self,
        shield: TwinShield,
        policy: ActionPolicyPlugin,
        *,
        snapshot: TwinSnapshot,
        demands: Mapping[str, float],
    ) -> None:
        if not isinstance(shield, TwinShield):
            raise TypeError(f"shield must be a TwinShield, got {type(shield).__name__}")
        if not isinstance(snapshot, TwinSnapshot):
            raise TypeError(
                f"snapshot must be a TwinSnapshot, got {type(snapshot).__name__}"
            )
        self._shield = shield
        self._policy = policy
        self._snapshot = snapshot
        self._demands = {str(k): float(v) for k, v in demands.items()}
        self._digest = ContinuumDigest.from_snapshot(snapshot)

    @property
    def digest(self) -> ContinuumDigest:
        return self._digest

    def place(self, graph: TaskGraph) -> ShieldedPlacement:
        """Place every task of ``graph`` through the shield.

        Raises:
            ShieldViolation: the policy ignored its mask, the mask was empty, or
                the policy returned an out-of-range index.
        """
        started = perf_counter()
        hosts = tuple(str(host["host_id"]) for host in self._digest.hosts)
        partial: dict[str, str] = {}
        steps: list[StepRecord] = []
        for task in graph.topological_order():
            decision = self._shield.decide(task, partial, self._demands)
            if not decision.admissible:
                raise ShieldViolation(
                    f"the shield left no admissible actor for {task!r}; the request "
                    "must be denied, not placed"
                )
            allowed = set(decision.admissible)
            mask = tuple(host in allowed for host in hosts)
            index = self._policy.select_action(self._digest, mask)
            if isinstance(index, bool) or not isinstance(index, int):
                raise ShieldViolation(
                    f"policy returned {index!r} for {task!r}; the contract requires "
                    "an int index"
                )
            if not 0 <= index < len(hosts):
                raise ShieldViolation(
                    f"policy returned index {index} outside [0, {len(hosts)}) for "
                    f"{task!r}"
                )
            if not mask[index]:
                raise ShieldViolation(
                    f"policy chose {hosts[index]!r} for {task!r}, which the shield "
                    f"had masked out; admissible = {list(decision.admissible)}"
                )
            partial[task] = hosts[index]
            steps.append(
                StepRecord(
                    task=task,
                    admissible=tuple(decision.admissible),
                    security_admissible=len(
                        self._shield.security_admissible(task)
                    ),
                    strict=bool(decision.strict),
                    chosen=hosts[index],
                    reason=str(decision.reason),
                )
            )
            choose = getattr(self._policy, "choose", None)
            if callable(choose):
                choose(self._digest, task, index)
        elapsed_ms = (perf_counter() - started) * 1000.0
        return ShieldedPlacement(
            placement=partial,
            steps=tuple(steps),
            policy_name=str(getattr(self._policy, "name", type(self._policy).__name__)),
            elapsed_ms=elapsed_ms,
        )


def _admissible(
    placement: Mapping[str, str],
    shield: TwinShield,
    graph: TaskGraph,
    demands: Mapping[str, float],
) -> bool:
    """Whether the shield admits ``placement`` at every step, in topological order."""
    partial: dict[str, str] = {}
    for task in graph.topological_order():
        decision = shield.decide(task, partial, demands)
        chosen = placement[task]
        if chosen not in decision.admissible:
            return False
        partial[task] = chosen
    return True


def unconstrained_optimum(
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    spec: ControlSpec,
    *,
    hosts: Iterable[str] | None = None,
    security: bool = True,
    params: ModelParams = DEFAULT_PARAMS,
) -> tuple[float, dict[str, str], int]:
    """Exhaustively minimise the twin's makespan over placement.

    Only usable on a small continuum --- the space is ``|hosts| ** |V|`` --- and it
    exists for exactly that reason: to price the shield's restriction against the
    true optimum on the three- and six-actor continuums the experiments use, rather
    than against another heuristic. Returns ``(makespan_ms, placement,
    evaluations)``.
    """
    del spec  # the unconstrained optimum does not consult the specification
    state = snapshot.state
    candidates = (
        tuple(node.host_id for node in state.nodes if (not security) or node.trusted)
        if hosts is None
        else tuple(hosts)
    )
    if not candidates:
        raise ValueError("no candidate hosts to enumerate")
    backend = TwinBackend(snapshot, graph, params=params, dispatch_mode="standard")
    names = graph.task_names
    best_ms = float("inf")
    best: dict[str, str] = {}
    evaluations = 0
    for combination in product(candidates, repeat=len(names)):
        placement = dict(zip(names, combination, strict=True))
        makespan = backend.predict(placement).makespan_ms
        evaluations += 1
        if makespan < best_ms:
            best_ms = float(makespan)
            best = placement
    return best_ms, best, evaluations


@dataclass(frozen=True, slots=True)
class ConstraintCost:
    """What the shield's restriction costs, measured against the unconstrained best.

    ``unconstrained_ms`` is the minimum predicted makespan over every placement in
    the enumerated space, ignoring the shield. ``shielded_ms`` is the minimum over
    placements the shield admits at every step. ``admissible`` records whether **at
    least one** unconstrained minimiser is itself admissible --- the case where the
    constraint costs nothing. Comparing a heuristic against a heuristic cannot price
    a constraint; comparing against the optimum can.

    ``optimum`` is the first minimiser in enumeration order (the placement a
    heuristic tie-break would report) and ``minimum_ties`` is how many placements
    attain ``unconstrained_ms``. ``admissible`` is tested against *all* of them
    so tied optima never report an exclusion when another minimiser is admitted
    with zero cost. When ``minimum_ties > 1`` the reported ``optimum`` is one of
    several equally optimal placements, so a claim about it alone is a claim
    about a tie-break, not about the constraint.
    """

    unconstrained_ms: float
    shielded_ms: float
    admissible: bool
    placements: int
    admissible_placements: int
    optimum: Mapping[str, str]
    shielded_optimum: Mapping[str, str]
    #: Number of placements attaining ``unconstrained_ms``. Defaulted so older
    #: callers constructing this record still work; a single-minimiser space is 1.
    minimum_ties: int = 1

    @property
    def optimum_unique(self) -> bool:
        """Whether exactly one placement attains the unconstrained minimum."""
        return self.minimum_ties == 1

    @property
    def admissible_optima(self) -> str:
        """``"all"``, ``"some"``, ``"none"`` or ``"unknown"``.

        ``some`` is the tie case the old boolean could not express: the reported
        optimum is not admissible but the constraint still costs nothing because
        another minimiser is.
        """
        if self.minimum_ties <= 0:  # pragma: no cover - impossible by construction
            return "unknown"
        if self.admissible and self.optimum_unique:
            return "all"
        if self.admissible:
            return "some"
        return "none"

    @property
    def cost_fraction(self) -> float:
        if self.shielded_ms <= 0.0:  # pragma: no cover - makespans are positive
            return 0.0
        return (self.shielded_ms - self.unconstrained_ms) / self.shielded_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "unconstrained_ms": float(self.unconstrained_ms),
            "shielded_ms": float(self.shielded_ms),
            "cost_fraction": float(self.cost_fraction),
            "admissible": bool(self.admissible),
            "placements": int(self.placements),
            "admissible_placements": int(self.admissible_placements),
            "optimum": dict(self.optimum),
            "shielded_optimum": dict(self.shielded_optimum),
            "minimum_ties": int(self.minimum_ties),
            "optimum_unique": bool(self.optimum_unique),
            "admissible_optima": self.admissible_optima,
        }


def constraint_cost(
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    spec: ControlSpec,
    *,
    params: ModelParams = DEFAULT_PARAMS,
    task_classes: Mapping[str, str] | None = None,
    hosts: Iterable[str] | None = None,
) -> ConstraintCost:
    """Price the shield's *capacity* restriction exactly, by enumeration.

    The comparison holds the security mask fixed and varies only the load bound,
    because the load bound is the constraint whose cost is unknown:

    ``unconstrained``
        the best predicted makespan over every placement whose target is
        security-permitted for its task (signature, quarantine, risk, tier mask);

    ``shielded``
        the best over placements the shield additionally admits at every step.

    Both are exact over the enumerated space, so ``cost_fraction`` is the price of
    the constraint rather than the price of a heuristic. The space is the product
    of the per-task candidate lists, so this is an offline measurement on a small
    continuum, not something the runtime does.

    The unconstrained optimum is a *set*: several placements can attain the same
    minimum. ``admissible`` is true when **any** of those minimisers is admitted,
    because that is the case in which the constraint costs nothing, and
    ``minimum_ties`` records the size of the minimiser set. Testing all tied
    minimisers prevents reporting an excluded optimum while ``cost_fraction`` is
    zero.
    """
    from ..pramana.certificate import feasible_hosts

    feasibility = feasible_hosts(
        graph, snapshot, spec, task_classes=task_classes
    )
    names = graph.task_names
    per_task: list[tuple[str, ...]] = []
    for task in names:
        allowed = tuple(feasibility.hosts_by_task[task])
        if hosts is not None:
            keep = set(hosts)
            allowed = tuple(host for host in allowed if host in keep)
        if not allowed:
            raise ValueError(f"no candidate host for task {task!r}")
        per_task.append(allowed)
    demands = graph.compute_ms
    shield = TwinShield(
        snapshot.state,
        spec,
        security=snapshot.security,
        params=params,
        task_classes=task_classes,
    )
    backend = TwinBackend(snapshot, graph, params=params, dispatch_mode="standard")
    unconstrained_ms = float("inf")
    optimum: dict[str, str] = {}
    minimisers: set[tuple[str, ...]] = set()
    shielded_ms = float("inf")
    shielded_optimum: dict[str, str] = {}
    placements = 0
    admissible_count = 0
    optimum_admissible = False
    for combination in product(*per_task):
        placement = dict(zip(names, combination, strict=True))
        placements += 1
        makespan = backend.predict(placement).makespan_ms
        if makespan < unconstrained_ms:
            unconstrained_ms = float(makespan)
            optimum = dict(placement)
            minimisers = {combination}
        elif makespan == unconstrained_ms:
            # A tied optimum is an unconstrained minimiser and must be tested
            # for admissibility so cost_fraction == 0 stays consistent with
            # ``admissible``.
            minimisers.add(combination)
    for combination in product(*per_task):
        placement = dict(zip(names, combination, strict=True))
        if not _admissible(placement, shield, graph, demands):
            continue
        admissible_count += 1
        # ``admissible`` is about the unconstrained optimum *set*: true when any
        # minimiser is admitted, which is exactly when the constraint costs
        # nothing.
        if combination in minimisers:
            optimum_admissible = True
        makespan = backend.predict(placement).makespan_ms
        if makespan < shielded_ms:
            shielded_ms = float(makespan)
            shielded_optimum = placement
    if not shielded_optimum:
        raise ShieldViolation(
            "the shield admits no placement at all in the enumerated space"
        )
    return ConstraintCost(
        unconstrained_ms=float(unconstrained_ms),
        shielded_ms=float(shielded_ms),
        admissible=bool(optimum_admissible),
        placements=int(placements),
        admissible_placements=int(admissible_count),
        optimum=optimum,
        shielded_optimum=shielded_optimum,
        minimum_ties=len(minimisers),
    )


def capacity_mask_on_fused(
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    spec: ControlSpec,
    placement: Mapping[str, str],
    *,
    params: ModelParams = DEFAULT_PARAMS,
    task_classes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """How often the capacity mask would reject a *fused* placement.

    Reported as a diagnostic, not a defect. A fused placement puts every task on
    one actor, so after the first step that actor carries the largest projected
    load and the capacity rule excludes it --- which is why the shield is defined
    over the distributed arm and the fused arm is screened by security and by the
    twin objective instead.
    """
    shield = TwinShield(
        snapshot.state,
        spec,
        security=snapshot.security,
        params=params,
        task_classes=task_classes,
    )
    demands = graph.compute_ms
    partial: dict[str, str] = {}
    rejected = 0
    steps = 0
    for task in graph.topological_order():
        decision = shield.decide(task, partial, demands)
        steps += 1
        if placement[task] not in decision.admissible:
            rejected += 1
        partial[task] = placement[task]
    return {"steps": steps, "rejected": rejected}

def reconcile_mode(
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    placement: Mapping[str, str],
    *,
    fused_ms: float,
    mdd_online_ms: float = 0.0,
    params: ModelParams = DEFAULT_PARAMS,
) -> dict[str, Any]:
    """Final mode decision: the gate proposes, the shield's plan disposes.

    The two planes disagree about the distributed arm in a way neither can see
    alone. The gate prices its own construction, which is a placement the twin
    likes; the shield then builds the distributed plan inside its capacity mask,
    which is a different placement and can be more expensive. On the medicial
    streaming workload the gap is 36 %, because the bound forbids the concentrated
    plan the construction prefers.

    A gate that priced the shielded plan itself would decide correctly and cost
    one to two milliseconds per decision, because admission must be asked once per
    task per candidate. Reconciling *after* the shield has built the plan costs one
    twin evaluation on the distributed arm only --- which the arm pays anyway ---
    and it needs no new information: the fused arm's price is already in the
    gate's decision record.

    So the composition rule is: if the plan the shield will execute does not beat
    the fused arm by at least ``mdd_online_ms`` (or costs at least as much as the
    fused arm when ``mdd_online_ms == 0.0``), the request executes fused. The
    returned dict records both prices, the hysteresis margin, the net saving, and
    which arm won, because a silent switch would make the routing table
    unauditable.

    This is not a heuristic rescue of a bad router. It is the statement that the
    distributed arm's *executed* cost is the shield's plan, not the gate's
    estimate, and that a request is never executed in a distributed mode whose
    shielded saving does not clear the online detection floor.
    """
    if (
        isinstance(mdd_online_ms, bool)
        or not isinstance(mdd_online_ms, (int, float))
        or not math.isfinite(float(mdd_online_ms))
        or float(mdd_online_ms) < 0.0
    ):
        raise ValueError(
            "mdd_online_ms must be a finite non-negative number, got "
            f"{mdd_online_ms!r}"
        )
    mdd = float(mdd_online_ms)
    backend = TwinBackend(
        snapshot, graph, params=params, dispatch_mode="standard"
    )
    shielded_ms = float(backend.predict(dict(placement)).makespan_ms)
    fused = float(fused_ms)
    saving_ms = fused - shielded_ms
    if mdd > 0.0:
        arm = ARM_FUSED if saving_ms < mdd else ARM_DISTRIBUTED
    else:
        arm = ARM_FUSED if fused <= shielded_ms else ARM_DISTRIBUTED
    return {
        "arm": arm,
        "fused_ms": fused,
        "shielded_plan_ms": shielded_ms,
        "chosen_ms": fused if arm == ARM_FUSED else shielded_ms,
        "overridden": arm == ARM_FUSED,
        "mdd_online_ms": mdd,
        "saving_ms": float(saving_ms),
        "premium_pct": (
            100.0 * (shielded_ms / fused - 1.0) if fused > 0.0 else None
        ),
    }

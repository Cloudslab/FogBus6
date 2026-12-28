"""The sub-millisecond ingress router: ``PramanaGate``.

The two-plane admission architecture's online half. A DAG request arrives at state ``S_t`` and
the gate must decide, in under a millisecond and without enumerating the
placement space, whether placement is worth thinking about at all:

.. code-block:: text

    FUSED_FAST_PATH        if  J_fused(G, j*, S_t) - min_a J_phys(a, S_t) < MDD_online
    TWIN_SHIELDED_DRL      otherwise

where ``j* = argmin_{j in N_safe} J_fused(G, j, S_t)`` and the second term is the
best distributed construction the gate prices. The rule is the certificate's
comparison applied to the two modes: the distributed arm is taken only when its
gain over the fused arm clears the online detection floor. ``Delta_hat``, the
spread between the worst single-host reference and the best distributed
construction, is still computed and recorded, but it is a diagnostic of how much
placement matters, not the routing statistic.

Why the two arms mean what they mean
------------------------------------
``FUSED_FAST_PATH`` executes the whole request inside one process on one actor.
It saves ``(|V|-1) * delta_disp`` of per-task dispatch (0.885 ms each by default,
2.26 ms per inter-process handoff in the calibrated continuum session) and
eliminates every cross-host transfer. ``TWIN_SHIELDED_DRL`` hands the request to
the shielded policy loop, which costs more wall-clock but can exploit placement.

The rule is the certificate's logic applied to the mode decision: when the
gain of the distributed arm over the fused arm is smaller than the online
detection floor, the two modes are not resolvable at this state, so paying the
distributed dispatch overhead buys nothing the deployment can measure. Routing on
a sub-floor gain is the failure the certificate exists to prevent, even when the
placement spread ``Delta_hat`` is large. ``MDD_online`` is supplied by the caller
(it is a property of the design's noise, not of the request) precisely so this
module does not invent a threshold.

Counterfactuals, not enumeration
--------------------------------
``TwinBackend`` evaluates a placement against the snapshot's physics without
executing anything. The gate evaluates a *bounded* candidate set -- every
single-host placement in both dispatch modes, plus four distributed
constructions (round-robin, load-greedy, fast-balanced and fork-join) --
rather than ``N**T`` placements, which is what keeps the decision inside
the budget. The number of
evaluations and the measured elapsed time are recorded in
``Action.gate_decision`` so the cost claim is auditable rather than asserted.

``Delta_hat`` is therefore *not* the range over all placements: it is the
difference of two specific counterfactuals, exactly as Section 4.2 defines it.
Two consequences a reader should not be surprised by: it is an approximation of
the range (generally below it, since it compares two placements rather than the
extremes), and it **can be negative** -- when a distributed construction is worse
than every single-host placement, ``Delta_hat < 0`` simply says that distributing
this request does not pay for itself at this state, and the threshold arm then
routes to the fused path. The state's own ``MDD_online`` remains the caller's
measurement, which is why the gate takes it as an argument instead of inventing
one.

Security
--------
Only actors in ``N_sec`` are ever placed on: trusted (signature valid, not
quarantined), not blocked by the security plane, and with live risk at or below
``ControlSpec.epsilon_sec``. When that set is empty the gate **refuses**: it
raises :class:`NoTrustedActorError` carrying
``SecurityVerdict.DENY_NO_ACTOR`` rather than returning a placement, because an
``Action`` has no representation for "no legal target" and silently falling back
to an untrusted host is the failure the security plane exists to prevent. The
application's own 503 path is the caller's decision, not the router's.

Units are milliseconds and bytes throughout; ``Action.gate_decision`` carries
floats only (the contract types it ``Mapping[str, float]``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from fogbus6_core.contracts import (
    Action,
    ContinuumState,
    ControlSpec,
    Placement,
    RoutingMode,
    SecurityVerdict,
    TwinSnapshot,
)
from fogbus6_core.pramana.certificate import (
    DEFAULT_ALPHA,
    DEFAULT_POWER,
    CertificationError,
    Feasibility,
    feasible_hosts,
    normal_quantile,
)
from fogbus6_core.twin import (
    DEFAULT_PARAMS,
    DegenerateBandwidthError,
    MissingLinkError,
    ModelParams,
    TaskGraph,
    TwinBackend,
    effective_parallelism,
    evaluate_makespan,
)

__all__ = [
    "GATE_DECISION_KEYS",
    "DistributedPlan",
    "GateError",
    "NoTrustedActorError",
    "PramanaGate",
    "best_distributed_plan",
    "evaluate_placement_ms",
    "online_gate_mdd_ms",
    "realized_mode_gain_ms",
    "workload_scaled_gate_mdd_ms",
]

#: The keys every ``Action.gate_decision`` carries. Recorded here so a reader
#: (and the E1 harness) can check a decision record without reading the code.
GATE_DECISION_KEYS: tuple[str, ...] = (
    "delta_hat_ms",
    "mode_gain_ms",
    "mdd_online_ms",
    "fused_ms",
    "best_local_ms",
    "worst_local_ms",
    "best_greedy_ms",
    "unconstrained_best_greedy_ms",
    "best_physical_ms",
    "dispatch_saving_ms",
    "evaluations",
    "elapsed_ms",
    "single_host_feasible",
    "structural_bypass",
)


class GateError(ValueError):
    """A malformed gate input or an impossible routing request."""


class NoTrustedActorError(GateError):
    """No actor passes the security gate, so no placement may be returned.

    ``security_verdict`` is ``SecurityVerdict.DENY_NO_ACTOR``, which is the
    verdict a caller records when it turns the refusal into an application-level
    error path.
    """

    def __init__(
        self, message: str, *, verdict: str = SecurityVerdict.DENY_NO_ACTOR
    ):
        super().__init__(message)
        self.security_verdict = verdict


@dataclass(frozen=True, slots=True)
class DistributedPlan:
    """The cheapest **genuinely distributed** placement the gate can construct.

    Returned by :meth:`PramanaGate.best_distributed_plan`. "Distributed" means
    the request's tasks span at least ``minimum_hosts`` distinct actors
    (default 2); a single-host plan is never returned, because the whole point of
    the record is to price the *distributed* arm against the fused one. Every
    plan is security-verified (it is built only from ``N_sec`` and the per-task
    ``tier_mask`` candidates) and, when an admission hook was supplied, repaired
    into the shield's mask, so it is a plan the runtime's shield would execute.

    ``makespan_ms`` is the twin's standard-dispatch prediction for this exact
    placement; ``unconstrained_makespan_ms`` is the prediction before the shield
    repair (equal to ``makespan_ms`` when no admission hook was supplied), which
    is what makes the price of the mask visible in the record.
    """

    placement: Mapping[str, str]
    makespan_ms: float
    construction: str
    hosts_used: tuple[str, ...]
    evaluations: int
    shield_checked: bool
    unconstrained_makespan_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "placement": dict(self.placement),
            "makespan_ms": float(self.makespan_ms),
            "construction": self.construction,
            "hosts_used": list(self.hosts_used),
            "evaluations": int(self.evaluations),
            "shield_checked": bool(self.shield_checked),
            "unconstrained_makespan_ms": (
                None
                if self.unconstrained_makespan_ms is None
                else float(self.unconstrained_makespan_ms)
            ),
        }


class PramanaGate:
    """The online granularity router.

    Stateless per decision: one instance can be shared across requests, and a
    decision depends only on ``(graph, snapshot, spec, mdd_online_ms)``. The
    cached per-decision reasons live in the returned ``Action``, never in the
    gate, so two concurrent requests cannot observe each other's decision.

    Args:
        params: model constants used for every counterfactual.
        maximum_evaluations: hard cap on the number of twin evaluations per
            decision, defaulting to 256. The candidate set is ``2 * |N_1| + 4``
            (two dispatch modes per single-host placement, plus four distributed
            constructions), where ``N_1`` is the subset of ``N_sec`` that the
            tier mask permits for every task, so 256 covers up to 126 all-task
            hosts; the default is a budget guard rather than a physical
            constant, and a decision that would exceed it raises instead of
            shrinking the candidate set silently.
    """

    def __init__(
        self,
        *,
        params: ModelParams = DEFAULT_PARAMS,
        maximum_evaluations: int = 256,
        max_fused_tasks: int | None = None,
        bypass_parallel_width: bool = False,
    ) -> None:
        if not isinstance(params, ModelParams):
            raise GateError(
                f"params must be a ModelParams, got {type(params).__name__}"
            )
        if (
            isinstance(maximum_evaluations, bool)
            or not isinstance(maximum_evaluations, int)
            or maximum_evaluations < 4
        ):
            raise GateError(
                "maximum_evaluations must be an int >= 4, got "
                f"{maximum_evaluations!r}"
            )
        if max_fused_tasks is not None and (
            isinstance(max_fused_tasks, bool)
            or not isinstance(max_fused_tasks, int)
            or max_fused_tasks < 1
        ):
            raise GateError(
                "max_fused_tasks must be a positive int or None, got "
                f"{max_fused_tasks!r}"
            )
        self._params = params
        self._maximum_evaluations = maximum_evaluations
        self._max_fused_tasks = max_fused_tasks
        self._bypass_parallel_width = bool(bypass_parallel_width)

    @property
    def params(self) -> ModelParams:
        return self._params

    @property
    def maximum_evaluations(self) -> int:
        return self._maximum_evaluations

    # -- the decision ----------------------------------------------------

    def decide(
        self,
        graph: TaskGraph,
        snapshot: TwinSnapshot,
        *,
        spec: ControlSpec,
        mdd_online_ms: float | None = None,
        one_sided_alpha: float | None = 0.025,
        fused_host: str | None = None,
        task_classes: Mapping[str, str] | None = None,
        admissible_hosts: Callable[[str, Mapping[str, str]], Collection[str]]
        | None = None,
        max_fused_tasks: int | None = None,
        bypass_parallel_width: bool | None = None,
    ) -> Action:
        """Route one request. Returns a contracts :class:`Action`.

        Args:
            graph: the incoming request's task graph.
            snapshot: the frozen state the decision is taken against.
            spec: the active control specification (its ``epsilon_sec`` defines
                ``N_sec``, its ``tier_mask`` restricts candidate hosts, and its
                ``iteration`` becomes the action's ``policy_version``).
            mdd_online_ms: the online detection floor in milliseconds. Must be
                finite and non-negative; it is the caller's measurement, not a
                constant of this module.
            fused_host: force the fused target. It must be security-verified and
                permitted by the tier mask for *every* task; an invalid pin
                raises rather than being ignored.
            task_classes: task-to-class map for a class-keyed ``spec.tier_mask``.
                Without it a class-keyed mask matches no task and the certificate
                fails closed, which is why the gate forwards it rather than
                guessing: a mask the caller believes is enforcing residency must
                be enforced, not silently skipped.
            admissible_hosts: optional hook ``(task, partial_assignment) -> hosts``
                that restricts the *distributed* constructions to placements the
                downstream shield would admit. It exists because the two arms do
                not have the same constraints: the fused arm is screened by
                security and the twin objective alone --- a single actor has no
                load to balance --- while the distributed arm is built by the
                shield's loop inside its capacity mask. Without the hook the gate
                prices a distributed plan that the shield will never execute, and
                on a fork-join that plan can be *better* than any executable one,
                so the gate routes to a cost it cannot reach. Pass
                ``TwinShield.decide``-backed admissibility to price what will run;
                leave it unset to keep the counterfactual an upper bound, which is
                what a caller measuring the router's decision quality wants.

        Returns:
            ``Action`` with ``mode`` set to ``RoutingMode.FUSED_FAST_PATH`` or
            ``RoutingMode.TWIN_SHIELDED_DRL``, ``placement`` (all tasks on one
            host in fused mode, the best reference placement otherwise) and
            ``gate_decision`` carrying every number behind the choice.

        Raises:
            GateError: a malformed argument, an unknown ``fused_host``, or a
                counterfactual that cannot be evaluated.
            NoTrustedActorError: no actor is security-verified.
            CertificationError: the graph/snapshot/spec types are wrong.
        """
        started = perf_counter()
        if not isinstance(graph, TaskGraph):
            raise GateError(
                f"graph must be a TaskGraph, got {type(graph).__name__}"
            )
        if not isinstance(snapshot, TwinSnapshot):
            raise GateError(
                f"snapshot must be a TwinSnapshot, got {type(snapshot).__name__}"
            )
        if not isinstance(spec, ControlSpec):
            raise GateError(
                f"spec must be a ControlSpec, got {type(spec).__name__}"
            )
        if one_sided_alpha is not None:
            if isinstance(one_sided_alpha, bool) or not isinstance(
                one_sided_alpha, (int, float)
            ):
                raise GateError(
                    "one_sided_alpha must be numeric or None, got "
                    f"{type(one_sided_alpha).__name__}"
                )
            alpha_val = float(one_sided_alpha)
            if not math.isfinite(alpha_val) or not (0.0 < alpha_val < 1.0):
                raise GateError(
                    f"one_sided_alpha must lie in (0, 1), got {one_sided_alpha!r}"
                )
        explicit_threshold: float | None
        if mdd_online_ms is None:
            explicit_threshold = None
        else:
            if isinstance(mdd_online_ms, bool) or not isinstance(
                mdd_online_ms, (int, float)
            ):
                raise GateError(
                    "mdd_online_ms must be numeric, got "
                    f"{type(mdd_online_ms).__name__}"
                )
            explicit_threshold = float(mdd_online_ms)
            if not math.isfinite(explicit_threshold) or explicit_threshold < 0.0:
                raise GateError(
                    "mdd_online_ms must be finite and non-negative, got "
                    f"{explicit_threshold!r}"
                )
        feasibility = self._feasibility(graph, snapshot, spec, task_classes)
        trusted = feasibility.verified_hosts
        if fused_host is not None:
            if fused_host not in trusted:
                raise GateError(
                    f"fused_host {fused_host!r} is not security-verified; "
                    f"N_sec = {list(trusted)}"
                )
            for task in graph.task_names:
                if fused_host not in feasibility.hosts_by_task[task]:
                    raise GateError(
                        f"fused_host {fused_host!r} is not permitted for task "
                        f"{task!r} by the tier mask"
                    )
        backend = TwinBackend(
            snapshot, graph, params=self._params, dispatch_mode="standard"
        )
        state = snapshot.state

        # A *single-host* placement must be legal for every task, not merely for
        # one of them: the fused arm runs the whole request on one actor, and a
        # single-host reference placement is the degenerate distributed arm. Using
        # ``N_sec`` here was a security bug --- on W3 the fastest verified actor is
        # a cloud node, the residency mask forbids PHI on cloud, and the gate
        # returned all-cloud0 with verdict ALLOW. The set below is the intersection
        # of the per-task candidate lists, so a mask violation cannot be scored,
        # let alone returned.
        single_host_hosts = tuple(
            host
            for host in trusted
            if all(host in feasibility.hosts_by_task[task] for task in graph.task_names)
        )
        eff_max_tasks = (
            self._max_fused_tasks
            if max_fused_tasks is None
            else int(max_fused_tasks)
        )
        eff_bypass_width = (
            self._bypass_parallel_width
            if bypass_parallel_width is None
            else bool(bypass_parallel_width)
        )
        n_tasks = len(graph.tasks)
        bypass_triggered = False
        if len(trusted) > 1 and eff_max_tasks is not None and n_tasks > eff_max_tasks:
            bypass_triggered = True
        elif (
            len(trusted) > 1
            and eff_bypass_width
            and single_host_hosts
        ):
            # Single-container fusion serializes tasks in one executor process;
            # graphs with branching width |V|/depth(W) > 1.5 serialize parallel
            # branches if fused on one process and bypass to multi-host mode.
            depth = self._topological_depth(graph)
            if depth > 0 and (n_tasks / float(depth)) > 1.5:
                bypass_triggered = True
        if bypass_triggered:
            single_host_feasible = bool(single_host_hosts)
            hosts_by_task = feasibility.hosts_by_task
            n_trusted = len(trusted)
            if not spec.tier_mask:
                placement = {
                    task: trusted[idx % n_trusted]
                    for idx, task in enumerate(graph._task_names)
                }
            else:
                placement = {
                    task: hosts_by_task[task][idx % len(hosts_by_task[task])]
                    for idx, task in enumerate(graph._task_names)
                }
            dispatch_saving = float(self._params.dispatch_ms) * (n_tasks - 1)
            elapsed_ms = (perf_counter() - started) * 1000.0
            bypass_threshold = (
                0.0 if explicit_threshold is None else explicit_threshold
            )
            return Action(
                mode=RoutingMode.TWIN_SHIELDED_DRL,
                placement=Placement(assignment=placement),
                gate_decision={
                    "delta_hat_ms": math.inf,
                    "mode_gain_ms": math.inf,
                    "mdd_online_ms": bypass_threshold,
                    "fused_ms": math.inf,
                    "best_local_ms": math.inf,
                    "worst_local_ms": math.inf,
                    "best_greedy_ms": 0.0,
                    "unconstrained_best_greedy_ms": 0.0,
                    "best_physical_ms": 0.0,
                    "dispatch_saving_ms": dispatch_saving,
                    "evaluations": 0.0,
                    "elapsed_ms": elapsed_ms,
                    "single_host_feasible": 1.0 if single_host_feasible else 0.0,
                    "structural_bypass": 1.0,
                },
                security_verdict=SecurityVerdict.ALLOW,
                policy_version=int(spec.iteration),
            )
        standard_by_host: dict[str, float] = {}
        fused_by_host: dict[str, float] = {}
        for host in single_host_hosts:
            placement = self._all_on(graph, host)
            standard_by_host[host] = backend._validated_makespan_ms(placement)
            fused_by_host[host] = self._fused_ms(backend, placement)
        if fused_host is None:
            fused_target = (
                min(single_host_hosts, key=lambda host: (fused_by_host[host], host))
                if single_host_hosts
                else None
            )
        else:
            fused_target = fused_host
        single_host_feasible = fused_target is not None
        fused_ms = (
            fused_by_host[fused_target] if fused_target is not None else math.inf
        )
        worst_local_ms = (
            max(standard_by_host.values()) if standard_by_host else math.inf
        )
        best_local_ms = (
            min(standard_by_host.values()) if standard_by_host else math.inf
        )
        best_local_host = (
            min(single_host_hosts, key=lambda host: (standard_by_host[host], host))
            if single_host_hosts
            else None
        )

        # Two evaluations per single-host reference (standard and fused), plus
        # one per distributed construction. The count is checked against the cap
        # before the loop runs, so a construction cannot be added without the
        # budget being raised deliberately.
        planned_evaluations = 2 * len(single_host_hosts) + 4
        if len(trusted) == 1:
            planned_evaluations = 2
        if planned_evaluations > self._maximum_evaluations:
            raise GateError(
                f"a decision over {len(trusted)} verified actors needs "
                f"{planned_evaluations} twin evaluations, above "
                f"maximum_evaluations = {self._maximum_evaluations}; raise the "
                "cap explicitly rather than letting the router enumerate"
            )
        distributed: dict[tuple[str, str], float] = {}
        if len(trusted) > 1:
            for label, placement in (
                (
                    "round_robin",
                    self._round_robin(graph, trusted, feasibility),
                ),
                (
                    "load_greedy",
                    self._load_greedy(graph, state, trusted, feasibility),
                ),
                (
                    # The construction that makes the distributed arm competitive
                    # when the work is wide. Round-robin and a load-greedy over
                    # every actor are both dominated by the *two fastest* actors
                    # when the request is a fan-out of large tasks: spreading onto
                    # a slow actor costs more than it balances. Without this
                    # candidate the gate cannot see the arm that wins, which is why
                    # it routed every workload fused.
                    "fast_balanced",
                    self._fast_balanced(graph, state, trusted, feasibility, k=2),
                ),
                (
                    # Balance chains, not tasks. On a fork-join the makespan is the
                    # longest branch, and a per-task greedy cannot see a branch: it
                    # will happily put two 200 ms chains on one actor because each
                    # individual task looked cheap there. W3 is the case that made
                    # this visible --- the gate missed its optimum by 36% with three
                    # constructions and none of them was wrong about a task.
                    "fork_join",
                    self._fork_join(
                        graph, state, trusted, feasibility, k=2, params=self._params
                    ),
                ),
            ):
                encoded = "|".join(
                    placement[task] for task in graph.task_names
                )
                key = (label, encoded)
                distributed[key] = backend._validated_makespan_ms(placement)
        best_greedy_ms = (
            min(distributed.values()) if distributed else worst_local_ms
        )
        best_greedy_key = (
            min(distributed, key=lambda key: (distributed[key], key))
            if distributed
            else None
        )
        # Price the arm that will actually execute. The distributed arm is built by
        # the shield's loop inside its capacity mask, so a construction that ignores
        # the mask proposes a plan the runtime will not run --- and on a fork-join
        # that plan can be *better* than any executable one, which makes the gate
        # route to a cost it cannot reach. Only the winner is repaired: repairing
        # all four candidates prices each of them correctly but costs 2--4 ms per
        # decision, because the admission rule has to be asked once per task per
        # candidate, and the fast plane cannot pay that. Repairing the winner costs
        # a quarter of it and removes the systematic optimism, which is the defect
        # that matters.
        unconstrained_best_greedy_ms = best_greedy_ms
        if admissible_hosts is not None and best_greedy_key is not None:
            repaired = self._shield_repaired(
                graph, state, trusted, feasibility,
                self._named_placement(graph, best_greedy_key),
                admissible_hosts,
            )
            best_greedy_ms = backend._validated_makespan_ms(repaired)
            best_greedy_key = (
                best_greedy_key[0],
                "|".join(repaired[task] for task in graph.task_names),
            )
        best_physical_ms = min(best_greedy_ms, best_local_ms)
        delta_hat = worst_local_ms - best_greedy_ms
        dispatch_saving = float(self._params.dispatch_ms) * (
            len(graph.tasks) - 1
        )

        # The route compares the two modes, not the placement spread. A large
        # delta_hat says placement matters somewhere in the candidate set; it
        # does not say the fused and distributed modes differ by a resolvable
        # amount. Routing distributed on a mode gain below MDD would rank a
        # comparison the deployment cannot resolve, which is the failure the
        # certificate exists to prevent. ``delta_hat`` is still recorded as a
        # diagnostic of how much the placement choice spans.
        mode_gain_ms = float(fused_ms - best_physical_ms)
        if explicit_threshold is not None:
            threshold = explicit_threshold
        elif not single_host_feasible:
            threshold = 0.0
        else:
            threshold = workload_scaled_gate_mdd_ms(
                fused_ms,
                best_physical_ms,
                one_sided_alpha=one_sided_alpha,
            )
        distributed_resolvable = mode_gain_ms >= threshold
        mode = (
            RoutingMode.TWIN_SHIELDED_DRL
            if not single_host_feasible
            else (
                RoutingMode.TWIN_SHIELDED_DRL
                if distributed_resolvable
                else RoutingMode.FUSED_FAST_PATH
            )
        )
        if mode == RoutingMode.FUSED_FAST_PATH:
            placement = self._all_on(graph, fused_target)
        elif best_local_host is not None and (
            best_greedy_key is None or best_local_ms < best_greedy_ms
        ):
            placement = self._all_on(graph, best_local_host)
        else:
            placement = self._named_placement(graph, best_greedy_key)
        elapsed_ms = (perf_counter() - started) * 1000.0
        evaluations = 2 * len(single_host_hosts) + len(distributed)
        return Action(
            mode=mode,
            placement=Placement(assignment=placement),
            gate_decision={
                "delta_hat_ms": float(delta_hat),
                "mode_gain_ms": mode_gain_ms,
                "mdd_online_ms": threshold,
                "fused_ms": float(fused_ms),
                "best_local_ms": float(best_local_ms),
                "worst_local_ms": float(worst_local_ms),
                "best_greedy_ms": float(best_greedy_ms),
                "unconstrained_best_greedy_ms": float(
                    unconstrained_best_greedy_ms
                ),
                "best_physical_ms": float(best_physical_ms),
                "dispatch_saving_ms": dispatch_saving,
                "evaluations": float(evaluations),
                "elapsed_ms": elapsed_ms,
                "single_host_feasible": 1.0 if single_host_feasible else 0.0,
                "structural_bypass": 0.0,
            },
            security_verdict=SecurityVerdict.ALLOW,
            policy_version=int(spec.iteration),
        )

    # -- the distributed baseline ---------------------------------------

    def best_distributed_plan(
        self,
        graph: TaskGraph,
        snapshot: TwinSnapshot,
        *,
        spec: ControlSpec,
        task_classes: Mapping[str, str] | None = None,
        admissible_hosts: Callable[[str, Mapping[str, str]], Collection[str]]
        | None = None,
        minimum_hosts: int = 2,
    ) -> DistributedPlan:
        """Price the best placement whose tasks span **more than one actor**.

        ``decide`` reports ``best_physical_ms = min(best_greedy_ms,
        best_local_ms)``, and ``best_local_ms`` is a *single-host*,
        standard-dispatch plan. That minimum is the right routing threshold for
        the gate, but it is **not** a distributed construction: on every shipped
        workload the single-host plan is cheaper than the mask-repaired
        distributed one, so ``min(best_greedy_ms, best_local_ms)`` resolves to a
        single host and a driver that calls it "always distribute" would price a
        fused placement in standard mode. This method
        returns the distributed arm's own plan, so a baseline can be priced
        without reading ``best_physical_ms``.

        The candidates are the gate's four distributed constructions
        (``round_robin``, ``load_greedy``, ``fast_balanced``, ``fork_join``),
        each built only from security-verified actors and each task's
        ``tier_mask`` candidate list. When ``admissible_hosts`` is supplied every
        candidate is repaired into that admission rule with
        :meth:`repair_placement` before it is priced, so the returned plan is one
        the shield would execute -- pass ``TwinShield.decide``-backed
        admissibility (see :func:`shield_hook` in the experiment drivers) to
        price the constrained arm, or leave it unset to price the construction
        itself.

        Args:
            graph: the request's task graph.
            snapshot: the frozen state to price against.
            spec: the active control specification; its ``epsilon_sec`` defines
                ``N_sec`` and its ``tier_mask`` restricts every task.
            task_classes: task-to-class map for a class-keyed ``tier_mask``.
            admissible_hosts: optional ``(task, partial_assignment) -> hosts``
                admission hook; when given, candidates are repaired into it.
            minimum_hosts: how many distinct actors a plan must use to count as
                distributed. Defaults to 2; must be at least 2, because a
                one-actor plan is the fused placement this method exists to
                avoid.

        Returns:
            The cheapest candidate's :class:`DistributedPlan`, with its exact
            placement, predicted makespan, construction name and the actors it
            spans.

        Raises:
            GateError: a malformed argument, or no candidate spans
                ``minimum_hosts`` actors (e.g. one verified actor, one task, or a
                mask that forbids every cross-host plan). A single-host plan is
                never returned as a fallback.
            NoTrustedActorError: no actor is security-verified.
            CertificationError: the graph/snapshot/spec types are wrong.
        """
        if not isinstance(graph, TaskGraph):
            raise GateError(
                f"graph must be a TaskGraph, got {type(graph).__name__}"
            )
        if not isinstance(snapshot, TwinSnapshot):
            raise GateError(
                f"snapshot must be a TwinSnapshot, got {type(snapshot).__name__}"
            )
        if not isinstance(spec, ControlSpec):
            raise GateError(
                f"spec must be a ControlSpec, got {type(spec).__name__}"
            )
        if (
            isinstance(minimum_hosts, bool)
            or not isinstance(minimum_hosts, int)
            or minimum_hosts < 2
        ):
            raise GateError(
                "minimum_hosts must be an int >= 2: a one-host plan is a fused "
                f"placement, not a distributed one; got {minimum_hosts!r}"
            )
        feasibility = self._feasibility(graph, snapshot, spec, task_classes)
        trusted = feasibility.verified_hosts
        state = snapshot.state
        tasks = graph.task_names
        if len(trusted) < minimum_hosts or len(tasks) < minimum_hosts:
            raise GateError(
                "no genuinely distributed plan exists: the request has "
                f"{len(tasks)} task(s) over {len(trusted)} security-verified "
                f"actor(s), which cannot span the {minimum_hosts} distinct "
                "actors a distributed placement needs"
            )
        backend = TwinBackend(
            snapshot, graph, params=self._params, dispatch_mode="standard"
        )
        constructions = (
            ("round_robin", self._round_robin(graph, trusted, feasibility)),
            ("load_greedy", self._load_greedy(graph, state, trusted, feasibility)),
            (
                "fast_balanced",
                self._fast_balanced(graph, state, trusted, feasibility, k=2),
            ),
            (
                "fork_join",
                self._fork_join(
                    graph, state, trusted, feasibility, k=2, params=self._params
                ),
            ),
        )
        best: DistributedPlan | None = None
        evaluations = 0
        for label, construction in constructions:
            unconstrained_ms = float(backend._validated_makespan_ms(construction))
            evaluations += 1
            placement = construction
            if admissible_hosts is not None:
                placement = self._shield_repaired(
                    graph, state, trusted, feasibility, construction,
                    admissible_hosts,
                )
                if placement != construction:
                    evaluations += 1
            makespan = (
                unconstrained_ms
                if placement is construction
                else float(backend._validated_makespan_ms(placement))
            )
            hosts_used = tuple(sorted(set(placement.values())))
            if len(hosts_used) < minimum_hosts:
                # A construction (or its repair) collapsed onto one actor: that
                # is the fused placement, not a distributed baseline.
                continue
            candidate = DistributedPlan(
                placement=dict(placement),
                makespan_ms=makespan,
                construction=label,
                hosts_used=hosts_used,
                evaluations=1,
                shield_checked=admissible_hosts is not None,
                unconstrained_makespan_ms=unconstrained_ms,
            )
            if best is None or (
                candidate.makespan_ms, candidate.construction
            ) < (best.makespan_ms, best.construction):
                best = candidate
        if best is None:
            raise GateError(
                "no genuinely distributed plan exists for this request: every "
                "one of the gate's four distributed constructions collapses onto "
                f"fewer than {minimum_hosts} actors under the security mask"
                + (
                    " and the shield's admission rule"
                    if admissible_hosts is not None
                    else ""
                )
                + ". Pricing such a plan as the 'always distribute' baseline "
                "would conflate single-host and distributed execution."
            )
        return DistributedPlan(
            placement=dict(best.placement),
            makespan_ms=float(best.makespan_ms),
            construction=best.construction,
            hosts_used=best.hosts_used,
            evaluations=evaluations,
            shield_checked=best.shield_checked,
            unconstrained_makespan_ms=best.unconstrained_makespan_ms,
        )

    # -- helpers ---------------------------------------------------------

    def _feasibility(
        self,
        graph: TaskGraph,
        snapshot: TwinSnapshot,
        spec: ControlSpec,
        task_classes: Mapping[str, str] | None = None,
    ) -> Feasibility:
        """``N_sec`` and the per-task candidate lists; refuses when empty."""
        try:
            return feasible_hosts(
                graph, snapshot, spec, task_classes=task_classes
            )
        except CertificationError as error:
            raise NoTrustedActorError(str(error)) from error

    def _fused_ms(
        self, backend: TwinBackend, placement: Mapping[str, str]
    ) -> float:
        """Fused-mode makespan of a single-host placement, in milliseconds."""
        try:
            return backend._validated_makespan_ms(placement, dispatch_mode="fused")
        except ValueError as error:  # pragma: no cover - placements are 1 host
            raise GateError(f"fused counterfactual failed: {error}") from error

    @staticmethod
    def _all_on(graph: TaskGraph, host: str) -> dict[str, str]:
        return {task: host for task in graph._task_names}

    @staticmethod
    def _topological_depth(graph: TaskGraph) -> int:
        depth_by_task: dict[str, int] = {}
        parents_map = graph._parents
        for task in graph._topological_order:
            parents = parents_map[task]
            if not parents:
                depth_by_task[task] = 1
            else:
                depth_by_task[task] = 1 + max(
                    depth_by_task[parent] for parent in parents
                )
        return max(depth_by_task.values(), default=0)

    @staticmethod
    def _round_robin(
        graph: TaskGraph,
        hosts: Sequence[str],
        feasibility: Feasibility,
    ) -> dict[str, str]:
        """Cycle through the hosts a task is *permitted* on, not through all of them."""
        trusted_set = set(hosts)
        hosts_by_task = feasibility.hosts_by_task
        assignment: dict[str, str] = {}
        cursor = 0
        for task in graph._task_names:
            allowed = [
                host for host in hosts_by_task[task] if host in trusted_set
            ]
            if not allowed:  # pragma: no cover - feasible_hosts guarantees non-empty
                raise GateError(f"no verified actor is permitted for task {task!r}")
            assignment[task] = allowed[cursor % len(allowed)]
            cursor += 1
        return assignment

    @staticmethod
    def _load_greedy(
        graph: TaskGraph,
        state: ContinuumState,
        hosts: Sequence[str],
        feasibility: Feasibility,
    ) -> dict[str, str]:
        """Place each task where the resulting projected load is lowest."""
        trusted_set = set(hosts)
        hosts_by_task = feasibility.hosts_by_task
        demands = graph._compute_ms_raw
        node_by_id = state._node_by_id
        rates = {h: float(node_by_id[h].service_rate) for h in trusted_set}
        base_loads = {
            h: float(node_by_id[h].queue_backlog_ms) / rates[h]
            for h in trusted_set
        }
        placed_demand = {h: 0.0 for h in trusted_set}
        queues = {h: float(node_by_id[h].queue_backlog_ms) for h in trusted_set}
        assignment: dict[str, str] = {}
        for task in graph._topological_order:
            demand = demands[task]
            best_host: str | None = None
            best_load = math.inf
            for host in hosts_by_task[task]:
                if host not in trusted_set:
                    continue
                load = base_loads[host] + demand / rates[host]
                if best_host is None or (load, host) < (best_load, best_host):
                    best_host, best_load = host, load
            if best_host is None:  # pragma: no cover - guaranteed non-empty
                raise GateError(f"no verified actor for task {task!r}")
            assignment[task] = best_host
            placed_demand[best_host] += demand
            base_loads[best_host] = (
                queues[best_host] + placed_demand[best_host]
            ) / rates[best_host]
        return assignment

    @staticmethod
    def _fast_balanced(
        graph: TaskGraph,
        state: ContinuumState,
        hosts: Sequence[str],
        feasibility: Feasibility,
        *,
        k: int = 2,
    ) -> dict[str, str]:
        """Greedy placement restricted to the ``k`` fastest verified actors."""
        trusted_set = set(hosts)
        hosts_by_task = feasibility.hosts_by_task
        demands = graph._compute_ms_raw
        node_by_id = state._node_by_id
        rates = {h: float(node_by_id[h].service_rate) for h in trusted_set}
        queues = {h: float(node_by_id[h].queue_backlog_ms) for h in trusted_set}
        base_loads = {h: queues[h] / rates[h] for h in trusted_set}
        placed_demand = {h: 0.0 for h in trusted_set}
        top_k = max(1, int(k))
        assignment: dict[str, str] = {}
        for task in graph._topological_order:
            options = [
                host for host in hosts_by_task[task] if host in trusted_set
            ]
            if not options:  # pragma: no cover - feasible_hosts guarantees non-empty
                raise GateError(f"no verified actor is permitted for task {task!r}")
            options.sort(key=lambda host: (-rates[host], host))
            options = options[:top_k]
            demand = demands[task]
            best_host: str | None = None
            best_load = math.inf
            for host in options:
                load = base_loads[host] + demand / rates[host]
                if best_host is None or (load, host) < (best_load, best_host):
                    best_host, best_load = host, load
            assert best_host is not None
            assignment[task] = best_host
            placed_demand[best_host] += demand
            base_loads[best_host] = (
                queues[best_host] + placed_demand[best_host]
            ) / rates[best_host]
        return assignment

    @staticmethod
    def _fork_join(
        graph: TaskGraph,
        state: ContinuumState,
        hosts: Sequence[str],
        feasibility: Feasibility,
        *,
        k: int = 2,
        params: ModelParams = DEFAULT_PARAMS,
    ) -> dict[str, str]:
        """Balance maximal *chains* across the fastest permitted actors."""
        topological = graph._topological_order
        parents_map = graph._parents
        children_map = graph._children
        incoming_edges = graph._incoming_edges
        compute_raw = graph._compute_ms_raw
        sib_weighted = graph._concurrent_siblings_weighted
        node_by_id = state._node_by_id
        link_by_pair = state._link_by_pair
        hosts_by_task = feasibility.hosts_by_task
        trusted_set = set(hosts)
        dispatch = float(params.dispatch_ms)
        cno_factor = 1.0 + float(params.cno_overhead)
        contention_enabled = bool(params.contention_enabled)

        segments: list[list[str]] = []
        segment_of: dict[str, int] = {}
        for task in topological:
            parents = parents_map[task]
            parent = parents[0] if len(parents) == 1 else None
            continues = (
                parent is not None
                and len(children_map[parent]) == 1
                and segment_of.get(parent) is not None
                and segments[segment_of[parent]][-1] == parent
            )
            if continues:
                index = segment_of[parent]
                segments[index].append(task)
                segment_of[task] = index
            else:
                segments.append([task])
                segment_of[task] = len(segments) - 1

        rates = {h: float(node_by_id[h].service_rate) for h in trusted_set}
        queues = {h: float(node_by_id[h].queue_backlog_ms) for h in trusted_set}
        p_eff_map = {
            h: effective_parallelism(node_by_id[h], fused_single_worker=False)
            for h in trusted_set
        }
        top_k = max(1, int(k))

        permitted_sets: list[set[str]] = []
        ranked_base: list[list[str]] = []
        for segment in segments:
            allowed = [
                host
                for host in hosts
                if all(host in hosts_by_task[task] for task in segment)
            ]
            if not allowed:
                allowed = [
                    host
                    for host in hosts_by_task[segment[0]]
                    if host in trusted_set
                ]
            if not allowed:  # pragma: no cover - feasible_hosts guarantees non-empty
                raise GateError(
                    f"no verified actor is permitted for segment {segment!r}"
                )
            permitted_sets.append(set(allowed))
            allowed.sort(key=lambda host: (-rates[host], host))
            ranked_base.append(allowed[:top_k])

        assignment: dict[str, str] = {}
        finish: dict[str, float] = {}

        def projected(
            segment: Sequence[str], host: str
        ) -> tuple[float, dict[str, float]]:
            """Finish times if ``segment`` ran on ``host``; returns (last, all)."""
            trial = dict(assignment)
            local_finish = dict(finish)
            own: dict[str, float] = {}
            mu = rates[host]
            q_over_mu = queues[host] / mu
            p_eff = p_eff_map[host]
            for task in segment:
                trial[task] = host
                arrival = q_over_mu
                for parent, payload in incoming_edges[task]:
                    parent_finish = local_finish.get(parent)
                    if parent_finish is None:  # pragma: no cover - topological order
                        continue
                    parent_host = trial.get(parent)
                    if parent_host == host:
                        hop = 0.0
                    else:
                        link = link_by_pair.get((parent_host, host))
                        if link is None:
                            raise MissingLinkError(
                                f"no directed link {parent_host!r}->{host!r} in the "
                                "continuum state; add the LinkState instead of "
                                "assuming zero transfer time"
                            )
                        latency = float(link.latency_ms)
                        bandwidth = float(link.bandwidth_bytes_per_ms)
                        if payload > 0.0 and bandwidth <= 0.0:
                            raise DegenerateBandwidthError(
                                f"link {parent_host!r}->{host!r} has "
                                f"bandwidth_bytes_per_ms = {bandwidth} but carries "
                                f"{payload} bytes; model a dead link by removing it "
                                "from the state"
                            )
                        serialisation = (
                            0.0
                            if payload == 0.0
                            else payload
                            / (bandwidth * (1.0 - float(link.dos_degradation)))
                        )
                        hop = cno_factor * (latency + serialisation)
                    cand_arr = parent_finish + hop
                    if cand_arr > arrival:
                        arrival = cand_arr
                w_u = compute_raw[task]
                w_eff = w_u
                if contention_enabled:
                    weighted = sib_weighted[task]
                    if weighted:
                        sib = 0.0
                        for other, weight in weighted:
                            if trial.get(other) == host:
                                sib += weight
                        if sib != 0.0:
                            w_eff = max(w_u, (w_u + sib) / p_eff)
                t_comp = dispatch + w_eff / mu
                ft = arrival + t_comp
                local_finish[task] = ft
                own[task] = ft
            return local_finish[segment[-1]], own

        def schedule_once() -> None:
            for index, segment in enumerate(segments):
                options = list(ranked_base[index])
                perm_set = permitted_sets[index]
                for parent in parents_map[segment[0]]:
                    parent_host = assignment.get(parent)
                    if parent_host in perm_set and parent_host not in options:
                        options.append(parent_host)
                best_host: str | None = None
                best_key: tuple[float, float, str] | None = None
                best_own: dict[str, float] | None = None
                for option in options:
                    end_ms, own = projected(segment, option)
                    key = (end_ms, -rates[option], option)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_host = option
                        best_own = own
                assert best_host is not None and best_own is not None
                for task in segment:
                    assignment[task] = best_host
                finish.update(best_own)

        schedule_once()
        schedule_once()
        return {task: assignment[task] for task in graph._task_names}

    def repair_placement(
        self,
        graph: TaskGraph,
        snapshot: TwinSnapshot,
        spec: ControlSpec,
        placement: Mapping[str, str],
        *,
        task_classes: Mapping[str, str] | None = None,
        admissible_hosts: Callable[[str, Mapping[str, str]], Collection[str]]
        | None = None,
    ) -> dict[str, str]:
        """Move a distributed plan inside the shield's mask, publicly.

        The gate uses this internally to price the arm that will execute; the
        experiment drivers need it for the same reason, and a second
        implementation in a driver would be a second definition of the admission
        rule. With no ``admissible_hosts`` the plan is returned unchanged, so a
        caller that wants the unconstrained plan does not need a separate path.

        When ``admissible_hosts`` is omitted the caller must supply it or the call
        is a no-op; :meth:`repair_with_shield` is the convenience wrapper that
        builds it from a ``TwinShield``.
        """
        feasibility = self._feasibility(graph, snapshot, spec, task_classes)
        return self._shield_repaired(
            graph, snapshot.state, feasibility.verified_hosts, feasibility,
            placement, admissible_hosts,
        )

    def repair_with_shield(
        self,
        graph: TaskGraph,
        snapshot: TwinSnapshot,
        spec: ControlSpec,
        placement: Mapping[str, str],
        shield,
        *,
        task_classes: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Repair a plan with a real ``TwinShield``'s admission rule."""
        demands = graph.compute_ms
        return self.repair_placement(
            graph, snapshot, spec, placement,
            task_classes=task_classes,
            admissible_hosts=lambda task, partial: shield.admissible_hosts(
                task, partial, demands
            ),
        )

    @staticmethod
    def _shield_repaired(
        graph: TaskGraph,
        state: ContinuumState,
        hosts: Sequence[str],
        feasibility: Feasibility,
        placement: Mapping[str, str],
        admissible_hosts: Callable[[str, Mapping[str, str]], Collection[str]]
        | None,
    ) -> dict[str, str]:
        """Move a construction's plan inside the shield's mask, keeping its intent.

        A construction proposes a placement; this makes that placement one the
        distributed arm can actually execute. The rule is the shield's own: walk
        the DAG in topological order, keep the construction's host when the shield
        admits it there, and otherwise take the least-loaded admitted host the tier
        mask permits --- which is what ``LeastLoadPolicy`` does inside
        ``ShieldedLoop``, so the repaired plan is a plan the runtime would build.

        With no hook this is the identity, which is why the unconstrained reading
        of a decision is still available: it is the same code path with
        ``admissible_hosts=None``.
        """
        if admissible_hosts is None:
            return dict(placement)
        trusted_set = set(hosts)
        node_by_id = state._node_by_id
        demands = graph._compute_ms_raw
        rates = {h: float(node_by_id[h].service_rate) for h in state._host_ids}
        queues = {
            h: float(node_by_id[h].queue_backlog_ms) for h in state._host_ids
        }
        base_loads = {h: queues[h] / rates[h] for h in state._host_ids}
        placed_demand = {h: 0.0 for h in state._host_ids}
        repaired: dict[str, str] = {}
        for task in graph._topological_order:
            admitted = set(admissible_hosts(task, repaired))
            host = placement[task]
            demand = demands[task]
            if host not in admitted:
                options = [
                    candidate
                    for candidate in feasibility.hosts_by_task[task]
                    if candidate in trusted_set and candidate in admitted
                ]
                if not options:  # pragma: no cover - the shield always admits one
                    options = [
                        candidate for candidate in admitted if candidate in trusted_set
                    ]
                if not options:  # pragma: no cover - defensive
                    raise GateError(
                        f"the shield admits no host for task {task!r}; a repair "
                        "cannot be constructed"
                    )
                host = min(
                    options,
                    key=lambda candidate: (
                        base_loads[candidate] + demand / rates[candidate],
                        candidate,
                    ),
                )
            repaired[task] = host
            placed_demand[host] += demand
            base_loads[host] = (queues[host] + placed_demand[host]) / rates[host]
        return repaired

    @staticmethod
    def _named_placement(
        graph: TaskGraph, key: tuple[str, str] | None
    ) -> dict[str, str]:
        """Rebuild the distributed placement a decision refers to.

        ``key`` is ``(name, "host|host|...")`` as recorded when the candidates
        were scored, so the returned placement is provably the one whose
        makespan appears in ``gate_decision``.
        """
        if key is None:  # pragma: no cover - caller guards
            raise GateError("no distributed placement was scored")
        _, encoded = key
        chosen = encoded.split("|")
        if len(chosen) != len(graph.task_names):
            raise GateError(
                f"recorded placement has {len(chosen)} hosts for "
                f"{len(graph.task_names)} tasks"
            )
        return dict(zip(graph.task_names, chosen, strict=True))


def best_distributed_plan(
    gate: PramanaGate,
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    *,
    spec: ControlSpec,
    task_classes: Mapping[str, str] | None = None,
    admissible_hosts: Callable[[str, Mapping[str, str]], Collection[str]] | None = None,
    minimum_hosts: int = 2,
) -> DistributedPlan:
    """Module-level entry point to :meth:`PramanaGate.best_distributed_plan`.

    Exported so an experiment driver can price the distributed arm without
    inventing a second definition of "distributed" or of the shield's admission
    rule: the plan is built from the gate's own constructions, restricted to the
    security mask, and (when ``admissible_hosts`` is given) repaired into the
    shield's mask. See the method's docstring for the full contract and for why
    ``decide(...)["best_physical_ms"]`` is *not* a distributed baseline.
    """
    if not isinstance(gate, PramanaGate):
        raise GateError(f"gate must be a PramanaGate, got {type(gate).__name__}")
    return gate.best_distributed_plan(
        graph,
        snapshot,
        spec=spec,
        task_classes=task_classes,
        admissible_hosts=admissible_hosts,
        minimum_hosts=minimum_hosts,
    )


def online_gate_mdd_ms(
    *,
    sigma_fused_ms: float,
    sigma_dist_ms: float,
    alpha: float = DEFAULT_ALPHA,
    power: float = DEFAULT_POWER,
    n_comparisons: int = 1,
    one_sided_alpha: float | None = None,
) -> float:
    """Single-shot heteroscedastic online mode-routing detection floor ``MDD_gate``.

    Computes the single-shot (``n_s = 1``) detection floor separating fused
    single-host execution from distributed execution when the two arms exhibit
    distinct prediction/execution standard deviations:

    .. code-block:: text

        MDD_gate = (z_alpha + z_{1 - beta})
                   * sqrt(sigma_fused_ms**2 + sigma_dist_ms**2)

    where ``z_alpha = z_{1 - alpha / (2 * n_comparisons)}`` when
    ``one_sided_alpha is None`` (conservative default matching two-sided
    ``alpha / 2``) and ``z_alpha = z_{1 - one_sided_alpha / n_comparisons}``
    when ``one_sided_alpha`` is supplied explicitly.

    Quantiles use :func:`fogbus6_core.pramana.certificate.normal_quantile`
    (exact ``statistics.NormalDist().inv_cdf``). Returns ``0.0`` only when both
    ``sigma_fused_ms`` and ``sigma_dist_ms`` are ``0.0``.
    """
    for name, raw in (
        ("sigma_fused_ms", sigma_fused_ms),
        ("sigma_dist_ms", sigma_dist_ms),
    ):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise GateError(
                f"{name} must be numeric, got {type(raw).__name__}"
            )
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise GateError(
                f"{name} must be finite and non-negative, got {raw!r}"
            )
    for name, raw in (("alpha", alpha), ("power", power)):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise GateError(
                f"{name} must be numeric, got {type(raw).__name__}"
            )
        val = float(raw)
        if not math.isfinite(val) or not (0.0 < val < 1.0):
            raise GateError(f"{name} must lie in (0, 1), got {raw!r}")
    if one_sided_alpha is not None:
        if isinstance(one_sided_alpha, bool) or not isinstance(
            one_sided_alpha, (int, float)
        ):
            raise GateError(
                "one_sided_alpha must be numeric or None, got "
                f"{type(one_sided_alpha).__name__}"
            )
        one_sided_val = float(one_sided_alpha)
        if not math.isfinite(one_sided_val) or not (0.0 < one_sided_val < 1.0):
            raise GateError(
                f"one_sided_alpha must lie in (0, 1), got {one_sided_alpha!r}"
            )
    if (
        isinstance(n_comparisons, bool)
        or not isinstance(n_comparisons, int)
        or n_comparisons < 1
    ):
        raise GateError(
            f"n_comparisons must be an int >= 1, got {n_comparisons!r}"
        )
    sigma_f = float(sigma_fused_ms)
    sigma_d = float(sigma_dist_ms)
    if sigma_f == 0.0 and sigma_d == 0.0:
        return 0.0
    if one_sided_alpha is None:
        z_alpha = normal_quantile(
            1.0 - float(alpha) / (2.0 * float(n_comparisons))
        )
    else:
        z_alpha = normal_quantile(
            1.0 - float(one_sided_alpha) / float(n_comparisons)
        )
    z_beta = normal_quantile(float(power))
    return float((z_alpha + z_beta) * math.hypot(sigma_f, sigma_d))


def workload_scaled_gate_mdd_ms(
    predicted_fused_ms: float,
    predicted_dist_ms: float,
    *,
    rel_sigma_fused: float = 0.035,
    rel_sigma_dist: float = 0.085,
    sigma0_fused_ms: float = 0.35,
    sigma0_dist_ms: float = 0.55,
    alpha: float = DEFAULT_ALPHA,
    power: float = DEFAULT_POWER,
    n_comparisons: int = 1,
    one_sided_alpha: float | None = None,
) -> float:
    """Workload-scaled heteroscedastic online mode-routing floor ``MDD_gate(W)``.

    Scales each mode's noise standard deviation linearly with its predicted
    makespan:

    .. code-block:: text

        sigma_mode = sigma0_mode + rel_sigma_mode * max(0.0, predicted_mode_ms)

    and delegates to :func:`online_gate_mdd_ms` (forwarding ``one_sided_alpha``
    when provided). This matches variance to workload scale so sub-20 ms
    micro-chains and 150+ ms cascades each receive an appropriately calibrated
    single-shot detection floor.
    """
    for name, raw in (
        ("predicted_fused_ms", predicted_fused_ms),
        ("predicted_dist_ms", predicted_dist_ms),
    ):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise GateError(
                f"{name} must be numeric, got {type(raw).__name__}"
            )
        if not math.isfinite(float(raw)):
            raise GateError(f"{name} must be finite, got {raw!r}")
    for name, raw in (
        ("rel_sigma_fused", rel_sigma_fused),
        ("rel_sigma_dist", rel_sigma_dist),
        ("sigma0_fused_ms", sigma0_fused_ms),
        ("sigma0_dist_ms", sigma0_dist_ms),
    ):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise GateError(
                f"{name} must be numeric, got {type(raw).__name__}"
            )
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise GateError(
                f"{name} must be finite and non-negative, got {raw!r}"
            )
    sigma_fused = float(sigma0_fused_ms) + float(rel_sigma_fused) * max(
        0.0, float(predicted_fused_ms)
    )
    sigma_dist = float(sigma0_dist_ms) + float(rel_sigma_dist) * max(
        0.0, float(predicted_dist_ms)
    )
    return online_gate_mdd_ms(
        sigma_fused_ms=sigma_fused,
        sigma_dist_ms=sigma_dist,
        alpha=alpha,
        power=power,
        n_comparisons=n_comparisons,
        one_sided_alpha=one_sided_alpha,
    )


def evaluate_placement_ms(
    graph: TaskGraph,
    placement: Mapping[str, str],
    snapshot: TwinSnapshot,
    *,
    params: ModelParams = DEFAULT_PARAMS,
    dispatch_mode: str = "standard",
) -> float:
    """``J_phys`` of one placement under the snapshot, in milliseconds.

    A thin convenience wrapper over ``evaluate_makespan`` for callers that want
    to check a gate decision against the full evaluation (the tests do exactly
    that); the gate itself goes through ``TwinBackend`` so calibration overrides
    are honoured.
    """
    if not isinstance(snapshot, TwinSnapshot):  # pragma: no cover - guard
        raise GateError("snapshot must be a TwinSnapshot")
    return float(
        evaluate_makespan(
            graph,
            placement,
            snapshot.state,
            params=params,
            dispatch_mode=dispatch_mode,
        ).makespan_ms
    )


def realized_mode_gain_ms(
    graph: TaskGraph,
    committed_placement: Mapping[str, str] | Placement,
    committed_mode: str,
    fused_placement: Mapping[str, str] | Placement | None,
    live_snapshot: TwinSnapshot,
    *,
    params: ModelParams = DEFAULT_PARAMS,
) -> float:
    """Realized post-failover mode gain ``g'`` (Algorithm 1, Line 28).

    Evaluates the committed placement against the best fused counterfactual on
    ``live_snapshot``:

    * returns ``math.nan`` when ``fused_placement is None`` (no single-host
      fused counterfactual was feasible);
    * returns ``0.0`` when ``committed_mode`` is ``RoutingMode.FUSED_FAST_PATH``
      (or ``"fused"``);
    * otherwise returns
      ``J_fused(graph, fused_placement, live_snapshot.state) -
      J_standard(graph, committed_placement, live_snapshot.state)``.
    """
    if not isinstance(graph, TaskGraph):
        raise GateError(
            f"graph must be a TaskGraph, got {type(graph).__name__}"
        )
    if not isinstance(live_snapshot, TwinSnapshot):
        raise GateError(
            f"live_snapshot must be a TwinSnapshot, got {type(live_snapshot).__name__}"
        )
    if not isinstance(params, ModelParams):
        raise GateError(
            f"params must be a ModelParams, got {type(params).__name__}"
        )
    if fused_placement is None:
        return math.nan
    if committed_mode in (RoutingMode.FUSED_FAST_PATH, "fused"):
        return 0.0
    fused_ms = evaluate_makespan(
        graph,
        fused_placement,
        live_snapshot.state,
        params=params,
        dispatch_mode="fused",
    ).makespan_ms
    committed_ms = evaluate_makespan(
        graph,
        committed_placement,
        live_snapshot.state,
        params=params,
        dispatch_mode="standard",
    ).makespan_ms
    return float(fused_ms - committed_ms)

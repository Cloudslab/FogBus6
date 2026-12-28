"""Shared plumbing for the external comparison arms.

This package implements the independent placement methods the FogBus6
manuscript compares against, plus the certificate audit that applies the
paper's own decision rule to their decisions.  It is deliberately separate from
the E-series drivers: an external arm is a *policy* first, and an experiment
only once the policy is tested against the twin's contract.

The four rules every arm obeys
-------------------------------

1. **No oracle access.**  An arm receives the DAG, the snapshot and the
   specification (including the residency mask), and returns a placement.  It is
   never handed the candidate set's makespans; HEFT and RT-SANE may call the
   same twin evaluators the certificate uses, because that is the model every
   arm is entitled to, but they must search for their own placement.
2. **The mask is binding.**  A returned placement must assign every task and
   must use only hosts the task's residency/security mask allows.  A violation
   is a failed arm, not a placement to repair silently.
3. **Twin provenance.**  Everything this package computes from the emulated
   state is `twin`; nothing here is a live measurement.  The smoke driver labels
   its envelope accordingly.
4. **Disclosed adaptation.**  Each module states where it departs from the
   published method (for example, HEFT's host-availability term is omitted
   because the twin models occupancy as contention, not as a serial machine).

Public entry points
-------------------

``build_candidate_set``
    Enumerate (or sample) the placements the certificate graded, in the same
    order and with the same sampling rule as ``pramana.certify``.
``placements_from_report``
    Rebuild that set from a ``CertificateReport`` without re-running the
    certificate, so an audit cannot disagree with the report it audits.
``validate_placement``
    The admissibility check every arm's output passes before it is scored.
``ExternalPolicy``
    The protocol the four arms implement.

The candidate-set reconstruction is intentionally a reimplementation of the
certificate's private ``_placement_set``; ``tests/test_external_arms.py`` pins
it against the report's own ``space_size``/``evaluated`` counts and, for the
fused family, against the intersection rule, so the two cannot drift silently.
"""

from __future__ import annotations

import math
import random
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

REPO = Path(__file__).resolve().parents[3]
RUNTIME = REPO / "fogbus6" if (REPO / "fogbus6" / "fogbus6_core").is_dir() else REPO
for _path in (REPO / "experiments", RUNTIME):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from fogbus6_core.contracts import (  # noqa: E402
    CertificateReport,
    ContinuumState,
    ControlSpec,
    TwinSnapshot,
)
from fogbus6_core.pramana import (  # noqa: E402
    Feasibility,
    PlacementMetrics,
    feasible_hosts,
    placement_metrics,
    placement_space_size,
)
from fogbus6_core.pramana.certificate import (  # noqa: E402
    HARD_ENUMERATION_CEILING,
)
from fogbus6_core.twin import (  # noqa: E402
    DEFAULT_PARAMS,
    ModelParams,
    TaskGraph,
    evaluate_makespan,
    service_time_ms,
    transfer_time_ms,
)

PLACEMENT_FAMILIES = ("all", "fused")


class ExternalArmError(ValueError):
    """An arm's input or output violates the comparison contract."""


# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CandidateSet:
    """The placements the certificate graded, with their twin makespans.

    ``makespans_ms`` is the twin's form-A makespan (the multiplicative-rate
    physics the runtime actually evaluates), one value per placement.  It is
    the audit's ground truth; the certificate's Delta interval additionally
    carries the additive form, which is why the verdict is not re-derived from
    this list alone.
    """

    placements: tuple[Mapping[str, str], ...]
    makespans_ms: tuple[float, ...]
    space_size: int
    sampled: bool
    rng_seed: int | None = None

    def __post_init__(self) -> None:
        if len(self.placements) != len(self.makespans_ms):
            raise ExternalArmError(
                "placements and makespans must have the same length"
            )
        if not self.placements:
            raise ExternalArmError("a candidate set needs at least one placement")
        if self.space_size < len(self.placements):
            raise ExternalArmError(
                "space_size cannot be smaller than the evaluated set"
            )

    def __len__(self) -> int:
        return len(self.placements)

    @property
    def oracle_index(self) -> int:
        return min(
            range(len(self.placements)),
            key=lambda index: self.makespans_ms[index],
        )

    @property
    def oracle_ms(self) -> float:
        return self.makespans_ms[self.oracle_index]

    def index_of(self, placement: Mapping[str, str]) -> int | None:
        target = {str(key): str(value) for key, value in placement.items()}
        for index, candidate in enumerate(self.placements):
            if dict(candidate) == target:
                return index
        return None

    def regret_ms(self, placement: Mapping[str, str]) -> float:
        """True makespan above the enumerated oracle; raises if not in the set.

        An arm that returns a placement outside the certificate's set has
        stepped outside the comparison (usually by ignoring the mask); the
        caller must treat that as an arm failure rather than score it.
        """
        index = self.index_of(placement)
        if index is None:
            raise ExternalArmError(
                "placement is not in the certificate's candidate set; an arm "
                "must choose from the set it was certified against"
            )
        return float(self.makespans_ms[index] - self.oracle_ms)


@dataclass(frozen=True, slots=True)
class ArmDecision:
    """One arm's answer for one request, with its own bookkeeping.

    ``security_violations`` counts tasks the arm placed on a host its declared
    security class forbids.  ``deadline_ms`` and ``deadline_met_estimate`` are
    the arm's *own* estimate; the driver scores the true makespan against the
    same deadline, so an arm is never graded on a number it produced.
    """

    arm: str
    placement: Mapping[str, str]
    decision_ms: float
    security_violations: int = 0
    deadline_ms: float | None = None
    deadline_met_estimate: bool | None = None
    notes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.arm:
            raise ExternalArmError("ArmDecision.arm must be non-empty")
        if not self.placement:
            raise ExternalArmError("ArmDecision.placement must be non-empty")
        if not math.isfinite(float(self.decision_ms)) or self.decision_ms < 0.0:
            raise ExternalArmError("decision_ms must be finite and non-negative")
        if self.security_violations < 0:
            raise ExternalArmError("security_violations must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "placement": dict(self.placement),
            "decision_ms": float(self.decision_ms),
            "security_violations": int(self.security_violations),
            "deadline_ms": self.deadline_ms,
            "deadline_met_estimate": self.deadline_met_estimate,
            "notes": dict(self.notes),
        }


@runtime_checkable
class ExternalPolicy(Protocol):
    """The interface every external arm implements.

    ``place`` must be pure with respect to the snapshot: it may keep learned
    weights, but it may not read the runtime's registries or the certificate's
    candidate set.  The returned placement must satisfy
    :func:`validate_placement`.
    """

    name: str

    def place(
        self,
        graph: TaskGraph,
        snapshot: TwinSnapshot,
        spec: ControlSpec,
        *,
        task_classes: Mapping[str, str] | None = None,
        deadline_ms: float | None = None,
    ) -> ArmDecision:
        ...


# ---------------------------------------------------------------------------
# workload/spec plumbing
# ---------------------------------------------------------------------------


def spec_for_workload(
    base: ControlSpec,
    workload: Any,
    *,
    spec_id: str | None = None,
) -> ControlSpec:
    """Return the certificate specification a workload's mask requires.

    This is the same construction ``certificate_population.py`` uses: a
    workload with tier constraints is certified with those constraints, and a
    workload without them keeps the base spec.  Keeping it in one helper means
    an arm and the certificate cannot disagree about the mask they were given.
    """
    from dataclasses import replace

    spec = (
        replace(base, tier_mask=dict(workload.tier_constraints))
        if getattr(workload, "tier_constraints", None)
        else base
    )
    if spec_id is not None:
        spec = replace(spec, spec_id=spec_id)
    return spec


def task_classes_for(workload: Any) -> Mapping[str, str] | None:
    """The class map a class-keyed mask needs, or ``None`` when it has none."""
    if getattr(workload, "tier_constraints", None):
        return dict(workload.task_classes)
    return None


# ---------------------------------------------------------------------------
# candidate set: enumeration, sampling and reconstruction
# ---------------------------------------------------------------------------


def _decode_index(
    index: int, tasks: Sequence[str], options: Sequence[Sequence[str]]
) -> dict[str, str]:
    """Mixed-radix decode; the last task varies fastest, matching ``product``."""
    chosen: list[str] = []
    remainder = index
    for hosts in reversed(options):
        remainder, digit = divmod(remainder, len(hosts))
        chosen.append(hosts[digit])
    chosen.reverse()
    return dict(zip(tasks, chosen, strict=True))


def _fused_hosts(feasibility: Feasibility) -> tuple[str, ...]:
    """Hosts permitted for every task, in the certificate's sorted order."""
    permitted: set[str] | None = None
    for options in feasibility.hosts_by_task.values():
        allowed = set(options)
        permitted = allowed if permitted is None else permitted & allowed
        if not permitted:
            return ()
    return tuple(sorted(permitted or ()))


def _placement_indices(
    *,
    space_size: int,
    evaluated: int,
    sampled: bool,
    rng_seed: int | None,
) -> tuple[int, ...]:
    if not sampled:
        if evaluated != space_size:
            raise ExternalArmError(
                "an enumerated candidate set must evaluate every placement: "
                f"evaluated {evaluated}, space {space_size}"
            )
        return tuple(range(space_size))
    if rng_seed is None:
        raise ExternalArmError("a sampled set must carry its rng seed")
    if evaluated < 1 or evaluated > space_size:
        raise ExternalArmError(
            f"sampled count {evaluated} is outside [1, {space_size}]"
        )
    rng = random.Random(int(rng_seed))
    return tuple(sorted(rng.sample(range(space_size), evaluated)))


def build_candidate_set(
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    spec: ControlSpec,
    *,
    task_classes: Mapping[str, str] | None = None,
    family: str = "all",
    placement_sample_limit: int | None = 1500,
    rng_seed: int = 0,
    params: ModelParams = DEFAULT_PARAMS,
) -> CandidateSet:
    """Enumerate or sample the certificate's candidate set, with makespans.

    Mirrors ``pramana.certificate._placement_set`` exactly: product order over
    the per-task candidate lists for ``family="all"``, the sorted intersection
    for ``family="fused"``, and the certificate's own
    ``sorted(random.Random(seed).sample(range(space), count))`` when a limit is
    given.  ``placement_sample_limit=None`` refuses to sample, as the
    certificate does.
    """
    if family not in PLACEMENT_FAMILIES:
        raise ExternalArmError(
            f"family must be one of {PLACEMENT_FAMILIES}, got {family!r}"
        )
    feasibility = feasible_hosts(
        graph, snapshot, spec, task_classes=task_classes
    )
    tasks = graph.task_names
    if family == "fused":
        hosts = _fused_hosts(feasibility)
        if not hosts:
            raise ExternalArmError(
                "the fused candidate family is empty: no host is permitted for "
                "every task under the residency mask"
            )
        placements = tuple({task: host for task in tasks} for host in hosts)
        space_size = len(placements)
        sampled = False
        indices: tuple[int, ...] = tuple(range(space_size))
        seed_used = None
    else:
        options = [feasibility.hosts_by_task[task] for task in tasks]
        space_size = placement_space_size(feasibility.hosts_by_task)
        if placement_sample_limit is not None and (
            isinstance(placement_sample_limit, bool)
            or not isinstance(placement_sample_limit, int)
            or placement_sample_limit < 1
        ):
            raise ExternalArmError(
                "placement_sample_limit must be a positive int or None"
            )
        if placement_sample_limit is None:
            if space_size > HARD_ENUMERATION_CEILING:
                raise ExternalArmError(
                    f"the feasible space is {space_size} placements; pass a "
                    "sample limit, as the certificate requires"
                )
            evaluated = space_size
            sampled = False
            seed_used = None
        elif space_size <= placement_sample_limit:
            evaluated = space_size
            sampled = False
            seed_used = None
        else:
            evaluated = min(placement_sample_limit, space_size)
            sampled = True
            seed_used = int(rng_seed)
        indices = _placement_indices(
            space_size=space_size,
            evaluated=evaluated,
            sampled=sampled,
            rng_seed=seed_used,
        )
        placements = tuple(
            _decode_index(index, tasks, options) for index in indices
        )
    makespans = tuple(
        float(evaluate_makespan(graph, placement, snapshot.state, params=params)
              .makespan_ms)
        for placement in placements
    )
    return CandidateSet(
        placements=placements,
        makespans_ms=makespans,
        space_size=space_size,
        sampled=sampled,
        rng_seed=seed_used,
    )


def placements_from_report(
    report: CertificateReport,
    graph: TaskGraph,
) -> tuple[tuple[Mapping[str, str], ...], int, bool, int | None]:
    """Rebuild the exact placement list a ``CertificateReport`` graded.

    Returns ``(placements, space_size, sampled, rng_seed)`` and does **not**
    evaluate them; the caller adds makespans.  The rebuild uses the report's own
    recorded ``placement_set`` and ``feasibility`` blocks, so it is an audit of
    what the certificate actually did rather than a second guess at it.

    Raises ``ExternalArmError`` if the report lacks the replay detail, which
    would make the audit untraceable.
    """
    detail = getattr(report, "detail", None) or {}
    placement_set = detail.get("placement_set")
    feasibility = detail.get("feasibility")
    if not isinstance(placement_set, Mapping) or not isinstance(
        feasibility, Mapping
    ):
        raise ExternalArmError(
            "CertificateReport.detail is missing placement_set/feasibility; "
            "the certificate must be built by pramana.certify with detail on"
        )
    hosts_by_task = feasibility.get("hosts_by_task")
    if not isinstance(hosts_by_task, Mapping):
        raise ExternalArmError("report.detail['feasibility']['hosts_by_task'] missing")
    space_size = int(placement_set.get("space_size", 0))
    evaluated = int(placement_set.get("evaluated", 0))
    sampled = bool(placement_set.get("sampled", False))
    rng_seed = placement_set.get("rng_seed")
    family = str((detail.get("replay") or {}).get("candidate_family", "all"))
    tasks = graph.task_names
    if family == "fused":
        permitted: set[str] | None = None
        for task in tasks:
            options = tuple(str(host) for host in hosts_by_task[task])
            permitted = set(options) if permitted is None else permitted & set(options)
            if not permitted:
                raise ExternalArmError(
                    "the report says fused, but its per-task candidate lists "
                    "have an empty intersection"
                )
        hosts = tuple(sorted(permitted or ()))
        placements = tuple({task: host for task in tasks} for host in hosts)
        if len(placements) != evaluated or space_size != evaluated:
            raise ExternalArmError(
                "fused reconstruction disagrees with the report: "
                f"rebuilt {len(placements)}, report evaluated {evaluated}, "
                f"space {space_size}"
            )
        return placements, space_size, False, None
    options = [tuple(str(host) for host in hosts_by_task[task]) for task in tasks]
    indices = _placement_indices(
        space_size=space_size,
        evaluated=evaluated,
        sampled=sampled,
        rng_seed=rng_seed,
    )
    placements = tuple(_decode_index(index, tasks, options) for index in indices)
    return placements, space_size, sampled, rng_seed


def candidate_set_from_report(
    report: CertificateReport,
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    *,
    params: ModelParams = DEFAULT_PARAMS,
) -> CandidateSet:
    """Rebuild the graded set and attach the twin's form-A makespans."""
    placements, space_size, sampled, rng_seed = placements_from_report(
        report, graph
    )
    makespans = tuple(
        float(evaluate_makespan(graph, placement, snapshot.state, params=params)
              .makespan_ms)
        for placement in placements
    )
    return CandidateSet(
        placements=placements,
        makespans_ms=makespans,
        space_size=space_size,
        sampled=sampled,
        rng_seed=rng_seed,
    )


# ---------------------------------------------------------------------------
# scoring and validation
# ---------------------------------------------------------------------------


def validate_placement(
    graph: TaskGraph,
    placement: Mapping[str, str],
    feasibility: Feasibility,
) -> dict[str, str]:
    """Check every task is assigned once and only to a permitted host.

    Returns the placement as a plain ``dict`` so a later mutation of the arm's
    object cannot change the audit.  Raises ``ExternalArmError`` with the
    offending task/host; an arm that ignores the mask must fail loudly.
    """
    if not isinstance(placement, Mapping):
        raise ExternalArmError(
            f"placement must be a mapping, got {type(placement).__name__}"
        )
    assigned = {str(task): str(host) for task, host in placement.items()}
    expected = set(graph.task_names)
    missing = sorted(expected - set(assigned))
    extra = sorted(set(assigned) - expected)
    if missing or extra:
        raise ExternalArmError(
            f"placement task set mismatch; missing {missing}, extra {extra}"
        )
    for task in graph.task_names:
        host = assigned[task]
        allowed = feasibility.hosts_by_task[task]
        if host not in allowed:
            raise ExternalArmError(
                f"task {task!r} placed on {host!r}, which is not in its "
                f"candidate list {tuple(allowed)}; the mask is binding"
            )
    return assigned


def evaluate_placement_ms(
    graph: TaskGraph,
    placement: Mapping[str, str],
    state: ContinuumState,
    *,
    params: ModelParams = DEFAULT_PARAMS,
) -> float:
    """The twin's form-A makespan for one placement, in milliseconds."""
    return float(
        evaluate_makespan(graph, placement, state, params=params).makespan_ms
    )


def arm_metrics(
    graph: TaskGraph,
    placement: Mapping[str, str],
    snapshot: TwinSnapshot,
    *,
    params: ModelParams = DEFAULT_PARAMS,
) -> PlacementMetrics:
    """The certificate's per-placement metrics record for one arm's answer."""
    report = evaluate_makespan(graph, placement, snapshot.state, params=params)
    return placement_metrics(graph, placement, report, snapshot.state)


def timed(func, *args, **kwargs):
    """Call ``func`` and return ``(result, wall_ms)`` with a monotonic clock."""
    started = time.perf_counter()
    result = func(*args, **kwargs)
    return result, (time.perf_counter() - started) * 1000.0


# ---------------------------------------------------------------------------
# small model helpers shared by the heuristic arms
# ---------------------------------------------------------------------------


def host_options(
    feasibility: Feasibility, task: str
) -> tuple[str, ...]:
    """The task's admissible hosts, in the certificate's order."""
    return tuple(feasibility.hosts_by_task[task])


def service_estimate_ms(
    graph: TaskGraph,
    task: str,
    host: str,
    partial: Mapping[str, str],
    state: ContinuumState,
    *,
    params: ModelParams = DEFAULT_PARAMS,
) -> float:
    """The twin's contention-aware service time for one task on one host.

    ``partial`` is the assignment built so far; co-located siblings already
    placed are charged exactly as the twin charges them.  This is the estimate
    HEFT and RT-SANE use, so neither arm is handicapped by a cruder compute
    model than the certificate's.
    """
    assignment = dict(partial)
    assignment.setdefault(task, host)
    return float(
        service_time_ms(
            task, host, assignment, graph, state, params=params
        )
    )


def transfer_estimate_ms(
    graph: TaskGraph,
    src: str,
    dst: str,
    src_host: str,
    dst_host: str,
    state: ContinuumState,
    *,
    params: ModelParams = DEFAULT_PARAMS,
) -> float:
    """The twin's transfer time for one dependency, in milliseconds."""
    return float(
        transfer_time_ms(
            src_host,
            dst_host,
            graph.edge_bytes(src, dst),
            state,
            params=params,
        )
    )


def earliest_finish_ms(
    graph: TaskGraph,
    task: str,
    host: str,
    placement: Mapping[str, str],
    finish: Mapping[str, float],
    state: ContinuumState,
    *,
    params: ModelParams = DEFAULT_PARAMS,
) -> float:
    """Finish time if ``task`` runs on ``host`` after its already-placed parents.

    This is the twin's readiness recurrence (the longest parent path plus the
    transfer, then the service time); it deliberately has no host-availability
    term, because the twin models occupancy as contention inside the service
    time.  HEFT, CPOP and RT-SANE share it so their estimates differ only in the
    search rule, not in the physics.
    """
    ready = 0.0
    for parent in graph.parents(task):
        parent_host = placement[parent]
        ready = max(
            ready,
            finish[parent]
            + transfer_estimate_ms(
                graph, parent, task, parent_host, host, state, params=params
            ),
        )
    service = service_estimate_ms(
        graph, task, host, placement, state, params=params
    )
    return ready + service


__all__ = [
    "ArmDecision",
    "CandidateSet",
    "ExternalArmError",
    "ExternalPolicy",
    "PLACEMENT_FAMILIES",
    "arm_metrics",
    "build_candidate_set",
    "earliest_finish_ms",
    "candidate_set_from_report",
    "evaluate_placement_ms",
    "host_options",
    "placements_from_report",
    "service_estimate_ms",
    "spec_for_workload",
    "task_classes_for",
    "timed",
    "transfer_estimate_ms",
    "validate_placement",
]

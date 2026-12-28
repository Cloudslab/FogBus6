"""RT-SANE: the external security-aware, deadline-aware scheduler.

Reimplementation of

    A. Singh, N. Auluck, O. Rana, A. Jones, S. Nepal, "Scheduling real-time
    security aware tasks in fog networks," IEEE TSC 14(6):1981-1994, 2021.

The published model tags each job ``private``, ``semi-private`` or ``public``
and each host ``trusted``, ``semi-trusted`` or ``untrusted``.  Private jobs run
only on trusted hosts, semi-private jobs on trusted or semi-trusted hosts, and
public jobs anywhere; subject to those constraints the scheduler places for the
deadline (and otherwise for the earliest finish).

Adaptation to this apparatus
----------------------------

* **Tags come from the workload's residency mask.**  A task whose admissible
  hosts are all edge-tier is ``private``; one confined to edge+fog is
  ``semi-private``; anything that may reach cloud is ``public``.  This is the
  only faithful mapping available: the catalogue's classes are residency
  classes (raw PHI, derived PHI, aggregate), not the paper's three labels, and
  deriving the label from the mask keeps RT-SANE and the certificate looking at
  the same permitted hosts.  A caller may pass explicit ``tags`` instead; the
  tests use that to pin the three branches.
* **Tiers map to trust.**  edge = trusted, fog = semi-trusted, cloud =
  untrusted.  RT-SANE never reads the live security plane, an image digest, a
  risk score or a quarantine flag; that is the published method, and it is the
  difference the commit-time experiment measures.
* **One request, one deadline.**  The DAG's tasks inherit the request deadline;
  the arm orders them topologically and estimates finish with the twin's
  readiness recurrence, then chooses the most trusted host that meets the
  deadline (earliest finish if none does).  Without a deadline it chooses the
  earliest finish inside the trust class.
* **A mask-conflict fallback is recorded, not hidden.**  If the residency mask
  permits only hosts outside the task's trust class, no RT-SANE placement exists.
  The arm takes the least-exposed permitted host and counts a security
  violation, so the driver can report the conflict instead of crashing.

Like HEFT, this arm may call the twin's estimators (the model every arm gets) but
never sees the certificate's candidate set or its makespans.
"""

from __future__ import annotations

from collections.abc import Mapping

from external.base import (
    ArmDecision,
    earliest_finish_ms,
    timed,
    validate_placement,
)
from fogbus6_core.contracts import ControlSpec, TwinSnapshot
from fogbus6_core.pramana import feasible_hosts
from fogbus6_core.twin import DEFAULT_PARAMS, ModelParams, TaskGraph

#: Host tier -> trust class, in the paper's vocabulary.
TRUST_BY_TIER: Mapping[str, str] = {
    "edge": "trusted",
    "fog": "semi-trusted",
    "cloud": "untrusted",
}
#: Trust rank, low is more trusted (used for tie-breaks and fallbacks).
TRUST_RANK: Mapping[str, int] = {"edge": 0, "fog": 1, "cloud": 2}
#: Which tiers each job tag may use.
TIERS_BY_TAG: Mapping[str, frozenset[str]] = {
    "private": frozenset({"edge"}),
    "semi-private": frozenset({"edge", "fog"}),
    "public": frozenset({"edge", "fog", "cloud"}),
}
TAGS = tuple(TIERS_BY_TAG)


class RTSANEPolicy:
    """Security- and deadline-aware placement with static trust tags."""

    name = "RT-SANE"

    def __init__(
        self,
        *,
        tags: Mapping[str, str] | None = None,
        params: ModelParams = DEFAULT_PARAMS,
    ) -> None:
        self.tags = dict(tags or {})
        for task, tag in self.tags.items():
            if tag not in TIERS_BY_TAG:
                raise ValueError(
                    f"tag for {task!r} must be one of {TAGS}, got {tag!r}"
                )
        self.params = params

    def _tag_for(
        self,
        task: str,
        options: tuple[str, ...],
        snapshot: TwinSnapshot,
    ) -> str:
        if task in self.tags:
            return self.tags[task]
        tiers = {snapshot.state.node(host).tier for host in options}
        if tiers <= {"edge"}:
            return "private"
        if tiers <= {"edge", "fog"}:
            return "semi-private"
        return "public"

    def place(
        self,
        graph: TaskGraph,
        snapshot: TwinSnapshot,
        spec: ControlSpec,
        *,
        task_classes: Mapping[str, str] | None = None,
        deadline_ms: float | None = None,
    ) -> ArmDecision:
        def _solve() -> tuple[dict[str, str], int, dict[str, str], bool | None]:
            feasibility = feasible_hosts(
                graph, snapshot, spec, task_classes=task_classes
            )
            placement: dict[str, str] = {}
            finish: dict[str, float] = {}
            tag_by_task: dict[str, str] = {}
            violations = 0
            for task in graph.topological_order():
                options = feasibility.hosts_by_task[task]
                tag = self._tag_for(task, tuple(options), snapshot)
                tag_by_task[task] = tag
                permitted = TIERS_BY_TAG[tag]
                candidates = [
                    host
                    for host in options
                    if snapshot.state.node(host).tier in permitted
                ]
                if not candidates:
                    # No host satisfies both the residency mask and the trust
                    # class.  Take the least-exposed permitted host and record
                    # the conflict; the driver reports it as a violation.
                    violations += 1
                    candidates = sorted(
                        options,
                        key=lambda host: (
                            TRUST_RANK[snapshot.state.node(host).tier],
                            host,
                        ),
                    )[:1]
                scored = [
                    (
                        earliest_finish_ms(
                            graph,
                            task,
                            host,
                            placement,
                            finish,
                            snapshot.state,
                            params=self.params,
                        ),
                        host,
                    )
                    for host in candidates
                ]
                if deadline_ms is not None:
                    meeting = [entry for entry in scored if entry[0] <= deadline_ms]
                    pool = meeting or scored
                    # The trust class is a hard filter above; among hosts that
                    # meet both the mask and the deadline, the paper schedules
                    # for the deadline, so the earliest finish wins.  Trust is
                    # only the tie-break, not a preference that would send a
                    # public task to a slower edge host.
                    best_finish, best_host = min(
                        pool,
                        key=lambda entry: (
                            entry[0],
                            TRUST_RANK[snapshot.state.node(entry[1]).tier],
                        ),
                    )
                else:
                    best_finish, best_host = min(
                        scored,
                        key=lambda entry: (
                            entry[0],
                            TRUST_RANK[snapshot.state.node(entry[1]).tier],
                        ),
                    )
                placement[task] = best_host
                finish[task] = best_finish
            reached = (
                max(finish.values()) <= deadline_ms
                if deadline_ms is not None
                else None
            )
            return (
                validate_placement(graph, placement, feasibility),
                violations,
                tag_by_task,
                reached,
            )

        (placement, violations, tags, reached), elapsed = timed(_solve)
        return ArmDecision(
            arm=self.name,
            placement=placement,
            decision_ms=elapsed,
            security_violations=violations,
            deadline_ms=deadline_ms,
            deadline_met_estimate=reached,
            notes={
                "trust": dict(TRUST_BY_TIER),
                "tags": tags,
                "deadline_used": deadline_ms is not None,
                "security_model": "static tags at planning time; no live re-read",
            },
        )


__all__ = ["RTSANEPolicy", "TAGS", "TIERS_BY_TAG", "TRUST_BY_TIER"]

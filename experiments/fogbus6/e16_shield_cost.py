#!/usr/bin/env python3
"""E16: what does the load bound cost a policy that optimises latency instead?

A key evaluation question is whether the shield is only ever paired with
``LeastLoadPolicy``, which minimises the very statistic the shield bounds, so the
shield can never change its choice and the makespan price of shielding is never
measured. The paper said the same thing in its own words ("the driver has no
unshielded arm"). This driver adds the missing arm.

Design
======

Two policies, both deterministic and both driven through the same shield:

* ``least_load`` --- the reference policy, which minimises projected load, i.e.
  the shield's own statistic (this is the existing ``E2`` arm, kept as the
  control that shows the null);
* ``latency_greedy`` --- a *latency-optimising* policy: it places each task on
  the actor whose projected response time for that task, ``queue +
  demand/mu``, is smallest, without regard to the spread it creates. That is the
  unshielded behaviour a makespan-minimising scheduler has, and the review lists
  exactly this policy class (a makespan minimiser, or a DRL policy) as the one
  the shield has never been tested against.

Two arms per policy:

* **shielded**: the bound at the tested ``epsilon_load``, with the quantile
  fallback;
* **unshielded**: the same security and tier mask, with the load bound at
  ``1.0`` --- the loosest value Proposition 1 permits, which admits every
  security-verified actor and is therefore "no load bound" without also removing
  the security constraint.

For the unshielded plan the driver asks the shield, step by step, whether the
host the policy chose is one the bound at that ``epsilon_load`` would have
admitted; the count is the plan's bound violations. So the two numbers the
review asks for are measured, not argued: the violation reduction the shield buys
and the makespan it costs, across ``epsilon_load`` in ``[0.15, 1.00]``.

Run from this directory with the runtime's interpreter:

    /opt/fogbus6/.venv/bin/python e16_shield_cost.py

Writes ``results/e16_shield_cost.json``.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import ResultSet  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    WORKLOADS,
    ContinuumProfile,
    build_state,
    make_snapshot,
)
from fogbus6_core.intelligence.symbolic_advisor import (  # noqa: E402
    SymbolicAutoTunerPlugin,
)
from fogbus6_core.scheduler import (  # noqa: E402
    LeastLoadPolicy,
    ShieldedLoop,
    ShieldViolation,
    TwinShield,
)
from fogbus6_core.twin import evaluate_makespan  # noqa: E402

POPULATION = ("W1", "W2", "W3", "S08", "S41")

#: The registered grid, plus the loose end the review proposes.
BOUNDS = (0.15, 0.25, 0.35, 0.50, 0.65, 0.85, 1.00)

#: The bound's value when the arm is "unshielded": the loosest Proposition 1
#: permits, which admits every security-verified actor.
UNSHIELDED = 1.0


class LatencyGreedyPolicy:
    """Place each task where its own projected response time is smallest.

    ``queue + demand/mu`` is what a user waits for that task, so a scheduler that
    optimises latency and ignores balance picks its minimiser at every step. The
    loop places tasks in the graph's topological order and does not pass the task
    name to ``select_action``, so the policy is handed that order at construction
    and consumes it one step at a time; a policy that silently priced the previous
    task would be a different policy and is not what this driver measures.
    """

    name = "latency_greedy"

    def __init__(self, demands: Mapping[str, float], order: Sequence[str]) -> None:
        self._demands = {str(k): float(v) for k, v in demands.items()}
        self._order = tuple(str(task) for task in order)
        self._step = 0
        self._placed: dict[str, str] = {}

    @property
    def placed(self) -> Mapping[str, str]:
        return dict(self._placed)

    def select_action(
        self, digest: Any, shielded_action_mask: Sequence[bool]
    ) -> int:
        hosts = digest.hosts
        if len(shielded_action_mask) != len(hosts):
            raise ValueError(
                f"mask has {len(shielded_action_mask)} entries for {len(hosts)} hosts"
            )
        if self._step >= len(self._order):
            raise ShieldViolation(
                "the loop asked for more placements than the graph has tasks"
            )
        task = self._order[self._step]
        demand = self._demands.get(task, 0.0)
        best_index = -1
        best_key: tuple[float, int] | None = None
        for index, host in enumerate(hosts):
            if not shielded_action_mask[index]:
                continue
            rate = float(host["service_rate"])
            if rate <= 0.0:  # pragma: no cover - the contract forbids it
                continue
            latency = float(host["queue_backlog_ms"]) + demand / rate
            key = (latency, index)
            if best_key is None or key < best_key:
                best_index, best_key = index, key
        if best_index < 0:
            raise ShieldViolation(
                "the shield left no admissible actor, so no action can be chosen"
            )
        return best_index

    def choose(self, digest: Any, task: str, index: int) -> None:
        self._placed[str(task)] = str(digest.hosts[index]["host_id"])
        self._step += 1

    def observe_transition(self, transition: Any, is_virtual: bool) -> None:
        return None


def bound_violations(graph, placement: Mapping[str, str], state, demands, spec,
                     epsilon_load: float, *, security: Any = None,
                     task_classes: Mapping[str, str] | None = None) -> int:
    """Steps at which the chosen host violates the bound at ``epsilon_load``.

    The shield's own admission rule is asked, with the bound set to the value
    under test, whether it would have admitted the host an unshielded policy chose
    at that step. A violation is therefore a plan the shipped shield would have
    refused, not a statistic recomputed here.
    """
    bound_spec = replace(spec, epsilon_load=epsilon_load)
    shield = TwinShield(
        state, bound_spec, security=security,
        task_classes=dict(task_classes) if task_classes is not None else None,
    )
    partial: dict[str, str] = {}
    violations = 0
    for task in graph.topological_order():
        if placement[task] not in shield.admissible_hosts(task, partial, demands):
            violations += 1
        partial[task] = placement[task]
    return violations


def main() -> int:
    profile = ContinuumProfile.emulated()
    snapshot = make_snapshot(build_state(profile))
    base_spec = SymbolicAutoTunerPlugin().default_spec()

    rows: list[dict] = []
    for key in POPULATION:
        workload = WORKLOADS[key]
        graph = workload.graph
        demands = dict(graph.compute_ms)
        for epsilon_load in BOUNDS:
            shielded_spec = replace(base_spec, epsilon_load=epsilon_load)
            unshielded_spec = replace(base_spec, epsilon_load=UNSHIELDED)
            for policy_name in ("least_load", "latency_greedy"):
                for armed in ("shielded", "unshielded"):
                    spec = shielded_spec if armed == "shielded" else unshielded_spec
                    policy = (
                        LeastLoadPolicy(demands)
                        if policy_name == "least_load"
                        else LatencyGreedyPolicy(
                            demands, graph.topological_order()
                        )
                    )
                    shield = TwinShield(
                        snapshot.state, spec, security=snapshot.security,
                        task_classes=dict(workload.task_classes),
                    )
                    loop = ShieldedLoop(
                        shield, policy, snapshot=snapshot, demands=demands
                    )
                    result = loop.place(graph)
                    placement = dict(result.placement)
                    makespan = evaluate_makespan(
                        graph, placement, snapshot.state
                    ).makespan_ms
                    violations = bound_violations(
                        graph, placement, snapshot.state, demands, base_spec,
                        epsilon_load, security=snapshot.security,
                        task_classes=workload.task_classes,
                    )
                    rows.append(
                        {
                            "workload": key,
                            "application": workload.name,
                            "tasks": len(graph.task_names),
                            "policy": policy_name,
                            "arm": armed,
                            "epsilon_load": epsilon_load,
                            "makespan_ms": round(float(makespan), 4),
                            "bound_violations": violations,
                            "hosts_used": len(set(placement.values())),
                            "single_actor_steps": len(
                                [
                                    step
                                    for step in result.steps
                                    if len(step.admissible) == 1
                                ]
                            ),
                        }
                    )

    summary = summarise(rows)
    result = ResultSet(
        experiment="e16_shield_cost",
        design={
            "question": (
                "what does the load bound cost a latency-optimising policy, and "
                "how many bound-violating placements does it prevent?"
            ),
            "policies": {
                "least_load": (
                    "the reference policy; it minimises the shield's own statistic, "
                    "so the shield cannot change its choice --- the null the "
                    "previous driver reported"
                ),
                "latency_greedy": (
                    "places each task where queue + demand/mu is smallest; the "
                    "latency-optimising class the review says was never tested"
                ),
            },
            "arms": {
                "shielded": "the bound at the tested epsilon_load, with the fallback",
                "unshielded": (
                    "the same security and tier mask with the bound at 1.0, the "
                    "loosest value Proposition 1 permits"
                ),
            },
            "violation_rule": (
                "the shield's own admission rule, asked at the tested "
                "epsilon_load, on the host the arm chose at that step"
            ),
            "population": list(POPULATION),
            "bounds": list(BOUNDS),
            "note": (
                "twin evaluation on the emulated continuum; both policies are "
                "deterministic, so each cell is one placement"
            ),
        },
    )
    for row in rows:
        result.add(row)
    result.header["summary"] = summary
    path = result.write()
    print(f"wrote {path}")
    for policy in ("least_load", "latency_greedy"):
        block = summary["by_policy"][policy]
        print(
            f"  {policy:15s} worst unshielded violations "
            f"{block['max_unshielded_violations']:3d} "
            f"({100 * block['max_violation_rate']:.1f} % of steps)"
            f" | overhead {block['min_overhead_pct']:+.1f} to "
            f"{block['max_overhead_pct']:+.1f} %"
        )
        for row in block["by_bound"]:
            print(
                f"     eps {row['epsilon_load']:4.2f}: unshielded viol "
                f"{row['unshielded_violations']:2d}"
                f" ({100 * row['unshielded_violation_rate']:5.1f} %) | shielded "
                f"{row['median_shielded_ms']:8.2f} vs unshielded "
                f"{row['median_unshielded_ms']:8.2f} ms"
                f" = {row['median_overhead_pct']:+7.1f} %"
            )
    return 0


def summarise(rows: list[dict]) -> dict:
    """Per policy and per bound: the plan the bound refuses, and what it costs.

    The unshielded arm's plan does not depend on the bound --- it is generated
    with the bound at 1.0 --- so every unshielded row is the same plan checked
    against a different bound, and its ``bound_violations`` count is how often
    that plan leaves the bound at that value. The shielded arm cannot violate its
    own bound by construction, so its count is reported as the control that says
    so rather than as a result.
    """
    by_policy: dict[str, dict] = {}
    for policy in ("least_load", "latency_greedy"):
        cells = [row for row in rows if row["policy"] == policy]
        by_bound = []
        for epsilon_load in BOUNDS:
            unshielded = [
                row
                for row in cells
                if row["arm"] == "unshielded"
                and row["epsilon_load"] == epsilon_load
            ]
            shielded = [
                row
                for row in cells
                if row["arm"] == "shielded" and row["epsilon_load"] == epsilon_load
            ]
            baseline = {row["workload"]: row["makespan_ms"] for row in unshielded}
            overheads = [
                (row["makespan_ms"] - baseline[row["workload"]])
                / baseline[row["workload"]]
                * 100.0
                for row in shielded
            ]
            steps = sum(row["tasks"] for row in unshielded)
            by_bound.append(
                {
                    "epsilon_load": epsilon_load,
                    "unshielded_violations": sum(
                        row["bound_violations"] for row in unshielded
                    ),
                    "unshielded_violation_rate": round(
                        sum(row["bound_violations"] for row in unshielded) / steps, 4
                    ),
                    "shielded_violations": sum(
                        row["bound_violations"] for row in shielded
                    ),
                    "median_shielded_ms": _median(
                        [row["makespan_ms"] for row in shielded]
                    ),
                    "median_unshielded_ms": _median(
                        [row["makespan_ms"] for row in unshielded]
                    ),
                    "median_overhead_pct": round(_median(overheads), 3),
                    "single_actor_steps": sum(
                        row["single_actor_steps"] for row in shielded
                    ),
                    "hosts_used": sum(row["hosts_used"] for row in shielded),
                }
            )
        by_policy[policy] = {
            "cells": len(cells),
            "by_bound": by_bound,
            "max_unshielded_violations": max(
                entry["unshielded_violations"] for entry in by_bound
            ),
            "max_violation_rate": max(
                entry["unshielded_violation_rate"] for entry in by_bound
            ),
            "max_overhead_pct": max(
                entry["median_overhead_pct"] for entry in by_bound
            ),
            "min_overhead_pct": min(
                entry["median_overhead_pct"] for entry in by_bound
            ),
        }
    return {"by_policy": by_policy, "cells": len(rows)}


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


if __name__ == "__main__":
    raise SystemExit(main())

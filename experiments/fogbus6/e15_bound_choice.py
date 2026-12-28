#!/usr/bin/env python3
"""E15: is the shipped load bound what forces fusion, and what would 0.70 buy?

A key sensitivity question is whether the shipped $\\varepsilon_{load}=0.35$ blocks distributed
plans and forces every request onto the fused path, so the distributed runtime is
dead code in production; it suggests shipping 0.70--1.00 instead. That claim is
testable without a fleet, because it is a statement about the twin the router
uses --- and fleet calibration showed the twin's prices were the problem.

This driver prices both arms under the **fleet-anchored** twin of
``fleet_harness.py`` (measured per-board rates, the measured fused-executor
term per task) and sweeps the bound:

* the fused arm: the best single admissible actor, plus the executor term the
  fleet measurement says it pays (``e13``'s and ``e8``'s fused plans avoid it);
* the distributed arm: the plan ``ShieldedLoop`` builds under the same spec with
  the bound at that $\\varepsilon_{load}$, priced by the anchored twin;
* the mode the reconciliation rule picks at each bound, with the corrected
  fused price as the comparison.

What the sweep can and cannot say: it is a twin evaluation on the emulated
continuum with measured rates, so it is a statement about the *router*, not about
a live request. The live comparison is measured separately and is quoted as such.

Run from this directory with the runtime's interpreter:

    /opt/fogbus6/.venv/bin/python e15_bound_choice.py

Writes ``results/e15_bound_choice.json``.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import fleet_harness as fh  # noqa: E402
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
    ARM_DISTRIBUTED,
    ARM_FUSED,
    LeastLoadPolicy,
    ShieldedLoop,
    TwinShield,
)
from fogbus6_core.twin import evaluate_makespan  # noqa: E402

POPULATION = ("W1", "W2", "W3", "S08", "S09", "S10", "S15", "S19", "S36",
              "S41", "S46", "S47", "S33")

#: The shipped bound first, then a relaxed 0.70--1.00 bound regime.
BOUNDS = (0.15, 0.35, 0.55, 0.70, 0.85, 1.00)

#: The fused executor's per-task cost, as fitted on the fleet's own
#: campaigns. Imported as a number rather than re-fitted here: one fit, one place.
FUSED_TERM_MS = 19.82


def fused_cost(graph, state) -> float:
    """The corrected price of running the whole request in one process."""
    tasks = list(graph.task_names)
    best = min(
        evaluate_makespan(
            graph, {task: host for task in tasks}, state, dispatch_mode="fused"
        ).makespan_ms
        for host in state.host_ids
    )
    return float(best) + len(tasks) * FUSED_TERM_MS


def distributed_plan(graph, state, workload, spec, epsilon_load: float,
                     snapshot) -> dict:
    """The bound-admitted plan and its cost, with how the bound fell."""
    bound_spec = replace(spec, epsilon_load=epsilon_load)
    shield = TwinShield(
        state, bound_spec, security=snapshot.security,
        task_classes=dict(workload.task_classes),
    )
    loop = ShieldedLoop(
        shield, LeastLoadPolicy(graph.compute_ms), snapshot=snapshot,
        demands=graph.compute_ms,
    )
    result = loop.place(graph)
    placement = dict(result.placement)
    cost = evaluate_makespan(graph, placement, state).makespan_ms
    steps = getattr(result, "steps", ()) or ()
    fallback_steps = sum(1 for step in steps if getattr(step, "fallback", False))
    return {
        "cost_ms": round(float(cost), 4),
        "hosts": sorted(set(placement.values())),
        "steps": len(steps),
        "fallback_steps": fallback_steps,
    }


def main() -> int:
    profile = ContinuumProfile.emulated(
        service_rates=fh.fleet_rates(), name="fleet-anchored", provenance="live"
    )
    snapshot = make_snapshot(build_state(profile))
    base_spec = SymbolicAutoTunerPlugin().default_spec()

    rows: list[dict] = []
    for key in POPULATION:
        workload = WORKLOADS[key]
        graph = workload.graph
        fused = fused_cost(graph, snapshot.state)
        for epsilon_load in BOUNDS:
            plan = distributed_plan(
                graph, snapshot.state, workload, base_spec, epsilon_load, snapshot
            )
            rows.append(
                {
                    "workload": key,
                    "application": workload.name,
                    "tasks": len(graph.task_names),
                    "epsilon_load": epsilon_load,
                    "fused_corrected_ms": round(fused, 4),
                    "distributed_ms": plan["cost_ms"],
                    "distributed_hosts": plan["hosts"],
                    "fallback_steps": plan["fallback_steps"],
                    "chosen": (
                        ARM_DISTRIBUTED
                        if plan["cost_ms"] < fused
                        else ARM_FUSED
                    ),
                    "distributed_over_fused": round(plan["cost_ms"] / fused, 4),
                }
            )

    summary = summarise(rows)
    result = ResultSet(
        experiment="e15_bound_choice",
        design={
            "question": (
                "does the shipped load bound force fusion, and what does the "
                "relaxed 0.70--1.00 bound regime admit that 0.35 does not?"
            ),
            "twin": (
                "fleet-anchored: per-board rates and the fused executor's per-task "
                "cost from fleet calibration; the distributed arm is priced without "
                "that term, its plans cost no per-task executor"
            ),
            "fused_term_ms_per_task": FUSED_TERM_MS,
            "bounds": list(BOUNDS),
            "population": list(POPULATION),
            "decision_rule": (
                "the reconciliation rule of Algorithm 1: the fused arm is executed "
                "when its (corrected) makespan is no worse than the shield's plan"
            ),
            "note": (
                "twin evaluation on the emulated continuum with measured rates: a "
                "statement about the router, not about a live request"
            ),
        },
    )
    for row in rows:
        result.add(row)
    result.header["summary"] = summary
    path = result.write()
    print(f"wrote {path}")
    for bound in BOUNDS:
        entry = summary["by_bound"][str(bound)]
        print(
            f"  eps {bound:4.2f}: distributed {entry['distributed']:2d}/{entry['cells']}"
            f"  median ratio {entry['median_distributed_over_fused']:.3f}"
            f"  fallback steps {entry['fallback_steps']:3d}"
        )
    print("  switches:", summary["switches"])
    return 0


def summarise(rows: list[dict]) -> dict:
    by_bound: dict[str, dict] = {}
    for bound in BOUNDS:
        cells = [row for row in rows if row["epsilon_load"] == bound]
        ratios = sorted(row["distributed_over_fused"] for row in cells)
        by_bound[str(bound)] = {
            "cells": len(cells),
            "distributed": sum(1 for row in cells if row["chosen"] == ARM_DISTRIBUTED),
            "median_distributed_over_fused": round(ratios[len(ratios) // 2], 4),
            "fallback_steps": sum(row["fallback_steps"] for row in cells),
        }
    switches = []
    for key in POPULATION:
        modes = {
            row["epsilon_load"]: row["chosen"]
            for row in rows
            if row["workload"] == key
        }
        if len(set(modes.values())) > 1:
            switches.append(
                {
                    "workload": key,
                    "shipped": modes[0.35],
                    "at_070": modes[0.70],
                    "at_100": modes[1.00],
                }
            )
    return {
        "by_bound": by_bound,
        "switches": switches,
        "workloads": len(POPULATION),
    }


if __name__ == "__main__":
    raise SystemExit(main())

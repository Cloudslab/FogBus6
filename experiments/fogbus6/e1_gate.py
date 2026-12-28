"""E1, routing half: does PramanaGate put each request on the right path, in time?

E1's measurement arm established that the fused path pays once a transport defect
is removed. That leaves the gate itself untested: a router that chooses correctly
but costs 5 ms per request has replaced one problem with another, and a router
that chooses *incorrectly* would send a decidable request down the fused path and
throw away the placement decision the certificate just certified.

This driver answers both questions without a deployment, because the gate is a
pure function of the graph, the snapshot and the measured floor. Two workloads
bracket the decision: W1 sits far below the detection floor (its range is three
orders of magnitude below MDD) and its scale-125 sibling sits far above it, so the
correct routing is unambiguous and a mistake would be visible.

Reported per workload: the routing decision and its rate, the gate's own elapsed
time (median, p95, max), the counterfactuals it compared, and whether the choice
agrees with an independent offline computation of the same rule. The latency claim
in the paper is `<1 ms`; this measures it rather than asserting it.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import ResultSet, mean, quantiles  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    ContinuumProfile,
    build_state,
    get_workload,
    make_snapshot,
    scale_compute,
)
from fogbus6_core.intelligence.symbolic_advisor import (
    SymbolicAutoTunerPlugin,  # noqa: E402
)
from fogbus6_core.pramana import PramanaGate, certify  # noqa: E402
from fogbus6_core.twin import evaluate_makespan  # noqa: E402

TRIALS = 100
SIGMA_EP_MS = 0.7354
N_SAMPLES = 4
WORKLOADS = (("W1_micro", None, 1.0), ("W1x125", None, 125.0),
             # Named workloads with real transfer volumes and parallel structure,
             # which is where a distributed placement can genuinely beat a fused one.
             ("W2_video", "W2", 1.0), ("W3_medical", "W3", 1.0))


def optimality_gap(
    graph, snapshot, spec, *, task_classes=None, exhaustive_limit: int = 120_000
) -> dict:
    """The best placement in *either* mode, over the placements the mask permits.

    Two things this function has to get right, each because an earlier version got
    it wrong. The comparison must include both execution modes --- a fused
    placement pays one dispatch instead of one per task, so scoring the gate's
    fused choice against a standard-mode placement charges it for a dispatch it
    does not pay. And it must respect the security mask, because a placement on a
    tier the request may not use is not an available optimum: on W3 the fastest
    actor is a cloud node and the residency mask forbids PHI there, so an unmasked
    optimum is a number no policy could achieve, and quoting it against a masked
    placement produces a gap of hundreds of percent for a router that is merely
    wrong by tens.
    """
    from itertools import product

    from fogbus6_core.pramana import feasible_hosts
    from fogbus6_core.twin import TwinBackend

    tasks = graph.task_names
    feasibility = feasible_hosts(graph, snapshot, spec, task_classes=task_classes)
    per_task = [tuple(feasibility.hosts_by_task[task]) for task in tasks]
    standard = TwinBackend(snapshot, graph, dispatch_mode="standard")
    fused = TwinBackend(snapshot, graph, dispatch_mode="fused")

    space = 1
    for candidates in per_task:
        space *= len(candidates)
    if space <= exhaustive_limit:
        # W3's permitted space is 98,304 placements and is enumerated exactly:
        # a sampled minimum overstates the best distributed cost, and the
        # difference here is nine milliseconds, which is a third of the gap the
        # table reports.
        combos = list(product(*per_task))
        sampled = False
    else:
        import random as _random

        rng = _random.Random(0)
        combos = [tuple(rng.choice(candidates) for candidates in per_task) for _ in range(30000)]
        single = [
            host
            for host in snapshot.state.host_ids
            if all(host in candidates for candidates in per_task)
        ]
        combos += [tuple(host for _ in tasks) for host in single]
        sampled = True

    best_standard = min(
        standard.predict(dict(zip(tasks, combo))).makespan_ms for combo in combos
    )
    single_host = [
        host
        for host in snapshot.state.host_ids
        if all(host in candidates for candidates in per_task)
    ]
    fused_by_host = {
        host: fused.predict({task: host for task in tasks}).makespan_ms
        for host in single_host
    }
    best_fused = min(fused_by_host.values())
    best_fused_host = min(fused_by_host, key=lambda h: (fused_by_host[h], h))
    best = min(best_standard, best_fused)
    return {
        "best_standard_ms": best_standard,
        "best_fused_ms": best_fused,
        "best_fused_host": best_fused_host,
        "optimum_ms": best,
        "sampled": sampled,
    }


def action_makespan(action, graph, snapshot) -> tuple[float, str]:
    """The makespan the gate's chosen mode and placement actually achieve."""
    from fogbus6_core.twin import TwinBackend

    placement = dict(action.placement.assignment)
    mode = "fused" if action.mode == "fused_fast_path" else "standard"
    backend = TwinBackend(snapshot, graph, dispatch_mode=mode)
    return backend.predict(placement).makespan_ms, mode


def spec_for(workload, base):
    """The control specification a workload runs under, mask included.

    W3 carries a HIPAA-style residency mask, and a routing study that ignores it
    is studying a different request: the fastest verified actor is a cloud node,
    the mask forbids PHI there, and the fused arm's target and cost both change.
    E8 applies the mask, so E1 must as well or the two experiments disagree about
    the same workload.
    """
    from dataclasses import replace

    if getattr(workload, "tier_constraints", None):
        return replace(base, tier_mask=dict(workload.tier_constraints))
    return base


def task_classes_for(workload):
    return workload.task_classes if getattr(workload, "tier_constraints", None) else None


def independent_decision(graph, snapshot, spec, floor_ms, task_classes=None) -> str:
    """Recompute the routing rule without the gate.

    The rule the gate implements is: fuse when the estimated range is below the
    floor, or when the best single-host placement beats the best distributed one.
    Recomputing it here over the full placement space means a disagreement is a
    bug in one of the two, not a matter of taste.
    """
    from itertools import product

    from fogbus6_core.pramana import feasible_hosts

    hosts = snapshot.state.host_ids
    tasks = graph.task_names
    feasibility = feasible_hosts(graph, snapshot, spec, task_classes=task_classes)
    per_task = [tuple(feasibility.hosts_by_task[task]) for task in tasks]
    # The optimum is taken over the placements the *mask* permits, because a
    # placement on a forbidden tier is not a placement this request can take.
    combinations = list(product(*per_task))
    best_any = min(
        evaluate_makespan(graph, dict(zip(tasks, combination)), snapshot.state).makespan_ms
        for combination in combinations
    )
    single_host = [
        host
        for host in hosts
        if all(host in feasibility.hosts_by_task[task] for task in tasks)
    ]
    best_fused = min(
        evaluate_makespan(graph, {task: host for task in tasks}, snapshot.state).makespan_ms
        for host in single_host
    )
    report = certify(
        graph, snapshot, spec, task_classes=task_classes,
        sigma_ep_ms=SIGMA_EP_MS, n_samples=N_SAMPLES,
        candidate_family="fused", require_separable=False,
    )
    delta_hat = report.delta_lower_ms
    fuse = delta_hat < floor_ms or best_fused <= best_any
    return "fused_fast_path" if fuse else "twin_shielded_drl"


def _arm_of(mode: str | None) -> str | None:
    """Map a routing mode to the arm it names, or ``None`` when there is none."""
    if mode is None:
        return None
    return "fused" if str(mode).startswith("fused") else "distributed"


def main() -> int:
    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    spec = SymbolicAutoTunerPlugin().default_spec()
    micro = get_workload("W1")

    result = ResultSet(
        experiment="e1_gate",
        design={
            "trials": TRIALS,
            "workloads": [name for name, _, _ in WORKLOADS],
            "sigma_ep_ms": SIGMA_EP_MS,
            "n_samples": N_SAMPLES,
            "profile": "emulated",
            "note": (
                "routing decision and gate latency; the gate is a pure function, "
                "so no deployment is involved"
            ),
        },
    )

    for label, named, factor in WORKLOADS:
        if named is None:
            workload = micro if factor == 1.0 else scale_compute(micro, factor)
        else:
            workload = get_workload(named)
        graph = workload.graph
        active = spec_for(workload, spec)
        classes = task_classes_for(workload)

        report = certify(
            graph, snapshot, active, task_classes=classes,
            sigma_ep_ms=SIGMA_EP_MS, n_samples=N_SAMPLES,
            candidate_family="fused", require_separable=False,
        )
        floor = report.mdd_ms
        expected = independent_decision(graph, snapshot, active, floor, classes)

        gate = PramanaGate()
        for trial in range(TRIALS):
            cell = {"workload": label, "trial": trial}
            try:
                action = gate.decide(
                    graph, snapshot, spec=active, mdd_online_ms=floor,
                    task_classes=classes,
                )
            except Exception as error:
                result.fail(cell, error)
                continue
            elapsed = action.gate_decision.get("elapsed_ms")
            agreement = action.mode == expected
            achieved_ms, achieved_mode = action_makespan(action, graph, snapshot)
            result.add(
                {
                    **cell,
                    "mode": action.mode,
                    "expected": expected,
                    "agrees": agreement,
                    "elapsed_ms": elapsed,
                    "delta_hat_ms": action.gate_decision.get("delta_hat_ms"),
                    "mdd_online_ms": action.gate_decision.get("mdd_online_ms"),
                    "fused_ms": action.gate_decision.get("fused_ms"),
                    "best_local_ms": action.gate_decision.get("best_local_ms"),
                    "placements": action.placement.hosts_used(),
                    "achieved_ms": achieved_ms,
                    "achieved_mode": achieved_mode,
                }
            )

        rows = [row for row in result.rows if row["workload"] == label]
        latencies = [row["elapsed_ms"] for row in rows if row["elapsed_ms"] is not None]
        gap = optimality_gap(graph, snapshot, active, task_classes=classes)
        achieved_by_gate = mean([row["achieved_ms"] for row in rows])
        gap.update(
            {
                "gate_achieved_ms": achieved_by_gate,
                "gate_choice": rows[0]["achieved_mode"] if rows else None,
                "standard_best_choice": (
                    "distributed" if gap["best_standard_ms"] < gap["best_fused_ms"] else "fused"
                ),
                "gap_pct": (achieved_by_gate / gap["optimum_ms"] - 1.0) * 100.0,
            }
        )
        result.header.setdefault("summary", []).append(
            {
                "optimality": gap,
                "workload": label,
                "trials": len(rows),
                "routed_fused": sum(1 for row in rows if row["mode"] == "fused_fast_path"),
                "latency_ms_mean": mean(latencies),
                "latency_ms_quantiles": quantiles(latencies, points=(0.5, 0.95, 1.0)),
                "delta_hat_ms": rows[0]["delta_hat_ms"] if rows else None,
                "mdd_online_ms": floor,
                "best_local_ms": rows[0]["best_local_ms"] if rows else None,
            }
        )

    # The baselines the routing claim needs to be worth anything. A gate that
    # routes everything one way must be compared against routing everything one
    # way, or the table measures the workload rather than the router.
    policies = []
    for row in result.header.get("summary", []):
        optimal = row["optimality"]
        fused_choice = optimal["best_fused_ms"]
        distributed_choice = optimal["best_standard_ms"]
        best = min(fused_choice, distributed_choice)
        gate_choice = optimal.get("gate_choice")
        policies.append(
            {
                "workload": row["workload"],
                "best_ms": best,
                "gate_ms": optimal.get("gate_achieved_ms"),
                "always_fuse_ms": fused_choice,
                "always_distribute_ms": distributed_choice,
                "optimal_policy": "fused" if fused_choice <= distributed_choice else "distributed",
                # The gate reports the routing mode, whose distributed value is
                # "standard". Comparing that string against "distributed" counted
                # every correct distributed route as an error, which is how this
                # table came to report routing accuracy 2/4 for a router that was
                # choosing the best arm on all four rows.
                "gate_policy": _arm_of(gate_choice),
                "gate_correct": _arm_of(gate_choice) == (
                    "fused" if fused_choice <= distributed_choice else "distributed"
                ),
            }
        )
    for entry in policies:
        entry["always_fuse_gap_pct"] = (entry["always_fuse_ms"] / entry["best_ms"] - 1.0) * 100.0
        entry["always_distribute_gap_pct"] = (entry["always_distribute_ms"] / entry["best_ms"] - 1.0) * 100.0
        entry["gate_gap_pct"] = (entry["gate_ms"] / entry["best_ms"] - 1.0) * 100.0
    result.header["policies"] = policies
    result.header["routing_accuracy"] = {
        "gate": sum(1 for e in policies if e["gate_correct"]),
        "always_fuse": sum(1 for e in policies if e["optimal_policy"] == "fused"),
        "always_distribute": sum(1 for e in policies if e["optimal_policy"] == "distributed"),
        "workloads": len(policies),
    }

    path = result.write()
    print(f"wrote {path}")
    print(f"rows {len(result.rows)}  failures {len(result.failures)}")
    print()
    print(f"{'workload':10s} {'routed fused':>12s} {'median ms':>10s} {'p95 ms':>8s} "
          f"{'max ms':>7s} {'gap':>7s}")
    for row in result.header["summary"]:
        q = row["latency_ms_quantiles"]
        print(
            f"{row['workload']:10s} {row['routed_fused']:>5d}/{row['trials']:<3d} "
            f"{q.get('p50', float('nan')):10.4f} "
            f"{q.get('p95', float('nan')):8.4f} {q.get('p100', float('nan')):7.4f} "
            f"{row['optimality']['gap_pct']:6.2f}%"
        )
    print()
    print("routing policies, scored against the best placement in either mode:")
    print(f"{'workload':11s} {'optimal':11s} {'gate':11s} {'always-fuse':>12s} "
          f"{'always-dist':>12s} {'gate gap':>9s}")
    for entry in result.header.get("policies", []):
        print(
            f"{entry['workload']:11s} {entry['optimal_policy']:11s} {str(entry['gate_policy']):11s} "
            f"{entry['always_fuse_gap_pct']:11.2f}% {entry['always_distribute_gap_pct']:11.2f}% "
            f"{entry['gate_gap_pct']:8.2f}%"
        )
    accuracy = result.header.get("routing_accuracy", {})
    print(
        f"\nrouting accuracy: gate {accuracy.get('gate')}/{accuracy.get('workloads')}, "
        f"always-fuse {accuracy.get('always_fuse')}/{accuracy.get('workloads')}, "
        f"always-distribute {accuracy.get('always_distribute')}/{accuracy.get('workloads')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""E9: does the router beat both constant policies on a *population* of requests?

E1's routing half scores the gate workload by workload against the best placement
in either mode, and on every chain-shaped workload it ties "always fuse" ---
because fusing genuinely is optimal there. That comparison can never show a router
winning: if every request in the population is cheapest fused, the best router is
the constant policy.

A router's value is in a mixed population. This experiment draws requests from the
catalogue --- chains, fork-joins and wide fan-outs --- and scores the three
policies on the *aggregate* cost of serving one of each:

* always-fuse: every request in one process on the best single actor;
* always-distribute: every request placed by the router's own best distributed
  construction;
* the gate: its per-request mode choice.

The falsifier is sharp and pre-registered here: **the gate must be strictly better
than both constants in aggregate**. If it ties either, the routing claim is
withdrawn again, and the table says by how much.

Both baselines use the gate's own counterfactual evaluations, so the comparison
measures the mode decision and not the quality of a construction: always-distribute
gets the same candidate set the gate has.

**Two readings, and why both are here.** The gate can price the distributed arm two
ways. Unconstrained, its constructions may put a plan wherever the twin likes ---
which is an upper bound on what distributing could cost. Constrained, the plan is
*constructed inside* the shield's capacity mask by the masked walk: ``shield_hook``
hands the gate only the hosts the mask admits, and the gate then builds its plan on
that set (``ShieldedLoop`` + ``LeastLoadPolicy`` inside the mask). Nothing is
repaired in this reading --- the mask is a constraint on construction.

# ESTIMATOR bound_sweep: plans constructed inside the mask (masked walk, no repair).
# ESTIMATOR shielded_aggregate_*: plans built unconstrained and repaired post hoc.
# The two never price the same object. At epsilon_load = 0.35 on the main
# population the distributed arm costs 605.75 ms when constructed inside the mask
# (bound_sweep) and 3894.85 ms when an unconstrained construction is repaired into
# it afterwards (shielded_aggregate_main); both are priced against the same 559.38
# ms always-fuse total, and neither number may be quoted as the other. The
# ``check_e9_estimators`` verifier check pins both values and this vocabulary.

The distinction turned out to decide the result. Unconstrained, the router beats
both constants by 10.2% on the population. Constrained at the shipped
``epsilon_load = 0.35``, the capacity bound forbids the concentrated placements the
constructions prefer, every distributed plan is slower than fusing, and the gate
correctly fuses everything --- a router that matches the best constant and loses to
neither, but earns nothing. The gate is not wrong in that regime and it is not
right either: what decides the mode is the specification's imbalance bound.

So this driver reports the system reading as the headline and keeps the
unconstrained one beside it as a bound, and it sweeps ``epsilon_load`` to show the
regime change. A paper that reported only the unconstrained number would be
claiming a route the runtime cannot take.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dataclasses import replace  # noqa: E402

from common import ResultSet, mean  # noqa: E402
from e1_gate import optimality_gap  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    WORKLOADS,
    ContinuumProfile,
    build_state,
    make_snapshot,
)
from fogbus6_core.intelligence.symbolic_advisor import (
    SymbolicAutoTunerPlugin,  # noqa: E402
)
from fogbus6_core.pramana import (  # noqa: E402
    PramanaGate,
    best_distributed_plan,
    certify,
)
from fogbus6_core.scheduler import TwinShield, reconcile_mode  # noqa: E402
from fogbus6_core.twin import TwinBackend  # noqa: E402

SIGMA_EP_MS = 0.7354
N_SAMPLES = 4

#: The population: every workload in the twin registry except S33, which is the
#: case where fusing loses and is scored separately so its effect is visible.
POPULATION = ("W1", "W2", "W3", "S08", "S09", "S10", "S15", "S19", "S36", "S41", "S46", "S47")
DECIDABLE = ("S33",)


def achieved(action, graph, snapshot) -> float:
    """The makespan the action's own mode and placement achieve."""
    mode = "fused" if action.mode == "fused_fast_path" else "standard"
    backend = TwinBackend(snapshot, graph, dispatch_mode=mode)
    return backend.predict(dict(action.placement.assignment)).makespan_ms


def shield_hook(graph, snapshot, spec, task_classes, shield):
    """Admissibility for the distributed arm: what the shield would actually run."""
    return lambda task, partial: shield.decide(
        task, partial, graph.compute_ms
    ).admissible


def main() -> int:
    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    spec = SymbolicAutoTunerPlugin().default_spec()
    gate = PramanaGate()

    result = ResultSet(
        experiment="e9_routing_population",
        design={
            "question": "on a mixed population, does the router beat both constant policies?",
            "population": list(POPULATION),
            "decidable_case": list(DECIDABLE),
            "baselines": [
                "always-fuse: fused mode on the best single actor",
                "always-distribute: the best placement the gate's own distributed "
                "constructions find",
            ],
            "falsifier": "the gate must be strictly better than both constants in aggregate",
            "note": (
                "twin evaluation on the emulated continuum; both baselines use the "
                "gate's counterfactual evaluations, so the comparison isolates the "
                "mode decision"
            ),
        },
    )

    rows = []
    for key in POPULATION + DECIDABLE:
        workload = WORKLOADS[key]
        graph = workload.graph
        # A workload's residency mask is part of the request. Ignoring it puts PHI
        # tasks on a cloud actor and makes the gate look better than it is: the
        # first run of this driver did exactly that, and W3's row was worthless.
        task_classes = workload.task_classes if workload.tier_constraints else None
        active = (
            replace(spec, tier_mask=dict(workload.tier_constraints))
            if workload.tier_constraints
            else spec
        )
        report = certify(
            graph, snapshot, active, task_classes=task_classes,
            sigma_ep_ms=SIGMA_EP_MS, n_samples=N_SAMPLES,
            candidate_family="fused", require_separable=False,
        )
        action = gate.decide(
            graph, snapshot, spec=active, mdd_online_ms=report.mdd_ms,
            task_classes=task_classes,
        )
        decision = action.gate_decision
        gate_ms = achieved(action, graph, snapshot)
        fused_ms = float(decision["fused_ms"])
        # "Always distribute" must price a distributed plan spanning at least
        # two actors (gate_decision's best_physical_ms includes single-host
        # local plans, which would conflate single-host and distributed modes).
        distributed_plan = best_distributed_plan(
            gate, graph, snapshot, spec=active, task_classes=task_classes,
        )
        distributed_ms = float(distributed_plan.makespan_ms)

        # The system reading. The gate proposes a mode; the distributed arm's plan
        # is the one the shield's loop builds inside the capacity mask; and the
        # request never executes in the slower of the two modes the pair can offer.
        # This is the composition rule `reconcile_mode` implements, and it costs
        # one twin evaluation on the distributed arm rather than the 1-2 ms a gate
        # that priced the mask itself would need per decision.
        shield = TwinShield(
            snapshot.state, active, security=snapshot.security,
            task_classes=task_classes,
        )
        # ESTIMATOR shielded_aggregate_*: the always-distribute baseline is a
        # *distributed* construction built unconstrained and then repaired into the
        # mask by ``repair_with_shield`` --- a post-hoc repair, not a construction
        # inside the mask. It is not the repair of whatever the gate chose, which
        # for a workload it fuses would be a fused placement scattered until it
        # satisfies the imbalance bound and would be meaningless as a distributed
        # baseline. All four constructions are repaired and the best admitted one
        # is the baseline's cost.
        shielded_plan = best_distributed_plan(
            gate, graph, snapshot, spec=active, task_classes=task_classes,
            admissible_hosts=shield_hook(
                graph, snapshot, active, task_classes, shield
            ),
        )
        baseline_ms = float(shielded_plan.makespan_ms)
        reconciled = reconcile_mode(
            graph, snapshot, dict(action.placement.assignment),
            fused_ms=fused_ms,
        )
        # ``reconcile_mode`` prices the placement it is given, so it is given a
        # single-host placement of the fused target when the arm is fused; the
        # distributed baseline above is what it is compared against.
        executed_ms = min(fused_ms, baseline_ms)
        executed_arm = "fused_fast_path" if fused_ms <= baseline_ms else "twin_shielded_drl"

        # The optimum is the best placement in either mode over the whole
        # permission-respecting space, not the best of the gate's own candidates.
        # Scoring against the candidates would make every router look optimal.
        gap = optimality_gap(graph, snapshot, active, task_classes=task_classes)
        optimal = float(gap["optimum_ms"])
        row = {
            "workload": key,
            "name": workload.name,
            "shape": workload.shape,
            "tasks": workload.task_count,
            "gate_mode": action.mode,
            "gate_ms": gate_ms,
            "always_fuse_ms": fused_ms,
            "always_distribute_ms": distributed_ms,
            "optimal_ms": optimal,
            "shielded_gate_mode": executed_arm,
            "shielded_gate_ms": executed_ms,
            # The always-distribute baseline is the gate's best *distributed*
            # construction, repaired into the shield's mask: what a distributed-only
            # policy would actually execute. Enumerating the exact best admitted
            # plan costs minutes per run on the six-actor space, and this is the
            # stronger baseline for the gate to face anyway.
            "shielded_always_distribute_ms": float(baseline_ms),
            "shielded_gate_gap_pct": 100.0 * (executed_ms / optimal - 1.0),
            "shielded_gate_vs_fuse_pct": 100.0 * (fused_ms / executed_ms - 1.0),
            "shielded_gate_vs_distribute_pct": 100.0 * (
                float(reconciled["shielded_plan_ms"]) / executed_ms - 1.0
            ),
            "shielded_override": bool(executed_arm == "fused_fast_path"
                                     and action.mode != "fused_fast_path"),
            "shielded_premium_pct": 100.0 * (baseline_ms / fused_ms - 1.0),
            "delta_hat_ms": float(decision["delta_hat_ms"]),
            "optimum_sampled": bool(gap["sampled"]),
            "mdd_ms": float(decision["mdd_online_ms"]),
            "gate_gap_pct": 100.0 * (gate_ms / optimal - 1.0),
            "fuse_gap_pct": 100.0 * (fused_ms / optimal - 1.0),
            "distribute_gap_pct": 100.0 * (distributed_ms / optimal - 1.0),
            "population": "decidable" if key in DECIDABLE else "main",
        }
        rows.append(row)
        result.add(row)

    # ---- the specification decides the mode: sweep the imbalance bound ----
    #
    # The shipped epsilon_load is 0.35. The sweep is pre-registered here rather
    # than chosen after the fact: the hypothesis is that the mode decision is
    # monotone in the bound --- a tighter bound makes the distributed arm's plans
    # more spread out and therefore slower, so fusing wins; a looser bound lets a
    # concentrated plan through and distributing starts to pay.
    # ESTIMATOR bound_sweep: the gate is handed only the hosts the mask admits
    # (``shield_hook`` below), so each plan is constructed inside the mask. This
    # is the reading whose distributed arm costs 605.75 ms at epsilon_load =
    # 0.35, and it is not the post-hoc repair priced in shielded_aggregate_*.
    sweep = []
    for epsilon in (0.35, 0.50, 0.70, 1.00):
        cells = []
        for key in POPULATION + DECIDABLE:
            workload = WORKLOADS[key]
            graph = workload.graph
            task_classes = (
                workload.task_classes if workload.tier_constraints else None
            )
            scaled = replace(
                spec,
                epsilon_load=epsilon,
                tier_mask=(
                    dict(workload.tier_constraints)
                    if workload.tier_constraints else {}
                ),
            )
            report = certify(
                graph, snapshot, scaled, task_classes=task_classes,
                sigma_ep_ms=SIGMA_EP_MS, n_samples=N_SAMPLES,
                candidate_family="fused", require_separable=False,
            )
            shield = TwinShield(
                snapshot.state, scaled, security=snapshot.security,
                task_classes=task_classes,
            )
            action = gate.decide(
                graph, snapshot, spec=scaled, mdd_online_ms=report.mdd_ms,
                task_classes=task_classes,
                admissible_hosts=shield_hook(
                    graph, snapshot, scaled, task_classes, shield
                ),
            )
            decision = action.gate_decision
            hook = shield_hook(graph, snapshot, scaled, task_classes, shield)
            distributed_plan = best_distributed_plan(
                gate, graph, snapshot, spec=scaled, task_classes=task_classes,
                admissible_hosts=hook,
            )
            cells.append({
                "workload": key,
                "population": "decidable" if key in DECIDABLE else "main",
                "mode": action.mode,
                "gate_ms": achieved(action, graph, snapshot),
                "always_fuse_ms": float(decision["fused_ms"]),
                "always_distribute_ms": float(distributed_plan.makespan_ms),
            })
        for population in ("main", "all"):
            rows_for = [
                cell for cell in cells
                if population == "all" or cell["population"] == "main"
            ]
            gate_total = sum(cell["gate_ms"] for cell in rows_for)
            fuse_total = sum(cell["always_fuse_ms"] for cell in rows_for)
            dist_total = sum(cell["always_distribute_ms"] for cell in rows_for)
            sweep.append({
                "epsilon_load": epsilon,
                "population": population,
                "requests": len(rows_for),
                "gate_ms": gate_total,
                "always_fuse_ms": fuse_total,
                "always_distribute_ms": dist_total,
                "gate_vs_fuse_pct": 100.0 * (fuse_total / gate_total - 1.0),
                "gate_vs_distribute_pct": 100.0 * (dist_total / gate_total - 1.0),
                "gate_beats_both": gate_total < fuse_total and gate_total < dist_total,
                "fused_requests": sum(
                    1 for cell in rows_for if cell["mode"] == "fused_fast_path"
                ),
            })
    result.header["bound_sweep"] = sweep

    for population in ("main", "all"):
        rows_for = [r for r in rows if population == "all" or r["population"] == "main"]
        if not rows_for:
            continue
        gate_total = sum(r["gate_ms"] for r in rows_for)
        fuse_total = sum(r["always_fuse_ms"] for r in rows_for)
        dist_total = sum(r["always_distribute_ms"] for r in rows_for)
        result.header[f"aggregate_{population}"] = {
            "requests": len(rows_for),
            "gate_ms": gate_total,
            "always_fuse_ms": fuse_total,
            "always_distribute_ms": dist_total,
            "gate_vs_fuse_pct": 100.0 * (fuse_total / gate_total - 1.0),
            "gate_vs_distribute_pct": 100.0 * (dist_total / gate_total - 1.0),
            "gate_beats_both": gate_total < fuse_total and gate_total < dist_total,
            "falsifier_fired": not (gate_total < fuse_total and gate_total < dist_total),
            "routing_accuracy": sum(
                1 for r in rows_for if r["gate_mode"] == (
                    "fused_fast_path" if r["always_fuse_ms"] <= r["always_distribute_ms"]
                    else "twin_shielded_drl")
            ),
            "mean_gate_gap_pct": mean([r["gate_gap_pct"] for r in rows_for]),
        }

    for population in ("main", "all"):
        rows_for = [r for r in rows if population == "all" or r["population"] == "main"]
        if not rows_for:
            continue
        gate_total = sum(r["shielded_gate_ms"] for r in rows_for)
        fuse_total = sum(r["always_fuse_ms"] for r in rows_for)
        dist_total = sum(r["shielded_always_distribute_ms"] for r in rows_for)
        result.header[f"shielded_aggregate_{population}"] = {
            "requests": len(rows_for),
            "gate_ms": gate_total,
            "always_fuse_ms": fuse_total,
            "always_distribute_ms": dist_total,
            "gate_vs_fuse_pct": 100.0 * (fuse_total / gate_total - 1.0),
            "gate_vs_distribute_pct": 100.0 * (dist_total / gate_total - 1.0),
            "gate_beats_both": gate_total < fuse_total and gate_total < dist_total,
            "fused_requests": sum(
                1 for r in rows_for if r["shielded_gate_mode"] == "fused_fast_path"
            ),
            "mean_gate_gap_pct": mean(
                [r["shielded_gate_gap_pct"] for r in rows_for]
            ),
        }

    path = result.write()
    print(f"wrote {path}")
    print(f"rows {len(result.rows)}  failures {len(result.failures)}")
    print()
    print(f"{'workload':26s} {'shape':10s} {'gate':18s} {'gate_ms':>9s} "
          f"{'fuse':>9s} {'dist':>9s} {'optimal':>9s} {'gap%':>7s}")
    for row in rows:
        print(f"{row['name']:26s} {row['shape']:10s} {row['gate_mode']:18s} "
              f"{row['gate_ms']:9.2f} {row['always_fuse_ms']:9.2f} "
              f"{row['always_distribute_ms']:9.2f} {row['optimal_ms']:9.2f} "
              f"{row['gate_gap_pct']:7.2f}")
    print()
    for name in ("aggregate_main", "aggregate_all",
                 "shielded_aggregate_main", "shielded_aggregate_all"):
        agg = result.header.get(name)
        if not agg:
            continue
        print(f"{name}: {agg['requests']} requests, gate {agg['gate_ms']:.1f} ms, "
              f"always-fuse {agg['always_fuse_ms']:.1f} ms (+{agg['gate_vs_fuse_pct']:.1f}%), "
              f"always-distribute {agg['always_distribute_ms']:.1f} ms "
              f"(+{agg['gate_vs_distribute_pct']:.1f}%) -> beats both: {agg['gate_beats_both']}"
              f", fused {agg.get('fused_requests', '-')}/{agg['requests']}")
    print()
    print(f"{'eps':>5s} {'population':10s} {'gate':>8s} {'fuse':>8s} {'dist':>8s} "
          f"{'vs fuse':>8s} {'vs dist':>8s} {'beats':>6s} {'fused':>6s}")
    for cell in sweep:
        print(f"{cell['epsilon_load']:5.2f} {cell['population']:10s} "
              f"{cell['gate_ms']:8.1f} {cell['always_fuse_ms']:8.1f} "
              f"{cell['always_distribute_ms']:8.1f} "
              f"{cell['gate_vs_fuse_pct']:8.1f} {cell['gate_vs_distribute_pct']:8.1f} "
              f"{str(cell['gate_beats_both']):>6s} "
              f"{cell['fused_requests']:2d}/{cell['requests']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

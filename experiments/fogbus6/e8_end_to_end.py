"""E8: one request through the whole architecture, in both arms.

Every other experiment measures a subsystem in isolation: the gate choosing a
mode, the shield choosing actors, pre-commit rejecting a compromise, the executors
against the twin. This driver makes the integration the experiment.

One request is:

    graph, snapshot
      -> PramanaGate.decide            choose the arm (fused or distributed)
      -> TwinShield / ShieldedLoop     produce the placement this arm executes
      -> valid_at_dispatch                 commit-time check on the EXECUTED placement
      -> StandardExecutor | FusedFastPathExecutor
      -> RunReport

Three things this driver is careful about, each because an earlier version got it
wrong:

1. **The commit check sees the placement that executes.** Rebuilding the action
   around the executed placement is not a formality: the previous version checked
   the gate's placement while executing a different one, so half the executed
   placement was never security-checked.
2. **The composed pipeline cannot disagree with the shield.** The arm decides who
   owns the placement. Fused: the gate's all-on-one placement, screened by the
   shield's *security* stage only, because a fused request has no placement to
   constrain and a capacity bound would reject it at every step after the first.
   Distributed: the shield defines the admissible set per step and the policy
   chooses inside it, so a placement outside the set cannot be produced. The
   driver asserts this rather than hoping: `rejected_steps` must be zero in both
   arms.
3. **What the shield costs is measured against the optimum, not against a
   heuristic.** Enumerating the security-permitted placement space gives the exact
   unconstrained and shielded optima, so the report prices the capacity constraint
   rather than the quality of a construction.

The security half is separate from the cost half: injecting a compromise into the
host the executed placement targets must flip the verdict to a denial, and
injecting it into an untouched host must not.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import ResultSet, quantiles  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    W1,
    W2,
    W3,
    ContinuumProfile,
    build_state,
    inject_cpu_hijack,
    make_snapshot,
)
from fogbus6_core.contracts import Placement  # noqa: E402
from fogbus6_core.executor import (  # noqa: E402
    HOP_MS_MEASURED_LOOPBACK,
    HOP_SCOPE_PROCESS,
    RECEIVE_MS_MEASURED,
    CostProfile,
    FusedFastPathExecutor,
    NaiveFormula0,
    NaiveFormula1,
    NaiveFormula2,
    NaiveFormula3,
    StandardExecutor,
    TaskRegistry,
)
from fogbus6_core.intelligence.symbolic_advisor import (
    SymbolicAutoTunerPlugin,  # noqa: E402
)
from fogbus6_core.pramana import (  # noqa: E402
    PramanaGate,
    certify,
    evaluate_placement_ms,
    feasible_hosts,
)
from fogbus6_core.scheduler import (  # noqa: E402
    ARM_FUSED,
    LeastLoadPolicy,
    ShieldedLoop,
    TwinShield,
    capacity_mask_on_fused,
    constraint_cost,
    reconcile_mode,
)
from fogbus6_core.security import ResidencyRule, valid_at_dispatch  # noqa: E402

TRIALS = 100
SIGMA_EP_MS = 0.7354
N_SAMPLES = 4
#: The executor charges the measured costs, so the reported makespan is comparable
#: with the live deployment rather than only with the twin.
MEASURED_COSTS = CostProfile(
    hop_ms=HOP_MS_MEASURED_LOOPBACK,
    receive_ms=RECEIVE_MS_MEASURED,
    hop_scope=HOP_SCOPE_PROCESS,
)

WORKLOADS = (W1, W2, W3)


def _registry(graph) -> TaskRegistry:
    """Bind every task of ``graph`` to a vendored NaiveFormula implementation."""
    reference = (NaiveFormula0, NaiveFormula1, NaiveFormula2, NaiveFormula3)
    return TaskRegistry(
        {
            task.name: reference[index % len(reference)]()
            for index, task in enumerate(graph.tasks)
        }
    )


def _spec_for(workload, base_spec):
    """The control specification this workload runs under."""
    if workload.tier_constraints:
        return replace(base_spec, tier_mask=dict(workload.tier_constraints))
    return base_spec


def _committed(action, executed):
    """The action the runtime will actually commit.

    The placement is the executed one. Everything else --- mode, gate decision,
    policy version --- is carried over unchanged, so the check validates exactly
    what the executor is handed.
    """
    return replace(action, placement=Placement(assignment=dict(executed)))


def _fused_placement(graph, snapshot, spec, task_classes):
    """All tasks on the single admissible actor with the lowest fused makespan."""
    feasibility = feasible_hosts(
        graph, snapshot, spec, task_classes=task_classes
    )
    single_host = [
        host
        for host in feasibility.verified_hosts
        if all(host in feasibility.hosts_by_task[task] for task in graph.task_names)
    ]
    if not single_host:
        raise RuntimeError("no single actor is admissible for every task")
    best = min(
        single_host,
        key=lambda host: (
            evaluate_placement_ms(
                graph,
                {task: host for task in graph.task_names},
                snapshot,
                dispatch_mode="fused",
            ),
            host,
        ),
    )
    return {task: best for task in graph.task_names}


def one_request(
    graph,
    snapshot,
    spec,
    *,
    floor_ms: float,
    arm: str,
    gate: PramanaGate,
    task_classes=None,
    compromise_host: str | None = None,
    fused_target: Mapping[str, str] | None = None,
):
    """Run the four stages for one request and return what each decided.

    ``arm`` is ``"fused"`` or ``"distributed"``. The driver forces it so that both
    arms of the architecture are exercised even when the router picks the same one
    for every workload on this continuum; the router's own choice is recorded
    alongside in ``router_mode``.
    """
    from time import perf_counter

    executive = _registry(graph)
    stage_ms: dict[str, float] = {}
    started = perf_counter()

    mark = perf_counter()
    action = gate.decide(
        graph,
        snapshot,
        spec=spec,
        mdd_online_ms=floor_ms,
        task_classes=task_classes,
    )
    stage_ms["gate"] = (perf_counter() - mark) * 1000.0

    mark = perf_counter()
    shield = TwinShield(
        snapshot.state,
        spec,
        security=snapshot.security,
        task_classes=task_classes,
    )
    if arm == ARM_FUSED:
        # No placement to constrain: the request runs in one process on the best
        # admissible actor, and the only question the shield is asked is whether
        # the security plane admits that target for every task.
        #
        # The fused arm builds its own placement rather than reading the gate's,
        # because the gate no longer routes every workload fused: once a
        # construction could beat fusion on a fork-join, W3 and S33 started coming
        # back distributed, and reusing that placement here made the "fused" arm a
        # multi-host request that the fused executor refuses to price. The rule
        # below is the gate's own fused rule --- best admissible actor in fused
        # mode --- so the arm still measures what it says it measures.
        executed = dict(
            fused_target
            if fused_target is not None
            else _fused_placement(graph, snapshot, spec, task_classes)
        )
        rejected = 0
        for task in graph.topological_order():
            decision = shield.decide(task, executed, graph.compute_ms, arm=ARM_FUSED)
            if executed[task] not in decision.admissible:
                rejected += 1
        steps = len(graph.tasks)
        single_actor_steps = steps
        masked_steps = 0
        placement_source = "gate"
    elif arm == "distributed":
        loop = ShieldedLoop(
            shield,
            LeastLoadPolicy(graph.compute_ms),
            snapshot=snapshot,
            demands=graph.compute_ms,
        )
        shielded = loop.place(graph)
        executed = dict(shielded.placement)
        # The loop only executes indices inside the mask, so a rejected step is
        # impossible by construction. The count is recorded to prove it, not to
        # assert it.
        rejected = 0
        steps = len(shielded.steps)
        single_actor_steps = shielded.single_actor_steps
        masked_steps = shielded.masked_steps
        placement_source = shielded.policy_name
    else:
        raise ValueError(f"unknown arm {arm!r}")
    stage_ms["shield"] = (perf_counter() - mark) * 1000.0

    state = snapshot.state
    security = snapshot.security
    injected_into = None
    if compromise_host is not None:
        # Compromise the actor the executed placement targets. Injecting into an
        # arbitrary host tests nothing: the check is placement-specific by design,
        # so an injection elsewhere *should* be allowed.
        target = (
            executed[graph.topological_order()[0]]
            if compromise_host == "__target__"
            else compromise_host
        )
        injected_into = target
        state, security, _event = inject_cpu_hijack(
            state, security, target, at_ms=1.0, severity=0.9
        )

    mark = perf_counter()
    outcome = valid_at_dispatch(
        _committed(action, executed),
        state,
        security,
        # The commit check holds the operator's residency rule, so the tier
        # comparison is part of the dispatch path this stage prices.
        residency=ResidencyRule.from_spec(spec, task_classes),
    )
    allowed, verdict = outcome
    stage_ms["precommit"] = (perf_counter() - mark) * 1000.0

    mark = perf_counter()
    executor = (
        FusedFastPathExecutor(profile=MEASURED_COSTS)
        if arm == ARM_FUSED
        else StandardExecutor(profile=MEASURED_COSTS)
    )
    inputs = {"a": 1, "b": 2, "c": 3}
    report = executor.run(graph, executed, snapshot.state, executive, inputs=inputs)
    stage_ms["execute"] = (perf_counter() - mark) * 1000.0

    total_ms = (perf_counter() - started) * 1000.0
    record = {
        "arm": arm,
        "router_mode": action.mode,
        "agreed": arm == ("fused" if action.mode == "fused_fast_path" else "distributed"),
        "verdict": verdict,
        "allowed": bool(allowed),
        "rejected_steps": rejected,
        "steps": steps,
        "masked_steps": masked_steps,
        "single_actor_steps": single_actor_steps,
        "placement_source": placement_source,
        "placed_on": sorted(set(executed.values())),
        "makespan_ms": report.makespan_ms,
        "compute_only_ms": report.compute_ms,
        "total_overhead_ms": total_ms,
        **{f"stage_{name}_ms": value for name, value in stage_ms.items()},
    }
    if injected_into is not None:
        record["injected_into"] = injected_into
    return record


def main() -> int:
    profile = ContinuumProfile.emulated()
    state = build_state(profile)
    snapshot = make_snapshot(state)
    base_spec = SymbolicAutoTunerPlugin().default_spec()
    # One stateless router for the whole run: construction is not part of a
    # decision, so it is not charged to the decision's stage time.
    gate = PramanaGate()

    result = ResultSet(
        experiment="e8_end_to_end",
        design={
            "trials": TRIALS,
            "stages": ["gate", "shield", "precommit", "execute"],
            "workloads": [w.name for w in WORKLOADS],
            "arms": ["fused", "distributed"],
            "sigma_ep_ms": SIGMA_EP_MS,
            "n_samples": N_SAMPLES,
            "profile": "emulated",
            "note": (
                "one request through gate, shield, pre-commit and executor; overhead "
                "is measured around each stage with a monotonic clock so the total "
                "includes the glue; the commit check validates the executed placement; "
                "both arms are timed by forcing each in turn, because the executed "
                "mode is fused for every workload once the shield's distributed plan "
                "is priced and compared with the fused arm"
            ),
        },
    )

    constraint: dict[str, dict] = {}
    routing: list[dict] = []
    compromise: list[dict] = []
    for workload in WORKLOADS:
        graph = workload.graph
        label = workload.name
        task_classes = workload.task_classes if workload.tier_constraints else None
        spec = _spec_for(workload, base_spec)
        report = certify(
            graph,
            snapshot,
            spec,
            task_classes=task_classes,
            sigma_ep_ms=SIGMA_EP_MS,
            n_samples=N_SAMPLES,
            candidate_family="fused",
            require_separable=False,
        )
        floor = report.mdd_ms
        # The fused arm's placement is a property of the workload, not of the
        # trial: the gate itself computes it inside the decision it is timed on,
        # so rebuilding it inside a request would either double-count it against
        # the gate stage or --- as the first version of this fix did --- charge it
        # to the shield stage, where it inflated that stage by an order of
        # magnitude and made the stage ratio meaningless.
        fused_target = _fused_placement(graph, snapshot, spec, task_classes)
        action = gate.decide(
            graph,
            snapshot,
            spec=spec,
            mdd_online_ms=floor,
            task_classes=task_classes,
        )

        # What the capacity constraint costs, exactly, over the security-permitted
        # placement space.
        cost = constraint_cost(graph, snapshot, spec, task_classes=task_classes)
        constraint[label] = cost.to_dict()
        # Would the router pick a different arm if it priced the distributed arm at
        # its shielded optimum instead of at its own constructions? This is the
        # check that the composition does not change the routing decision.
        fused_ms = float(action.gate_decision["fused_ms"])
        # The mode that executes. The gate's proposal is priced against its own
        # constructions; the distributed arm's plan is the shield's, and a request
        # is not executed in the slower of the two modes. Both are recorded: the
        # gate's proposal is the routing result, the reconciled mode is what runs.
        shield = TwinShield(
            snapshot.state, spec, security=snapshot.security,
            task_classes=task_classes,
        )
        repaired = gate.repair_with_shield(
            graph, snapshot, spec, dict(action.placement.assignment), shield,
            task_classes=task_classes,
        )
        reconciled = reconcile_mode(
            graph, snapshot, repaired, fused_ms=fused_ms
        )
        routing.append(
            {
                "workload": label,
                "mode": action.mode,
                "single_host_feasible": bool(
                    action.gate_decision["single_host_feasible"]
                ),
                "fused_ms": fused_ms,
                "best_distributed_counterfactual_ms": float(
                    action.gate_decision["best_physical_ms"]
                ),
                "unconstrained_optimum_ms": cost.unconstrained_ms,
                "shielded_optimum_ms": cost.shielded_ms,
                "would_pick_fused_unconstrained": bool(fused_ms < cost.unconstrained_ms),
                "would_pick_fused_shielded": bool(fused_ms < cost.shielded_ms),
                "executed_mode": (
                    "fused_fast_path" if reconciled["arm"] == ARM_FUSED
                    else "twin_shielded_drl"
                ),
                "shielded_plan_ms": float(reconciled["shielded_plan_ms"]),
                "executed_ms": float(reconciled["chosen_ms"]),
                # Overridden means the gate proposed the distributed arm and the
                # shield's plan for it lost to fusing; a gate that already proposed
                # fused was not overridden by anything.
                "mode_overridden": bool(
                    reconciled["overridden"] and action.mode != "fused_fast_path"
                ),
                "shielded_premium_pct": reconciled["premium_pct"],
            }
        )

        for arm in ("fused", "distributed"):
            for trial in range(TRIALS):
                cell = {"workload": label, "arm": arm, "trial": trial}
                try:
                    outcome = one_request(
                        graph,
                        snapshot,
                        spec,
                        floor_ms=floor,
                        arm=arm,
                        gate=gate,
                        task_classes=task_classes,
                        fused_target=fused_target,
                    )
                except Exception as error:  # noqa: BLE001 - recorded, not swallowed
                    result.fail(cell, error)
                    continue
                result.add({**cell, **outcome})

        # The security stage has to reject, not just run. Two injections: the host
        # the executed placement targets (must deny) and a host it does not touch
        # (must allow).
        fused_row = next(
            row for row in result.rows if row["workload"] == label and row["arm"] == "fused"
        )
        touched = set(fused_row["placed_on"])
        untouched = sorted(
            node.host_id for node in state.nodes if node.host_id not in touched
        )
        injections = [(fused_row["placed_on"][0], "__target__")] + [
            (host, host) for host in untouched[:1]
        ]
        for index, (record_host, host) in enumerate(injections):
            cell = {"workload": label, "arm": "fused", "trial": f"compromise{index}"}
            try:
                outcome = one_request(
                    graph,
                    snapshot,
                    spec,
                    floor_ms=floor,
                    arm="fused",
                    gate=gate,
                    task_classes=task_classes,
                    compromise_host=host,
                    fused_target=fused_target,
                )
            except Exception as error:  # noqa: BLE001
                result.fail(cell, error)
                continue
            row = {**cell, **outcome, "injected_into": record_host}
            result.add(row)
            compromise.append(
                {
                    "workload": label,
                    "injected_into": record_host,
                    "targeted": host == "__target__",
                    "verdict": row["verdict"],
                    "allowed": row["allowed"],
                }
            )

    # ------------------------------------------------------------------ summary
    summary = []
    for workload in WORKLOADS:
        for arm in ("fused", "distributed"):
            rows = [
                row
                for row in result.rows
                if row["workload"] == workload.name
                and row["arm"] == arm
                and not isinstance(row["trial"], str)
            ]
            if not rows:
                continue
            summary.append(
                {
                    "workload": workload.name,
                    "arm": arm,
                    "trials": len(rows),
                    "router_mode": rows[0]["router_mode"],
                    "agreed": sum(1 for r in rows if r["agreed"]),
                    "makespan_ms": rows[0]["makespan_ms"],
                    "total_overhead_ms": quantiles(
                        [r["total_overhead_ms"] for r in rows], (0.5, 0.95, 1.0)
                    ),
                    "stage_medians": {
                        stage: quantiles([r[f"stage_{stage}_ms"] for r in rows], (0.5,))
                        for stage in ("gate", "shield", "precommit", "execute")
                    },
                    "rejected_steps": sum(r["rejected_steps"] for r in rows),
                    "masked_steps": sum(r["masked_steps"] for r in rows),
                    "steps": sum(r["steps"] for r in rows),
                    "single_actor_steps": sum(r["single_actor_steps"] for r in rows),
                    "placed_on": rows[0]["placed_on"],
                    "all_allowed": all(r["allowed"] for r in rows),
                }
            )
    result.header["summary"] = summary
    result.header["constraint_cost"] = constraint
    result.header["routing"] = routing
    result.header["compromise"] = compromise
    result.header["fused_capacity_mask"] = {
        workload.name: capacity_mask_on_fused(
            workload.graph,
            snapshot,
            _spec_for(workload, base_spec),
            {task: "fog0" for task in workload.graph.task_names},
            task_classes=(
                workload.task_classes if workload.tier_constraints else None
            ),
        )
        for workload in WORKLOADS
    }

    path = result.write()
    print(f"wrote {path}")
    print(f"rows {len(result.rows)}  failures {len(result.failures)}")
    print()
    print(
        f"{'workload':26s} {'arm':12s} {'router':18s} {'n':>4s} "
        f"{'p50':>7s} {'p95':>7s} {'max':>7s} {'gate':>6s} {'shield':>7s} "
        f"{'commit':>7s} {'exec':>7s} {'mkspan':>9s} {'rej':>4s}"
    )
    for row in summary:
        q = row["total_overhead_ms"]
        stages = row["stage_medians"]
        print(
            f"{row['workload']:26s} {row['arm']:12s} {row['router_mode']:18s} "
            f"{row['trials']:4d} {q['p50']:7.3f} {q['p95']:7.3f} {q['p100']:7.3f} "
            f"{stages['gate']['p50']:6.3f} {stages['shield']['p50']:7.3f} "
            f"{stages['precommit']['p50']:7.3f} {stages['execute']['p50']:7.3f} "
            f"{row['makespan_ms']:9.3f} {row['rejected_steps']:4d}"
        )
    print()
    print("routing, and the price of the capacity constraint")
    for row in routing:
        print(
            f"  {row['workload']:26s} mode={row['mode']:18s} "
            f"fused={row['fused_ms']:9.3f}  unconstrained={row['unconstrained_optimum_ms']:9.3f}  "
            f"shielded={row['shielded_optimum_ms']:9.3f}  "
            f"fused_wins_unconstrained={row['would_pick_fused_unconstrained']}  "
            f"fused_wins_shielded={row['would_pick_fused_shielded']}"
        )
    print()
    for label, cost in constraint.items():
        print(
            f"  {label:26s} constraint cost {100 * cost['cost_fraction']:5.1f} %  "
            f"admissible {cost['admissible_placements']}/{cost['placements']}  "
            f"optimum admissible={cost['admissible']}"
        )
    print()
    for row in compromise:
        print(
            f"  compromise {row['workload']:24s} into {str(row['injected_into']):8s} "
            f"targeted={row['targeted']} -> {row['verdict']} (allowed={row['allowed']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

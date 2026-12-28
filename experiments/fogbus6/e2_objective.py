"""E2: does the shield bind, and what is the objective actually made of?

Two questions, one driver, because they are the same question asked twice. The
naive multi-term reward shaping can exhibit a shaping share of 0.949 (94.9 % of the learning signal
auxiliary terms) and a shield that bound on 1.5-9.4 % of steps. This experiment
re-measures both under FogBus6 and reports them per cell rather than as a single
headline, because the interesting result is how they move with the workload.

Design (pre-declared in README.md):

* workloads: W1 (micro), W2 (heavy), and three synthetic points spanning the
  compute axis so the shaping share is a curve rather than a number;
* ``epsilon_load`` in {0.15, 0.25, 0.35, 0.50, 0.65, 0.95};
* specs: pure-physical (no shaping, ``kappa = 0`` by construction) and the
  shipped shaped reward, so the two can be compared on the same placements;
* every cell records the shield's pruning rate, its strict binding rate, the
  emptiness rate, the fraction of the objective that is shaping, kappa and rho,
  and the achieved makespan under the shield's own greedy.

The decision rule and the falsifier are in README.md; the driver only records.
It does not decide which cells "count".
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
sys.path.insert(0, os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2])))

from common import ResultSet, mean, quantiles  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    ContinuumProfile,
    build_state,
    get_workload,
    make_snapshot,
)
from fogbus6_core.intelligence.symbolic_advisor import (
    SymbolicAutoTunerPlugin,  # noqa: E402
)
from fogbus6_core.pramana import (  # noqa: E402
    DEFAULT_AMDAHL_ETA,
    SHIPPED_REWARD_WEIGHTS,
    certify,
    reward_cost_terms,
)
from fogbus6_core.scheduler import TwinShield  # noqa: E402
from fogbus6_core.twin import evaluate_makespan  # noqa: E402

EPSILONS = (0.15, 0.25, 0.35, 0.50, 0.65, 0.95)
SEEDS = (11, 12, 13, 14, 15)
WORKLOAD_NAMES = ("W1", "W2", "W3")
#: Compute multipliers applied to W1 so the shaping share is measured along the
#: axis that actually moves it, rather than at a single point.
COMPUTE_SCALES = (1.0, 10.0, 100.0)
ALTERNATIVE_FORM = "amdahl"
AMDAHL_ETA = float(DEFAULT_AMDAHL_ETA)
SAMPLING_STRATEGY = "stratified"


def build_variants() -> list[tuple[str, object]]:
    """Workload variants: the three named ones plus W1 scaled along compute."""
    from fogbus6_core.continuum import scale_compute

    variants: list[tuple[str, object]] = []
    for name in WORKLOAD_NAMES:
        variants.append((name, get_workload(name)))
    for factor in COMPUTE_SCALES:
        if factor == 1.0:
            continue
        scaled = scale_compute(get_workload("W1"), factor)
        variants.append((f"W1x{factor:g}", scaled))
    return variants


def run_spec(
    workload,
    snapshot,
    spec,
    *,
    epsilon_load: float,
    seed: int,
    imbalance_scale: str = "normalized",
) -> dict[str, object]:
    """Shield and objective statistics for one (workload, spec, epsilon) cell."""
    active = replace(spec, epsilon_load=epsilon_load)
    shield = TwinShield(snapshot.state, active, security=snapshot.security)
    graph = workload.graph
    demands = graph.compute_ms

    partial: dict[str, str] = {}
    empty_steps = 0
    multi_choice_steps = 0
    pruned_steps = 0
    single_actor_would_result = 0
    for task in graph.topological_order():
        decision = shield.decide(task, partial, demands)
        if decision.admissible:
            partial[task] = min(
                decision.admissible,
                key=lambda host: (decision.imbalance_by_host.get(host, 0.0), host),
            )
        else:
            empty_steps += 1
        if len(decision.imbalance_by_host) > 1:
            multi_choice_steps += 1
            if decision.bounded:
                pruned_steps += 1

    placed_hosts = set(partial.values())
    if len(placed_hosts) == 1:
        single_actor_would_result = 1

    makespan = evaluate_makespan(graph, partial, snapshot.state).makespan_ms

    report = certify(
        graph,
        snapshot,
        active,
        sigma_ep_ms=0.7354,
        n_samples=4,
        rng_seed=seed,
        require_separable=False,
        placement_sample_limit=1500,
        reward_weights=dict(SHIPPED_REWARD_WEIGHTS) if spec.weights_shaping else None,
        alternative_form=ALTERNATIVE_FORM,
        amdahl_eta=AMDAHL_ETA,
        sampling_strategy=SAMPLING_STRATEGY,
        normalize_imbalance_over_eligible=True,
        imbalance_scale=imbalance_scale,
    )
    legacy_report = (
        certify(
            graph,
            snapshot,
            active,
            sigma_ep_ms=0.7354,
            n_samples=4,
            rng_seed=seed,
            require_separable=False,
            placement_sample_limit=1500,
            reward_weights=dict(SHIPPED_REWARD_WEIGHTS),
            alternative_form=ALTERNATIVE_FORM,
            amdahl_eta=AMDAHL_ETA,
            sampling_strategy=SAMPLING_STRATEGY,
            normalize_imbalance_over_eligible=True,
            imbalance_scale="raw_cov",
        )
        if spec.weights_shaping
        else None
    )
    fused_report = certify(
        graph,
        snapshot,
        active,
        sigma_ep_ms=0.7354,
        n_samples=4,
        rng_seed=seed,
        require_separable=False,
        candidate_family="fused",
        reward_weights=dict(SHIPPED_REWARD_WEIGHTS) if spec.weights_shaping else None,
        alternative_form=ALTERNATIVE_FORM,
        amdahl_eta=AMDAHL_ETA,
        normalize_imbalance_over_eligible=True,
        imbalance_scale=imbalance_scale,
    )
    obj_detail = report.detail.get("objective", {})
    legacy_obj = legacy_report.detail.get("objective", {}) if legacy_report is not None else {}
    delta_detail = report.detail.get("delta", {})
    fused_delta = fused_report.detail.get("delta", {})
    regret_top1_ms = float(
        obj_detail.get("regret_top1_ms", obj_detail.get("top1_regret_ms", 0.0))
    )
    rho_top_decile = float(obj_detail.get("top_decile_rho", 1.0))
    rho_uniform_stratum = obj_detail.get("rho_uniform_stratum")

    physical_terms, shaping_terms = reward_cost_terms(
        active, dict(SHIPPED_REWARD_WEIGHTS) if spec.weights_shaping else None
    )
    physical = float(sum(physical_terms.values()))
    shaping = float(sum(shaping_terms.values()))
    total = shaping + physical
    return {
        "imbalance_scale": imbalance_scale,
        "kappa": report.kappa,
        "rho": report.rho,
        "kappa_legacy_raw_cov": float(legacy_report.kappa) if legacy_report is not None else 0.0,
        "rho_legacy_raw_cov": float(legacy_report.rho) if legacy_report is not None else float(report.rho),
        "regret_top1_ms_legacy_raw_cov": float(
            legacy_obj.get("regret_top1_ms", legacy_obj.get("top1_regret_ms", 0.0))
        )
        if legacy_report is not None
        else regret_top1_ms,
        "rho_top_decile": rho_top_decile,
        "rho_uniform_stratum": (
            None if rho_uniform_stratum is None else float(rho_uniform_stratum)
        ),
        "regret_top1_ms": regret_top1_ms,
        "delta_lower_ms": float(report.delta_lower_ms),
        "delta_upper_ms": float(report.delta_upper_ms),
        "delta_basis": report.delta_basis,
        "alternative_form": str(delta_detail.get("alternative_form", ALTERNATIVE_FORM)),
        "amdahl_eta": float(delta_detail.get("amdahl_eta", AMDAHL_ETA)),
        "fused_delta_lower_ms": float(fused_report.delta_lower_ms),
        "fused_delta_upper_ms": float(fused_report.delta_upper_ms),
        "fused_single_startup": bool(fused_delta.get("fused_single_startup", True)),
        "fused_separable": bool(fused_report.separable),
        "shield_yield_normalised": report.shield_yield,
        "strict_binding_rate": shield.strict_binding_rate(),
        "pruning_rate": (pruned_steps / multi_choice_steps) if multi_choice_steps else 0.0,
        "empty_step_rate": empty_steps / max(1, len(graph.tasks)),
        "multi_choice_steps": multi_choice_steps,
        "single_actor_episode": single_actor_would_result,
        "makespan_ms": makespan,
        "shaping_share": (shaping / total) if total > 0 else 0.0,
        "c_phys": physical,
        "c_shape": shaping,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--imbalance-scale",
        choices=("normalized", "raw_cov"),
        default="normalized",
    )
    args = parser.parse_args(argv if argv is not None else [])

    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    physical = SymbolicAutoTunerPlugin().default_spec()
    shaped = replace(
        physical,
        spec_id="shipped-shaped",
        weights_shaping={"imbalance": 0.25, "overload": 0.5},
        provenance="shipped_reward",
    )

    result = ResultSet(
        experiment="e2_objective",
        design={
            "workloads": [name for name, _ in build_variants()],
            "epsilons": list(EPSILONS),
            "seeds": list(SEEDS),
            "specs": ["pure_physical", "shipped_shaped"],
            "profile": "emulated",
            "sigma_ep_ms": 0.7354,
            "n_samples": 4,
            "alternative_form": ALTERNATIVE_FORM,
            "amdahl_eta": AMDAHL_ETA,
            "sampling_strategy": SAMPLING_STRATEGY,
            "fused_single_startup": True,
            "normalize_imbalance_over_eligible": True,
            "imbalance_scale": args.imbalance_scale,
        },
    )

    for name, workload in build_variants():
        for spec_label, spec in (("pure_physical", physical), ("shipped_shaped", shaped)):
            for epsilon in EPSILONS:
                for seed in SEEDS:
                    cell = {
                        "workload": name,
                        "spec": spec_label,
                        "epsilon_load": epsilon,
                        "seed": seed,
                    }
                    try:
                        stats = run_spec(
                            workload, snapshot, spec,
                            epsilon_load=epsilon, seed=seed,
                            imbalance_scale=args.imbalance_scale,
                        )
                    except Exception as error:  # recorded, not dropped
                        result.fail(cell, error)
                        continue
                    result.add({**cell, **stats})

    # Per-cell aggregation, so the paper reads a table rather than a scatter.
    grouped: dict[tuple[str, str, float], list[dict[str, object]]] = {}
    for row in result.rows:
        key = (row["workload"], row["spec"], row["epsilon_load"])
        grouped.setdefault(key, []).append(row)

    summary = []
    for (workload, spec_label, epsilon), rows in sorted(grouped.items()):
        summary.append(
            {
                "workload": workload,
                "spec": spec_label,
                "epsilon_load": epsilon,
                "n": len(rows),
                "shaping_share_mean": mean([r["shaping_share"] for r in rows]),
                "kappa_mean": mean([r["kappa"] for r in rows]),
                "rho_mean": mean([r["rho"] for r in rows]),
                "kappa_legacy_raw_cov_mean": mean([r["kappa_legacy_raw_cov"] for r in rows]),
                "rho_legacy_raw_cov_mean": mean([r["rho_legacy_raw_cov"] for r in rows]),
                "regret_top1_ms_legacy_raw_cov_mean": mean(
                    [r["regret_top1_ms_legacy_raw_cov"] for r in rows]
                ),
                "rho_top_decile_mean": mean([r["rho_top_decile"] for r in rows]),
                "regret_top1_ms_mean": mean([r["regret_top1_ms"] for r in rows]),
                "delta_lower_ms_mean": mean([r["delta_lower_ms"] for r in rows]),
                "delta_upper_ms_mean": mean([r["delta_upper_ms"] for r in rows]),
                "fused_delta_lower_ms_mean": mean(
                    [r["fused_delta_lower_ms"] for r in rows]
                ),
                "fused_delta_upper_ms_mean": mean(
                    [r["fused_delta_upper_ms"] for r in rows]
                ),
                "strict_binding_rate_mean": mean([r["strict_binding_rate"] for r in rows]),
                "strict_binding_rate_quantiles": quantiles(
                    [r["strict_binding_rate"] for r in rows]
                ),
                "pruning_rate_mean": mean([r["pruning_rate"] for r in rows]),
                "empty_step_rate_max": max(r["empty_step_rate"] for r in rows),
                "single_actor_episodes": sum(r["single_actor_episode"] for r in rows),
                "makespan_ms_mean": mean([r["makespan_ms"] for r in rows]),
            }
        )
    result.header["summary"] = summary

    path = result.write(out=args.out)
    print(f"wrote {path}")
    print(f"rows {len(result.rows)}  failures {len(result.failures)}")
    print()
    print(f"{'workload':10s} {'spec':15s} {'eps':>5s} {'shape%':>7s} {'kappa':>10s} "
          f"{'rho':>6s} {'regret':>8s} {'strict':>7s} {'prune':>6s} {'empty':>6s}")
    for row in summary:
        print(
            f"{row['workload']:10s} {row['spec']:15s} {row['epsilon_load']:5.2f} "
            f"{row['shaping_share_mean']*100:6.1f}% {row['kappa_mean']:10.3g} "
            f"{row['rho_mean']:6.3f} {row['regret_top1_ms_mean']:8.3f} "
            f"{row['strict_binding_rate_mean']:7.3f} {row['pruning_rate_mean']:6.3f} "
            f"{row['empty_step_rate_max']:6.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

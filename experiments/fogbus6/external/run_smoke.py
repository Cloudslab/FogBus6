"""Smoke run for the external comparison arms and the certificate audit.

This is the implementation test, not the manuscript experiment.  It runs the
four recommended arms on the emulated continuum and writes one result envelope
with twin provenance, so the testbed campaign can be a change of apparatus
rather than a change of code.

What it does per (workload, candidate family) cell:

1. certifies the workload with the paper's own ``pramana.certify`` (fused or
   all placements, the design's sigma and sample count);
2. rebuilds the exact candidate set the certificate graded, with the twin's
   form-A makespans;
3. runs HEFT, CPOP, RT-SANE and GA-DRL, validates each answer against the
   residency mask, and scores it against the set's oracle;
4. simulates the four statistical decision rules plus the certificate on the
   same measurements and records refusal rate, material/exact flips and regret;
5. writes every row to ``results/external_smoke.json`` (or ``--out``).

GA-DRL is trained on the selected workloads before evaluation, so its cells are
in-sample and labelled as such.  That is acceptable for a smoke run; the paper
campaign must split train and evaluation workloads and report both.

Usage
-----

    python experiments/fogbus6/external/run_smoke.py
    python experiments/fogbus6/external/run_smoke.py --workloads W1,W2,W3 \\
        --families fused,all --draws 100 --gadrl-episodes 120
    python experiments/fogbus6/external/run_smoke.py --gadrl-episodes 0

The deadline passed to RT-SANE is ``deadline_factor * the set's oracle
makespan``.  It is a workload parameter assigned by the driver, not knowledge
the arm has; every deadline-aware arm receives the same number, and the audit
scores the true makespan against it.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RUNTIME = REPO / "fogbus6" if (REPO / "fogbus6" / "fogbus6_core").is_dir() else REPO
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(RUNTIME))

from common import ResultSet  # noqa: E402

from external.audit import RULES, audit_arms, simulate_rules  # noqa: E402
from external.base import (  # noqa: E402
    candidate_set_from_report,
    spec_for_workload,
    task_classes_for,
)
from external.heft import CPOPPolicy, HEFTPolicy  # noqa: E402
from external.rtsane import RTSANEPolicy  # noqa: E402
from fogbus6_core.continuum import (  # noqa: E402
    ContinuumProfile,
    build_state,
    get_workload,
    make_snapshot,
)
from fogbus6_core.intelligence.symbolic_advisor import (  # noqa: E402
    SymbolicAutoTunerPlugin,
)
from fogbus6_core.pramana import certify  # noqa: E402

SIGMA_EP_MS = 0.7354
N_SAMPLES = 4
PLACEMENT_SAMPLE_LIMIT = 1500


def _parse_csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _workloads(keys: Sequence[str]) -> list[tuple[str, Any]]:
    rows = []
    for key in keys:
        workload = get_workload(key)
        rows.append((key, workload))
    return rows


def _train_gadrl(
    workloads: Sequence[tuple[str, Any]],
    snapshot: Any,
    base_spec: Any,
    *,
    episodes: int,
    seed: int,
) -> tuple[Any, dict[str, Any]]:
    from external.gadrl import GADRLConfig, GADRLPolicy

    policy = GADRLPolicy(GADRLConfig(seed=seed))
    training = [
        (
            workload.graph,
            snapshot,
            spec_for_workload(base_spec, workload),
            task_classes_for(workload),
        )
        for _, workload in workloads
    ]
    history = policy.train(training, episodes=episodes, seed=seed)
    summary = {
        "episodes": episodes,
        "first_makespan_ms": history[0]["makespan_ms"] if history else None,
        "last_makespan_ms": history[-1]["makespan_ms"] if history else None,
        "last_loss": history[-1]["loss"] if history else None,
        "in_sample": True,
    }
    return policy, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", default="W1,W2,W3")
    parser.add_argument("--families", default="fused,all")
    parser.add_argument(
        "--profile", default="emulated", choices=("emulated", "measured")
    )
    parser.add_argument("--sample-limit", type=int, default=PLACEMENT_SAMPLE_LIMIT)
    parser.add_argument("--sigma", type=float, default=SIGMA_EP_MS)
    parser.add_argument("--n-samples", type=int, default=N_SAMPLES)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deadline-factor", type=float, default=1.2)
    parser.add_argument("--gadrl-episodes", type=int, default=120)
    parser.add_argument(
        "--gadrl-checkpoint",
        default=None,
        help="load a trained GA-DRL checkpoint instead of training in-sample",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    workload_keys = _parse_csv(args.workloads)
    families = _parse_csv(args.families)
    if not workload_keys:
        raise SystemExit("no workloads selected")
    for family in families:
        if family not in ("fused", "all"):
            raise SystemExit(f"unknown family {family!r}")
    if args.deadline_factor <= 0.0:
        raise SystemExit("deadline-factor must be positive")

    if args.profile == "measured":
        # The re-anchored fleet profile: per-host calibration and the measured
        # RTT matrix recorded by the campaigns.  Imported lazily so the smoke
        # run does not depend on the fleet artefacts when it is emulated.
        from certificate_population import build_profile

        profile = build_profile("measured")
    else:
        profile = ContinuumProfile.emulated()
    snapshot = make_snapshot(build_state(profile))
    base_spec = SymbolicAutoTunerPlugin().default_spec()
    workloads = _workloads(workload_keys)

    result = ResultSet(
        experiment="external_smoke",
        design={
            "purpose": (
                "implementation smoke run for the external arms and the "
                "certificate audit; not the manuscript experiment"
            ),
            "profile": args.profile,
            "workloads": list(workload_keys),
            "families": list(families),
            "sigma_ep_ms": args.sigma,
            "n_samples": args.n_samples,
            "placement_sample_limit": args.sample_limit,
            "draws": args.draws,
            "seed": args.seed,
            "deadline_factor": args.deadline_factor,
            "gadrl_episodes": args.gadrl_episodes,
            "provenance_note": (
                "every placement and makespan here is a twin evaluation; no "
                "live measurement is included"
            ),
        },
    )

    gadrl = None
    try:
        from external.gadrl import GADRLConfig, GADRLPolicy
        has_torch_gadrl = True
    except ImportError:
        has_torch_gadrl = False

    if not has_torch_gadrl:
        gadrl_summary = {
            "episodes": 0,
            "in_sample": None,
            "status": "skipped_missing_optional_dependency",
            "missing_package": "torch",
        }
    elif args.gadrl_checkpoint:
        try:
            gadrl = GADRLPolicy(GADRLConfig(seed=args.seed))
            gadrl.load(args.gadrl_checkpoint)
            gadrl_summary = {
                "checkpoint": args.gadrl_checkpoint,
                "episodes": gadrl.episodes_trained,
                "in_sample": False,
            }
        except Exception as error:  # noqa: BLE001 - a failed load is a result
            result.fail({"cell": "gadrl-checkpoint"}, error)
            gadrl = GADRLPolicy(GADRLConfig(seed=args.seed))
            gadrl_summary = {"episodes": 0, "error": type(error).__name__}
    elif args.gadrl_episodes > 0:
        try:
            gadrl, gadrl_summary = _train_gadrl(
                workloads,
                snapshot,
                base_spec,
                episodes=args.gadrl_episodes,
                seed=args.seed,
            )
        except Exception as error:  # noqa: BLE001 - a failed training is a result
            result.fail({"cell": "gadrl-training"}, error)
            gadrl = GADRLPolicy(GADRLConfig(seed=args.seed))
            gadrl_summary = {"episodes": 0, "error": type(error).__name__}
    else:
        gadrl = GADRLPolicy(GADRLConfig(seed=args.seed))
        gadrl_summary = {"episodes": 0, "in_sample": None}
    result.header["gadrl_training"] = gadrl_summary
    result.header["data_provenance"] = "twin"
    result.header["placement_source"] = (
        "digital twin, form-A multiplicative-rate makespan; no live measurement"
    )

    verdict_counts: dict[str, dict[str, int]] = {}

    for key, workload in workloads:
        spec = spec_for_workload(base_spec, workload, spec_id=f"ext-{key}")
        task_classes = task_classes_for(workload)
        for family in families:
            cell = {"workload": key, "family": family}
            try:
                report = certify(
                    workload.graph,
                    snapshot,
                    spec,
                    task_classes=task_classes,
                    sigma_ep_ms=args.sigma,
                    n_samples=args.n_samples,
                    placement_sample_limit=args.sample_limit,
                    candidate_family=family,
                    shield_yield_rule="normalised",
                    require_separable=False,
                )
                candidate_set = candidate_set_from_report(
                    report, workload.graph, snapshot
                )
            except Exception as error:  # noqa: BLE001 - a failed cell is a result
                result.fail(cell, error)
                continue

            verdict = str(report.detail["separation"])
            verdict_counts.setdefault(family, {"separable": 0, "undetermined": 0, "none": 0})
            verdict_counts[family][verdict] += 1
            deadline_ms = args.deadline_factor * candidate_set.oracle_ms

            arms = [
                arm
                for arm in (HEFTPolicy(), CPOPPolicy(), RTSANEPolicy(), gadrl)
                if arm is not None
            ]
            decisions = []
            for arm in arms:
                try:
                    decision = arm.place(
                        workload.graph,
                        snapshot,
                        spec,
                        task_classes=task_classes,
                        deadline_ms=deadline_ms,
                    )
                    decisions.append(decision)
                except Exception as error:  # noqa: BLE001 - an arm failure is a result
                    result.fail({**cell, "arm": getattr(arm, "name", type(arm).__name__)}, error)

            for row in audit_arms(
                report,
                candidate_set,
                decisions,
                graph=workload.graph,
                snapshot=snapshot,
            ):
                makespan = row["makespan_ms"]
                result.add(
                    {
                        "kind": "arm",
                        "provenance": "twin",
                        "workload": key,
                        "name": workload.name,
                        "family": family,
                        "verdict": verdict,
                        "sampled": candidate_set.sampled,
                        "placements": len(candidate_set),
                        "space_size": candidate_set.space_size,
                        "oracle_ms": row["oracle_ms"],
                        "deadline_ms": deadline_ms,
                        "family_violation": (
                            family == "fused"
                            and len(set(row["placement"].values())) > 1
                        ),
                        "deadline_met": makespan <= deadline_ms,
                        "deadline_met_estimate": row["deadline_met_estimate"],
                        **{
                            name: row[name]
                            for name in (
                                "arm",
                                "makespan_ms",
                                "in_certified_set",
                                "regret_ms",
                                "gap_to_sample_oracle_ms",
                                "committed_on_undetermined",
                                "committed_without_separable",
                                "decision_ms",
                                "security_violations",
                                "placement",
                                "notes",
                            )
                        },
                    }
                )

            try:
                rules = simulate_rules(
                    report,
                    candidate_set,
                    sigma_ms=args.sigma,
                    n_samples=args.n_samples,
                    draws=args.draws,
                    seed=args.seed,
                )
            except Exception as error:  # noqa: BLE001 - a failed audit is a result
                result.fail({**cell, "audit": "simulate_rules"}, error)
                continue
            for rule in RULES:
                summary = rules["rules"][rule]
                result.add(
                    {
                        "kind": "rule",
                        "provenance": "twin",
                        "workload": key,
                        "name": workload.name,
                        "family": family,
                        "verdict": verdict,
                        "sampled": candidate_set.sampled,
                        "placements": len(candidate_set),
                        "space_size": candidate_set.space_size,
                        "rule": rule,
                        "conformal_q_ms": rules["conformal_q_ms"],
                        **summary,
                    }
                )

    result.header["verdict_counts"] = verdict_counts
    path = result.write(out=args.out)
    print(f"wrote {path}")
    print(
        f"rows {len(result.rows)}  failures {len(result.failures)}  "
        f"gadrl episodes {gadrl_summary.get('episodes')}"
    )
    print()
    header = (
        f"{'workload':8s} {'family':6s} {'arm':8s} {'verdict':13s} "
        f"{'in':3s} {'ms':>10s} {'regret':>9s} {'dec ms':>8s} {'viol':>4s}"
    )
    print(header)
    for row in result.rows:
        if row["kind"] != "arm":
            continue
        if row["regret_ms"] is not None:
            gap = f"{row['regret_ms']:9.3f}"
        else:
            # A sampled certificate grades only a sample; an arm outside it is
            # marked with ~ and its gap is to the sample's oracle, not a true
            # regret.  It is not pooled with the in-set rows.
            gap = f"~{row['gap_to_sample_oracle_ms']:8.3f}"
        marker = "!" if row.get("family_violation") else " "
        print(
            f"{row['workload']:8s} {row['family']:6s} {row['arm']:8s} "
            f"{row['verdict']:13s} {str(row['in_certified_set'])[0]}{marker}"
            f"{'':1s} {row['makespan_ms']:10.3f} {gap} "
            f"{row['decision_ms']:8.3f} {row['security_violations']:4d}"
        )
    print()
    print("~ = placement outside a sampled certified set; gap is to its oracle")
    print("! = a multi-host placement returned for a fused-family cell")
    print()

    def _fmt(value: float | None, width: int) -> str:
        return "-".rjust(width) if value is None else f"{value:{width}.3f}"

    print(
        f"{'workload':8s} {'family':6s} {'rule':13s} {'commit':>7s} "
        f"{'regret':>9s} {'exact':>7s} {'material':>8s}"
    )
    for row in result.rows:
        if row["kind"] != "rule":
            continue
        print(
            f"{row['workload']:8s} {row['family']:6s} {row['rule']:13s} "
            f"{row['commit_rate']:7.3f} "
            f"{_fmt(row['mean_regret_ms'], 9)} "
            f"{_fmt(row['exact_flip_rate'], 7)} "
            f"{_fmt(row['material_flip_rate'], 8)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The certificate on the whole implemented population, under both candidate families.

The paper's central object is a three-state verdict about *placement
identifiability*: the range a request's cost can move when the placement changes
(Delta) is compared with the floor at which the apparatus could detect such a
difference (MDD). A workload is **separable** when the whole interval clears the
floor, **undetermined** when the interval straddles it, and **none** when the whole
interval is below it. The verdict is a property of a *pair* --- the workload and the
action set it is certified against --- which is the paper's stated dependence of
D1's answer on the candidate set.

Until now the paper showed that property on two worked examples (W1 and W2, in
``certificate_examples.py``). Two examples cannot show what a *reader* needs, which
is how a population of real applications distributes across the three states, and
whether the answer changes when the action set does. This driver certifies all
thirteen implemented workloads under both families:

* ``family="fused"`` --- the action set is the single-actor placements, which is
  what the fast path can execute;
* ``family="all"`` --- every security-permitted placement.

Each workload is certified with its own residency mask and task-class map, because
a class-keyed mask that is not threaded binds nothing and would certify a request
against an action set it can never use.

The verdict is computed from the reported interval and floor by the same three-way
test the certificate applies internally, and both of those numbers are recorded so
the verdict can be re-derived rather than trusted.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
sys.path.insert(0, os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2])))

from common import ResultSet  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    WORKLOADS,
    ContinuumProfile,
    TierProfile,
    build_state,
    make_snapshot,
)
from fogbus6_core.contracts import LinkState  # noqa: E402
from fogbus6_core.intelligence.symbolic_advisor import (
    SymbolicAutoTunerPlugin,  # noqa: E402
)
from fogbus6_core.pramana import DEFAULT_AMDAHL_ETA, certify  # noqa: E402

SIGMA_EP_MS = 0.7354
N_SAMPLES = 4
PLACEMENT_SAMPLE_LIMIT = 1500
FAMILIES = ("fused", "all")
DEFAULT_ALTERNATIVE_FORM = "amdahl"
DEFAULT_SAMPLING_STRATEGY = "stratified"

HERE = Path(__file__).resolve().parent


def build_profile(which: str = "emulated"):
    """The continuum this run evaluates.

    ``emulated`` is the declared six-actor profile every earlier E9 result uses.
    ``measured`` rebuilds it from ``results/reanchor_profile.json``: per-host
    service rates and capacities from the rig's calibration, link latencies from
    the measured RTT matrix, bandwidth and cores assumed. ``3site`` loads the
    calibrated 14-actor three-site profile.
    """
    if which == "emulated":
        return ContinuumProfile.emulated()
    if which == "3site":
        path = HERE / "results" / "continuum_3site_profile.json"
        payload = json.loads(path.read_text())
        profile_name = str(payload.get("name", "3site-14actor-continuum"))
        provenance_tag = str(payload.get("provenance", "live"))
    elif which == "measured":
        path = HERE / "results" / "reanchor_profile.json"
        payload = json.loads(path.read_text())
        profile_name = "fb6-measured-links"
        provenance_tag = "synthetic"
    elif Path(which).is_file():
        path = Path(which)
        payload = json.loads(path.read_text())
        profile_name = str(payload.get("name", path.stem))
        provenance_tag = str(payload.get("provenance", "live"))
    else:
        raise SystemExit(f"unknown profile {which!r}")
    tiers = tuple(
        TierProfile(
            tier=host["tier"],
            service_rate=float(host.get("mu", host.get("service_rate"))),
            cpu_cores=int(host.get("cores_assumed", host.get("cpu_cores", 4))),
            host_ids=(host.get("host", host.get("host_id")),),
            capacity_ms=float(host["capacity_ms"]),
        )
        for host in payload["profile"]["hosts"]
    )
    links = tuple(
        LinkState(
            src=link["src"],
            dst=link["dst"],
            latency_ms=float(link["latency_ms"]),
            bandwidth_bytes_per_ms=float(link["bandwidth_bytes_per_ms"]),
        )
        for link in payload["profile"]["links"]
    )
    return ContinuumProfile(tiers=tiers, links=links,
                            name=profile_name, provenance=provenance_tag)


def verdict(separable: bool, delta_lower_ms: float, delta_upper_ms: float,
            mdd_ms: float) -> str:
    """The three-state reading, mirroring ``certificate._separation_state``.

    Written out here rather than imported so the driver records what it *read*
    from the interval; a test pins the two against each other.
    """
    if delta_lower_ms >= mdd_ms:
        return "separable"
    if delta_upper_ms >= mdd_ms:
        return "undetermined"
    return "none"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="emulated",
                        help="profile name (emulated, measured, 3site) or path to a profile JSON")
    parser.add_argument("--alternative-form", default=DEFAULT_ALTERNATIVE_FORM,
                        choices=("amdahl", "additive"))
    parser.add_argument("--amdahl-eta", type=float, default=float(DEFAULT_AMDAHL_ETA))
    parser.add_argument("--sampling-strategy", default=DEFAULT_SAMPLING_STRATEGY,
                        choices=("stratified", "uniform"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    profile = build_profile(args.profile)
    snapshot = make_snapshot(build_state(profile))
    base = SymbolicAutoTunerPlugin().default_spec()

    result = ResultSet(
        experiment="certificate_population",
        design={
            "purpose": (
                "the three-state identifiability verdict on every implemented "
                "workload, under two candidate families"
            ),
            "workloads": list(WORKLOADS),
            "families": list(FAMILIES),
            "sigma_ep_ms": SIGMA_EP_MS,
            "n_samples": N_SAMPLES,
            "placement_sample_limit": PLACEMENT_SAMPLE_LIMIT,
            "profile": args.profile,
            "alternative_form": args.alternative_form,
            "amdahl_eta": float(args.amdahl_eta),
            "sampling_strategy": args.sampling_strategy,
            "fused_single_startup": True,
            "normalize_imbalance_over_eligible": True,
            "require_separable": True,
        },
    )

    for key, workload in WORKLOADS.items():
        graph = workload.graph
        # A residency mask is part of the request: certify with it, or the answer
        # describes an action set the request will never be given.
        task_classes = workload.task_classes if workload.tier_constraints else None
        spec = (
            replace(base, tier_mask=dict(workload.tier_constraints))
            if workload.tier_constraints
            else base
        )
        for family in FAMILIES:
            cell = {"workload": key, "name": workload.name,
                    "shape": workload.shape, "family": family}
            try:
                report = certify(
                    graph, snapshot, spec,
                    task_classes=task_classes,
                    sigma_ep_ms=SIGMA_EP_MS,
                    n_samples=N_SAMPLES,
                    placement_sample_limit=PLACEMENT_SAMPLE_LIMIT,
                    candidate_family=family,
                    shield_yield_rule="normalised",
                    require_separable=True,
                    alternative_form=args.alternative_form,
                    amdahl_eta=float(args.amdahl_eta),
                    sampling_strategy=args.sampling_strategy,
                    normalize_imbalance_over_eligible=True,
                )
            except Exception as error:  # noqa: BLE001 - a failed cell is a result
                result.fail(cell, error)
                continue
            obj_detail = report.detail.get("objective", {})
            delta_detail = report.detail.get("delta", {})
            pset_detail = report.detail.get("placement_set", {})
            regret_top1_ms = float(
                obj_detail.get(
                    "regret_top1_ms", obj_detail.get("top1_regret_ms", 0.0)
                )
            )
            rho_top_decile = float(obj_detail.get("top_decile_rho", 1.0))
            rho_uniform_stratum = obj_detail.get("rho_uniform_stratum")
            result.add({
                **cell,
                "passed": bool(report.passed),
                "separable": bool(report.separable),
                "verdict": verdict(
                    bool(report.separable),
                    float(report.delta_lower_ms),
                    float(report.delta_upper_ms),
                    float(report.mdd_ms),
                ),
                "delta_lower_ms": float(report.delta_lower_ms),
                "delta_upper_ms": float(report.delta_upper_ms),
                "delta_basis": report.delta_basis,
                "alternative_form": str(
                    delta_detail.get("alternative_form", args.alternative_form)
                ),
                "amdahl_eta": float(
                    delta_detail.get("amdahl_eta", float(args.amdahl_eta))
                ),
                "amdahl_partial_ms": float(
                    delta_detail.get("amdahl_partial_ms", 0.0)
                ),
                "multiplicative_rate_ms": float(
                    delta_detail.get("multiplicative_rate_ms", 0.0)
                ),
                "fused_single_startup": bool(
                    delta_detail.get("fused_single_startup", family == "fused")
                ),
                "mdd_ms": float(report.mdd_ms),
                "delta_over_mdd": float(report.delta_upper_ms / report.mdd_ms),
                "kappa": float(report.kappa),
                "rho": float(report.rho),
                "rho_top_decile": rho_top_decile,
                "rho_uniform_stratum": (
                    None
                    if rho_uniform_stratum is None
                    else float(rho_uniform_stratum)
                ),
                "regret_top1_ms": regret_top1_ms,
                "shield_yield": float(report.shield_yield),
                "placements": int(report.samples),
                "sampling_strategy": pset_detail.get("sampling_strategy"),
                "failures": list(report.failures),
            })

    counts: dict[str, dict[str, int]] = {}
    for family in FAMILIES:
        family_rows = [row for row in result.rows if row["family"] == family]
        counts[family] = {
            state: sum(1 for row in family_rows if row["verdict"] == state)
            for state in ("separable", "undetermined", "none")
        }
        counts[family]["workloads"] = len(family_rows)
        counts[family]["passed"] = sum(1 for row in family_rows if row["passed"])
    # Keep the per-family verdict tally separate from the envelope's built-in
    # ``counts`` block (rows, failures, attempted) so both remain intact.
    result.header["verdict_counts"] = counts

    # The paper's table is the population by verdict and family, so the flip
    # between families is recorded explicitly rather than left to a reader.
    flips = []
    by_workload: dict[str, dict[str, dict]] = {}
    for row in result.rows:
        by_workload.setdefault(row["workload"], {})[row["family"]] = row
    for key, cells in by_workload.items():
        fused = cells.get("fused")
        every = cells.get("all")
        if fused is None or every is None:
            continue
        if fused["verdict"] != every["verdict"]:
            flips.append({
                "workload": key,
                "name": fused["name"],
                "fused": fused["verdict"],
                "all": every["verdict"],
            })
    result.header["verdict_flips"] = flips

    path = result.write(out=args.out)
    print(f"wrote {path}")
    print(f"rows {len(result.rows)}  failures {len(result.failures)}")
    print()
    print(f"{'workload':26s} {'shape':10s} {'family':6s} {'verdict':13s} "
          f"{'delta ms':>18s} {'mdd':>7s} {'ratio':>6s} {'kappa':>9s} {'yield':>6s}")
    for row in result.rows:
        print(f"{row['name']:26s} {row['shape']:10s} {row['family']:6s} "
              f"{row['verdict']:13s} "
              f"[{row['delta_lower_ms']:7.3f}, {row['delta_upper_ms']:7.3f}] "
              f"{row['mdd_ms']:7.3f} {row['delta_over_mdd']:6.2f} "
              f"{row['kappa']:9.4f} {row['shield_yield']:6.3f}")
    print()
    for family, tally in counts.items():
        print(f"{family:6s} {tally}")
    print(f"verdict flips between families: {len(flips)}")
    for flip in flips:
        print(f"  {flip['workload']:4s} {flip['name']:26s} "
              f"fused={flip['fused']} all={flip['all']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

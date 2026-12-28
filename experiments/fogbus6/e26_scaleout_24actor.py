#!/usr/bin/env python3
"""Campaign N6: 24-Actor 3-Site Physical Continuum Scale-Out (8 Edge + 8 Fog + 8 HPC-BareMetal Bare-Metal Cloud).

Quantifies control-plane scaling (6 -> 14 -> 24 Actors), calibrated Poisson
throughput/tail-latency capacity expansion (14 vs. 24 Actors up to 80 req/s),
and merges the clean-room live 24-Actor physical runs (warm fused vs.
distributed latency, persistent-session concurrent spillover up to C=16, and
multi-site schedulers HEFT / OHNSGAMasked / PPOWarm / FogBus6) into
``results/e26_scaleout_24actor.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2])))

import e21_concurrent_load  # noqa: E402
import e25_public_dag_traces  # noqa: E402
from common import provenance  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    ContinuumProfile,
    build_state,
    get_workload,
    make_snapshot,
)
from fogbus6_core.contracts import (  # noqa: E402
    Action,
    ControlSpec,
    Placement,
    SecurityState,
)
from fogbus6_core.pramana import (  # noqa: E402
    PramanaGate,
    certify,
    workload_scaled_gate_mdd_ms,
)
from fogbus6_core.scheduler import TwinShield  # noqa: E402
from fogbus6_core.security.precommit import (  # noqa: E402
    LiveSecurityRCU,
    ResidencyRule,
    ValidAtDispatch,
    issue_dispatch_token,
    verify_actor_launch_token,
)

RES_DIR = HERE / "results"


def _stats_ms(samples: Sequence[float]) -> dict[str, Any]:
    if not samples:
        return {"n": 0, "median": None, "p95": None, "mean": None, "max": None}
    ordered = sorted(float(x) for x in samples)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    return {
        "n": len(ordered),
        "median": round(statistics.median(ordered), 4),
        "p95": round(p95, 4),
        "mean": round(statistics.fmean(ordered), 4),
        "max": round(ordered[-1], 4),
    }


def measure_control_plane_scaling(
    profile_14_path: Path,
    profile_24_path: Path,
    *,
    reps: int = 300,
    warmups: int = 20,
) -> dict[str, Any]:
    """Measure fast-plane & slow-plane latency across 6, 14, and 24 Actors."""
    profiles = [
        ("6host_emulated", 6, ContinuumProfile.emulated()),
        ("14actor_3site", 14, e21_concurrent_load.load_continuum_profile(profile_14_path)),
        ("24actor_3site", 24, e21_concurrent_load.load_continuum_profile(profile_24_path)),
    ]
    workloads = [("W1", get_workload("W1")), ("W2", get_workload("W2")), ("W3", get_workload("W3"))]

    # Load largest WfCommons DAG (1000genome, ~1983 tasks) for structural bypass check
    wf_1983 = None
    for wf in e25_public_dag_traces.load_wfcommons_workflows():
        if int(wf.get("tasks", len(wf["graph"].task_names))) >= 1000:
            wf_1983 = wf
            break

    base_spec = ControlSpec(
        spec_id="scaleout-audit",
        weights_physical={"response": 1.0, "processing": 0.15, "network": 0.20},
        epsilon_load=0.65,
        epsilon_sec=0.30,
        queue_gate_ms=5.0,
        tier_mask={"*": ("edge", "fog", "cloud")},
    )
    phi_spec = ControlSpec(
        spec_id="scaleout-audit-phi",
        weights_physical={"response": 1.0, "processing": 0.15, "network": 0.20},
        epsilon_load=0.65,
        epsilon_sec=0.30,
        queue_gate_ms=5.0,
        tier_mask={"phi": ("edge", "fog"), "*": ("edge", "fog", "cloud")},
    )
    gate_full = PramanaGate()
    gate_bypass = PramanaGate(max_fused_tasks=32)

    rows: list[dict[str, Any]] = []
    for prof_key, expected_hosts, prof in profiles:
        state = build_state(prof)
        sec = SecurityState(
            risk_by_host={h: 0.05 for h in state.host_ids},
            quarantined=frozenset(),
        )
        snapshot = make_snapshot(state, security=sec, snapshot_id=f"scale-{prof_key}")
        rcu = LiveSecurityRCU(state, sec, base_spec, siem_epoch=1, updated_at_ms=1000.0)
        n_hosts = len(state.host_ids)

        prof_entry: dict[str, Any] = {
            "profile_key": prof_key,
            "profile_name": prof.name,
            "n_actors": n_hosts,
            "expected_actors": expected_hosts,
            "workloads": {},
        }

        for wl_key, wl in workloads:
            graph = wl.graph
            tclasses = getattr(wl, "task_classes", None)
            spec = (
                phi_spec
                if (tclasses and "phi" in set(tclasses.values()))
                else base_spec
            )
            mdd_w = workload_scaled_gate_mdd_ms(25.0, 40.0)

            # 1. PramanaGate
            for _ in range(warmups):
                gate_full.decide(graph, snapshot, spec=spec, mdd_online_ms=mdd_w, task_classes=tclasses)
            g_samples = []
            last_act = None
            for _ in range(reps):
                t0 = time.perf_counter()
                last_act = gate_full.decide(
                    graph, snapshot, spec=spec, mdd_online_ms=mdd_w, task_classes=tclasses
                )
                g_samples.append((time.perf_counter() - t0) * 1000.0)

            # 2. TwinShield interleaved walk
            s_samples = []
            sample_placement: dict[str, str] = {}
            demands = {u: float(graph.compute_ms[u]) for u in graph.task_names}
            for i in range(warmups + reps):
                t0 = time.perf_counter()
                shield = TwinShield(
                    state, spec, security=sec, task_classes=tclasses, queue_gate_ms=5.0
                )
                pl: dict[str, str] = {}
                for u in graph.topological_order():
                    adm = shield.decide(u, pl, demands)
                    chosen = adm.admissible[0]
                    pl[u] = chosen
                dt = (time.perf_counter() - t0) * 1000.0
                if i >= warmups:
                    s_samples.append(dt)
                    sample_placement = pl

            # 3. ValidAtDispatch (RCU read + ValidAtDispatch) & Actor wire token
            v_samples_us = []
            tok_samples_us = []
            secret = b"scaleout-epoch-hmac-key"
            first_task = graph.topological_order()[0]
            first_host = sample_placement[first_task]
            first_tier = state.tier_of[first_host]
            action_obj = Action(
                mode="twin_shielded_drl", placement=Placement(sample_placement)
            )
            res_rule = ResidencyRule.from_spec(spec, tclasses)
            tok = issue_dispatch_token(
                secret=secret,
                host_id=first_host,
                actor_tier=first_tier,
                siem_epoch=1,
                epsilon_sec=spec.epsilon_sec,
                allowed_tiers=("edge", "fog", "cloud"),
            )
            for i in range(warmups + reps):
                t0 = time.perf_counter()
                live_s, live_sec, _, _, _ = rcu.read_live_state(
                    now_ms=1002.0, decay_rate_per_ms=1.0e-5
                )
                out = ValidAtDispatch(
                    action_obj,
                    live_s,
                    live_sec,
                    residency=res_rule,
                    risk_limit=spec.epsilon_sec,
                )
                dt_us = (time.perf_counter() - t0) * 1.0e6
                if not out.allowed:
                    raise RuntimeError(f"unexpected deny in scaling benchmark: {out}")
                t1 = time.perf_counter()
                v_actor = verify_actor_launch_token(
                    tok,
                    secret=secret,
                    local_host_id=first_host,
                    local_tier=first_tier,
                    local_risk_score=0.05,
                    local_quarantined=False,
                    local_signature_valid=True,
                )
                dt_tok_us = (time.perf_counter() - t1) * 1.0e6
                if not v_actor.allowed:
                    raise RuntimeError(f"unexpected actor token deny: {v_actor}")
                if i >= warmups:
                    v_samples_us.append(dt_us)
                    tok_samples_us.append(dt_tok_us)

            # 4. Offline Pramana.certify (K=1500 stratified)
            c_samples_ms = []
            for _ in range(5):
                t0 = time.perf_counter()
                certify(
                    graph,
                    snapshot,
                    spec,
                    sigma_ep_ms=0.7354,
                    n_samples=4,
                    placement_sample_limit=1500,
                    rng_seed=0,
                    task_classes=tclasses,
                )
                c_samples_ms.append((time.perf_counter() - t0) * 1000.0)

            prof_entry["workloads"][wl_key] = {
                "workload_name": wl.name,
                "tasks": len(graph.task_names),
                "n1_candidates_evaluated": (
                    int(last_act.gate_decision.get("candidates_evaluated", 0))
                    if last_act and hasattr(last_act, "gate_decision")
                    else None
                ),
                "pramana_gate_ms": _stats_ms(g_samples),
                "twin_shield_walk_ms": _stats_ms(s_samples),
                "valid_at_dispatch_rcu_us": _stats_ms(v_samples_us),
                "actor_wire_token_verify_us": _stats_ms(tok_samples_us),
                "offline_certify_k1500_ms": _stats_ms(c_samples_ms),
            }

        if wf_1983 is not None:
            b_samples = []
            for i in range(warmups + 100):
                t0 = time.perf_counter()
                gate_bypass.decide(
                    wf_1983["graph"], snapshot, spec=base_spec, mdd_online_ms=19.385
                )
                if i >= warmups:
                    b_samples.append((time.perf_counter() - t0) * 1000.0)
            prof_entry["wfcommons_large_bypass_ms"] = {
                "workflow": wf_1983["name"],
                "tasks": wf_1983["tasks"],
                "gate_bypass_ms": _stats_ms(b_samples),
            }

        rows.append(prof_entry)

    return {
        "reps": reps,
        "warmups": warmups,
        "profiles": rows,
    }


def run_twin_capacity_comparison(
    profile_14_path: Path,
    profile_24_path: Path,
    *,
    requests_per_rate: int = 2000,
    rates: str = "4,16,32,48,64,80,112,144",
) -> dict[str, Any]:
    """Compare calibrated 14-Actor vs. 24-Actor continuum capacity under identical Poisson load."""
    out: dict[str, Any] = {"rates_per_s": [float(x) for x in rates.split(",")]}
    for key, ppath in (("14actor", profile_14_path), ("24actor", profile_24_path)):
        ns = e21_concurrent_load._cli().parse_args([
            "--twin",
            "--profile", str(ppath),
            "--rates", rates,
            "--requests", str(requests_per_rate),
            "--mdd-mode", "scaled",
            "--queue-gate-ms", "5.0",
            "--always-fuse-policy", "least_loaded_n1",
        ])
        prof = e21_concurrent_load.load_continuum_profile(ppath)
        twin_doc = e21_concurrent_load._scenario_twin(prof, ns)
        out[key] = {
            "profile_name": prof.name,
            "n_actors": len(build_state(prof).host_ids),
            "mdd_by_workload_ms": twin_doc["design"].get("mdd_by_workload_ms"),
            "rows": [
                {
                    "rate_per_s": r["arrivals_per_s"],
                    "fogbus6_p50_ms": r["fogbus6"]["median_ms"],
                    "fogbus6_p95_ms": r["fogbus6"]["p95_ms"],
                    "fogbus6_distributed_pct": r["fogbus6"]["distributed_pct"],
                    "fogbus6_iota_median": r["fogbus6"]["iota_median"],
                    "always_fuse_pinned_p95_ms": r["always_fuse_fastest_pinned"]["p95_ms"],
                    "always_fuse_n1_p95_ms": r["always_fuse_least_loaded_n1"]["p95_ms"],
                }
                for r in twin_doc["rows"]
            ],
        }
    return out


def _read_optional_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def build_envelope(args: argparse.Namespace) -> dict[str, Any]:
    prof14 = Path(args.profile_14)
    prof24 = Path(args.profile_24)
    if not prof24.exists():
        raise SystemExit(f"missing 24-actor profile: {prof24}")

    scaling = measure_control_plane_scaling(
        prof14, prof24, reps=args.reps, warmups=args.warmups
    )
    twin_cmp = run_twin_capacity_comparison(
        prof14, prof24, requests_per_rate=args.twin_requests, rates=args.rates
    )

    inv24 = _read_optional_json(RES_DIR / "hardware_inventory_24actor.json")
    rtt24 = _read_optional_json(RES_DIR / "tailnet_24actor_matrix.json")
    cal24 = _read_optional_json(prof24)

    # Merge warm e20 24-actor runs if present
    e20_24 = _read_optional_json(RES_DIR / "e20_24actor_modes.json")
    e21_24 = _read_optional_json(RES_DIR / "e21_live_24actor.json")
    e22_24 = _read_optional_json(RES_DIR / "e22_native_24actor.json")

    live_summary: dict[str, Any] = {
        "e20_warm_modes_available": e20_24 is not None,
        "e21_live_concurrency_available": e21_24 is not None,
        "e22_live_schedulers_available": e22_24 is not None,
    }
    if e20_24 is not None:
        live_summary["e20_cells"] = e20_24.get("cells", {})
        live_summary["e20_counts"] = e20_24.get("counts", {})
    if e21_24 is not None:
        live_summary["e21_rows"] = e21_24.get("rows", [])
        live_summary["e21_design"] = e21_24.get("design", {})
    if e22_24 is not None:
        live_summary["e22_summary"] = e22_24.get("summary", [])
        live_summary["e22_counts"] = {
            "rows": len(e22_24.get("rows", [])),
            "failures": len(e22_24.get("failures", [])),
        }

    return {
        "experiment": "e26_scaleout_24actor",
        "captured_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "provenance": provenance({"mode": "24actor_3site_scaleout"}),
        "cluster_24actor": {
            "topology": "8 Campus ARM64 Edge RPi + 8 OpenStack Fog + 8 Bare-Metal HPC Xeon Gold 6254 Cloud + 1 Master VM (4 Relay VMs)",
            "total_actors": 24,
            "tier_actor_counts": {"edge": 8, "fog": 8, "cloud": 8},
            "tier_speeds": (cal24 or {}).get("tier_speeds"),
            "comm_ms": (cal24 or {}).get("comm_ms"),
            "hardware_inventory_hosts": (inv24 or {}).get("total_hosts"),
            "rtt_directed_pairs": len((rtt24 or {}).get("pairs", [])),
        },
        "admission_scaling_6_14_24": scaling,
        "twin_capacity_14_vs_24": twin_cmp,
        "live_24actor": live_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--profile-14",
        default=str(RES_DIR / "continuum_3site_profile.json"),
    )
    ap.add_argument(
        "--profile-24",
        default=str(RES_DIR / "continuum_24actor_profile.json"),
    )
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--warmups", type=int, default=20)
    ap.add_argument("--twin-requests", type=int, default=2000)
    ap.add_argument("--rates", default="4,16,32,48,64,80,112,144")
    ap.add_argument(
        "--out",
        type=Path,
        default=RES_DIR / "e26_scaleout_24actor.json",
    )
    args = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    payload = build_envelope(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"wrote {args.out}")
    for p in payload["admission_scaling_6_14_24"]["profiles"]:
        w2 = p["workloads"]["W2"]
        print(
            f"  {p['profile_key']:16s} (N={p['n_actors']:2d}): "
            f"Gate={w2['pramana_gate_ms']['median']:.3f} ms, "
            f"Shield={w2['twin_shield_walk_ms']['median']:.3f} ms, "
            f"ValidRCU={w2['valid_at_dispatch_rcu_us']['median']:.2f} us, "
            f"Certify={w2['offline_certify_k1500_ms']['median']:.2f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

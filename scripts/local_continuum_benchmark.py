#!/usr/bin/env python3
"""Single-machine FogBus6 continuum benchmark.

This script exercises the four FogBus6 mechanisms in process on any Linux host
with the Python environment installed, without Docker, network access, or a
multi-host testbed:

* Demo A: PramanaGate mode routing and queueing spillover, plus real task-body
  execution through the fused and standard executors.
* Demo B: TwinShield Stage 1 residency and security filtering with Stage 2
  normalized load imbalance and its non-empty median fallback.
* Demo C: dispatch-time TOCTOU revalidation through LivePrecommitGate and
  fogbus6_core.security.precommit across clean and compromised states.
* Demo D: Decision Certificate reward audit and closed-loop advisor repair
  with a scripted advisor, cached replay, and the symbolic tuner.

Pass --with-live-daemons to additionally boot local RemoteLogger, Master (HEFT),
two Actor processes and one User request over loopback TCP using dynamically
selected ports, temporary TLS material, and automatic teardown.

Every result is written as JSON to --out (default output/local_continuum_summary.json).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import types
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


# ===========================================================================
# formatting and small helpers
# ===========================================================================


def _print_table(title: str, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """Print one aligned ASCII table with '=' dividers."""
    print()
    print(title)
    widths = [len(str(header)) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(str(cell)))
    border = "+" + "+".join("=" * (width + 2) for width in widths) + "+"
    print(border)
    print("| " + " | ".join(str(header).ljust(widths[i]) for i, header in enumerate(headers)) + " |")
    print(border)
    for row in rows:
        print("| " + " | ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)) + " |")
    print(border)


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(float(v) for v in values))


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(math.ceil(fraction * len(ordered))) - 1))
    return float(ordered[index])


def _emulated_base():
    from fogbus6_core.continuum import ContinuumProfile, build_state

    profile = ContinuumProfile.emulated()
    return profile, build_state(profile, timestamp_ms=1000.0)


# ===========================================================================
# Demo A: PramanaGate routing, queue spillover, and real task bodies
# ===========================================================================


def _workload_registry(name: str):
    from fogbus6_core.executor import (
        NaiveFormula0,
        NaiveFormula1,
        NaiveFormula2,
        NaiveFormula3,
        TaskRegistry,
    )
    from fogbus6_core.executor.applications import (
        physionet_mitbih_registry,
        surveillance_cascade_registry,
    )
    from fogbus6_core.executor.catalogue import catalogue_registry

    if name == "MicroTelemetry4":
        from fogbus6_core.continuum import get_workload

        graph = get_workload(name).graph
        runtimes = (
            NaiveFormula0(),
            NaiveFormula1(),
            NaiveFormula2(),
            NaiveFormula3(),
        )
        registry = TaskRegistry()
        for task_name, runtime in zip(graph.task_names, runtimes, strict=True):
            registry.register(task_name, runtime)
        return registry, {"a": 1, "b": 2, "c": 3}
    if name == "CameraCapturePipeline6":
        return TaskRegistry(catalogue_registry("S09")), {"seed": 3}
    if name == "SurveillanceCascade9":
        return TaskRegistry(surveillance_cascade_registry()), {"seed": 3}
    if name == "PhysioNetMITBIH6":
        return TaskRegistry(physionet_mitbih_registry()), {"seed": 3}
    raise ValueError(f"no local task registry for {name}")


def _demo_a(repeats: int) -> dict[str, Any]:
    from fogbus6_core.contracts import ControlSpec
    from fogbus6_core.continuum import get_workload
    from fogbus6_core.executor import (
        CostProfile,
        FusedFastPathExecutor,
        StandardExecutor,
    )
    from fogbus6_core.pramana import PramanaGate, minimum_detectable_difference
    from fogbus6_core.twin import build_snapshot

    profile, base_state = _emulated_base()
    mdd_ms = minimum_detectable_difference(
        sigma_ep_ms=0.7354, n_samples=4, policies=2
    ).mdd_ms
    gate = PramanaGate()
    base_snapshot = build_snapshot(
        base_state, snapshot_id="local-demo-a-base", created_at_ms=1000.0
    )

    body_workloads = (
        "MicroTelemetry4",
        "CameraCapturePipeline6",
        "SurveillanceCascade9",
        "PhysioNetMITBIH6",
    )
    fused_executor = FusedFastPathExecutor()
    standard_executor = StandardExecutor(
        profile=CostProfile.measured_loopback()
    )
    execution_rows: list[dict[str, Any]] = []
    for name in body_workloads:
        workload = get_workload(name)
        graph = workload.graph
        registry, inputs = _workload_registry(name)
        placement = {task: "fog0" for task in graph.task_names}
        fused_ms: list[float] = []
        standard_ms: list[float] = []
        fused_measured: list[float] = []
        standard_measured: list[float] = []
        outputs_match = True
        for _ in range(repeats):
            fused_report = fused_executor.run(
                graph, placement, base_state, registry, inputs=inputs
            )
            standard_report = standard_executor.run(
                graph, placement, base_state, registry, inputs=inputs
            )
            fused_ms.append(fused_report.makespan_ms)
            standard_ms.append(standard_report.makespan_ms)
            fused_measured.append(fused_report.measured_execute_ms)
            standard_measured.append(standard_report.measured_execute_ms)
            if fused_report.outputs != standard_report.outputs:
                outputs_match = False
        speedup = _median(standard_ms) / _median(fused_ms)
        execution_rows.append(
            {
                "workload": name,
                "tasks": len(graph.task_names),
                "fused_model_ms": _round(_median(fused_ms)),
                "standard_model_ms": _round(_median(standard_ms)),
                "model_speedup": _round(speedup, 3),
                "fused_measured_ms": _round(_median(fused_measured)),
                "standard_measured_ms": _round(_median(standard_measured)),
                "outputs_identical": outputs_match,
            }
        )
    _print_table(
        "Demo A1: real task-body execution through FogBus6 executors (single local host)",
        [
            "Workload",
            "Tasks",
            "Fused model ms",
            "Standard model ms",
            "Speedup",
            "Fused body ms",
            "Standard body ms",
            "Outputs match",
        ],
        [
            [
                row["workload"],
                row["tasks"],
                f"{row['fused_model_ms']:.3f}",
                f"{row['standard_model_ms']:.3f}",
                f"{row['model_speedup']:.2f}x",
                f"{row['fused_measured_ms']:.3f}",
                f"{row['standard_measured_ms']:.3f}",
                row["outputs_identical"],
            ]
            for row in execution_rows
        ],
    )

    routing_workloads = (
        "S09",
        "S50",
        "S51",
        "S08",
    )
    queue_levels = (0.0, 10.0, 20.0, 30.0)
    base_spec = ControlSpec(
        spec_id="local-demo-a",
        weights_physical={"response": 1.0, "processing": 0.15, "network": 0.20},
        weights_shaping={},
        time_scale_ms=1000.0,
        epsilon_sec=0.25,
        epsilon_load=0.35,
        provenance="hand_written",
    )
    routing_rows: list[dict[str, Any]] = []
    gate_latencies_us: list[float] = []
    routing_matches_repeats = True
    for workload_key in routing_workloads:
        workload = get_workload(workload_key)
        graph = workload.graph
        spec = replace(
            base_spec,
            spec_id=f"local-demo-a-{workload_key}",
            tier_mask=dict(workload.tier_constraints),
        )
        for queue_ms in queue_levels:
            nodes = tuple(
                replace(node, queue_backlog_ms=queue_ms)
                if node.tier == "fog"
                else node
                for node in base_state.nodes
            )
            state = base_state.advanced(nodes=nodes, timestamp_ms=1000.0)
            snapshot = build_snapshot(
                state,
                snapshot_id=f"local-demo-a-{workload_key}-q{int(queue_ms)}",
                created_at_ms=1000.0,
            )
            modes: list[str] = []
            gains: list[float] = []
            fused_values: list[float] = []
            physical_values: list[float] = []
            latencies: list[float] = []
            for _ in range(repeats):
                action = gate.decide(
                    graph,
                    snapshot,
                    spec=spec,
                    mdd_online_ms=mdd_ms,
                    fused_host="fog0",
                    task_classes=workload.task_classes,
                )
                modes.append(str(action.mode))
                detail = action.gate_decision
                gains.append(float(detail["mode_gain_ms"]))
                fused_values.append(float(detail["fused_ms"]))
                physical_values.append(float(detail["best_physical_ms"]))
                latencies.append(float(detail["elapsed_ms"]) * 1000.0)
            if len(set(modes)) != 1:
                routing_matches_repeats = False
            gate_latencies_us.extend(latencies)
            routing_rows.append(
                {
                    "workload": workload.name,
                    "workload_key": workload_key,
                    "fog_queue_ms": queue_ms,
                    "mode": "fused" if modes[0] == "fused_fast_path" else "distributed",
                    "mode_gain_ms": _round(_median(gains)),
                    "fused_ms": _round(_median(fused_values)),
                    "best_physical_ms": _round(_median(physical_values)),
                    "gate_us": _round(_median(latencies), 2),
                }
            )
    _print_table(
        f"Demo A2: PramanaGate routing across Fog queue load (MDD = {mdd_ms:.3f} ms)",
        [
            "Workload",
            "Fog queue ms",
            "Route",
            "Gain g ms",
            "g >= MDD",
            "Fused ms",
            "Best physical ms",
            "Gate us",
        ],
        [
            [
                row["workload"],
                f"{row['fog_queue_ms']:.1f}",
                row["mode"],
                f"{row['mode_gain_ms']:.3f}",
                row["mode_gain_ms"] >= mdd_ms,
                f"{row['fused_ms']:.3f}",
                f"{row['best_physical_ms']:.3f}",
                f"{row['gate_us']:.1f}",
            ]
            for row in routing_rows
        ],
    )
    idle_fused = sum(
        1
        for row in routing_rows
        if row["fog_queue_ms"] == 0.0 and row["mode"] == "fused"
    )
    high_distributed = sum(
        1
        for row in routing_rows
        if row["fog_queue_ms"] == max(queue_levels) and row["mode"] == "distributed"
    )
    summary = {
        "idle_fused_count": idle_fused,
        "idle_workloads": len(routing_workloads),
        "high_load_distributed_count": high_distributed,
        "routing_matches_across_repeats": routing_matches_repeats,
        "median_gate_us": _round(_median(gate_latencies_us), 2),
        "all_outputs_identical": all(row["outputs_identical"] for row in execution_rows),
    }
    print(
        f"Demo A summary: idle fused {idle_fused}/{len(routing_workloads)}, "
        f"loaded distributed {high_distributed}/{len(routing_workloads)}, "
        f"median gate {summary['median_gate_us']:.1f} us, "
        f"task-body outputs identical: {summary['all_outputs_identical']}"
    )
    return {
        "mdd_ms": _round(mdd_ms),
        "execution": execution_rows,
        "routing": routing_rows,
        "summary": summary,
        "profile": profile.name,
    }


# ===========================================================================
# Demo B: TwinShield residency and normalized load imbalance
# ===========================================================================


def _demo_b(repeats: int) -> dict[str, Any]:
    from fogbus6_core.contracts import ControlSpec, SecurityState
    from fogbus6_core.continuum import get_workload
    from fogbus6_core.scheduler import TwinShield, relative_imbalance
    from fogbus6_core.security.precommit import ResidencyRule
    from fogbus6_core.twin import CapacityModel

    _, base_state = _emulated_base()
    phi_workloads = ("S51", "W3", "S41")
    spec_base = ControlSpec(
        spec_id="local-demo-b",
        weights_physical={"response": 1.0, "processing": 0.15, "network": 0.20},
        weights_shaping={},
        time_scale_ms=1000.0,
        epsilon_sec=0.25,
        epsilon_load=0.35,
        provenance="hand_written",
    )
    rows: list[dict[str, Any]] = []
    total_steps = 0
    total_fallback = 0
    total_nonempty_fallback = 0
    total_empty = 0
    total_cloud_leaks = 0
    total_phi_tasks = 0
    first_iotas: list[float] = []
    first_raw_covs: list[float] = []
    final_iotas: list[float] = []
    all_fallbacks_nonempty = True
    for workload_key in phi_workloads:
        workload = get_workload(workload_key)
        graph = workload.graph
        demands = graph.compute_ms
        spec = replace(
            spec_base,
            spec_id=f"local-demo-b-{workload_key}",
            tier_mask=dict(workload.tier_constraints),
        )
        rule = ResidencyRule.from_spec(spec, workload.task_classes)
        workload_steps: list[int] = []
        workload_fallbacks: list[int] = []
        workload_empty: list[int] = []
        workload_cloud_leaks: list[int] = []
        workload_first_iota: list[float] = []
        workload_first_raw_cov: list[float] = []
        workload_final_iota: list[float] = []
        workload_yield: list[float] = []
        placement: dict[str, str] = {}
        for _ in range(repeats):
            shield = TwinShield(
                base_state,
                spec,
                security=SecurityState(),
                task_classes=workload.task_classes,
            )
            placement = {}
            steps = 0
            fallback_steps = 0
            nonempty_fallback_steps = 0
            empty_steps = 0
            cloud_leaks = 0
            first_iota = None
            first_raw_cov = None
            for task in graph.topological_order():
                steps += 1
                decision = shield.decide(task, placement, demands)
                allowed_tiers = rule.allowed_tiers(task)
                if str(workload.task_classes[task]).startswith("phi"):
                    total_phi_tasks += 1
                for host in decision.admissible:
                    if allowed_tiers is not None and base_state.node(host).tier not in allowed_tiers:
                        cloud_leaks += 1
                if not decision.admissible:
                    empty_steps += 1
                    continue
                if not decision.strict:
                    fallback_steps += 1
                    if decision.admissible:
                        nonempty_fallback_steps += 1
                    else:  # pragma: no cover - guarded by the branch above
                        all_fallbacks_nonempty = False
                imbalance_map = dict(decision.imbalance_by_host)
                if first_iota is None and imbalance_map:
                    first_iota = max(imbalance_map.values())
                    candidates = list(shield.security_admissible(task))
                    raw_map = shield.raw_imbalance_for(task, {}, demands, candidates)
                    first_raw_cov = max(raw_map.values()) if raw_map else 0.0
                host = min(
                    decision.admissible,
                    key=lambda candidate: (
                        imbalance_map.get(candidate, 1.0),
                        candidate,
                    ),
                )
                if allowed_tiers is not None and base_state.node(host).tier not in allowed_tiers:
                    cloud_leaks += 1
                placement[task] = host
            loads = CapacityModel(base_state).loads(placement, demands)
            final_iota = relative_imbalance(loads)
            total_steps += steps
            total_fallback += fallback_steps
            total_nonempty_fallback += nonempty_fallback_steps
            total_empty += empty_steps
            total_cloud_leaks += cloud_leaks
            workload_steps.append(steps)
            workload_fallbacks.append(fallback_steps)
            workload_empty.append(empty_steps)
            workload_cloud_leaks.append(cloud_leaks)
            workload_final_iota.append(final_iota)
            workload_yield.append(shield.feasibility_yield(graph.task_names))
            if first_iota is not None:
                first_iotas.append(first_iota)
                workload_first_iota.append(first_iota)
            if first_raw_cov is not None:
                first_raw_covs.append(first_raw_cov)
                workload_first_raw_cov.append(first_raw_cov)
            final_iotas.append(final_iota)
        rows.append(
            {
                "workload": workload.name,
                "workload_key": workload_key,
                "tasks": len(graph.task_names),
                "phi_tasks": sum(
                    1
                    for task in graph.task_names
                    if str(workload.task_classes[task]).startswith("phi")
                ),
                "steps": int(_median(workload_steps)),
                "fallback_steps": int(_median(workload_fallbacks)),
                "empty_steps": int(_median(workload_empty)),
                "cloud_residency_leaks": int(_median(workload_cloud_leaks)),
                "iota_idle_first": _round(_median(workload_first_iota)),
                "raw_cov_idle_first": _round(_median(workload_first_raw_cov)),
                "iota_final": _round(_median(workload_final_iota)),
                "feasibility_yield": _round(_median(workload_yield)),
                "placement": placement,
            }
        )
    _print_table(
        "Demo B: TwinShield PHI residency, normalized imbalance, and fallback",
        [
            "Workload",
            "Tasks",
            "PHI tasks",
            "Fallback steps",
            "Empty steps",
            "Cloud leaks",
            "iota(L) idle",
            "Raw CoV idle",
            "iota(L) final",
            "Yield",
        ],
        [
            [
                row["workload"],
                row["tasks"],
                row["phi_tasks"],
                row["fallback_steps"],
                row["empty_steps"],
                row["cloud_residency_leaks"],
                f"{row['iota_idle_first']:.3f}",
                f"{row['raw_cov_idle_first']:.3f}",
                f"{row['iota_final']:.3f}",
                f"{row['feasibility_yield']:.3f}",
            ]
            for row in rows
        ],
    )

    # Stage 1 filter under a compromised host view.
    compromised = SecurityState(
        quarantined=frozenset({"fog0"}),
        unsigned_images=frozenset({"fog1"}),
        risk_by_host={"cloud0": 0.5},
    )
    stage1_rows: list[dict[str, Any]] = []
    health_workload = get_workload("S51")
    health_spec = replace(
        spec_base,
        spec_id="local-demo-b-security",
        tier_mask=dict(health_workload.tier_constraints),
    )
    clean_shield = TwinShield(
        base_state,
        health_spec,
        security=SecurityState(),
        task_classes=health_workload.task_classes,
    )
    compromised_shield = TwinShield(
        base_state,
        health_spec,
        security=compromised,
        task_classes=health_workload.task_classes,
    )
    for task_class, sample_task in (("phi", "S51_decode_mit212"), ("alert", "S51_clinical_alert")):
        clean = clean_shield.security_admissible(sample_task)
        filtered = compromised_shield.security_admissible(sample_task)
        stage1_rows.append(
            {
                "task_class": task_class,
                "clean_admissible": list(clean),
                "compromised_admissible": list(filtered),
                "removed_by_stage1": sorted(set(clean) - set(filtered)),
            }
        )
    _print_table(
        "Demo B Stage 1 security and residency mask (quarantined fog0, unsigned fog1, risky cloud0)",
        ["Task class", "Clean admissible", "Compromised admissible", "Removed by Stage 1"],
        [
            [
                row["task_class"],
                ",".join(row["clean_admissible"]),
                ",".join(row["compromised_admissible"]),
                ",".join(row["removed_by_stage1"]) or "none",
            ]
            for row in stage1_rows
        ],
    )
    all_fallbacks_nonempty = (
        all_fallbacks_nonempty
        and total_nonempty_fallback == total_fallback
        and total_fallback > 0
    )
    summary = {
        "total_steps": total_steps,
        "phi_tasks": total_phi_tasks,
        "fallback_steps": total_fallback,
        "nonempty_fallback_steps": total_nonempty_fallback,
        "empty_host_stalls": total_empty,
        "cloud_residency_leaks": total_cloud_leaks,
        "all_fallbacks_nonempty": all_fallbacks_nonempty,
        "idle_iota_first": _round(_median(first_iotas)),
        "raw_cov_idle_first": _round(_median(first_raw_covs)),
        "final_iota_median": _round(_median(final_iotas)),
        "epsilon_load": spec_base.epsilon_load,
    }
    print(
        f"Demo B summary: steps {total_steps}, fallback steps {total_fallback} "
        f"(non-empty {total_nonempty_fallback}), empty stalls {total_empty}, "
        f"Cloud residency leaks {total_cloud_leaks}, idle iota(L) {summary['idle_iota_first']:.3f}"
    )
    return {
        "workloads": rows,
        "stage1_filter": stage1_rows,
        "summary": summary,
    }


# ===========================================================================
# Demo C: dispatch-time TOCTOU revalidation
# ===========================================================================


def _load_live_precommit():
    """Load the master's live precommit module without importing its config tree."""
    security_dir = (
        REPO / "containers" / "master" / "sources" / "utils" / "master" / "security"
    ).resolve()
    package_name = "_fogbus6_local_live_security"
    if package_name in sys.modules:
        return sys.modules[f"{package_name}.live_precommit"]
    if not security_dir.is_dir():
        raise RuntimeError(f"live precommit package not found at {security_dir}")
    package = types.ModuleType(package_name)
    package.__path__ = [str(security_dir)]
    sys.modules[package_name] = package
    for module_name in ("feeds", "live_precommit"):
        path = security_dir / f"{module_name}.py"
        spec = importlib.util.spec_from_file_location(
            f"{package_name}.{module_name}", path
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load {path.name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"{package_name}.{module_name}"] = module
        spec.loader.exec_module(module)
    return sys.modules[f"{package_name}.live_precommit"]


def _demo_c(repeats: int) -> dict[str, Any]:
    from fogbus6_core.contracts import (
        Action,
        ContinuumState,
        LinkState,
        NodeState,
        Placement,
        RoutingMode,
        SecurityState,
    )
    from fogbus6_core.security.precommit import valid_at_dispatch

    live_precommit = _load_live_precommit()
    # Import the feeds module from the same synthetic package for the stale-feed case.
    feeds_module = sys.modules["_fogbus6_local_live_security.feeds"]

    def make_actor(host_id: str, tier: str, cores: int):
        return types.SimpleNamespace(
            hostID=host_id,
            tier=tier,
            actorResources=types.SimpleNamespace(
                cpu=types.SimpleNamespace(cores=cores)
            ),
        )

    actors = [
        make_actor("edge0", "edge", 4),
        make_actor("edge1", "edge", 4),
        make_actor("fog0", "fog", 4),
        make_actor("fog1", "fog", 4),
        make_actor("cloud0", "cloud", 8),
        make_actor("cloud1", "cloud", 8),
    ]
    six_host_placement = {
        "t0": "edge0",
        "t1": "edge1",
        "t2": "fog0",
        "t3": "fog1",
        "t4": "cloud0",
        "t5": "cloud1",
    }
    fog_pair_placement = {"t0": "fog0", "t1": "fog1"}
    iterations = max(20, repeats * 40)

    with tempfile.TemporaryDirectory(prefix="fogbus6-precommit-") as tmp:
        stale_path = Path(tmp) / "stale_security_state.json"
        stale_state = SecurityState(
            risk_by_host={},
            detected_at_ms=(time.time() - 60.0) * 1000.0,
        )
        stale_path.write_text(
            json.dumps({**stale_state.to_dict()}), encoding="utf-8"
        )
        stale_feed = feeds_module.JsonFileFeed(str(stale_path), max_age_ms=1000.0)

        import logging

        feeds_logger = logging.getLogger(
            "_fogbus6_local_live_security.feeds"
        )
        previous_level = feeds_logger.level
        feeds_logger.setLevel(logging.ERROR)

        scenarios = [
            {
                "name": "clean_six_host",
                "kind": "clean",
                "feed": lambda: SecurityState(
                    risk_by_host={"fog0": 0.01},
                    detected_at_ms=time.time() * 1000.0,
                ),
                "actors": actors,
                "placement": six_host_placement,
                "expected_verdict": "allow",
                "expected_allowed": True,
            },
            {
                "name": "clean_fog_pair",
                "kind": "clean",
                "feed": lambda: SecurityState(
                    risk_by_host={"fog0": 0.01, "fog1": 0.02},
                    detected_at_ms=time.time() * 1000.0,
                ),
                "actors": actors,
                "placement": fog_pair_placement,
                "expected_verdict": "allow",
                "expected_allowed": True,
            },
            {
                "name": "post_snapshot_quarantine",
                "kind": "attack",
                "feed": lambda: SecurityState(
                    quarantined=frozenset({"fog0"}),
                    detected_at_ms=time.time() * 1000.0,
                ),
                "actors": actors,
                "placement": six_host_placement,
                "expected_verdict": "deny_quarantine",
                "expected_allowed": False,
            },
            {
                "name": "post_snapshot_risk_spike",
                "kind": "attack",
                "feed": lambda: SecurityState(
                    risk_by_host={"fog0": 0.42},
                    detected_at_ms=time.time() * 1000.0,
                ),
                "actors": actors,
                "placement": six_host_placement,
                "expected_verdict": "deny_risk",
                "expected_allowed": False,
            },
            {
                "name": "unsigned_image",
                "kind": "attack",
                "feed": lambda: SecurityState(
                    unsigned_images=frozenset({"edge0"}),
                    detected_at_ms=time.time() * 1000.0,
                ),
                "actors": actors,
                "placement": six_host_placement,
                "expected_verdict": "deny_signature",
                "expected_allowed": False,
            },
            {
                "name": "departed_host",
                "kind": "attack",
                "feed": lambda: SecurityState(
                    risk_by_host={"fog0": 0.01},
                    detected_at_ms=time.time() * 1000.0,
                ),
                "actors": [actor for actor in actors if actor.hostID != "fog0"],
                "placement": six_host_placement,
                "expected_verdict": "deny_no_actor",
                "expected_allowed": False,
            },
            {
                "name": "stale_feed",
                "kind": "attack",
                "feed": stale_feed,
                "actors": actors,
                "placement": six_host_placement,
                "expected_verdict": "deny_no_live_state",
                "expected_allowed": False,
            },
            {
                "name": "missing_feed",
                "kind": "attack",
                "feed": lambda: None,
                "actors": actors,
                "placement": six_host_placement,
                "expected_verdict": "deny_no_live_state",
                "expected_allowed": False,
            },
        ]

        rows: list[dict[str, Any]] = []
        all_check_us: list[float] = []
        all_gate_us: list[float] = []
        attack_calls = 0
        blocked_attack_calls = 0
        clean_calls = 0
        allowed_clean_calls = 0
        for scenario in scenarios:
            gate = live_precommit.LivePrecommitGate(
                feed=scenario["feed"], mode=live_precommit.MODE_ENFORCE
            )
            verdicts: list[str] = []
            allowed: list[bool] = []
            check_us: list[float] = []
            gate_us: list[float] = []
            for _ in range(iterations):
                decision = gate.check(scenario["placement"], scenario["actors"])
                verdicts.append(str(decision.verdict))
                allowed.append(bool(decision.allowed))
                if decision.check_ms > 0.0:
                    check_us.append(float(decision.check_ms) * 1000.0)
                gate_us.append(float(decision.elapsed_ms) * 1000.0)
            expected_verdict = scenario["expected_verdict"]
            expected_allowed = bool(scenario["expected_allowed"])
            scenario_consistent = all(
                verdict == expected_verdict and flag == expected_allowed
                for verdict, flag in zip(verdicts, allowed, strict=True)
            )
            if scenario["kind"] == "attack":
                attack_calls += iterations
                blocked_attack_calls += sum(
                    1
                    for verdict, flag in zip(verdicts, allowed, strict=True)
                    if verdict == expected_verdict and not flag
                )
            else:
                clean_calls += iterations
                allowed_clean_calls += sum(1 for flag in allowed if flag)
            all_check_us.extend(check_us)
            all_gate_us.extend(gate_us)
            rows.append(
                {
                    "scenario": scenario["name"],
                    "kind": scenario["kind"],
                    "expected_verdict": expected_verdict,
                    "observed_verdict": verdicts[0],
                    "allowed": allowed[0],
                    "consistent": scenario_consistent,
                    "iterations": iterations,
                    "median_check_us": _round(_median(check_us), 2) if check_us else 0.0,
                    "median_gate_us": _round(_median(gate_us), 2),
                }
            )
        feeds_logger.setLevel(previous_level)

    _print_table(
        "Demo C: dispatch-time TOCTOU revalidation (LivePrecommitGate, enforce mode)",
        [
            "Scenario",
            "Kind",
            "Expected verdict",
            "Observed verdict",
            "Allowed",
            "Median check us",
            "Median gate us",
        ],
        [
            [
                row["scenario"],
                row["kind"],
                row["expected_verdict"],
                row["observed_verdict"],
                row["allowed"],
                f"{row['median_check_us']:.2f}",
                f"{row['median_gate_us']:.2f}",
            ]
            for row in rows
        ],
    )

    # Also measure the bare precommit.py check on a six-host state.
    nodes = tuple(
        NodeState(
            host_id=host,
            tier=tier,
            cpu_cores=cores,
            service_rate=1.0,
            capacity_ms=capacity,
        )
        for host, tier, cores, capacity in (
            ("edge0", "edge", 4, 500.0),
            ("edge1", "edge", 4, 500.0),
            ("fog0", "fog", 4, 1000.0),
            ("fog1", "fog", 4, 1000.0),
            ("cloud0", "cloud", 8, 4000.0),
            ("cloud1", "cloud", 8, 4000.0),
        )
    )
    links = tuple(
        LinkState(
            src=source,
            dst=target,
            latency_ms=1.0,
            bandwidth_bytes_per_ms=125_000.0,
        )
        for source in [node.host_id for node in nodes]
        for target in [node.host_id for node in nodes]
        if source != target
    )
    state = ContinuumState(
        generation=1,
        timestamp_ms=2000.0,
        nodes=nodes,
        links=links,
    )
    action = Action(
        mode=RoutingMode.TWIN_SHIELDED_DRL,
        placement=Placement(six_host_placement),
    )
    security = SecurityState(risk_by_host={"fog0": 0.01})
    direct_us: list[float] = []
    direct_failures = 0
    for _ in range(max(100, repeats * 200)):
        outcome = valid_at_dispatch(action, state, security)
        direct_us.append(float(outcome.elapsed_ms) * 1000.0)
        if not outcome.allowed:
            direct_failures += 1
    direct_median_us = _median(direct_us)
    direct_p95_us = _percentile(direct_us, 0.95)

    median_check_us = _median(all_check_us) if all_check_us else 0.0
    p95_check_us = _percentile(all_check_us, 0.95) if all_check_us else 0.0
    median_gate_us = _median(all_gate_us) if all_gate_us else 0.0
    attack_block_rate = (
        blocked_attack_calls / attack_calls if attack_calls else 0.0
    )
    clean_allow_rate = (
        allowed_clean_calls / clean_calls if clean_calls else 0.0
    )
    summary = {
        "median_check_us": _round(median_check_us, 2),
        "p95_check_us": _round(p95_check_us, 2),
        "median_gate_us": _round(median_gate_us, 2),
        "direct_precommit_median_us": _round(direct_median_us, 2),
        "direct_precommit_p95_us": _round(direct_p95_us, 2),
        "attack_calls": attack_calls,
        "blocked_attack_calls": blocked_attack_calls,
        "attack_block_rate": _round(attack_block_rate, 4),
        "clean_calls": clean_calls,
        "allowed_clean_calls": allowed_clean_calls,
        "clean_allow_rate": _round(clean_allow_rate, 4),
        "all_scenarios_consistent": all(row["consistent"] for row in rows),
        "direct_failures": direct_failures,
    }
    print(
        f"Demo C summary: median check {summary['median_check_us']:.2f} us "
        f"(P95 {summary['p95_check_us']:.2f} us), gate {summary['median_gate_us']:.2f} us, "
        f"attack blocking {summary['attack_block_rate'] * 100:.1f}%, "
        f"clean admission {summary['clean_allow_rate'] * 100:.1f}%, "
        f"direct precommit {summary['direct_precommit_median_us']:.2f} us"
    )
    return {"scenarios": rows, "summary": summary}


# ===========================================================================
# Demo D: Decision Certificate audit and closed-loop advisor repair
# ===========================================================================


class _ScriptedTransport:
    """Deterministic offline transport returning queued JSON replies."""

    def __init__(self, replies: Sequence[Mapping[str, Any]]) -> None:
        self._replies = [copy.deepcopy(dict(reply)) for reply in replies]
        self._index = 0

    def complete(self, prompt: str, schema: Mapping[str, Any]) -> Mapping[str, Any]:
        if self._index >= len(self._replies):
            from fogbus6_core.intelligence.llm_advisor import ModelDeclined

            raise ModelDeclined("scripted transcript exhausted")
        reply = self._replies[self._index]
        self._index += 1
        return reply


def _demo_d(repeats: int) -> dict[str, Any]:
    from fogbus6_core.contracts import ControlSpec
    from fogbus6_core.pramana import SHIPPED_REWARD_WEIGHTS
    from fogbus6_core.continuum import get_workload
    from fogbus6_core.intelligence.llm_advisor import (
        CachedLLMTracePlugin,
        LLMSpecAdvisorPlugin,
        RecordingTransport,
    )
    from fogbus6_core.intelligence.symbolic_advisor import SymbolicAutoTunerPlugin
    from fogbus6_core.intelligence.verifier_loop import (
        CertificatePolicy,
        VerifierLoop,
    )
    from fogbus6_core.pramana import certify
    from fogbus6_core.twin import build_snapshot

    _, base_state = _emulated_base()
    base_snapshot = build_snapshot(
        base_state, snapshot_id="local-demo-d", created_at_ms=1000.0
    )
    physical_weights = {
        "response": float(SHIPPED_REWARD_WEIGHTS["response"]),
        "processing": float(SHIPPED_REWARD_WEIGHTS["processing"]),
        "network": float(SHIPPED_REWARD_WEIGHTS["network"]),
    }
    shaping_weights = {
        "imbalance": float(SHIPPED_REWARD_WEIGHTS["imbalance"]),
        "overload": float(SHIPPED_REWARD_WEIGHTS["overload"]),
    }
    physical_mass = sum(physical_weights.values())
    shaping_mass = sum(shaping_weights.values())
    penalty_share = shaping_mass / (physical_mass + shaping_mass)

    audit_workloads = ("W2", "S41")
    audit_rows: list[dict[str, Any]] = []
    audit_consistent = True
    for workload_key in audit_workloads:
        workload = get_workload(workload_key)
        for label, weights_shaping in (
            ("pure_physical", {}),
            ("shipped_shaped", shaping_weights),
        ):
            spec = ControlSpec(
                spec_id=f"local-demo-d-{workload_key}-{label}",
                weights_physical=physical_weights,
                weights_shaping=weights_shaping,
                time_scale_ms=1000.0,
                epsilon_sec=0.25,
                epsilon_load=0.65,
                tier_mask=dict(workload.tier_constraints),
                provenance="hand_written",
            )
            previous: tuple[Any, ...] | None = None
            sampled: dict[str, Any] = {}
            for _ in range(repeats):
                report = certify(
                    workload.graph,
                    base_snapshot,
                    spec,
                    sigma_ep_ms=0.7354,
                    n_samples=4,
                    placement_sample_limit=1500,
                    rng_seed=0,
                    kappa_max=1.0,
                    rho_min=0.90,
                    shield_yield_min=0.0,
                    require_separable=True,
                    shield_yield_rule="normalised",
                    task_classes=workload.task_classes,
                )
                fingerprint = (
                    report.passed,
                    _round(report.kappa),
                    _round(report.rho),
                    _round(report.delta_lower_ms),
                    _round(report.delta_upper_ms),
                    tuple(report.failures),
                )
                if previous is None:
                    previous = fingerprint
                    sampled = {
                        "workload": workload.name,
                        "workload_key": workload_key,
                        "spec": label,
                        "kappa": _round(report.kappa),
                        "rho": _round(report.rho),
                        "delta_lower_ms": _round(report.delta_lower_ms),
                        "delta_upper_ms": _round(report.delta_upper_ms),
                        "mdd_ms": _round(report.mdd_ms),
                        "shield_yield": _round(report.shield_yield),
                        "passed": bool(report.passed),
                        "failures": list(report.failures),
                    }
                elif fingerprint != previous:
                    audit_consistent = False
            audit_rows.append(sampled)
    _print_table(
        "Demo D1: Decision Certificate audit of pure physical vs shaped RL weights",
        [
            "Workload",
            "Spec",
            "kappa",
            "rho",
            "Delta [lower, upper] ms",
            "MDD ms",
            "Passed",
            "Failure summary",
        ],
        [
            [
                row["workload"],
                row["spec"],
                f"{row['kappa']:.3f}",
                f"{row['rho']:.3f}",
                f"[{row['delta_lower_ms']:.2f}, {row['delta_upper_ms']:.2f}]",
                f"{row['mdd_ms']:.3f}",
                row["passed"],
                row["failures"][0][:52] if row["failures"] else "none",
            ]
            for row in audit_rows
        ],
    )

    video = get_workload("W2")
    policy = CertificatePolicy(
        kappa_max=1.0,
        rho_min=0.90,
        shield_yield_min=0.0,
        require_separable=True,
    )
    witness: dict[str, Any] = {}

    def certifier(spec: ControlSpec, snapshot):
        return certify(
            video.graph,
            snapshot,
            spec,
            sigma_ep_ms=0.7354,
            n_samples=4,
            placement_sample_limit=1500,
            rng_seed=0,
            kappa_max=policy.kappa_max,
            rho_min=policy.rho_min,
            shield_yield_min=policy.shield_yield_min,
            require_separable=policy.require_separable,
            shield_yield_rule="normalised",
            task_classes=video.task_classes,
        )

    shaped_reply = {
        "weights_physical": dict(physical_weights),
        "weights_shaping": dict(shaping_weights),
        "time_scale_ms": 1000.0,
        "epsilon_sec": 0.25,
        "epsilon_load": 0.65,
        "rationale": "use the shipped shaped reward weights",
    }
    repaired_reply = {
        "weights_physical": dict(physical_weights),
        "weights_shaping": {},
        "time_scale_ms": 1000.0,
        "epsilon_sec": 0.25,
        "epsilon_load": 0.65,
        "rationale": "remove shaping after the ordinal alignment failure",
    }
    loop = VerifierLoop(certifier, policy=policy, max_rounds=3)
    scripted_consistent = True
    replay_consistent = True
    symbolic_consistent = True
    for _ in range(repeats):
        transport = RecordingTransport(
            _ScriptedTransport([shaped_reply, repaired_reply])
        )
        advisor = LLMSpecAdvisorPlugin(
            transport, model_name="scripted-demo", policy=policy
        )
        outcome = loop.run(
            advisor, "minimise response time for video OCR", base_snapshot
        )
        cache_document = transport.to_cache_document()
        replay_advisor = CachedLLMTracePlugin(cache_document)
        replay_outcome = loop.run(
            replay_advisor, "minimise response time for video OCR", base_snapshot
        )
        replay_match = (
            replay_outcome.accepted == outcome.accepted
            and replay_outcome.rounds == outcome.rounds
            and replay_outcome.spec == outcome.spec
            and [
                (
                    attempt.report.passed,
                    _round(attempt.report.kappa),
                    _round(attempt.report.rho),
                    tuple(attempt.report.failures),
                )
                for attempt in replay_outcome.attempts
            ]
            == [
                (
                    attempt.report.passed,
                    _round(attempt.report.kappa),
                    _round(attempt.report.rho),
                    tuple(attempt.report.failures),
                )
                for attempt in outcome.attempts
            ]
        )
        tuner = SymbolicAutoTunerPlugin()
        symbolic_outcome = loop.run(
            tuner, "minimise response time for video OCR", base_snapshot
        )
        fingerprint = (
            outcome.accepted,
            outcome.rounds,
            outcome.spec.spec_id if outcome.spec else None,
            tuple(
                (a.iteration, a.report.passed, _round(a.report.rho))
                for a in outcome.attempts
            ),
            replay_match,
            symbolic_outcome.accepted,
            symbolic_outcome.rounds,
        )
        if not witness:
            witness = {
                "scripted": outcome,
                "replay": replay_outcome,
                "symbolic": symbolic_outcome,
                "replay_match": replay_match,
                "cache_document": cache_document,
            }
        else:
            previous = (
                witness["scripted"].accepted,
                witness["scripted"].rounds,
                witness["scripted"].spec.spec_id if witness["scripted"].spec else None,
                tuple(
                    (a.iteration, a.report.passed, _round(a.report.rho))
                    for a in witness["scripted"].attempts
                ),
                witness["replay_match"],
                witness["symbolic"].accepted,
                witness["symbolic"].rounds,
            )
            if fingerprint != previous:
                scripted_consistent = False
                replay_consistent = replay_consistent and replay_match
                symbolic_consistent = False
        if not replay_match:
            replay_consistent = False
    scripted_outcome = witness["scripted"]
    replay_outcome = witness["replay"]
    symbolic_outcome = witness["symbolic"]
    scripted_rounds = [
        {
            "iteration": attempt.iteration,
            "spec_id": attempt.spec.spec_id,
            "passed": bool(attempt.report.passed),
            "kappa": _round(attempt.report.kappa),
            "rho": _round(attempt.report.rho),
            "failures": list(attempt.report.failures),
        }
        for attempt in scripted_outcome.attempts
    ]
    _print_table(
        "Demo D2: closed-loop verifier repair (scripted advisor, cached replay, symbolic tuner)",
        [
            "Advisor",
            "Accepted",
            "Rounds",
            "Round outcomes",
            "Final spec",
            "Replay exact",
        ],
        [
            [
                "scripted_llm",
                scripted_outcome.accepted,
                scripted_outcome.rounds,
                " -> ".join(
                    "reject" if not row["passed"] else "certify"
                    for row in scripted_rounds
                ),
                scripted_outcome.spec.spec_id if scripted_outcome.spec else "none",
                witness["replay_match"],
            ],
            [
                "cached_replay",
                replay_outcome.accepted,
                replay_outcome.rounds,
                " -> ".join(
                    "reject" if not attempt.report.passed else "certify"
                    for attempt in replay_outcome.attempts
                ),
                replay_outcome.spec.spec_id if replay_outcome.spec else "none",
                witness["replay_match"],
            ],
            [
                "symbolic_tuner",
                symbolic_outcome.accepted,
                symbolic_outcome.rounds,
                " -> ".join(
                    "reject" if not attempt.report.passed else "certify"
                    for attempt in symbolic_outcome.attempts
                ),
                symbolic_outcome.spec.spec_id if symbolic_outcome.spec else "none",
                "not_applicable",
            ],
        ],
    )
    summary = {
        "shaping_penalty_share": _round(penalty_share, 4),
        "audit_consistent_across_repeats": audit_consistent,
        "scripted_accepted": bool(scripted_outcome.accepted),
        "scripted_rounds": int(scripted_outcome.rounds),
        "scripted_round0_rejected": bool(
            scripted_outcome.attempts
            and not scripted_outcome.attempts[0].report.passed
        ),
        "scripted_rejected_round0_rho": _round(
            scripted_outcome.attempts[0].report.rho, 3
        )
        if scripted_outcome.attempts
        else 0.0,
        "scripted_rejected_round0_kappa": _round(
            scripted_outcome.attempts[0].report.kappa, 3
        )
        if scripted_outcome.attempts
        else 0.0,
        "scripted_final_kappa": _round(
            scripted_outcome.attempts[-1].report.kappa, 3
        )
        if scripted_outcome.attempts
        else 0.0,
        "scripted_final_rho": _round(scripted_outcome.attempts[-1].report.rho, 3)
        if scripted_outcome.attempts
        else 0.0,
        "replay_exact": bool(witness["replay_match"]),
        "replay_consistent_across_repeats": replay_consistent,
        "scripted_consistent_across_repeats": scripted_consistent,
        "symbolic_accepted": bool(symbolic_outcome.accepted),
        "symbolic_rounds": int(symbolic_outcome.rounds),
        "symbolic_consistent_across_repeats": symbolic_consistent,
        "cache_exchanges": len(witness["cache_document"].get("exchanges", [])),
    }
    print(
        f"Demo D summary: penalty share {penalty_share * 100:.1f}%, "
        f"scripted accepted {summary['scripted_accepted']} in {summary['scripted_rounds']} rounds "
        f"(round 0 rho {summary['scripted_rejected_round0_rho']:.3f}, "
        f"kappa {summary['scripted_rejected_round0_kappa']:.3f}), "
        f"cached replay exact {summary['replay_exact']}, "
        f"symbolic accepted {summary['symbolic_accepted']} in {summary['symbolic_rounds']} round"
    )
    return {
        "audit": audit_rows,
        "scripted_rounds": scripted_rounds,
        "symbolic_rounds": [
            {
                "iteration": attempt.iteration,
                "spec_id": attempt.spec.spec_id,
                "passed": bool(attempt.report.passed),
                "kappa": _round(attempt.report.kappa),
                "rho": _round(attempt.report.rho),
            }
            for attempt in symbolic_outcome.attempts
        ],
        "summary": summary,
    }


# ===========================================================================
# Optional live local daemons
# ===========================================================================


def _port_free(host: str, port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _reserve_ports(host: str, count: int) -> list[int]:
    sockets: list[socket.socket] = []
    ports: list[int] = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind((host, 0))
            sockets.append(sock)
            ports.append(int(sock.getsockname()[1]))
    finally:
        for sock in sockets:
            sock.close()
    return ports


def _find_free_block(host: str, span: int, avoid: set[int]) -> int:
    for _ in range(400):
        base = int(_reserve_ports(host, 1)[0])
        if base + span > 65000:
            continue
        if any(port in avoid for port in range(base, base + span)):
            continue
        sockets: list[socket.socket] = []
        try:
            for port in range(base, base + span):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.bind((host, port))
                sockets.append(sock)
            return base
        except OSError:
            continue
        finally:
            for sock in sockets:
                sock.close()
    raise RuntimeError(f"could not find a free port block of size {span} on {host}")


def _wait_for_log(
    log_path: Path,
    needles: Sequence[str],
    *,
    timeout: float,
    proc: subprocess.Popen | None = None,
) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if log_path.exists():
            text = log_path.read_text(encoding="utf-8", errors="replace")
            if all(needle in text for needle in needles):
                return text
        if proc is not None and proc.poll() is not None:
            text = (
                log_path.read_text(encoding="utf-8", errors="replace")
                if log_path.exists()
                else ""
            )
            if all(needle in text for needle in needles):
                return text
            tail = "\n".join(text.splitlines()[-60:]) if text.strip() else "<empty log>"
            raise RuntimeError(
                f"process {proc.pid} ({log_path.name}) exited with code {proc.returncode} "
                f"before logging {needles!r}. Log tail:\n{tail}"
            )
        time.sleep(0.15)
    tail_text = (
        log_path.read_text(encoding="utf-8", errors="replace")
        if log_path.exists()
        else ""
    )
    tail = "\n".join(tail_text.splitlines()[-60:]) if tail_text.strip() else "<empty log>"
    raise RuntimeError(
        f"timed out waiting for log markers {needles!r} in {log_path.name}. Log tail:\n{tail}"
    )


def _kill_process_groups(
    procs: Sequence[tuple[str, subprocess.Popen, Any]],
    master_port: int,
) -> bool:
    """Terminate registered children and orphaned task executors for this run."""
    for _, proc, _ in reversed(procs):
        try:
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    deadline = time.monotonic() + 3.0
    for _, proc, _ in procs:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            if proc.poll() is None:
                proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            pass
    for _, proc, _ in reversed(procs):
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
    # A task executor is spawned by the actor shell in the background, so kill
    # any process whose command line carries this run's unique master port.
    port_text = str(master_port)
    for pid_text in os.listdir("/proc"):
        if not pid_text.isdigit():
            continue
        pid = int(pid_text)
        if pid == os.getpid():
            continue
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            continue
        cmdline = raw.decode("utf-8", errors="replace").replace("\x00", " ")
        if "taskExecutor.py" not in cmdline:
            continue
        if f"--masterPort {port_text}" not in cmdline:
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    time.sleep(0.25)
    for pid_text in os.listdir("/proc"):
        if not pid_text.isdigit():
            continue
        pid = int(pid_text)
        if pid == os.getpid():
            continue
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            continue
        cmdline = raw.decode("utf-8", errors="replace").replace("\x00", " ")
        if "taskExecutor.py" in cmdline and f"--masterPort {port_text}" in cmdline:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    for _, proc, handle in procs:
        try:
            proc.wait(timeout=1.0)
        except (subprocess.TimeoutExpired, OSError):
            pass
        try:
            handle.close()
        except OSError:
            pass
    # Confirm no matching task executor or registered child remains.
    for _, proc, _ in procs:
        if proc.poll() is None:
            return False
    for pid_text in os.listdir("/proc"):
        if not pid_text.isdigit():
            continue
        try:
            raw = Path(f"/proc/{pid_text}/cmdline").read_bytes()
        except OSError:
            continue
        cmdline = raw.decode("utf-8", errors="replace").replace("\x00", " ")
        if "taskExecutor.py" in cmdline and f"--masterPort {port_text}" in cmdline:
            return False
    return True


def _run_live_daemons(timeout_s: float = 120.0) -> dict[str, Any]:
    """Boot RemoteLogger, Master (HEFT), two Actors and one User request locally."""
    openssl = shutil.which("openssl")
    if openssl is None:
        raise RuntimeError("openssl is required for the local live-daemon check")
    singles = _reserve_ports("127.0.0.1", 3)
    remote_logger_port, master_port, user_port = singles
    avoid = set(singles)
    actor_base = _find_free_block("127.0.0.1", 8, avoid)
    avoid.update(range(actor_base, actor_base + 8))
    te_base = _find_free_block("127.0.0.1", 40, avoid)
    actor0_port = actor_base
    actor1_port = actor_base + 1
    actor0_ip = "127.0.0.2" if _port_free("127.0.0.2", 0) else "127.0.0.1"
    actor1_ip = "127.0.0.3" if _port_free("127.0.0.3", 0) else "127.0.0.1"
    if not (_port_free(actor0_ip, actor0_port) and _port_free(actor1_ip, actor1_port)):
        # Fall back to another block if a loopback alias is occupied.
        for _ in range(50):
            actor_base = _find_free_block("127.0.0.1", 8, avoid)
            if _port_free(actor0_ip, actor_base) and _port_free(actor1_ip, actor_base + 1):
                actor0_port = actor_base
                actor1_port = actor_base + 1
                avoid.update(range(actor_base, actor_base +8))
                break
        else:
            raise RuntimeError("could not find free actor loopback ports")

    python = sys.executable or shutil.which("python3")
    if not python:
        raise RuntimeError("no Python interpreter found")

    summary: dict[str, Any] = {
        "ok": False,
        "scheduler_requested": "HEFT",
        "application": "NaiveFormulaSerialized",
        "actors": 2,
        "master_port": master_port,
        "remote_logger_port": remote_logger_port,
        "user_port": user_port,
        "actor_ports": [actor0_port, actor1_port],
        "task_executor_port_block": [te_base, te_base + 40],
    }
    with tempfile.TemporaryDirectory(prefix="fogbus6-live-") as temp_dir:
        temp_path = Path(temp_dir)
        cert_path = temp_path / "server.crt"
        key_path = temp_path / "server.key"
        subprocess.run(
            [
                openssl,
                "req",
                "-new",
                "-x509",
                "-days",
                "1",
                "-nodes",
                "-out",
                str(cert_path),
                "-keyout",
                str(key_path),
                "-subj",
                "/CN=fogbus6-local",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        (temp_path / "sitecustomize.py").write_text(
            "import json, os, sys, types\n"
            "raw = os.environ.get('FOG6_LOCAL_DOTENV_JSON')\n"
            "if raw:\n"
            "    env = json.loads(raw)\n"
            "    mod = types.ModuleType('dotenv')\n"
            "    mod.dotenv_values = lambda *a, **k: dict(env)\n"
            "    sys.modules['dotenv'] = mod\n",
            encoding="utf-8",
        )
        dotenv = {
            "MASTER_PORT_RANGE": f"{master_port}-{master_port + 10}",
            "ACTOR_PORT_RANGE": f"{actor_base}-{actor_base + 10}",
            "USER_PORT_RANGE": f"{user_port}-{user_port + 10}",
            "TASK_EXECUTOR_PORT_RANGE": f"{te_base}-{te_base + 80}",
            "REMOTE_LOGGER_PORT_RANGE": f"{remote_logger_port}-{remote_logger_port}",
            "MASTER_SCHEDULER_NAME": "HEFT",
            "USER": "demo",
            "HOST": "127.0.0.1",
            "PORT": "3306",
            "PASSWORD": "demo",
        }
        env = dict(os.environ)
        env["FOG6_LOCAL_DOTENV_JSON"] = json.dumps(dotenv)
        env["PYTHONUNBUFFERED"] = "1"
        existing_pythonpath = env.get("PYTHONPATH", "")
        pieces = [str(temp_path), str(REPO), str(REPO / "tests" / "stubs")]
        if existing_pythonpath:
            pieces.append(existing_pythonpath)
        env["PYTHONPATH"] = os.pathsep.join(pieces)
        env["PATH"] = str(Path(python).parent) + os.pathsep + env.get("PATH", "")
        for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env[variable] = "1"
        procs: list[tuple[str, subprocess.Popen, Any]] = []
        logs: dict[str, Path] = {}

        def start(
            name: str,
            cwd: Path,
            arguments: Sequence[str],
            *,
            extra_env: Mapping[str, str] | None = None,
            stdin_pipe: bool = False,
        ) -> subprocess.Popen:
            process_env = dict(env)
            if extra_env:
                process_env.update(extra_env)
            log_path = temp_path / f"{name}.log"
            log_handle = open(log_path, "w", encoding="utf-8")
            process = subprocess.Popen(
                [python, *arguments],
                cwd=str(cwd),
                env=process_env,
                stdin=subprocess.PIPE if stdin_pipe else subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            procs.append((name, process, log_handle))
            logs[name] = log_path
            return process

        cleanup_ok = True
        try:
            start(
                "remoteLogger",
                REPO / "containers" / "remoteLogger" / "sources",
                [
                    "remoteLogger.py",
                    "--bindIP",
                    "127.0.0.1",
                    "--bindPort",
                    str(remote_logger_port),
                    "--databaseType",
                    "Memory",
                    "--domainName",
                    "fogbus2",
                    "--certFile",
                    str(cert_path),
                    "--keyFile",
                    str(key_path),
                ],
            )
            _wait_for_log(
                logs["remoteLogger"],
                ["Listening at"],
                timeout=20.0,
                proc=procs[-1][1],
            )
            start(
                "master",
                REPO / "containers" / "master" / "sources",
                [
                    "master.py",
                    "--advertiseIP",
                    "127.0.0.1",
                    "--bindPort",
                    str(master_port),
                    "--remoteLoggerIP",
                    "127.0.0.1",
                    "--remoteLoggerPort",
                    str(remote_logger_port),
                    "--databaseType",
                    "Memory",
                    "--schedulerName",
                    "HEFT",
                    "--minimumActors",
                    "2",
                    "--domainName",
                    "fogbus2",
                    "--certFile",
                    str(cert_path),
                    "--keyFile",
                    str(key_path),
                ],
            )
            _wait_for_log(
                logs["master"],
                ["Waiting for 2 actors"],
                timeout=30.0,
                proc=procs[-1][1],
            )
            start(
                "actor0",
                REPO / "containers" / "actor" / "sources",
                [
                    "actor.py",
                    "--bindIP",
                    actor0_ip,
                    "--bindPort",
                    str(actor0_port),
                    "--masterIP",
                    "127.0.0.1",
                    "--masterPort",
                    str(master_port),
                    "--domainName",
                    "fogbus2",
                ],
                extra_env={"ACTOR_TIER": "edge"},
            )
            start(
                "actor1",
                REPO / "containers" / "actor" / "sources",
                [
                    "actor.py",
                    "--bindIP",
                    actor1_ip,
                    "--bindPort",
                    str(actor1_port),
                    "--masterIP",
                    "127.0.0.1",
                    "--masterPort",
                    str(master_port),
                    "--domainName",
                    "fogbus2",
                ],
                extra_env={"ACTOR_TIER": "fog"},
            )
            _wait_for_log(
                logs["master"],
                ["There are 2 actors registered"],
                timeout=30.0,
                proc=procs[1][1],
            )
            user = start(
                "user",
                REPO / "containers" / "user" / "sources",
                [
                    "user.py",
                    "--bindIP",
                    "127.0.0.1",
                    "--bindPort",
                    str(user_port),
                    "--masterIP",
                    "127.0.0.1",
                    "--masterPort",
                    str(master_port),
                    "--domainName",
                    "fogbus2",
                    "--certFile",
                    str(cert_path),
                    "--keyFile",
                    str(key_path),
                    "--applicationName",
                    "NaiveFormulaSerialized",
                ],
                stdin_pipe=True,
            )
            if user.stdin is not None:
                user.stdin.write("1\n2\n3\n")
                user.stdin.flush()
                user.stdin.close()
            started = time.monotonic()
            _wait_for_log(
                logs["user"],
                ["The result is"],
                timeout=timeout_s,
                proc=user,
            )
            elapsed = time.monotonic() - started
            user_text = logs["user"].read_text(encoding="utf-8", errors="replace")
            master_text = logs["master"].read_text(
                encoding="utf-8", errors="replace"
            )
            match = re.search(
                r"['\"]finalResult['\"]\s*:\s*['\"]?(-?\d+(?:\.\d+)?)",
                user_text,
            )
            result_value = float(match.group(1)) if match else None
            expected_value = 7.5933
            scheduler_ok = "Effective scheduler: HEFT" in master_text
            actors_ok = master_text.count("Registered: Actor-") >= 2
            summary.update(
                {
                    "ok": bool(
                        result_value is not None
                        and abs(result_value - expected_value) < 1e-3
                        and scheduler_ok
                        and actors_ok
                    ),
                    "effective_scheduler_verified": scheduler_ok,
                    "actors_registered": actors_ok,
                    "result_final": result_value,
                    "result_expected": expected_value,
                    "result_matches_expected": bool(
                        result_value is not None
                        and abs(result_value - expected_value) < 1e-3
                    ),
                    "request_seconds": _round(elapsed, 3),
                }
            )
        finally:
            cleanup_ok = _kill_process_groups(procs, master_port)
            summary["cleanup_reaped"] = bool(cleanup_ok)
    if not summary.get("ok"):
        raise RuntimeError(
            "local live daemon request did not complete as expected: "
            f"scheduler={summary.get('effective_scheduler_verified')}, "
            f"actors={summary.get('actors_registered')}, "
            f"result={summary.get('result_final')}"
        )
    return summary


def _print_live_summary(live: Mapping[str, Any]) -> None:
    _print_table(
        "Live local daemon check (loopback TCP, temporary TLS, automatic teardown)",
        ["Check", "Value"],
        [
            ["Scheduler requested", live["scheduler_requested"]],
            ["Effective Master scheduler HEFT verified", live["effective_scheduler_verified"]],
            ["Actors registered", live["actors_registered"]],
            ["Application", live["application"]],
            ["Master port", live["master_port"]],
            ["RemoteLogger port", live["remote_logger_port"]],
            ["Actor ports", ",".join(str(p) for p in live["actor_ports"])],
            ["TaskExecutor port block", f"{live['task_executor_port_block'][0]}..{live['task_executor_port_block'][1] - 1}"],
            ["finalResult", f"{live['result_final']:.4f}"],
            ["Expected finalResult", f"{live['result_expected']:.4f}"],
            ["Result matches", live["result_matches_expected"]],
            ["Request wall time s", f"{live['request_seconds']:.2f}"],
            ["Children reaped", live["cleanup_reaped"]],
        ],
    )


# ===========================================================================
# entry point
# ===========================================================================


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Single-machine FogBus6 continuum benchmark: PramanaGate, TwinShield, "
            "dispatch-time revalidation, Decision Certificate and optional local daemons."
        )
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="number of repetitions for each deterministic demonstration (default 5)",
    )
    parser.add_argument(
        "--with-live-daemons",
        action="store_true",
        help=(
            "also boot local RemoteLogger, Master (HEFT), two Actors and one User "
            "request over loopback TCP and verify end-to-end completion"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "output" / "local_continuum_summary.json",
        help="path for the machine-readable JSON summary",
    )
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.monotonic()
    print("FogBus6 Local Continuum Benchmark")
    print("=" * 34)
    print(f"Python {platform.python_version()} on {platform.platform()}")
    print(f"CPU count: {os.cpu_count()}  repeats: {args.repeats}")
    demo_a = _demo_a(args.repeats)
    demo_b = _demo_b(args.repeats)
    demo_c = _demo_c(args.repeats)
    demo_d = _demo_d(args.repeats)
    summary: dict[str, Any] = {
        "tool": "local_continuum_benchmark",
        "repeats": args.repeats,
        "host": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "design": {
            "mdd_ms": demo_a["mdd_ms"],
            "sigma_ep_ms": 0.7354,
            "n_samples": 4,
            "epsilon_load": 0.35,
            "epsilon_sec": 0.25,
            "profile": demo_a["profile"],
        },
        "demo_a": {
            "execution": demo_a["execution"],
            "routing": demo_a["routing"],
            "summary": demo_a["summary"],
        },
        "demo_b": {
            "workloads": demo_b["workloads"],
            "stage1_filter": demo_b["stage1_filter"],
            "summary": demo_b["summary"],
        },
        "demo_c": {
            "scenarios": demo_c["scenarios"],
            "summary": demo_c["summary"],
        },
        "demo_d": {
            "audit": demo_d["audit"],
            "scripted_rounds": demo_d["scripted_rounds"],
            "symbolic_rounds": demo_d["symbolic_rounds"],
            "summary": demo_d["summary"],
        },
        "live_daemons": None,
    }
    live_error: Exception | None = None
    if args.with_live_daemons:
        print("\nStarting local live daemon check (RemoteLogger + Master + 2 Actors + User) ...")
        try:
            live = _run_live_daemons()
            summary["live_daemons"] = live
            _print_live_summary(live)
        except Exception as error:  # noqa: BLE001 - always write the summary
            live_error = error
            summary["live_daemons"] = {"ok": False, "error": str(error)}
            print(f"Live daemon check failed: {type(error).__name__}: {error}")
    summary["elapsed_seconds"] = _round(time.monotonic() - started, 3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print()
    print(f"Wrote summary JSON: {args.out}")
    if live_error is not None:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

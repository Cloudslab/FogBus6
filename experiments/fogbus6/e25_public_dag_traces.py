#!/usr/bin/env python3
"""E25: public scientific and production DAG trace benchmarks.

The driver evaluates FogBus6 and fair baseline schedulers on two public DAG
suites using the calibrated 14-actor three-site continuum profile:

Part A (WfCommons / Pegasus scientific workflows)
    Fifteen real Chameleon-Cloud execution traces in WfCommons schema 1.4
    across montage, seismology, epigenomics, 1000genome and cycles. Raw task
    runtimes become compute demands in milliseconds and shared output/input
    file listings become edge payloads. Five arms are compared on the native
    profile and on a 60 ms WAN cloud variant: always_fuse, unshielded_dist,
    heft, cpop and fogbus6 (PramanaGate routing plus TwinShield list placement
    with a fused fallback). All arms are scored with the same host-core
    serialized DAG finish time so wide parallel branches physically benefit
    from distributing work across the 14 actors beyond each actor's quota
    cores. PramanaGate routing latency is also timed, together with an offline
    K=1500 uniform placement-sampling certificate timing probe.

Part B (Alibaba Cluster Trace v2018 bursty production DAG replay)
    Six hundred real multi-stage production DAG jobs are replayed preserving
    their exact trace inter-arrival gaps (including simultaneous zero-gap
    production bursts) after scaling the stream to mean arrival rates of
    2, 6, 12 and 20 req/s. Half of the jobs apply a privacy-sensitive
    edge/fog residency mask to their entry ingestion stages. Five arms
    (always_fuse, always_fuse_least_loaded_n1, unshielded_dist, heft and
    fogbus6) are replayed while tracking per-host queue backlog across
    arriving jobs.

Usage::

    python3 e25_public_dag_traces.py --out results/e25_public_dag_traces.json
    python3 e25_public_dag_traces.py --quick --out /tmp/e25_quick.json
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import random
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2] / ("fogbus6" if (Path(__file__).resolve().parents[2] / "fogbus6" / "fogbus6_core").is_dir() else ""))))

from common import ResultSet, bootstrap_ci  # noqa: E402
from external.heft import CPOPPolicy, HEFTPolicy  # noqa: E402

# Reference baseline policy classes from the external comparison suite. The
# e25 heft/cpop placements keep their upward-rank and critical-path structures
# and add explicit per-host core availability queues across all 14 actors.
_REFERENCE_BASELINES = (HEFTPolicy, CPOPPolicy)

DEFAULT_PROFILE = HERE / "results" / "continuum_3site_profile.json"
TRACES_DIR = HERE / "data" / "public_traces"
WFCOMMONS_DIR = TRACES_DIR / "wfcommons_pegasus"
ALIBABA_PATH = TRACES_DIR / "alibaba_v2018_dags.json"
DEFAULT_OUT = HERE / "results" / "e25_public_dag_traces.json"

FAMILY_ORDER = ("montage", "seismology", "epigenomics", "1000genome", "cycles")
REGIMES = ("native", "wan60")
TRACE_ARMS = ("always_fuse", "unshielded_dist", "heft", "cpop", "fogbus6")
ALIBABA_ARMS = (
    "always_fuse",
    "always_fuse_least_loaded_n1",
    "unshielded_dist",
    "heft",
    "fogbus6",
)
ALIBABA_RATES_DEFAULT = "2,6,12,20"
REPRESENTATIVE_CERT_FILES = (
    "montage-chameleon-2mass-01d-001.json",
    "seismology-chameleon-100p-001.json",
    "epigenomics-chameleon-hep-2seq-50k-001.json",
    "1000genome-chameleon-10ch-100k-001.json",
    "cycles-chameleon-10l-1c-9p-001.json",
)

MDD_ONLINE_MS = 1.4568
DISPATCH_MS = 0.884765625
CNO_OVERHEAD = 0.017
DEFAULT_BANDWIDTH_BYTES_PER_MS = 125000.0
QUICK_ALIBABA_JOBS = 120
QUICK_BOOTSTRAP = 250
FULL_BOOTSTRAP = 500


# ===========================================================================
# continuum profile and state helpers
# ===========================================================================


def _quota_cores(quota: Any, fallback: Any = 1) -> int:
    """Convert a profile quota (possibly fractional) into integer core slots."""
    try:
        value = float(quota)
    except (TypeError, ValueError):
        value = float(fallback)
    if not math.isfinite(value) or value < 1.0:
        return 1
    return max(1, int(value + 0.5))


def _build_state_from_profile(payload: Mapping[str, Any] | None, regime: str):
    """Build a 14-node ContinuumState from the calibrated profile JSON.

    Uses ``profile["hosts"]`` mu/capacity_ms/tier and ``comm_ms`` same_tier,
    edge_fog and cloud categories. Missing pieces fall back to the emulated
    six-actor ContinuumProfile.
    """
    from fogbus6_core.continuum import ContinuumProfile, build_state
    from fogbus6_core.contracts import ContinuumState, LinkState, NodeState

    if isinstance(payload, Mapping):
        prof = payload.get("profile")
        comm = payload.get("comm_ms")
        if isinstance(prof, Mapping) and isinstance(comm, Mapping):
            hosts = prof.get("hosts")
            if isinstance(hosts, list) and hosts:
                nodes: list[NodeState] = []
                for row in hosts:
                    if not isinstance(row, Mapping):
                        continue
                    host_id = str(
                        row.get("host_id") or row.get("host") or row.get("id") or ""
                    )
                    if not host_id:
                        continue
                    tier = str(row.get("tier") or "edge")
                    rate = float(row.get("mu", row.get("service_rate", 1.0)))
                    quota = row.get("quota", row.get("cores_assumed", 1))
                    cores = _quota_cores(quota, row.get("cores_assumed", 1))
                    cap_raw = row.get("capacity_ms")
                    if cap_raw is None:
                        cap_raw = float(quota or 1.0) * 1000.0
                    capacity = float(cap_raw)
                    if not math.isfinite(capacity) or capacity <= 0.0:
                        capacity = 1000.0
                    nodes.append(
                        NodeState(
                            host_id=host_id,
                            tier=tier,
                            cpu_cores=cores,
                            service_rate=rate,
                            capacity_ms=capacity,
                        )
                    )
                if len(nodes) >= 2:
                    same_tier = float(comm.get("same_tier", 1.792))
                    edge_fog = float(comm.get("edge_fog", 1.829))
                    cloud = float(comm.get("cloud", 2.192))
                    bandwidth = DEFAULT_BANDWIDTH_BYTES_PER_MS
                    links_in = prof.get("links")
                    if isinstance(links_in, list):
                        for lrow in links_in:
                            if not isinstance(lrow, Mapping):
                                continue
                            bw = lrow.get("bandwidth_bytes_per_ms")
                            if bw is not None and float(bw) > 0.0:
                                bandwidth = float(bw)
                                break
                    links: list[LinkState] = []
                    for a in nodes:
                        for b in nodes:
                            if a.host_id == b.host_id:
                                continue
                            if a.tier == b.tier:
                                latency = same_tier
                            elif "cloud" in (a.tier, b.tier):
                                latency = cloud
                            else:
                                latency = edge_fog
                            if regime == "wan60" and "cloud" in (a.tier, b.tier):
                                latency = 30.0
                            links.append(
                                LinkState(
                                    src=a.host_id,
                                    dst=b.host_id,
                                    latency_ms=latency,
                                    bandwidth_bytes_per_ms=bandwidth,
                                )
                            )
                    prov = str(payload.get("provenance", "live"))
                    if prov not in {"live", "twin", "replay", "synthetic"}:
                        prov = "twin"
                    state = ContinuumState(
                        generation=0,
                        timestamp_ms=0.0,
                        nodes=tuple(nodes),
                        links=tuple(links),
                        provenance=prov,
                    )
                    name = str(
                        payload.get("name")
                        or prof.get("name")
                        or "continuum-3site-profile"
                    )
                    if regime == "wan60":
                        name = f"{name}-wan60"
                    return state, {
                        "name": name,
                        "regime": regime,
                        "provenance": prov,
                        "source": "profile_json",
                    }

    base = ContinuumProfile.emulated()
    state = build_state(base)
    if regime == "wan60":
        tier_of = state.tier_of
        links = tuple(
            LinkState(
                src=link.src,
                dst=link.dst,
                latency_ms=(
                    30.0
                    if "cloud" in (tier_of[link.src], tier_of[link.dst])
                    else link.latency_ms
                ),
                bandwidth_bytes_per_ms=link.bandwidth_bytes_per_ms,
            )
            for link in state.links
        )
        state = state.advanced(links=links)
    name = base.name if regime == "native" else f"{base.name}-wan60"
    return state, {
        "name": name,
        "regime": regime,
        "provenance": "synthetic",
        "source": "ContinuumProfile.emulated",
    }


def _state_context(state) -> dict[str, Any]:
    """Precompute fast lookup tables for the calibrated continuum state."""
    hosts = list(state.host_ids)
    nodes = {node.host_id: node for node in state.nodes}
    rates = {host: float(nodes[host].service_rate) for host in hosts}
    tiers = {host: str(nodes[host].tier) for host in hosts}
    cores = {host: max(1, int(nodes[host].cpu_cores)) for host in hosts}
    links: dict[tuple[str, str], tuple[float, float, float]] = {}
    for link in state.links:
        links[(link.src, link.dst)] = (
            float(link.latency_ms),
            float(link.bandwidth_bytes_per_ms),
            float(link.dos_degradation),
        )
    return {
        "state": state,
        "hosts": hosts,
        "host_index": {host: idx for idx, host in enumerate(hosts)},
        "rates": rates,
        "tiers": tiers,
        "cores": cores,
        "links": links,
    }


def _fastest_host(ctx: Mapping[str, Any], allowed: Sequence[str] | None = None) -> str:
    options = list(allowed if allowed is not None else ctx["hosts"])
    return min(
        options,
        key=lambda host: (
            -float(ctx["rates"][host]),
            int(ctx["host_index"][host]),
        ),
    )


def _transfer_ms(
    ctx: Mapping[str, Any],
    src: str,
    dst: str,
    bytes_uv: float,
) -> float:
    if src == dst:
        return 0.0
    latency, bandwidth, dos = ctx["links"][(src, dst)]
    remaining = 1.0 - dos
    serial = 0.0
    if bytes_uv > 0.0:
        serial = float(bytes_uv) / (bandwidth * remaining)
    return (1.0 + CNO_OVERHEAD) * (latency + serial)


def _all_hosts(ctx: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(ctx["hosts"])


# ===========================================================================
# host-core-serialized DAG finish time (RES-03)
# ===========================================================================


def _serialized_schedule(
    graph,
    placement: Mapping[str, str],
    ctx: Mapping[str, Any],
    *,
    dispatch_mode: str = "standard",
    initial_free: Mapping[str, Sequence[float]] | None = None,
    arrival_ms: float = 0.0,
    return_free: bool = False,
) -> dict[str, Any]:
    """Host-core serialized longest-path list schedule for one placement.

    Tasks are ordered by upward rank. Each host owns ``quota`` logical core
    slots (cloud 4, fog 2, edge 1 in the calibrated profile), so tasks placed
    on the same host beyond its core count serialize on the earliest free
    slot. This is the same evaluator for every arm, including Always-Fuse.
    """
    names = graph.task_names
    n_tasks = len(names)
    compute = graph.compute_ms
    rates = ctx["rates"]
    cores = ctx["cores"]
    hosts = ctx["hosts"]
    dispatch_unit = (DISPATCH_MS / n_tasks) if dispatch_mode == "fused" else DISPATCH_MS

    durations: dict[str, float] = {}
    for task in names:
        host = placement[task]
        durations[task] = dispatch_unit + float(compute[task]) / float(rates[host])

    edge_transfer: dict[tuple[str, str], float] = {}
    for edge in graph.edges:
        src_host = placement[edge.src]
        dst_host = placement[edge.dst]
        edge_transfer[(edge.src, edge.dst)] = _transfer_ms(
            ctx, src_host, dst_host, float(edge.bytes_uv)
        )

    rank: dict[str, float] = {}
    for task in reversed(graph.topological_order()):
        worst = 0.0
        for child in graph.children(task):
            value = edge_transfer[(task, child)] + rank[child]
            if value > worst:
                worst = value
        rank[task] = durations[task] + worst

    order_index = {task: idx for idx, task in enumerate(names)}
    order = sorted(names, key=lambda task: (-rank[task], order_index[task]))

    free_by_host: dict[str, list[float]] = {}
    for host in hosts:
        slots = [0.0] * int(cores[host])
        if initial_free is not None and host in initial_free:
            prior = [float(v) for v in initial_free[host]]
            if len(prior) < len(slots):
                prior = prior + [max(prior) if prior else 0.0] * (
                    len(slots) - len(prior)
                )
            slots = [max(float(arrival_ms), float(v)) for v in prior[: len(slots)]]
        heapq.heapify(slots)
        free_by_host[host] = slots

    finish: dict[str, float] = {}
    for task in order:
        ready = 0.0
        for parent in graph.parents(task):
            arrival = finish[parent] + edge_transfer[(parent, task)]
            if arrival > ready:
                ready = arrival
        host = placement[task]
        slots = free_by_host[host]
        slot = heapq.heappop(slots)
        start = slot if slot > ready else ready
        done = start + durations[task]
        heapq.heappush(slots, done)
        finish[task] = done

    makespan = max(finish.values()) if finish else 0.0
    result: dict[str, Any] = {
        "makespan_ms": float(makespan),
        "finish_ms": finish,
    }
    if return_free:
        result["free_by_host"] = {
            host: sorted(list(slots)) for host, slots in free_by_host.items()
        }
    return result


# ===========================================================================
# shared DAG scheduling helpers
# ===========================================================================


def _task_index(graph) -> dict[str, int]:
    return {task: idx for idx, task in enumerate(graph.task_names)}


def _parents_edges(graph) -> dict[str, list[tuple[str, float]]]:
    return {
        task: [(parent, float(graph.edge_bytes(parent, task)))
                for parent in graph.parents(task)]
        for task in graph.task_names
    }


def _mean_transfer_coeffs(
    ctx: Mapping[str, Any],
    hosts_a: Sequence[str],
    hosts_b: Sequence[str],
    cache: dict[tuple[tuple[str, ...], tuple[str, ...]], tuple[float, float]],
) -> tuple[float, float]:
    key = (tuple(sorted(hosts_a)), tuple(sorted(hosts_b)))
    cached = cache.get(key)
    if cached is not None:
        return cached
    count = max(1, len(hosts_a) * len(hosts_b))
    c0 = 0.0
    c_bytes = 0.0
    for ha in hosts_a:
        for hb in hosts_b:
            if ha == hb:
                continue
            latency, bandwidth, dos = ctx["links"][(ha, hb)]
            remaining = 1.0 - dos
            c0 += (1.0 + CNO_OVERHEAD) * latency
            c_bytes += (1.0 + CNO_OVERHEAD) / (bandwidth * remaining)
    value = (c0 / count, c_bytes / count)
    cache[key] = value
    return value


def _upward_rank(
    graph,
    ctx: Mapping[str, Any],
    allowed_by_task: Mapping[str, Sequence[str]],
    *,
    dispatch_mode: str = "standard",
) -> dict[str, float]:
    names = graph.task_names
    dispatch_unit = (
        DISPATCH_MS / len(names)
        if dispatch_mode == "fused"
        else DISPATCH_MS
    )
    rates = ctx["rates"]
    rank: dict[str, float] = {}
    coeff_cache: dict[
        tuple[tuple[str, ...], tuple[str, ...]], tuple[float, float]
    ] = {}
    for task in reversed(graph.topological_order()):
        options = allowed_by_task[task]
        own = sum(
            dispatch_unit + float(graph.compute_ms[task]) / float(rates[host])
            for host in options
        ) / max(1, len(options))
        children = graph.children(task)
        if not children:
            rank[task] = own
            continue
        worst = 0.0
        for child in children:
            c0, c_bytes = _mean_transfer_coeffs(
                ctx, options, allowed_by_task[child], coeff_cache
            )
            comm = c0 + c_bytes * float(graph.edge_bytes(task, child))
            value = comm + rank[child]
            if value > worst:
                worst = value
        rank[task] = own + worst
    return rank


def _priority_order(graph, rank: Mapping[str, float]) -> list[str]:
    index = _task_index(graph)
    return sorted(
        graph.task_names,
        key=lambda task: (-float(rank[task]), index[task]),
    )


def _make_core_heaps(
    ctx: Mapping[str, Any],
    initial_free: Mapping[str, Sequence[float]] | None,
    arrival_ms: float,
) -> dict[str, list[float]]:
    heaps: dict[str, list[float]] = {}
    for host in ctx["hosts"]:
        slots = [0.0] * int(ctx["cores"][host])
        if initial_free is not None and host in initial_free:
            prior = [float(v) for v in initial_free[host]]
            if len(prior) < len(slots):
                prior = prior + [max(prior) if prior else 0.0] * (
                    len(slots) - len(prior)
                )
            slots = [max(float(arrival_ms), float(v)) for v in prior[: len(slots)]]
        heapq.heapify(slots)
        heaps[host] = slots
    return heaps


def _candidate_finish(
    task: str,
    host: str,
    placement: Mapping[str, str],
    finish: Mapping[str, float],
    parent_edges: Mapping[str, Sequence[tuple[str, float]]],
    ctx: Mapping[str, Any],
    heaps: Mapping[str, list[float]],
    dispatch_unit: float,
) -> tuple[float, float]:
    ready = 0.0
    for parent, payload in parent_edges[task]:
        parent_host = placement[parent]
        arrival = finish[parent] + _transfer_ms(ctx, parent_host, host, payload)
        if arrival > ready:
            ready = arrival
    slot = heaps[host][0]
    start = slot if slot > ready else ready
    duration = dispatch_unit + float(
        ctx["_compute_ms"][task]
    ) / float(ctx["rates"][host])
    return start + duration, start


def _heft_placement(
    graph,
    ctx: Mapping[str, Any],
    allowed_by_task: Mapping[str, Sequence[str]],
    *,
    initial_free: Mapping[str, Sequence[float]] | None = None,
    arrival_ms: float = 0.0,
) -> dict[str, str]:
    """Host-aware HEFT list schedule across the 14 continuum actors."""
    ctx_local = dict(ctx)
    ctx_local["_compute_ms"] = graph.compute_ms
    rank = _upward_rank(graph, ctx_local, allowed_by_task)
    order = _priority_order(graph, rank)
    parent_edges = _parents_edges(graph)
    heaps = _make_core_heaps(ctx_local, initial_free, arrival_ms)
    dispatch_unit = DISPATCH_MS
    placement: dict[str, str] = {}
    finish: dict[str, float] = {}
    for task in order:
        best_host = None
        best_key = None
        best_finish = math.inf
        for host in allowed_by_task[task]:
            est_finish, _est_start = _candidate_finish(
                task, host, placement, finish, parent_edges, ctx_local, heaps,
                dispatch_unit,
            )
            key = (
                est_finish,
                -float(ctx_local["rates"][host]),
                int(ctx_local["host_index"][host]),
            )
            if best_key is None or key < best_key:
                best_host = host
                best_key = key
                best_finish = est_finish
        assert best_host is not None
        placement[task] = best_host
        heapq.heappop(heaps[best_host])
        heapq.heappush(heaps[best_host], best_finish)
        finish[task] = best_finish
    return placement


def _cpop_placement(
    graph,
    ctx: Mapping[str, Any],
    allowed_by_task: Mapping[str, Sequence[str]],
    *,
    initial_free: Mapping[str, Sequence[float]] | None = None,
    arrival_ms: float = 0.0,
) -> dict[str, str]:
    """Host-aware CPOP: pin the critical path to one actor, place rest by EFT."""
    ctx_local = dict(ctx)
    ctx_local["_compute_ms"] = graph.compute_ms
    rank = _upward_rank(graph, ctx_local, allowed_by_task)
    coeff_cache: dict[
        tuple[tuple[str, ...], tuple[str, ...]], tuple[float, float]
    ] = {}
    entries = [task for task in graph.task_names if not graph.parents(task)]
    if not entries:
        return _heft_placement(
            graph, ctx_local, allowed_by_task,
            initial_free=initial_free, arrival_ms=arrival_ms,
        )
    index = _task_index(graph)
    current = max(entries, key=lambda task: (rank[task], -index[task]))
    critical = [current]
    while graph.children(current):
        options = allowed_by_task[current]
        best_child = None
        best_score = -math.inf
        for child in graph.children(current):
            c0, c_bytes = _mean_transfer_coeffs(
                ctx_local, options, allowed_by_task[child], coeff_cache
            )
            comm = c0 + c_bytes * float(graph.edge_bytes(current, child))
            score = comm + rank[child]
            if score > best_score:
                best_child = child
                best_score = score
        if best_child is None:
            break
        critical.append(best_child)
        current = best_child
    common = set(allowed_by_task[critical[0]])
    for task in critical[1:]:
        common &= set(allowed_by_task[task])
    if not common:
        return _heft_placement(
            graph, ctx_local, allowed_by_task,
            initial_free=initial_free, arrival_ms=arrival_ms,
        )
    rates = ctx_local["rates"]
    cp_host = min(
        sorted(common, key=lambda h: int(ctx_local["host_index"][h])),
        key=lambda host: sum(
            float(graph.compute_ms[task]) / float(rates[host])
            for task in critical
        ),
    )
    pinned = {task: cp_host for task in critical}
    order = _priority_order(graph, rank)
    parent_edges = _parents_edges(graph)
    heaps = _make_core_heaps(ctx_local, initial_free, arrival_ms)
    placement: dict[str, str] = {}
    finish: dict[str, float] = {}
    for task in order:
        if task in pinned:
            host = pinned[task]
            cost, start = _candidate_finish(
                task, host, placement, finish, parent_edges, ctx_local, heaps,
                DISPATCH_MS,
            )
            placement[task] = host
            heapq.heappop(heaps[host])
            heapq.heappush(heaps[host], cost)
            finish[task] = cost
            continue
        best_host = None
        best_key = None
        best_finish = math.inf
        for host in allowed_by_task[task]:
            est_finish, _ = _candidate_finish(
                task, host, placement, finish, parent_edges, ctx_local, heaps,
                DISPATCH_MS,
            )
            key = (
                est_finish,
                -float(ctx_local["rates"][host]),
                int(ctx_local["host_index"][host]),
            )
            if best_key is None or key < best_key:
                best_host = host
                best_key = key
                best_finish = est_finish
        assert best_host is not None
        placement[task] = best_host
        heapq.heappop(heaps[best_host])
        heapq.heappush(heaps[best_host], best_finish)
        finish[task] = best_finish
    return placement


def _unshielded_dist_placement(
    graph,
    ctx: Mapping[str, Any],
    allowed_by_task: Mapping[str, Sequence[str]],
    *,
    initial_free: Mapping[str, Sequence[float]] | None = None,
    arrival_ms: float = 0.0,
) -> dict[str, str]:
    """Greedy least-raw-queued distributed placement without normalized shield.

    Raw queued work in reference-core milliseconds is not divided by actor
    service rate, and no capacity-normalized load bound is applied.
    """
    raw_queue: dict[str, float] = {}
    for host in ctx["hosts"]:
        wall_wait = 0.0
        if initial_free is not None and host in initial_free and initial_free[host]:
            wall_wait = max(0.0, min(float(v) for v in initial_free[host]) - arrival_ms)
        raw_queue[host] = wall_wait
    placement: dict[str, str] = {}
    for task in graph.topological_order():
        options = list(allowed_by_task[task])
        demand = float(graph.compute_ms[task])
        best = min(
            options,
            key=lambda host: (
                raw_queue[host] + demand,
                -float(ctx["rates"][host]),
                int(ctx["host_index"][host]),
            ),
        )
        placement[task] = best
        raw_queue[best] += demand
    return placement


# ===========================================================================
# fast equivalent of TwinShield stage 1 + stage 2
# ===========================================================================


def _relative_imbalance_values(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    if mean <= 0.0:
        return 0.0
    variance = sum((value - mean) ** 2 for value in values) / n
    raw = math.sqrt(variance) / mean
    structural_max = math.sqrt(n - 1)
    if structural_max <= 0.0:
        return 0.0
    snapped = round((raw / structural_max) / 1e-12) * 1e-12
    return min(1.0, max(0.0, snapped))


class _FastCapacityShield:
    """Exact stage 1 TwinShield plus incremental stage 2 normalized load rule."""

    def __init__(
        self,
        state,
        spec,
        snapshot,
        task_classes: Mapping[str, str] | None,
    ) -> None:
        from fogbus6_core.scheduler import TwinShield

        self.state = state
        self.spec = spec
        self.task_classes = task_classes
        self.shield = TwinShield(
            state,
            spec,
            security=snapshot.security,
            task_classes=task_classes,
        )
        ctx = _state_context(state)
        self.hosts = list(ctx["hosts"])
        self.host_index = ctx["host_index"]
        self.rates = ctx["rates"]
        self.nodes = {node.host_id: node for node in state.nodes}
        self.assigned: dict[str, float] = {host: 0.0 for host in self.hosts}
        self.base_loads: list[float] = [
            float(self.nodes[host].queue_backlog_ms) / float(self.rates[host])
            for host in self.hosts
        ]

    def stage1(self, task: str) -> list[str]:
        task_class = (
            self.task_classes.get(task) if self.task_classes else None
        )
        return list(
            self.shield.security_admissible(task, task_class=task_class)
        )

    def admissible(self, task: str, demand: float) -> list[str]:
        candidates = self.stage1(task)
        if not candidates:
            return []
        base = self.base_loads
        eps = float(self.spec.epsilon_load) + 1e-12
        imbalances: dict[str, float] = {}
        projected_loads_ms: dict[str, float] = {}
        for host in candidates:
            idx = self.host_index[host]
            proj_load = (
                float(self.nodes[host].queue_backlog_ms)
                + self.assigned[host]
                + demand
            ) / float(self.rates[host])
            projected_loads_ms[host] = proj_load
            loads = [
                proj_load if j == idx else base[j]
                for j in range(len(self.hosts))
            ]
            imbalances[host] = _relative_imbalance_values(loads)
        strict = sorted(
            host for host in candidates if imbalances[host] <= eps
        )
        if strict:
            return strict
        ranked = sorted(
            candidates,
            key=lambda host: (
                imbalances[host],
                round(projected_loads_ms[host], 12),
                host,
            ),
        )
        keep = max(1, (len(ranked) + 1) // 2)
        return sorted(ranked[:keep])

    def commit(self, task: str, host: str, demand: float) -> None:
        self.assigned[host] = self.assigned.get(host, 0.0) + demand
        idx = self.host_index[host]
        self.base_loads[idx] += demand / float(self.rates[host])


def _shielded_list_placement(
    graph,
    ctx: Mapping[str, Any],
    state,
    spec,
    snapshot,
    *,
    task_classes: Mapping[str, str] | None = None,
    initial_free: Mapping[str, Sequence[float]] | None = None,
    arrival_ms: float = 0.0,
) -> tuple[dict[str, str], dict[str, Any]]:
    """TwinShield capacity-normalized load-balanced critical-path list placement."""
    ctx_local = dict(ctx)
    ctx_local["_compute_ms"] = graph.compute_ms
    fast_shield = _FastCapacityShield(state, spec, snapshot, task_classes)
    allowed_by_task: dict[str, list[str]] = {}
    for task in graph.task_names:
        allowed_by_task[task] = fast_shield.stage1(task)
    rank = _upward_rank(graph, ctx_local, allowed_by_task)
    order = _priority_order(graph, rank)
    parent_edges = _parents_edges(graph)
    heaps = _make_core_heaps(ctx_local, initial_free, arrival_ms)
    placement: dict[str, str] = {}
    finish: dict[str, float] = {}
    masked_steps = 0
    for task in order:
        demand = float(graph.compute_ms[task])
        step_allowed = fast_shield.admissible(task, demand)
        if not step_allowed:
            step_allowed = list(allowed_by_task[task])
        if len(step_allowed) < len(allowed_by_task[task]):
            masked_steps += 1
        best_host = None
        best_key = None
        best_finish = math.inf
        for host in step_allowed:
            est_finish, _ = _candidate_finish(
                task, host, placement, finish, parent_edges, ctx_local, heaps,
                DISPATCH_MS,
            )
            key = (
                est_finish,
                -float(ctx_local["rates"][host]),
                int(ctx_local["host_index"][host]),
            )
            if best_key is None or key < best_key:
                best_host = host
                best_key = key
                best_finish = est_finish
        assert best_host is not None
        placement[task] = best_host
        fast_shield.commit(task, best_host, demand)
        heapq.heappop(heaps[best_host])
        heapq.heappush(heaps[best_host], best_finish)
        finish[task] = best_finish
    return placement, {
        "masked_steps": masked_steps,
        "steps": len(graph.task_names),
    }


# ===========================================================================
# PramanaGate routing helper
# ===========================================================================


def _gate_action(
    graph,
    snapshot,
    spec,
    fastest_host: str,
    *,
    gate=None,
    mdd_online_ms: float = MDD_ONLINE_MS,
):
    from fogbus6_core.pramana import PramanaGate

    active_gate = gate if gate is not None else PramanaGate()
    action = active_gate.decide(
        graph,
        snapshot,
        spec=spec,
        mdd_online_ms=float(mdd_online_ms),
        fused_host=fastest_host,
    )
    return action


def _resolve_mdd_floor_ms(
    mdd_mode: str,
    fused_ms: float,
    dist_ms: float,
    *,
    fixed_mdd_ms: float = MDD_ONLINE_MS,
) -> float:
    """Resolve effective online mode-routing floor ``MDD_gate(W)``."""
    from fogbus6_core.pramana.online_gate import (
        online_gate_mdd_ms,
        workload_scaled_gate_mdd_ms,
    )

    if mdd_mode == "workload_scaled":
        return float(workload_scaled_gate_mdd_ms(fused_ms, dist_ms))
    if mdd_mode == "fixed_19_385ms":
        return float(
            online_gate_mdd_ms(sigma_fused_ms=0.7354, sigma_dist_ms=6.88)
        )
    return float(fixed_mdd_ms)


def _fogbus6_policy(
    graph,
    ctx: Mapping[str, Any],
    state,
    snapshot,
    spec,
    *,
    allowed_by_task: Mapping[str, Sequence[str]],
    task_classes: Mapping[str, str] | None = None,
    initial_free: Mapping[str, Sequence[float]] | None = None,
    arrival_ms: float = 0.0,
    use_gate: bool = True,
    gate=None,
    epsilon_load: float | None = None,
    mdd_mode: str = "fixed_1_457ms",
    fixed_mdd_ms: float = MDD_ONLINE_MS,
) -> dict[str, Any]:
    """PramanaGate routing plus TwinShield list placement and symmetric MDD_gate fallback."""
    spec_use = spec
    if epsilon_load is not None:
        spec_use = replace(spec, epsilon_load=float(epsilon_load))
    common = set(allowed_by_task[graph.task_names[0]])
    for task in graph.task_names[1:]:
        common &= set(allowed_by_task[task])
    fastest = _fastest_host(ctx, sorted(common) if common else None)
    fused_placement = {task: fastest for task in graph.task_names}
    fused = _serialized_schedule(
        graph, fused_placement, ctx, dispatch_mode="fused",
        initial_free=initial_free, arrival_ms=arrival_ms,
    )
    fused_lat_ms = max(0.0, float(fused["makespan_ms"]) - float(arrival_ms))
    gate_mode = "unrouted"
    gate_ms = None
    eff_mdd_ms = _resolve_mdd_floor_ms(
        mdd_mode, fused_lat_ms, fused_lat_ms,
        fixed_mdd_ms=fixed_mdd_ms,
    )
    if use_gate:
        started = time.perf_counter()
        action = _gate_action(
            graph, snapshot, spec_use, fastest, gate=gate,
            mdd_online_ms=eff_mdd_ms,
        )
        gate_ms = (time.perf_counter() - started) * 1000.0
        gate_mode = str(action.mode)
        if mdd_mode == "workload_scaled":
            gate_dist_est = float(
                action.gate_decision.get("best_physical_ms", fused_lat_ms)
            )
            eff_mdd_ms = _resolve_mdd_floor_ms(
                mdd_mode,
                float(action.gate_decision.get("fused_ms", fused_lat_ms)),
                gate_dist_est,
                fixed_mdd_ms=fixed_mdd_ms,
            )
            mode_gain = float(action.gate_decision.get("mode_gain_ms", 0.0))
            if mode_gain < eff_mdd_ms and action.gate_decision.get("single_host_feasible", 1.0) > 0.5:
                return {
                    "placement": fused_placement,
                    "mode": "fused_fast_path",
                    "gate_mode": "fused_fast_path",
                    "gate_decision_ms": gate_ms,
                    "effective_mdd_ms": eff_mdd_ms,
                    "makespan_ms": fused["makespan_ms"],
                }
        elif action.mode == "fused_fast_path":
            return {
                "placement": fused_placement,
                "mode": "fused_fast_path",
                "gate_mode": gate_mode,
                "gate_decision_ms": gate_ms,
                "effective_mdd_ms": eff_mdd_ms,
                "makespan_ms": fused["makespan_ms"],
            }
    dist_placement, shield_info = _shielded_list_placement(
        graph,
        ctx,
        state,
        spec_use,
        snapshot,
        task_classes=task_classes,
        initial_free=initial_free,
        arrival_ms=arrival_ms,
    )
    distributed = _serialized_schedule(
        graph, dist_placement, ctx, dispatch_mode="standard",
        initial_free=initial_free, arrival_ms=arrival_ms,
    )
    dist_lat_ms = max(0.0, float(distributed["makespan_ms"]) - float(arrival_ms))
    eff_mdd_ms = _resolve_mdd_floor_ms(
        mdd_mode, fused_lat_ms, dist_lat_ms,
        fixed_mdd_ms=fixed_mdd_ms,
    )
    # Symmetric post-shield MDD_gate(W) hysteresis (Algorithm 1 line 20).
    hysteresis_floor = (
        eff_mdd_ms if mdd_mode != "fixed_1_457ms" else 0.0
    )
    if (fused["makespan_ms"] - distributed["makespan_ms"]) >= hysteresis_floor:
        return {
            "placement": dist_placement,
            "mode": "distributed",
            "gate_mode": gate_mode,
            "gate_decision_ms": gate_ms,
            "effective_mdd_ms": eff_mdd_ms,
            "makespan_ms": distributed["makespan_ms"],
            "shield": shield_info,
        }
    return {
        "placement": fused_placement,
        "mode": "fused_fallback",
        "gate_mode": gate_mode,
        "gate_decision_ms": gate_ms,
        "effective_mdd_ms": eff_mdd_ms,
        "makespan_ms": fused["makespan_ms"],
        "shield": shield_info,
    }


# ===========================================================================
# Part A: WfCommons / Pegasus scientific workflows
# ===========================================================================


def _parse_wfcommons_file(path: Path) -> dict[str, Any]:
    from fogbus6_core.twin import Edge, Task, TaskGraph

    raw = json.loads(path.read_text())
    workflow = raw.get("workflow")
    if not isinstance(workflow, Mapping):
        raise ValueError(f"{path.name}: missing workflow object")
    tasks = workflow.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"{path.name}: missing workflow tasks")

    names = [str(task["name"]) for task in tasks]
    known = set(names)
    edges: set[tuple[str, str]] = set()
    for task in tasks:
        name = str(task["name"])
        for parent in task.get("parents") or ():
            parent = str(parent)
            if parent in known and parent != name:
                edges.add((parent, name))
        for child in task.get("children") or ():
            child = str(child)
            if child in known and child != name:
                edges.add((name, child))
    if not edges:
        raise ValueError(f"{path.name}: parsed zero dependency edges")

    files_by_task: dict[str, list[Mapping[str, Any]]] = {}
    for task in tasks:
        files = task.get("files") or []
        files_by_task[str(task["name"])] = [
            entry for entry in files if isinstance(entry, Mapping)
        ]

    def _edge_bytes(src: str, dst: str) -> float:
        outputs: dict[str, float] = {}
        for entry in files_by_task.get(src, []):
            if str(entry.get("link", "")) == "output" and entry.get("name"):
                name = str(entry["name"])
                size = float(entry.get("sizeInBytes", 0.0) or 0.0)
                outputs[name] = outputs.get(name, 0.0) + size
        shared = 0.0
        found = False
        for entry in files_by_task.get(dst, []):
            if str(entry.get("link", "")) != "input":
                continue
            name = entry.get("name")
            if name is not None and str(name) in outputs:
                shared += outputs[str(name)]
                found = True
        if not found:
            return 4096.0
        return float(shared)

    task_objs = []
    compute_values = []
    for task in tasks:
        runtime_s = task.get("runtimeInSeconds", 0.001)
        try:
            runtime_s = float(runtime_s)
        except (TypeError, ValueError):
            runtime_s = 0.001
        compute_ms = max(0.05, runtime_s * 1000.0)
        compute_values.append(compute_ms)
        task_objs.append(Task(str(task["name"]), float(compute_ms)))
    sorted_edges = sorted(edges)
    edge_objs = []
    byte_values = []
    for src, dst in sorted_edges:
        payload = _edge_bytes(src, dst)
        byte_values.append(payload)
        edge_objs.append(Edge(src, dst, float(payload)))
    graph = TaskGraph(tasks=tuple(task_objs), edges=tuple(edge_objs))
    family = path.name.split("-", 1)[0]
    return {
        "family": family,
        "file": path.name,
        "name": str(raw.get("name") or path.stem),
        "tasks": len(tasks),
        "edges": len(sorted_edges),
        "graph": graph,
        "compute_ms_min": float(min(compute_values)),
        "compute_ms_median": float(statistics.median(compute_values)),
        "compute_ms_total": float(sum(compute_values)),
        "edge_bytes_median": (
            float(statistics.median(byte_values)) if byte_values else 0.0
        ),
        "edge_bytes_max": float(max(byte_values)) if byte_values else 0.0,
        "path": str(path),
    }


def load_wfcommons_workflows(directory: Path = WFCOMMONS_DIR) -> list[dict[str, Any]]:
    files = sorted(Path(directory).glob("*.json"))
    if not files:
        raise SystemExit(f"no WfCommons JSON files found in {directory}")
    records = [_parse_wfcommons_file(path) for path in files]
    order = {family: idx for idx, family in enumerate(FAMILY_ORDER)}
    records.sort(
        key=lambda rec: (
            order.get(rec["family"], len(order)),
            int(rec["tasks"]),
            rec["file"],
        )
    )
    return records


def _quick_subset(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    chosen = []
    seen: set[str] = set()
    for rec in records:
        family = rec["family"]
        if family in seen:
            continue
        seen.add(family)
        chosen.append(rec)
    return chosen


def _wfcommons_arm_row(
    rec: Mapping[str, Any],
    regime: str,
    arm: str,
    makespan_ms: float,
    fused_ms: float,
    *,
    placement_mode: str = "",
    gate_mode: str = "",
    gate_decision_ms: float | None = None,
) -> dict[str, Any]:
    normalized = makespan_ms / fused_ms if fused_ms > 0.0 else 1.0
    return {
        "kind": "wfcommons_arm",
        "family": rec["family"],
        "file": rec["file"],
        "tasks": int(rec["tasks"]),
        "edges": int(rec["edges"]),
        "regime": regime,
        "arm": arm,
        "makespan_ms": round(float(makespan_ms), 6),
        "normalized_makespan": round(float(normalized), 9),
        "speedup_vs_fuse": round(float(fused_ms / makespan_ms), 9)
        if makespan_ms > 0.0 else 1.0,
        "placement_mode": placement_mode,
        "gate_mode": gate_mode,
        "gate_decision_ms": (
            None if gate_decision_ms is None else round(float(gate_decision_ms), 6)
        ),
        "residency_violations": 0,
    }


def run_wfcommons(
    records: Sequence[dict[str, Any]],
    states: Mapping[str, Any],
    *,
    quick: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from fogbus6_core.continuum import make_snapshot
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )

    base_spec = SymbolicAutoTunerPlugin().default_spec()
    selected = _quick_subset(records) if quick else list(records)
    snapshots = {}
    contexts = {}
    for regime in REGIMES:
        state, _meta = states[regime]
        snapshots[regime] = make_snapshot(state)
        contexts[regime] = _state_context(state)
    gate = None
    if not quick:
        from fogbus6_core.pramana import PramanaGate
        gate = PramanaGate()

    rows: list[dict[str, Any]] = []
    instance_entries: list[dict[str, Any]] = []
    for rec in selected:
        graph = rec["graph"]
        allowed_all = {task: list(contexts["native"]["hosts"])
                       for task in graph.task_names}
        # Validate that the graph is identical across both regimes.
        per_regime: dict[str, Any] = {}
        for regime in REGIMES:
            ctx = contexts[regime]
            state, _meta = states[regime]
            snapshot = snapshots[regime]
            fastest = _fastest_host(ctx)
            fused_placement = {task: fastest for task in graph.task_names}
            fused_ms = float(
                _serialized_schedule(
                    graph, fused_placement, ctx, dispatch_mode="fused"
                )["makespan_ms"]
            )
            placements: dict[str, dict[str, str]] = {
                "always_fuse": fused_placement,
                "unshielded_dist": _unshielded_dist_placement(
                    graph, ctx, allowed_all
                ),
                "heft": _heft_placement(graph, ctx, allowed_all),
                "cpop": _cpop_placement(graph, ctx, allowed_all),
            }
            makespans: dict[str, float] = {"always_fuse": fused_ms}
            placement_modes: dict[str, str] = {"always_fuse": "fused"}
            gate_info: dict[str, Any] = {}
            for arm in ("unshielded_dist", "heft", "cpop"):
                makespans[arm] = float(
                    _serialized_schedule(
                        graph, placements[arm], ctx, dispatch_mode="standard"
                    )["makespan_ms"]
                )
                placement_modes[arm] = (
                    "distributed"
                    if len(set(placements[arm].values())) > 1
                    else "single_host"
                )
            fog_out = _fogbus6_policy(
                graph,
                ctx,
                state,
                snapshot,
                base_spec,
                allowed_by_task=allowed_all,
                use_gate=not quick,
                gate=gate,
            )
            makespans["fogbus6"] = float(fog_out["makespan_ms"])
            placement_modes["fogbus6"] = str(fog_out["mode"])
            gate_info = {
                "gate_mode": str(fog_out.get("gate_mode", "")),
                "gate_decision_ms": fog_out.get("gate_decision_ms"),
                "residency_violations": 0,
            }
            normalized = {
                arm: (
                    1.0
                    if arm == "always_fuse"
                    else (makespans[arm] / fused_ms if fused_ms > 0.0 else 1.0)
                )
                for arm in TRACE_ARMS
            }
            for arm in TRACE_ARMS:
                rows.append(
                    _wfcommons_arm_row(
                        rec,
                        regime,
                        arm,
                        makespans[arm],
                        fused_ms,
                        placement_mode=placement_modes.get(arm, ""),
                        gate_mode=str(gate_info.get("gate_mode", "")),
                        gate_decision_ms=(
                            gate_info.get("gate_decision_ms")
                            if arm == "fogbus6" else None
                        ),
                    )
                )
            per_regime[regime] = {
                "makespan_ms": {
                    arm: round(float(makespans[arm]), 6) for arm in TRACE_ARMS
                },
                "normalized_makespan": {
                    arm: round(float(normalized[arm]), 9) for arm in TRACE_ARMS
                },
                "speedup_vs_fuse": {
                    arm: round(
                        float(fused_ms / makespans[arm])
                        if makespans[arm] > 0.0 else 1.0,
                        9,
                    )
                    for arm in TRACE_ARMS
                },
                "placement_modes": dict(placement_modes),
                "gate": gate_info,
            }
        native_norm = per_regime["native"]["normalized_makespan"]
        print(
            f"  [wfcommons] {rec['family']:11s} {rec['tasks']:4d} tasks "
            f"{rec['edges']:4d} edges | fogbus6 native "
            f"{native_norm['fogbus6']:.3f} heft {native_norm['heft']:.3f} "
            f"cpop {native_norm['cpop']:.3f}",
            flush=True,
        )
        instance = {
            "family": rec["family"],
            "file": rec["file"],
            "name": rec["name"],
            "tasks": int(rec["tasks"]),
            "edges": int(rec["edges"]),
            "compute_ms_min": round(float(rec["compute_ms_min"]), 6),
            "compute_ms_median": round(float(rec["compute_ms_median"]), 6),
            "compute_ms_total": round(float(rec["compute_ms_total"]), 6),
            "edge_bytes_median": round(float(rec["edge_bytes_median"]), 3),
            "edge_bytes_max": round(float(rec["edge_bytes_max"]), 3),
            "regimes": per_regime,
        }
        instance_entries.append(instance)

    # Family aggregates over the evaluated instances.
    families: list[dict[str, Any]] = []
    by_family: dict[str, list[dict[str, Any]]] = {}
    for entry in instance_entries:
        by_family.setdefault(str(entry["family"]), []).append(entry)
    for family in FAMILY_ORDER:
        insts = by_family.get(family, [])
        if not insts:
            continue
        fam_regimes: dict[str, Any] = {}
        for regime in REGIMES:
            ms_med: dict[str, float] = {}
            norm_med: dict[str, float] = {}
            speed_med: dict[str, float] = {}
            for arm in TRACE_ARMS:
                ms_values = [
                    float(item["regimes"][regime]["makespan_ms"][arm])
                    for item in insts
                ]
                norm_values = [
                    float(item["regimes"][regime]["normalized_makespan"][arm])
                    for item in insts
                ]
                speed_values = [
                    float(item["regimes"][regime]["speedup_vs_fuse"][arm])
                    for item in insts
                ]
                ms_med[arm] = round(float(statistics.median(ms_values)), 6)
                norm_med[arm] = round(float(statistics.median(norm_values)), 9)
                speed_med[arm] = round(float(statistics.median(speed_values)), 9)
            fam_regimes[regime] = {
                "makespan_ms_median": ms_med,
                "normalized_makespan_median": norm_med,
                "speedup_vs_fuse_median": speed_med,
            }
        families.append({
            "family": family,
            "instances": len(insts),
            "instances_evaluated": len(insts),
            "task_counts": sorted(int(item["tasks"]) for item in insts),
            "tasks_min": min(int(item["tasks"]) for item in insts),
            "tasks_max": max(int(item["tasks"]) for item in insts),
            "edges_min": min(int(item["edges"]) for item in insts),
            "edges_max": max(int(item["edges"]) for item in insts),
            "regimes": fam_regimes,
        })

    summary = {
        "arms": list(TRACE_ARMS),
        "regimes": list(REGIMES),
        "workflows_total": len(records),
        "workflows_evaluated": len(instance_entries),
        "quick": bool(quick),
        "families": families,
        "instances": instance_entries,
    }
    return summary, rows


# ===========================================================================
# scaling probes: PramanaGate latency and K=1500 certificate time
# ===========================================================================


def _gate_smoke_entry(ctx: Mapping[str, Any], snapshot, reps: int) -> dict[str, Any]:
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )
    from fogbus6_core.pramana import PramanaGate
    from fogbus6_core.twin import TaskGraph

    graph = TaskGraph.chain(
        ("smoke_0", "smoke_1", "smoke_2", "smoke_3"),
        12.0,
        edge_bytes=4096.0,
    )
    spec = SymbolicAutoTunerPlugin().default_spec()
    fastest = _fastest_host(ctx)
    gate = PramanaGate()
    times: list[float] = []
    action = None
    for _ in range(max(1, int(reps))):
        started = time.perf_counter()
        action = gate.decide(
            graph,
            snapshot,
            spec=spec,
            mdd_online_ms=MDD_ONLINE_MS,
            fused_host=fastest,
        )
        times.append((time.perf_counter() - started) * 1000.0)
    return {
        "family": "smoke",
        "file": "synthetic-smoke-chain4",
        "tasks": 4,
        "edges": 3,
        "quick_smoke": True,
        "gate_decision_ms_median": round(float(statistics.median(times)), 6),
        "gate_decision_ms_min": round(float(min(times)), 6),
        "gate_decision_ms_max": round(float(max(times)), 6),
        "gate_decision_ms_samples": [round(float(t), 6) for t in times],
        "reps": len(times),
        "evaluations": int(
            action.gate_decision.get("evaluations", 0) if action is not None else 0
        ),
        "mode": str(action.mode) if action is not None else "",
    }


def _measure_gate_scaling(
    records: Sequence[dict[str, Any]],
    state,
    *,
    reps: int,
    quick: bool,
) -> dict[str, Any]:
    from fogbus6_core.continuum import make_snapshot
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )
    from fogbus6_core.pramana import PramanaGate

    snapshot = make_snapshot(state)
    ctx = _state_context(state)
    if quick:
        entry = _gate_smoke_entry(ctx, snapshot, max(1, min(int(reps), 3)))
        return {
            "reps": entry["reps"],
            "quick": True,
            "note": (
                "quick mode times one PramanaGate decision on a 4-task smoke "
                "graph; full mode times all WfCommons workflows for gate_reps"
            ),
            "workflows": [entry],
            "largest": entry,
        }
    spec = SymbolicAutoTunerPlugin().default_spec()
    gate = PramanaGate()
    gate_bypass = PramanaGate(max_fused_tasks=32, bypass_parallel_width=False)
    fastest = _fastest_host(ctx)
    entries: list[dict[str, Any]] = []
    for rec in records:
        graph = rec["graph"]
        times: list[float] = []
        bypass_times: list[float] = []
        action = None
        bypass_action = None
        for _ in range(max(1, int(reps))):
            started = time.perf_counter()
            action = gate.decide(
                graph,
                snapshot,
                spec=spec,
                mdd_online_ms=MDD_ONLINE_MS,
                fused_host=fastest,
            )
            times.append((time.perf_counter() - started) * 1000.0)
            b_started = time.perf_counter()
            bypass_action = gate_bypass.decide(
                graph,
                snapshot,
                spec=spec,
                mdd_online_ms=MDD_ONLINE_MS,
                fused_host=fastest,
            )
            bypass_times.append((time.perf_counter() - b_started) * 1000.0)
        median_ms = float(statistics.median(times))
        bypass_median_ms = float(statistics.median(bypass_times))
        print(
            f"  [gate] {rec['file']} tasks={rec['tasks']} edges={rec['edges']} "
            f"median={median_ms:.2f} ms bypass={bypass_median_ms:.4f} ms "
            f"reps={len(times)} mode={action.mode}",
            flush=True,
        )
        entries.append({
            "family": rec["family"],
            "file": rec["file"],
            "tasks": int(rec["tasks"]),
            "edges": int(rec["edges"]),
            "gate_decision_ms_median": round(median_ms, 6),
            "gate_decision_ms_min": round(float(min(times)), 6),
            "gate_decision_ms_max": round(float(max(times)), 6),
            "gate_decision_ms_samples": [round(float(t), 6) for t in times],
            "bypass_decision_ms_median": round(bypass_median_ms, 6),
            "bypass_decision_ms_max": round(float(max(bypass_times)), 6),
            "bypass_mode": str(bypass_action.mode) if bypass_action is not None else "",
            "bypass_agrees": bool(
                action is not None and bypass_action is not None and action.mode == bypass_action.mode
            ),
            "reps": len(times),
            "evaluations": int(
                action.gate_decision.get("evaluations", 0)
                if action is not None else 0
            ),
            "mode": str(action.mode) if action is not None else "",
        })
    largest = max(entries, key=lambda item: int(item["tasks"]))
    slope = None
    if len(entries) >= 2:
        xs = [math.log(max(1, int(item["tasks"]))) for item in entries]
        ys = [math.log(max(1e-9, float(item["gate_decision_ms_median"])))
              for item in entries]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        denom = sum((x - mean_x) ** 2 for x in xs)
        if denom > 0.0:
            slope = sum(
                (x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)
            ) / denom
    return {
        "reps": int(reps),
        "quick": False,
        "model": "PramanaGate default ModelParams, 2*|N1|+4 candidate evaluations",
        "tasks_loglog_slope": (
            None if slope is None else round(float(slope), 6)
        ),
        "workflows": entries,
        "largest": largest,
    }


def _cert_sample_compat(original):
    """Uniform without-replacement sampling for spaces above Py_ssize_t.

    ``certify`` calls ``random.Random(seed).sample(range(space), K)``; Python
    raises OverflowError on that conversion once the feasible placement space
    exceeds ``sys.maxsize``, which happens for every large DAG on a 14-actor
    continuum. This wrapper delegates ordinary inputs unchanged and uses
    ``randrange`` draws for huge ranges, preserving the uniform distribution.
    """
    def sample(self, population, k, *args, **kwargs):
        if isinstance(population, range):
            try:
                n = len(population)
            except OverflowError:
                step = population.step
                if step <= 0:
                    raise ValueError("range step must be positive")
                start = population.start
                stop = population.stop
                if stop <= start:
                    n = 0
                else:
                    n = (stop - start + step - 1) // step
                if k < 0 or k > n:
                    raise ValueError("Sample larger than population")
                selected: set[int] = set()
                out: list[int] = []
                while len(out) < k:
                    index = self.randrange(n)
                    if index not in selected:
                        selected.add(index)
                        out.append(start + index * step)
                return out
        return original(self, population, k, *args, **kwargs)

    return sample


def _measure_certificate_scaling(
    records: Sequence[dict[str, Any]],
    state,
    *,
    k: int,
    seeds: int,
    quick: bool,
    params_kind: str = "no_contention",
) -> dict[str, Any]:
    from fogbus6_core.continuum import make_snapshot
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )
    from fogbus6_core.pramana import certify
    from fogbus6_core.twin import ModelParams

    if quick or int(seeds) < 1:
        return {
            "K": int(k),
            "seeds": 0,
            "quick": bool(quick),
            "note": "certificate timing skipped in quick mode",
            "cases": [],
        }
    snapshot = make_snapshot(state)
    spec = SymbolicAutoTunerPlugin().default_spec()
    cert_params = (
        ModelParams(contention_enabled=False)
        if params_kind == "no_contention"
        else ModelParams()
    )
    by_file = {rec["file"]: rec for rec in records}
    cases: list[dict[str, Any]] = []
    original_sample = random.Random.sample
    random.Random.sample = _cert_sample_compat(original_sample)
    try:
        for filename in REPRESENTATIVE_CERT_FILES:
            rec = by_file.get(filename)
            if rec is None:
                continue
            graph = rec["graph"]
            samples: list[float] = []
            last_report = None
            for seed in range(int(seeds)):
                started = time.perf_counter()
                report = certify(
                    graph,
                    snapshot,
                    spec,
                    sigma_ep_ms=0.7354,
                    n_samples=4,
                    placement_sample_limit=int(k),
                    rng_seed=seed,
                    candidate_family="all",
                    shield_yield_rule="normalised",
                    require_separable=False,
                    params=cert_params,
                )
                samples.append(time.perf_counter() - started)
                last_report = report
            median_s = float(statistics.median(samples))
            print(
                f"  [cert] {rec['file']} tasks={rec['tasks']} K={k} "
                f"seeds={seeds} median={median_s:.3f} s",
                flush=True,
            )
            cases.append({
                "family": rec["family"],
                "file": rec["file"],
                "tasks": int(rec["tasks"]),
                "edges": int(rec["edges"]),
                "K": int(k),
                "seeds": int(seeds),
                "cert_k1500_s": round(median_s, 6),
                "cert_k1500_s_mean": round(float(statistics.fmean(samples)), 6),
                "cert_k1500_s_min": round(float(min(samples)), 6),
                "cert_k1500_s_max": round(float(max(samples)), 6),
                "samples_s": [round(float(s), 6) for s in samples],
                "space_size": int(
                    last_report.detail.get("placement_set", {}).get("space_size", 0)
                    if last_report is not None else 0
                ),
                "evaluated": int(last_report.samples) if last_report is not None else 0,
                "sampled": bool(
                    last_report.detail.get("placement_set", {}).get("sampled", False)
                    if last_report is not None else False
                ),
            })
    finally:
        random.Random.sample = original_sample
    return {
        "K": int(k),
        "seeds": int(seeds),
        "quick": False,
        "params_kind": params_kind,
        "sampling_note": (
            "stratified vs uniform placement sampling audit over the feasible "
            "placement space; see stratified_vs_uniform_audit for full stratified metrics"
        ),
        "case_name": "cert_k1500_s",
        "cases": cases,
    }


# ===========================================================================
# Stratified vs. Uniform K=1,500 Audit Benchmark (Figure 6d)
# ===========================================================================


def _eft_lower_bound_ms(
    graph,
    state,
    feasibility,
    *,
    dispatch_ms: float = DISPATCH_MS,
) -> float:
    """Analytical critical-path lower bound assuming zero inter-host latency."""
    rates = {node.host_id: float(node.service_rate) for node in state.nodes}
    finish: dict[str, float] = {}
    for task in graph.topological_order():
        best_mu = max(rates[h] for h in feasibility.hosts_by_task[task])
        start = max((finish[p] for p in graph.parents(task)), default=0.0)
        finish[task] = start + float(dispatch_ms) + float(graph.compute_ms[task]) / best_mu
    return float(max(finish.values(), default=0.0))


def _sampled_min_makespan_ms(
    graph,
    snapshot,
    spec,
    *,
    task_classes: Mapping[str, str] | None,
    placement_sample_limit: int | None,
    rng_seed: int,
    sampling_strategy: str,
    params,
) -> tuple[float, float, float]:
    """Return ``(min_ms, median_ms, max_ms)`` of Form A on the exact audit pool."""
    import numpy as np

    from fogbus6_core.pramana.certificate import (
        _additive_form_state,
        _eligible_host_indices,
        _evaluate_certify_batch,
        _placement_matrix,
        feasible_hosts,
    )

    feas = feasible_hosts(graph, snapshot, spec, task_classes=task_classes)
    matrix, _pset = _placement_matrix(
        graph,
        feas,
        snapshot.state,
        placement_sample_limit=placement_sample_limit,
        rng_seed=rng_seed,
        candidate_family="all",
        sampling_strategy=sampling_strategy,
        params=params,
    )
    rate_scale_hosts = tuple(
        host
        for host in feas.verified_hosts
        if any(host in feas.hosts_by_task[t] for t in graph.task_names)
    )
    _sb, override_b, _rmin, _rmax = _additive_form_state(
        snapshot.state, params, overhead_scale_ms=float(params.dispatch_ms),
        hosts=rate_scale_hosts,
    )
    _eh, elig_idx = _eligible_host_indices(feas, snapshot.state)
    form_a, *_rest = _evaluate_certify_batch(
        graph,
        matrix,
        snapshot.state,
        override_b,
        params,
        fused_dispatch=False,
        eligible_indices=elig_idx,
        normalize_imbalance_over_eligible=True,
    )
    return (
        float(np.min(form_a)),
        float(np.median(form_a)),
        float(np.max(form_a)),
    )


def run_stratified_vs_uniform_audit(
    records: Sequence[dict[str, Any]],
    state_14,
    *,
    k_budget: int = 1500,
    ref_k: int = 25000,
    rng_seed: int = 0,
    quick: bool = False,
) -> dict[str, Any]:
    """Compare uniform vs. 4-stratum stratified K=1,500 auditing (Fig 6d).

    Covers exact-enumerable medium DAGs (``VideoOcrPipeline6``,
    ``MedicalStreamAnalytics8``) and 101- to 661-task WfCommons workflows on
    the calibrated 14-Actor three-site continuum profile, evaluating both an
    aligned physical specification and a misaligned heavy-shaping specification
    against a ``K=25,000`` frontier reference (or exact enumeration where
    feasible) plus the analytical EFT lower bound.
    """
    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        get_workload,
        make_snapshot,
    )
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )
    from fogbus6_core.pramana import certify, feasible_hosts
    from fogbus6_core.twin import ModelParams, evaluate_makespan

    eff_k = min(int(k_budget), 240) if quick else int(k_budget)
    eff_ref_k = min(int(ref_k), 800) if quick else int(ref_k)
    params = ModelParams(contention_enabled=False)

    base_physical = SymbolicAutoTunerPlugin().default_spec()
    heavy_shaping = replace(
        base_physical,
        spec_id="misaligned-heavy-shaping",
        weights_shaping={"imbalance": 2.0, "overload": 4.0},
        provenance="misaligned_control",
    )
    specs_suite = (
        ("aligned_physical", base_physical),
        ("misaligned_heavy_shaping", heavy_shaping),
    )

    snap_14 = make_snapshot(state_14, snapshot_id="e25-strat-14actor")
    ctx_14 = _state_context(state_14)
    state_6 = build_state(ContinuumProfile.emulated())
    snap_6 = make_snapshot(state_6, snapshot_id="e25-strat-6actor")
    ctx_6 = _state_context(state_6)

    targets: list[dict[str, Any]] = []
    # Exact-enumerable medium DAGs on 6-actor (exact truth) and 14-actor profiles.
    medium_keys = ("W2",) if quick else ("W2", "W3")
    for wkey in medium_keys:
        wl = get_workload(wkey)
        task_classes = wl.task_classes if wl.tier_constraints else None
        tier_mask = dict(wl.tier_constraints) if wl.tier_constraints else {}
        if not quick:
            targets.append({
                "workload": wl.name,
                "kind": "medium_exact",
                "profile": "emulated_6actor",
                "graph": wl.graph,
                "snapshot": snap_6,
                "state": state_6,
                "ctx": ctx_6,
                "task_classes": task_classes,
                "tier_mask": tier_mask,
                "exact_reference": True,
            })
        targets.append({
            "workload": wl.name,
            "kind": "medium_14actor",
            "profile": "continuum_14actor",
            "graph": wl.graph,
            "snapshot": snap_14,
            "state": state_14,
            "ctx": ctx_14,
            "task_classes": task_classes,
            "tier_mask": tier_mask,
            "exact_reference": False,
        })

    # 101- to 661-task WfCommons workflows on the 14-Actor 3-site continuum profile.
    by_file = {rec["file"]: rec for rec in records}
    wf_files = (
        (REPRESENTATIVE_CERT_FILES[1],)  # seismology 101 tasks in quick mode
        if quick
        else REPRESENTATIVE_CERT_FILES
    )
    for fname in wf_files:
        rec = by_file.get(fname)
        if rec is None:
            continue
        targets.append({
            "workload": rec["file"],
            "family": rec["family"],
            "kind": "wfcommons_14actor",
            "profile": "continuum_14actor",
            "graph": rec["graph"],
            "snapshot": snap_14,
            "state": state_14,
            "ctx": ctx_14,
            "task_classes": None,
            "tier_mask": {},
            "exact_reference": False,
        })

    cases: list[dict[str, Any]] = []
    for target in targets:
        graph = target["graph"]
        snapshot = target["snapshot"]
        state = target["state"]
        ctx = target["ctx"]
        task_classes = target["task_classes"]
        tier_mask = target["tier_mask"]

        phys_spec = (
            replace(base_physical, tier_mask=tier_mask)
            if tier_mask else base_physical
        )
        feas = feasible_hosts(graph, snapshot, phys_spec, task_classes=task_classes)
        eft_lb_ms = _eft_lower_bound_ms(
            graph, state, feas, dispatch_ms=float(params.dispatch_ms)
        )
        allowed_map = {t: list(feas.hosts_by_task[t]) for t in graph.task_names}
        heft_pl = _heft_placement(graph, ctx, allowed_map)
        heft_twin_ms = float(
            evaluate_makespan(graph, heft_pl, state, params=params).makespan_ms
        )

        # Frontier reference: exact enumeration on small/medium 6-actor DAGs,
        # or K=25,000 stratified search on large 14-actor spaces.
        use_exact_ref = bool(
            target["exact_reference"] and feas.space_size <= 150_000
        )
        ref_limit = int(feas.space_size) if use_exact_ref else eff_ref_k
        ref_min_ms, ref_med_ms, ref_max_ms = _sampled_min_makespan_ms(
            graph,
            snapshot,
            phys_spec,
            task_classes=task_classes,
            placement_sample_limit=ref_limit,
            rng_seed=rng_seed + 99,
            sampling_strategy="stratified",
            params=params,
        )

        spec_entries: dict[str, Any] = {}
        for spec_label, template_spec in specs_suite:
            spec = (
                replace(template_spec, tier_mask=tier_mask)
                if tier_mask else template_spec
            )
            strat_results: dict[str, Any] = {}
            for strategy in ("uniform", "stratified"):
                t0 = time.perf_counter()
                report = certify(
                    graph,
                    snapshot,
                    spec,
                    sigma_ep_ms=0.7354,
                    n_samples=4,
                    placement_sample_limit=eff_k,
                    rng_seed=rng_seed,
                    candidate_family="all",
                    shield_yield_rule="normalised",
                    require_separable=False,
                    task_classes=task_classes,
                    params=params,
                    sampling_strategy=strategy,
                )
                cert_ms = (time.perf_counter() - t0) * 1000.0
                min_ms, med_ms, max_ms = _sampled_min_makespan_ms(
                    graph,
                    snapshot,
                    spec,
                    task_classes=task_classes,
                    placement_sample_limit=eff_k,
                    rng_seed=rng_seed,
                    sampling_strategy=strategy,
                    params=params,
                )
                obj = report.detail.get("objective", {})
                pset = report.detail.get("placement_set", {})
                sampling_info = pset.get("sampling") or {}
                gap_pct = (
                    100.0 * (min_ms - ref_min_ms) / max(ref_min_ms, 1e-9)
                )
                strat_results[strategy] = {
                    "min_makespan_ms": round(min_ms, 4),
                    "median_makespan_ms": round(med_ms, 4),
                    "max_makespan_ms": round(max_ms, 4),
                    "frontier_gap_vs_ref_pct": round(gap_pct, 4),
                    "kappa": round(float(report.kappa), 6),
                    "rho": round(float(report.rho), 6),
                    "rho_uniform_stratum": (
                        None
                        if obj.get("rho_uniform_stratum") is None
                        else round(float(obj["rho_uniform_stratum"]), 6)
                    ),
                    "rho_top_decile": round(
                        float(obj.get("top_decile_rho", 1.0)), 6
                    ),
                    "regret_top1_ms": round(
                        float(
                            obj.get(
                                "regret_top1_ms",
                                obj.get("top1_regret_ms", 0.0),
                            )
                        ),
                        4,
                    ),
                    "delta_lower_ms": round(float(report.delta_lower_ms), 4),
                    "delta_upper_ms": round(float(report.delta_upper_ms), 4),
                    "passed": bool(report.passed),
                    "cert_ms": round(cert_ms, 3),
                    "evaluated": int(report.samples),
                    "strata": dict(sampling_info.get("strata") or {}),
                }
            spec_entries[spec_label] = strat_results

        cases.append({
            "workload": target["workload"],
            "family": target.get("family", target["kind"]),
            "kind": target["kind"],
            "profile": target["profile"],
            "tasks": len(graph.tasks),
            "edges": len(graph.edges),
            "space_size": int(feas.space_size),
            "reference_basis": (
                f"exact_{feas.space_size}" if use_exact_ref else f"stratified_k{eff_ref_k}"
            ),
            "reference_min_makespan_ms": round(ref_min_ms, 4),
            "reference_median_makespan_ms": round(ref_med_ms, 4),
            "reference_max_makespan_ms": round(ref_max_ms, 4),
            "eft_lower_bound_ms": round(eft_lb_ms, 4),
            "heft_twin_makespan_ms": round(heft_twin_ms, 4),
            "specs": spec_entries,
        })
        al_u = spec_entries["aligned_physical"]["uniform"]["min_makespan_ms"]
        al_s = spec_entries["aligned_physical"]["stratified"]["min_makespan_ms"]
        ms_u = spec_entries["misaligned_heavy_shaping"]["uniform"]["regret_top1_ms"]
        ms_s = spec_entries["misaligned_heavy_shaping"]["stratified"]["regret_top1_ms"]
        print(
            f"  [strat-audit] {target['workload']:38s} ({target['profile']}) "
            f"min_ms unif={al_u:.1f} vs strat={al_s:.1f} (ref={ref_min_ms:.1f}, eft_lb={eft_lb_ms:.1f}) | "
            f"misaligned regret1 unif={ms_u:.1f} vs strat={ms_s:.1f} ms",
            flush=True,
        )

    # Aggregate comparison for Figure 6d.
    unif_gaps = [
        c["specs"]["aligned_physical"]["uniform"]["frontier_gap_vs_ref_pct"]
        for c in cases
    ]
    strat_gaps = [
        c["specs"]["aligned_physical"]["stratified"]["frontier_gap_vs_ref_pct"]
        for c in cases
    ]
    unif_regrets = [
        c["specs"]["misaligned_heavy_shaping"]["uniform"]["regret_top1_ms"]
        for c in cases
    ]
    strat_regrets = [
        c["specs"]["misaligned_heavy_shaping"]["stratified"]["regret_top1_ms"]
        for c in cases
    ]
    return {
        "k_budget": eff_k,
        "reference_k": eff_ref_k,
        "rng_seed": int(rng_seed),
        "quick": bool(quick),
        "summary": {
            "cases": len(cases),
            "uniform_frontier_gap_median_pct": (
                round(statistics.median(unif_gaps), 4) if unif_gaps else 0.0
            ),
            "stratified_frontier_gap_median_pct": (
                round(statistics.median(strat_gaps), 4) if strat_gaps else 0.0
            ),
            "uniform_misaligned_regret_top1_median_ms": (
                round(statistics.median(unif_regrets), 4) if unif_regrets else 0.0
            ),
            "stratified_misaligned_regret_top1_median_ms": (
                round(statistics.median(strat_regrets), 4) if strat_regrets else 0.0
            ),
            "uniform_misaligned_false_passes": int(sum(
                1 for c in cases
                if c["specs"]["misaligned_heavy_shaping"]["uniform"]["passed"]
            )),
            "stratified_misaligned_false_passes": int(sum(
                1 for c in cases
                if c["specs"]["misaligned_heavy_shaping"]["stratified"]["passed"]
            )),
        },
        "cases": cases,
    }


# ===========================================================================
# Part B: Alibaba Cluster Trace v2018 bursty DAG replay
# ===========================================================================


def _load_alibaba_jobs(path: Path = ALIBABA_PATH) -> list[dict[str, Any]]:
    raw = json.loads(Path(path).read_text())
    dags = raw.get("dags") if isinstance(raw, Mapping) else raw
    if not isinstance(dags, list) or not dags:
        raise SystemExit(f"no Alibaba DAG jobs found in {path}")
    jobs: list[dict[str, Any]] = []
    for index, dag in enumerate(dags):
        if not isinstance(dag, Mapping):
            continue
        tasks_raw = dag.get("tasks") or []
        if not isinstance(tasks_raw, list) or not tasks_raw:
            continue
        task_by_name: dict[str, Mapping[str, Any]] = {}
        for item in tasks_raw:
            if isinstance(item, Mapping) and item.get("task_name"):
                task_by_name[str(item["task_name"])] = item
        if not task_by_name:
            continue
        edges_raw = dag.get("edges") or []
        edges: list[tuple[str, str]] = []
        seen_edges: set[tuple[str, str]] = set()
        for edge in edges_raw:
            if not isinstance(edge, (list, tuple)) or len(edge) < 2:
                continue
            src, dst = str(edge[0]), str(edge[1])
            if (src in task_by_name and dst in task_by_name
                    and src != dst and (src, dst) not in seen_edges):
                seen_edges.add((src, dst))
                edges.append((src, dst))
        # Fall back to the parents field when an edge list is sparse.
        for dst, item in task_by_name.items():
            stage_id = item.get("stage_id")
            for parent_stage in item.get("parents") or ():
                candidates = [
                    src for src, src_item in task_by_name.items()
                    if src_item.get("stage_id") == parent_stage
                ]
                for src in candidates:
                    if src != dst and (src, dst) not in seen_edges:
                        seen_edges.add((src, dst))
                        edges.append((src, dst))
        edges.sort()
        jobs.append({
            "index": index,
            "job_name": str(dag.get("job_name", f"job_{index}")),
            "arrival_time_s": float(dag.get("arrival_time_s", 0.0)),
            "tasks": task_by_name,
            "edges": edges,
        })
    if not jobs:
        raise SystemExit(f"no valid Alibaba jobs parsed from {path}")
    return jobs


def _build_alibaba_task_graph(
    job: Mapping[str, Any],
) -> tuple[Any, dict[str, list[str]]]:
    from fogbus6_core.twin import Edge, Task, TaskGraph

    task_by_name: Mapping[str, Mapping[str, Any]] = job["tasks"]
    roots: set[str] = set()
    child_names: set[str] = set()
    edges = list(job["edges"])
    for src, dst in edges:
        child_names.add(dst)
    for name in task_by_name:
        if name not in child_names:
            roots.add(name)

    task_objs = []
    for name, item in task_by_name.items():
        duration_s = float(item.get("duration_s", 1.0) or 1.0)
        plan_cpu = float(item.get("plan_cpu", 50.0) or 50.0)
        compute_ms = round(
            min(
                240.0,
                max(
                    1.5,
                    12.0
                    * math.log1p(max(0.0, duration_s))
                    * max(0.25, plan_cpu / 100.0),
                ),
            ),
            3,
        )
        task_objs.append(Task(str(name), float(compute_ms)))
    edge_objs = []
    for src, dst in edges:
        src_mem = float(task_by_name[src].get("plan_mem", 0.1) or 0.1)
        payload = round(max(4096.0, src_mem * 32768.0), 1)
        edge_objs.append(Edge(str(src), str(dst), float(payload)))
    graph = TaskGraph(tasks=tuple(task_objs), edges=tuple(edge_objs))
    root_list = sorted(roots)
    return graph, {"roots": root_list}


def _percentile_bootstrap_ci(
    values: Sequence[float],
    stat: str,
    *,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    sample = [float(v) for v in values]
    if len(sample) < 2:
        val = sample[0] if sample else 0.0
        return val, val
    rng = random.Random(int(seed))
    n = len(sample)
    stats: list[float] = []
    for _ in range(max(50, int(resamples))):
        draw = [sample[rng.randrange(n)] for _ in range(n)]
        if stat == "median":
            stats.append(float(statistics.median(draw)))
        else:
            ordered = sorted(draw)
            pos = 0.95 * (len(ordered) - 1)
            low = int(pos)
            high = min(low + 1, len(ordered) - 1)
            weight = pos - low
            stats.append(
                ordered[low] * (1.0 - weight) + ordered[high] * weight
            )
    stats.sort()
    lo_idx = int(0.025 * (len(stats) - 1))
    hi_idx = int(0.975 * (len(stats) - 1))
    return float(stats[lo_idx]), float(stats[hi_idx])


def _scaled_alibaba_arrivals(
    jobs: Sequence[Mapping[str, Any]],
    rate: float,
) -> tuple[list[float], dict[str, float]]:
    arrivals_s = [float(job["arrival_time_s"]) for job in jobs]
    origin = arrivals_s[0]
    raw_span = arrivals_s[-1] - origin
    n_jobs = len(arrivals_s)
    if raw_span > 0.0 and n_jobs > 1:
        raw_mean_rate = (n_jobs - 1) / raw_span
        factor = raw_mean_rate / float(rate)
    else:
        raw_mean_rate = float(rate)
        factor = 1.0
    arrivals_ms = [
        (value - origin) * factor * 1000.0 for value in arrivals_s
    ]
    scaled_span_s = arrivals_ms[-1] / 1000.0 if arrivals_ms else 0.0
    meta = {
        "raw_mean_rate_per_s": round(float(raw_mean_rate), 9),
        "scale_factor": round(float(factor), 9),
        "scaled_span_s": round(float(scaled_span_s), 6),
    }
    return arrivals_ms, meta


def _state_with_arrival_queue(
    base_state,
    ctx,
    available_at_ms: Mapping[str, float],
    arrival_ms: float,
):
    from fogbus6_core.contracts import ContinuumState, NodeState

    nodes: list[NodeState] = []
    for node in base_state.nodes:
        free_wall = available_at_ms.get(node.host_id, 0.0)
        wait_ms = max(0.0, float(free_wall) - float(arrival_ms))
        queue_work = wait_ms * float(node.service_rate)
        nodes.append(replace(node, queue_backlog_ms=float(queue_work)))
    state = ContinuumState(
        generation=0,
        timestamp_ms=max(0.0, float(arrival_ms)),
        nodes=tuple(nodes),
        links=base_state.links,
        provenance=base_state.provenance,
    )
    return state


def simulate_alibaba_arm(
    arm: str,
    jobs: Sequence[dict[str, Any]],
    graph_roots: Sequence[tuple[Any, dict[str, Any]]],
    arrivals_ms: Sequence[float],
    masked_flags: Sequence[bool],
    state,
    ctx: Mapping[str, Any],
    *,
    quick: bool = False,
    use_gate: bool = True,
    resamples: int,
    mdd_mode: str = "fixed_1_457ms",
) -> dict[str, Any]:
    from fogbus6_core.continuum import make_snapshot
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )

    base_spec = SymbolicAutoTunerPlugin().default_spec()
    all_hosts = list(ctx["hosts"])
    restricted_hosts = [
        host for host in all_hosts if ctx["tiers"][host] in ("edge", "fog")
    ]
    core_free: dict[str, list[float]] = {
        host: [0.0] * int(ctx["cores"][host]) for host in all_hosts
    }
    available_at_ms: dict[str, float] = {host: 0.0 for host in all_hosts}
    latencies: list[float] = []
    iotas: list[float] = []
    eff_mdds: list[float] = []
    distributed_jobs = 0
    residency_violations = 0
    from fogbus6_core.scheduler import relative_imbalance
    from fogbus6_core.twin import CapacityModel

    gate = None
    if use_gate:
        from fogbus6_core.pramana import PramanaGate
        gate = PramanaGate()

    for idx, (job, (graph, info)) in enumerate(zip(jobs, graph_roots)):
        arrival_ms = float(arrivals_ms[idx])
        masked = bool(masked_flags[idx])
        allowed_by_task: dict[str, list[str]] = {}
        roots = set(info.get("roots", ()))
        spec = base_spec
        if masked:
            tier_mask: dict[str, tuple[str, ...]] = {
                "*": ("edge", "fog", "cloud")
            }
            for task in graph.task_names:
                if task in roots:
                    allowed_by_task[task] = list(restricted_hosts)
                    tier_mask[task] = ("edge", "fog")
                else:
                    allowed_by_task[task] = list(all_hosts)
            spec = replace(base_spec, tier_mask=tier_mask)
        else:
            for task in graph.task_names:
                allowed_by_task[task] = list(all_hosts)

        state_now = _state_with_arrival_queue(
            state, ctx, available_at_ms, arrival_ms
        )
        snapshot = make_snapshot(state_now)
        ctx_now = ctx

        if arm == "always_fuse":
            common = set(allowed_by_task[graph.task_names[0]])
            for task in graph.task_names[1:]:
                common &= set(allowed_by_task[task])
            host = _fastest_host(ctx_now, sorted(common) if common else None)
            placement = {task: host for task in graph.task_names}
            mode = "fused"
            dispatch_mode = "fused"
        elif arm == "always_fuse_least_loaded_n1":
            common = set(allowed_by_task[graph.task_names[0]])
            for task in graph.task_names[1:]:
                common &= set(allowed_by_task[task])
            n1_candidates = sorted(common) if common else list(all_hosts)
            total_work_ms = sum(float(v) for v in graph.compute_ms.values())
            host = min(
                n1_candidates,
                key=lambda h: (
                    max(arrival_ms, float(min(core_free[h])))
                    + total_work_ms / max(1e-6, float(ctx_now["rates"][h])),
                    -float(ctx_now["rates"][h]),
                    int(ctx_now["host_index"][h]),
                ),
            )
            placement = {task: host for task in graph.task_names}
            mode = "fused"
            dispatch_mode = "fused"
        elif arm == "unshielded_dist":
            placement = _unshielded_dist_placement(
                graph, ctx_now, allowed_by_task,
                initial_free=core_free, arrival_ms=arrival_ms,
            )
            mode = "distributed"
            dispatch_mode = "standard"
        elif arm == "heft":
            placement = _heft_placement(
                graph, ctx_now, allowed_by_task,
                initial_free=core_free, arrival_ms=arrival_ms,
            )
            mode = "distributed"
            dispatch_mode = "standard"
        elif arm == "fogbus6":
            out = _fogbus6_policy(
                graph,
                ctx_now,
                state_now,
                snapshot,
                spec,
                allowed_by_task=allowed_by_task,
                initial_free=core_free,
                arrival_ms=arrival_ms,
                use_gate=use_gate,
                gate=gate,
                epsilon_load=0.65,
                mdd_mode=mdd_mode,
            )
            placement = dict(out["placement"])
            mode = str(out["mode"])
            if out.get("effective_mdd_ms") is not None:
                eff_mdds.append(float(out["effective_mdd_ms"]))
            dispatch_mode = (
                "fused" if mode in ("fused_fast_path", "fused_fallback")
                else "standard"
            )
        else:
            raise ValueError(f"unknown alibaba arm {arm!r}")

        # Validate residency on every arm.
        for task in graph.task_names:
            if placement[task] not in allowed_by_task[task]:
                residency_violations += 1

        schedule = _serialized_schedule(
            graph,
            placement,
            ctx_now,
            dispatch_mode=dispatch_mode,
            initial_free=core_free,
            arrival_ms=arrival_ms,
            return_free=True,
        )
        latency = max(0.0, float(schedule["makespan_ms"]) - arrival_ms)
        latencies.append(latency)
        # Update global per-core availability for subsequent arriving jobs.
        new_free = schedule.get("free_by_host", {})
        for host in all_hosts:
            if host in new_free:
                core_free[host] = [float(v) for v in new_free[host]]
            else:
                core_free[host] = [
                    max(float(arrival_ms), float(v)) for v in core_free[host]
                ]
            available_at_ms[host] = float(min(core_free[host]))
        if len(set(placement.values())) > 1:
            distributed_jobs += 1
        try:
            loads = CapacityModel(state_now).loads(
                placement, graph.compute_ms
            )
            iotas.append(float(relative_imbalance(loads)))
        except Exception:
            iotas.append(0.0)

    ordered = sorted(latencies)
    n = len(ordered)
    if n:
        median_ms = float(statistics.median(ordered))
        p95_idx = int(round(0.95 * (n - 1)))
        p95_ms = float(ordered[min(n - 1, max(0, p95_idx))])
        mean_ms = float(statistics.fmean(ordered))
        max_ms = float(max(ordered))
    else:
        median_ms = p95_ms = mean_ms = max_ms = 0.0
    seed_base = 9173 + sum(ord(ch) for ch in f"{arm}:{mdd_mode}") * 13
    med_lo, med_hi = _percentile_bootstrap_ci(
        ordered, "median", resamples=resamples, seed=seed_base
    )
    p95_lo, p95_hi = _percentile_bootstrap_ci(
        ordered, "p95", resamples=resamples, seed=seed_base + 1
    )
    mean_lo, mean_hi = bootstrap_ci(
        ordered, resamples=min(400, max(80, resamples // 2)),
        seed=seed_base + 2,
    ) if n >= 2 else (mean_ms, mean_ms)
    eff_mdd_ord = sorted(eff_mdds)
    eff_mdd_med = float(statistics.median(eff_mdd_ord)) if eff_mdd_ord else None
    eff_mdd_p95 = (
        float(eff_mdd_ord[min(len(eff_mdd_ord) - 1, int(round(0.95 * (len(eff_mdd_ord) - 1))))])
        if eff_mdd_ord
        else None
    )
    return {
        "n": n,
        "median_ms": round(median_ms, 6),
        "median_ci95": [round(med_lo, 6), round(med_hi, 6)],
        "p95_ms": round(p95_ms, 6),
        "p95_ci95": [round(p95_lo, 6), round(p95_hi, 6)],
        "mean_ms": round(mean_ms, 6),
        "mean_ci95": [round(float(mean_lo), 6), round(float(mean_hi), 6)],
        "max_ms": round(max_ms, 6),
        "pct_distributed": round(
            100.0 * distributed_jobs / max(1, n), 4
        ),
        "distributed_jobs": int(distributed_jobs),
        "mean_imbalance_iota": round(
            float(statistics.fmean(iotas)) if iotas else 0.0, 6
        ),
        "median_imbalance_iota": round(
            float(statistics.median(iotas)) if iotas else 0.0, 6
        ),
        "effective_mdd_ms_median": (
            None if eff_mdd_med is None else round(eff_mdd_med, 4)
        ),
        "effective_mdd_ms_p95": (
            None if eff_mdd_p95 is None else round(eff_mdd_p95, 4)
        ),
        "residency_violations": int(residency_violations),
        "final_available_at_ms": {
            host: round(float(available_at_ms[host]), 3)
            for host in all_hosts
        },
    }


ALIBABA_MDD_POLICIES: tuple[tuple[str, str], ...] = (
    ("fixed_1_457ms", "Legacy 4-sample single-host floor (1.457 ms)"),
    ("workload_scaled", "Workload-scaled heteroscedastic MDD_gate(W)"),
    ("fixed_19_385ms", "Global single-shot heteroscedastic floor (19.385 ms)"),
)


def run_alibaba_mdd_sensitivity(
    jobs: Sequence[dict[str, Any]],
    state,
    *,
    rates: Sequence[float],
    quick: bool = False,
    bootstrap_resamples: int = FULL_BOOTSTRAP,
    use_gate: bool = True,
) -> dict[str, Any]:
    """Online ``MDD_gate(W)`` sensitivity across 1.457 ms, scaled, and 19.385 ms (Fig 7b)."""
    ctx = _state_context(state)
    selected_jobs = list(jobs[:QUICK_ALIBABA_JOBS] if quick else jobs)
    graph_roots = [_build_alibaba_task_graph(job) for job in selected_jobs]
    masked_flags = [idx % 2 == 0 for idx in range(len(selected_jobs))]
    resamples = QUICK_BOOTSTRAP if quick else int(bootstrap_resamples)
    policies_out: dict[str, Any] = {}
    for mode_key, desc in ALIBABA_MDD_POLICIES:
        per_rate: list[dict[str, Any]] = []
        for rate in rates:
            arrivals_ms, _meta = _scaled_alibaba_arrivals(
                selected_jobs, float(rate)
            )
            stats = simulate_alibaba_arm(
                "fogbus6",
                selected_jobs,
                graph_roots,
                arrivals_ms,
                masked_flags,
                state,
                ctx,
                quick=quick,
                use_gate=use_gate and not quick,
                resamples=resamples,
                mdd_mode=mode_key,
            )
            per_rate.append({
                "arrival_rate_mean_per_s": float(rate),
                **stats,
            })
        policies_out[mode_key] = {
            "policy": mode_key,
            "description": desc,
            "rates": per_rate,
        }
    return {
        "dataset": "Alibaba Cluster Trace v2018 (batch_task.csv)",
        "jobs": len(selected_jobs),
        "rates_per_s": [float(r) for r in rates],
        "policies": policies_out,
        "quick": bool(quick),
    }


def run_alibaba_burst(
    jobs: Sequence[dict[str, Any]],
    state,
    *,
    rates: Sequence[float],
    quick: bool = False,
    bootstrap_resamples: int = FULL_BOOTSTRAP,
    use_gate: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ctx = _state_context(state)
    selected_jobs = list(jobs[:QUICK_ALIBABA_JOBS] if quick else jobs)
    graph_roots: list[tuple[Any, dict[str, Any]]] = []
    for job in selected_jobs:
        graph, info = _build_alibaba_task_graph(job)
        graph_roots.append((graph, info))
    masked_flags = [idx % 2 == 0 for idx in range(len(selected_jobs))]
    rate_rows: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    resamples = QUICK_BOOTSTRAP if quick else int(bootstrap_resamples)
    for rate in rates:
        arrivals_ms, timing_meta = _scaled_alibaba_arrivals(
            selected_jobs, float(rate)
        )
        arms: dict[str, Any] = {}
        for arm in ALIBABA_ARMS:
            summary = simulate_alibaba_arm(
                arm,
                selected_jobs,
                graph_roots,
                arrivals_ms,
                masked_flags,
                state,
                ctx,
                quick=quick,
                use_gate=use_gate and not quick,
                resamples=resamples,
            )
            arms[arm] = summary
            rows.append({
                "kind": "alibaba_burst_arm",
                "arrival_rate_mean_per_s": float(rate),
                "arm": arm,
                **summary,
            })
        print(
            f"  [alibaba] rate={float(rate):4.1f} req/s jobs={len(selected_jobs)} "
            f"fogbus6_p95={arms['fogbus6']['p95_ms']:.1f} ms "
            f"af_p95={arms['always_fuse']['p95_ms']:.1f} ms "
            f"af_n1_p95={arms['always_fuse_least_loaded_n1']['p95_ms']:.1f} ms "
            f"fogbus6_split={arms['fogbus6']['pct_distributed']:.1f}%",
            flush=True,
        )
        rate_rows.append({
            "arrival_rate_mean_per_s": float(rate),
            "lambda_mean_per_s": float(rate),
            **timing_meta,
            "arms": arms,
        })
    summary = {
        "dataset": "Alibaba Cluster Trace v2018 (batch_task.csv)",
        "jobs": len(selected_jobs),
        "jobs_total": len(jobs),
        "masked_jobs": int(sum(1 for flag in masked_flags if flag)),
        "mask_rule": (
            "entry/root ingestion stages restricted to edge/fog tiers on 50% "
            "of jobs"
        ),
        "rates_per_s": [float(r) for r in rates],
        "arms": list(ALIBABA_ARMS),
        "epsilon_load": 0.65,
        "mdd_online_ms": MDD_ONLINE_MS,
        "quick": bool(quick),
        "rates": rate_rows,
    }
    return summary, rows


# ===========================================================================
# CLI and main
# ===========================================================================


def _parse_rates(text: str) -> list[float]:
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if part:
            values.append(float(part))
    return values or [2.0, 6.0, 12.0, 20.0]


def _cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--quick", action="store_true",
                        help="small offline smoke run for unit tests")
    parser.add_argument("--gate-reps", type=int, default=15)
    parser.add_argument("--cert-k", type=int, default=1500)
    parser.add_argument("--audit-ref-k", type=int, default=25000)
    parser.add_argument("--cert-seeds", type=int, default=10)
    parser.add_argument("--cert-params", choices=("no_contention", "default"),
                        default="no_contention")
    parser.add_argument("--bootstrap-resamples", type=int, default=400)
    parser.add_argument("--alibaba-rates", default=ALIBABA_RATES_DEFAULT)
    parser.add_argument("--workflows", default="",
                        help="optional comma-separated WfCommons filenames")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _cli().parse_args(argv)
    started = time.perf_counter()
    payload_profile: dict[str, Any] | None = None
    profile_path = Path(args.profile)
    if profile_path.exists():
        try:
            raw_profile = json.loads(profile_path.read_text())
            if isinstance(raw_profile, Mapping):
                payload_profile = dict(raw_profile)
        except Exception:
            payload_profile = None
    states: dict[str, tuple[Any, dict[str, Any]]] = {}
    for regime in REGIMES:
        states[regime] = _build_state_from_profile(payload_profile, regime)
    native_state, native_meta = states["native"]

    records = load_wfcommons_workflows()
    if args.workflows.strip():
        wanted = {
            part.strip() for part in args.workflows.split(",") if part.strip()
        }
        records = [rec for rec in records if rec["file"] in wanted]
        if not records:
            raise SystemExit("no WfCommons workflow matched --workflows")

    wf_summary, wf_rows = run_wfcommons(
        records, states, quick=bool(args.quick)
    )
    gate_summary = _measure_gate_scaling(
        records,
        native_state,
        reps=int(args.gate_reps),
        quick=bool(args.quick),
    )
    cert_summary = _measure_certificate_scaling(
        records,
        native_state,
        k=int(args.cert_k),
        seeds=int(args.cert_seeds),
        quick=bool(args.quick),
        params_kind=str(args.cert_params),
    )
    stratified_audit = run_stratified_vs_uniform_audit(
        records,
        native_state,
        k_budget=int(args.cert_k),
        ref_k=int(args.audit_ref_k),
        quick=bool(args.quick),
    )
    scaling_summary = {
        "gate": gate_summary,
        "certificate_k1500": cert_summary,
        "stratified_vs_uniform_audit": stratified_audit,
        "cert_k1500_s": {
            case["file"]: case["cert_k1500_s"]
            for case in cert_summary.get("cases", [])
        },
        "gate_decision_ms": {
            item["file"]: item["gate_decision_ms_median"]
            for item in gate_summary.get("workflows", [])
        },
    }

    alibaba_jobs = _load_alibaba_jobs()
    parsed_rates = _parse_rates(args.alibaba_rates)
    alibaba_summary, alibaba_rows = run_alibaba_burst(
        alibaba_jobs,
        native_state,
        rates=parsed_rates,
        quick=bool(args.quick),
        bootstrap_resamples=int(args.bootstrap_resamples),
        use_gate=not bool(args.quick),
    )
    mdd_sensitivity = run_alibaba_mdd_sensitivity(
        alibaba_jobs,
        native_state,
        rates=parsed_rates,
        quick=bool(args.quick),
        bootstrap_resamples=int(args.bootstrap_resamples),
        use_gate=not bool(args.quick),
    )
    alibaba_summary["mdd_sensitivity"] = mdd_sensitivity

    result = ResultSet(
        experiment="e25_public_dag_traces",
        design={
            "question": (
                "how do FogBus6 and fair baselines perform on public scientific "
                "and production DAG traces across the calibrated 14-actor "
                "three-site continuum and bursty production arrivals?"
            ),
            "progress": "quick" if args.quick else "full",
            "profile": native_meta["name"],
            "profile_source": native_meta["source"],
            "profile_provenance": native_meta["provenance"],
            "hosts": list(native_state.host_ids),
            "host_tiers": dict(native_state.tier_of),
            "host_cores": {
                node.host_id: max(1, int(node.cpu_cores))
                for node in native_state.nodes
            },
            "regimes": list(REGIMES),
            "quick": bool(args.quick),
            "mdd_online_ms": MDD_ONLINE_MS,
            "gate_reps": int(args.gate_reps),
            "cert_k": int(args.cert_k),
            "audit_ref_k": int(args.audit_ref_k),
            "cert_seeds": int(args.cert_seeds),
            "cert_params": str(args.cert_params),
            "alibaba_rates_per_s": parsed_rates,
            "alibaba_jobs": alibaba_summary["jobs"],
            "evaluator": (
                "host-core serialized upward-rank list schedule shared by all "
                "arms; host cores follow profile quota (cloud 4, fog 2, edge 1)"
            ),
            "provenance": "twin",
        },
        rows=[*wf_rows, *alibaba_rows],
        failures=[],
        header={
            "wfcommons_summary": wf_summary,
            "scaling_summary": scaling_summary,
            "stratified_vs_uniform_audit": stratified_audit,
            "alibaba_burst_summary": alibaba_summary,
            "alibaba_mdd_sensitivity": mdd_sensitivity,
            "elapsed_s": round(time.perf_counter() - started, 3),
        },
    )
    payload = result.to_dict()
    payload["experiment"] = "e25_public_dag_traces"
    payload["mode"] = "quick" if args.quick else "full"
    payload["provenance"]["timestamp"] = time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(
        f"wrote {args.out}: {len(result.rows)} rows, "
        f"{wf_summary['workflows_evaluated']} WfCommons workflows, "
        f"{alibaba_summary['jobs']} Alibaba jobs across "
        f"{len(alibaba_summary['rates_per_s'])} rates, "
        f"elapsed {payload['elapsed_s']:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

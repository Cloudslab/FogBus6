#!/usr/bin/env python3
"""Campaign N2: concurrent arrival load, queueing and dynamic mode shift.

Two complementary measurements share one envelope.

``--live``
    Drives closed-loop concurrent requests against the running three-site fleet.
    Concurrency levels default to ``1,2,4,8,12`` with ``10`` warm-up and ``60``
    timed requests per point across four policy arms: ``always_fuse``,
    ``unshielded_dist``, ``twinshield_dist`` and ``fogbus6``.  Every worker
    thread owns a disjoint eight-port block starting at
    ``50101 + worker_id * 8`` within ``50101..50200`` so parallel user
    sessions never collide.

    By default ``--live`` enforces a **clean-room cluster reset** before every
    ``(trial, arm, concurrency)`` cell (``deploy_cluster.sh stop`` + ``clean`` +
    zero-process verification + ``start``), supports counterbalanced multi-trial
    blocks (``--trials``), routes ``fogbus6`` from real Master queue telemetry
    ``q_j(t)`` (direct TCP ``ACTORS_COUNT`` query returning ``liveQueuesMs`` +
    ``live_queues.json`` fallback + local optimistic in-flight tracking), and
    supports persistent multiplexed User sessions (``--persistent-session``)
    alongside event-driven one-shot ``req.sh`` (``--no-persistent-session``).

``--twin``
    Runs the deterministic, seeded continuum twin over a fine Poisson arrival
    rate sweep ``0.5..40 req/s`` (default ``1000`` requests per rate).  Host
    queues ``q_j`` (work-ms) drain at their service rates and accumulate the
    executed task demands.  ``PramanaGate`` routes each request from the
    calibrated continuum profile using the workload-scaled heteroscedastic
    floor ``MDD_gate(W)`` (``--mdd-mode {scaled,fixed,legacy}``),
    ``TwinShield(queue_gate_ms=5.0)``, and ``reconcile_mode`` post-shield
    hysteresis.  Both ``always_fuse`` policies (``least_loaded_n1`` and
    ``fastest_pinned``) are supported and recorded transparently.

``--merge``
    Combines the live and twin envelopes into ``results/e21_concurrent_load.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import select
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from queue import Queue
from typing import Any

HERE = Path(__file__).resolve().parent
HOSTS_DIR = HERE.parent / "hosts"
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2])))

from common import ResultSet, provenance  # noqa: E402

DEFAULT_CONCURRENCY = "1,2,4,8,12"
DEFAULT_RATES = "0.5,1,2,4,8,12,16,24,32,40"
DEFAULT_ARMS = "always_fuse,unshielded_dist,twinshield_dist,fogbus6"
DEFAULT_TWIN_REQUESTS = 1000
DEFAULT_LIVE_REQUESTS = 60
DEFAULT_LIVE_WARMUP = 10
DEFAULT_MDD_MS = 1.4568420387250793
DEFAULT_FIXED_SIGMA_FUSED_MS = 0.7354
DEFAULT_FIXED_SIGMA_DIST_MS = 6.88
DEFAULT_QUEUE_GATE_MS = 5.0
DEFAULT_HEARTBEAT_SEC = 2.0
DEFAULT_SEED = 7
DEFAULT_MASTER_PORT = 5001

FIRST_PORT = 50101
LAST_PORT = 50200
PORTS_PER_WORKER = 6
MAX_WORKERS = (LAST_PORT - FIRST_PORT + 1) // PORTS_PER_WORKER  # 16 (within 50101..50200)

#: Live mixed request stream: a serial pipeline (S09) and a parallel fork-join cascade (S08).
TWIN_WORKLOADS = ("S09", "S08")
LIVE_APPLICATIONS = ("CameraCapturePipeline6", "SurveillanceCascade9")
WORKLOAD_ID_TO_APP = {
    "S09": "CameraCapturePipeline6",
    "S08": "SurveillanceCascade9",
}
APP_TO_WORKLOAD_ID = {v: k for k, v in WORKLOAD_ID_TO_APP.items()}


# ---------------------------------------------------------------------------
# profile loading and helpers
# ---------------------------------------------------------------------------


def load_continuum_profile(path: str | Path | None):
    """Load a calibrated profile JSON, or return the default emulated profile.

    Accepts the ``reanchor_profile.json`` / ``continuum_3site_profile.json``
    document (``profile`` with ``hosts`` and ``links``) as well as a standalone
    dict of the same shape.
    """
    from fogbus6_core.continuum import ContinuumProfile
    from fogbus6_core.continuum.tiers import TierProfile
    from fogbus6_core.contracts import LinkState

    if path is None:
        return ContinuumProfile.emulated()
    payload = json.loads(Path(path).read_text())
    data = payload.get("profile", payload)
    hosts = data.get("hosts")
    links = data.get("links")
    if not hosts or not links:
        raise SystemExit(f"profile {path} has no hosts/links")
    tiers = tuple(
        TierProfile(
            tier=row["tier"],
            service_rate=float(row.get("mu", row.get("service_rate"))),
            cpu_cores=int(row.get("cores_assumed", row.get("cpu_cores", 4))),
            host_ids=(row.get("host", row.get("host_id")),),
            capacity_ms=float(row["capacity_ms"])
            if row.get("capacity_ms") is not None else float(row.get("quota", 1.0)) * 1000.0,
        )
        for row in hosts
    )
    link_rows = tuple(
        LinkState(
            src=row["src"], dst=row["dst"],
            latency_ms=float(row["latency_ms"]),
            bandwidth_bytes_per_ms=float(row["bandwidth_bytes_per_ms"]),
        )
        for row in links
    )
    return ContinuumProfile(
        tiers=tiers,
        links=link_rows,
        name=str(data.get("name", "loaded-profile")),
        provenance=str(data.get("provenance", "synthetic")),
    )


def load_profile_host_ips(path: str | Path | None) -> dict[str, str]:
    """Return ``{host_id: ip}`` from a calibrated profile JSON when present."""
    if path is None:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        payload = json.loads(p.read_text())
        data = payload.get("profile", payload)
        mapping: dict[str, str] = {}
        for row in data.get("hosts", ()):
            host_id = str(row.get("host") or row.get("host_id") or "").strip()
            ip = str(row.get("ip") or "").strip()
            if host_id and ip:
                mapping[host_id] = ip
        return mapping
    except Exception:
        return {}


def _select_workloads(workload_filter: str | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Filter ``(TWIN_WORKLOADS, LIVE_APPLICATIONS)`` by ID or application name."""
    raw = str(workload_filter or "").strip()
    if not raw or raw.lower() == "all":
        return TWIN_WORKLOADS, LIVE_APPLICATIONS
    tokens = {part.strip().lower() for part in raw.split(",") if part.strip()}
    selected_ids: list[str] = []
    for wid, app in WORKLOAD_ID_TO_APP.items():
        if wid.lower() in tokens or app.lower() in tokens:
            selected_ids.append(wid)
    if not selected_ids:
        raise SystemExit(
            f"--workload-filter {workload_filter!r} matched none of "
            f"{list(WORKLOAD_ID_TO_APP.items())}"
        )
    twin_keys = tuple(selected_ids)
    live_apps = tuple(WORKLOAD_ID_TO_APP[wid] for wid in selected_ids)
    return twin_keys, live_apps


def port_for(worker_id: int, sequence: int) -> int:
    """Disjoint port allocation: worker ``w`` owns ``50101+w*8 .. +7``."""
    if not 0 <= worker_id < MAX_WORKERS:
        raise ValueError(
            f"worker_id {worker_id} outside 0..{MAX_WORKERS - 1}; "
            "parallel request ports would collide"
        )
    return FIRST_PORT + worker_id * PORTS_PER_WORKER + (sequence % PORTS_PER_WORKER)


def _parse_float_list(text: str) -> list[float]:
    return [float(part.strip()) for part in str(text).split(",") if part.strip()]


def _parse_int_list(text: str) -> list[int]:
    return [int(part.strip()) for part in str(text).split(",") if part.strip()]


def _quantile(values: Sequence[float], point: float) -> float | None:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return round(ordered[0], 6)
    position = point * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return round(ordered[low] * (1 - weight) + ordered[high] * weight, 6)


def _summarise_latencies(values: Sequence[float]) -> dict[str, Any]:
    ordered = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not ordered:
        return {"n": 0, "median_ms": None, "p50_ms": None, "p95_ms": None}
    p50 = statistics.median(ordered)
    p95 = _quantile(ordered, 0.95)
    return {
        "n": len(ordered),
        "median_ms": round(p50, 6),
        "p50_ms": round(p50, 6),
        "p95_ms": p95,
        "p95_wall_ms": p95,
        "p95_queue_ms": p95,
        "mean_ms": round(statistics.fmean(ordered), 6),
        "max_ms": round(max(ordered), 6),
    }


def _resolve_mdd_ms(
    base_fused_ms: float,
    base_dist_ms: float,
    *,
    mdd_mode: str = "scaled",
    mdd_override: float | None = None,
) -> float:
    """Resolve the online mode-routing detection floor ``MDD_gate(W)``."""
    from fogbus6_core.pramana.online_gate import (
        online_gate_mdd_ms,
        workload_scaled_gate_mdd_ms,
    )

    if mdd_override is not None:
        return float(mdd_override)
    mode = str(mdd_mode or "scaled").strip().lower()
    if mode == "legacy":
        return float(DEFAULT_MDD_MS)
    if mode == "fixed":
        return float(
            online_gate_mdd_ms(
                sigma_fused_ms=DEFAULT_FIXED_SIGMA_FUSED_MS,
                sigma_dist_ms=DEFAULT_FIXED_SIGMA_DIST_MS,
                n_comparisons=1,
            )
        )
    return float(workload_scaled_gate_mdd_ms(base_fused_ms, base_dist_ms))


def _select_fused_host_n1(
    single_hosts: Sequence[str],
    queues_ms: Mapping[str, float],
    nodes_by_id: Mapping[str, Any],
    order: Mapping[str, int],
    total_compute_ms: float,
    policy: str,
    fastest: str,
) -> str:
    """Choose the Stage-1-admissible (``N_1``) fused host transparently.

    - ``least_loaded_n1``: minimizes projected finish time ``(q_h + W_total) / mu_h``
      across all Stage-1-admissible hosts ``N_1`` (deterministic tie-break on
      service rate and declaration order).
    - ``fastest_pinned``: pins to the fastest host in ``N_1``.
    """
    if policy == "fastest_pinned" or not single_hosts:
        return fastest
    return min(
        single_hosts,
        key=lambda h: (
            (float(queues_ms.get(h, 0.0)) + float(total_compute_ms))
            / max(1e-6, float(nodes_by_id[h].service_rate)),
            -float(nodes_by_id[h].service_rate),
            order.get(h, 0),
        ),
    )


# ---------------------------------------------------------------------------
# real-time Master queue query & optimistic local in-flight tracker
# ---------------------------------------------------------------------------


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise EOFError("socket closed by Master")
        buf.extend(chunk)
    return bytes(buf)


def _recv_fogbus_frame(sock: socket.socket) -> dict[str, Any]:
    header = _recv_exact(sock, 5)
    msg_len = int.from_bytes(header[:4], byteorder="big")
    body = _recv_exact(sock, msg_len)
    return pickle.loads(body)


def _send_fogbus_frame(sock: socket.socket, message: dict[str, Any]) -> None:
    blob = pickle.dumps(message)
    frame = len(blob).to_bytes(4, byteorder="big") + b"," + blob
    sock.sendall(frame)


def query_master_live_queues_tcp(
    master_ip: str,
    master_port: int = DEFAULT_MASTER_PORT,
    *,
    timeout_s: float = 0.5,
    sock: socket.socket | None = None,
) -> tuple[dict[str, float], dict[str, Any], socket.socket | None]:
    """Query Master's ``ACTORS_COUNT`` endpoint directly over TCP in ``< 1 ms``.

    Returns ``(live_queues_ms, actor_cgroup_v2, reusable_socket)``. Skips any
    interleaved ``profiling/timeDifference`` control frames from Master.
    """
    owned_sock = sock
    try:
        if owned_sock is None:
            owned_sock = socket.create_connection(
                (master_ip, int(master_port)), timeout=timeout_s
            )
            owned_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        owned_sock.settimeout(timeout_s)
        local_ip, local_port = owned_sock.getsockname()
        probe_id = f"e21-probe-{os.getpid()}-{local_port}"
        request = {
            "type": "experimental",
            "subType": "actorsCount",
            "subSubType": "",
            "data": {},
            "receivedAtLocalTimestamp": 0.0,
            "sentAtSourceTimestamp": time.time() * 1000.0,
            "source": {
                "role": "User",
                "componentID": probe_id,
                "addr": [local_ip, int(local_port)],
                "name": f"User-{probe_id}",
                "nameLogPrinting": f"User-{probe_id}",
                "nameConsistent": f"User_{probe_id}",
                "hostID": probe_id,
            },
            "destination": {
                "role": "Master",
                "componentID": "?",
                "addr": [master_ip, int(master_port)],
                "name": f"Master-?_{master_ip}-{master_port}",
                "nameLogPrinting": f"Master-?_{master_ip}-{master_port}",
                "nameConsistent": f"Master_{master_ip}",
                "hostID": master_ip,
            },
        }
        _send_fogbus_frame(owned_sock, request)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            remaining = max(0.01, deadline - time.monotonic())
            owned_sock.settimeout(remaining)
            reply = _recv_fogbus_frame(owned_sock)
            if (
                isinstance(reply, dict)
                and reply.get("type") == "experimental"
                and reply.get("subType") == "actorsCount"
            ):
                data = reply.get("data") or {}
                queues = data.get("liveQueuesMs") or {}
                cgroup = data.get("actorCgroupV2") or {}
                return (
                    {str(k): float(v) for k, v in queues.items()},
                    dict(cgroup) if isinstance(cgroup, dict) else {},
                    owned_sock,
                )
        return {}, {}, owned_sock
    except Exception:
        if owned_sock is not None:
            try:
                owned_sock.close()
            except OSError:
                pass
        return {}, {}, None


def read_live_queues_file(path: str | Path | None) -> dict[str, float]:
    """Read Master's atomic ``live_queues.json`` fallback snapshot if available."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        queues = payload.get("queues_ms")
        if isinstance(queues, dict):
            return {str(k): float(v) for k, v in queues.items()}
    except Exception:
        pass
    return {}


class LiveQueueTracker:
    """Real-time Master ``q_j(t)`` reader with optimistic local burst tracking.

    Combines Master's authoritative ``liveQueuesMs`` (polled over TCP
    ``ACTORS_COUNT`` in ``< 1 ms`` or read from ``live_queues.json``) with a
    thread-safe local optimistic reservation ledger draining at each host's
    calibrated ``mu_j`` so concurrent burst arrivals within the same millisecond
    immediately reflect queued work on ``fog1``/``fog2``.
    """

    def __init__(
        self,
        *,
        master_ip: str,
        master_port: int = DEFAULT_MASTER_PORT,
        host_rates: Mapping[str, float],
        host_ips: Mapping[str, str] | None = None,
        live_queue_json: str | Path | None = None,
        min_poll_interval_s: float = 0.005,
    ) -> None:
        self._master_ip = master_ip
        self._master_port = int(master_port)
        self._host_rates = {str(h): max(1e-6, float(mu)) for h, mu in host_rates.items()}
        self._host_ips = {str(h): str(ip) for h, ip in (host_ips or {}).items()}
        self._live_queue_json = live_queue_json or os.environ.get("FB6_LIVE_QUEUE_JSON")
        self._min_poll_interval_s = float(min_poll_interval_s)
        self._lock = threading.Lock()
        self._probe_sock: socket.socket | None = None
        self._last_master_poll = 0.0
        self._last_master_queues: dict[str, float] = {}
        self._last_source = "none"
        # Local optimistic queue per profile host_id, drained continuously at mu_h.
        now = time.monotonic()
        self._local_q: dict[str, float] = {h: 0.0 for h in self._host_rates}
        self._local_ts: dict[str, float] = {h: now for h in self._host_rates}
        self._inflight: dict[int, dict[str, float]] = {}
        self._next_token = 1

    def reset(self) -> None:
        with self._lock:
            now = time.monotonic()
            self._last_master_poll = 0.0
            self._last_master_queues = {}
            self._last_source = "none"
            self._local_q = {h: 0.0 for h in self._host_rates}
            self._local_ts = {h: now for h in self._host_rates}
            self._inflight.clear()
            if self._probe_sock is not None:
                try:
                    self._probe_sock.close()
                except OSError:
                    pass
                self._probe_sock = None

    def close(self) -> None:
        self.reset()

    def _drain_local_locked(self, now: float) -> None:
        for h, mu in self._host_rates.items():
            dt_ms = max(0.0, (now - self._local_ts.get(h, now)) * 1000.0)
            if dt_ms > 0.0:
                self._local_q[h] = max(0.0, self._local_q.get(h, 0.0) - mu * dt_ms)
                self._local_ts[h] = now

    def _poll_master_locked(self, now: float) -> dict[str, float]:
        if (now - self._last_master_poll) < self._min_poll_interval_s:
            return self._last_master_queues
        self._last_master_poll = now
        queues, _cg, sock = query_master_live_queues_tcp(
            self._master_ip,
            self._master_port,
            timeout_s=0.35,
            sock=self._probe_sock,
        )
        self._probe_sock = sock
        if queues:
            self._last_master_queues = queues
            self._last_source = "master_tcp"
            return queues
        file_q = read_live_queues_file(self._live_queue_json)
        if file_q:
            self._last_master_queues = file_q
            self._last_source = "live_queues_json"
            return file_q
        return self._last_master_queues

    def snapshot_queues_ms(self) -> tuple[dict[str, float], str]:
        """Return effective live ``q_j(t)`` per profile ``host_id`` and source tag."""
        with self._lock:
            now = time.monotonic()
            self._drain_local_locked(now)
            master_raw = self._poll_master_locked(now)
            effective: dict[str, float] = {}
            for host_id in self._host_rates:
                ip = self._host_ips.get(host_id, "")
                m_val = 0.0
                if host_id in master_raw:
                    m_val = max(0.0, float(master_raw[host_id]))
                elif ip and ip in master_raw:
                    m_val = max(0.0, float(master_raw[ip]))
                l_val = max(0.0, float(self._local_q.get(host_id, 0.0)))
                # Take the maximum of Master's live estimate and local optimistic
                # in-flight burst work so same-millisecond bursts are never blind.
                effective[host_id] = max(m_val, l_val)
            source = self._last_source if master_raw else "local_optimistic"
            return effective, source

    def reserve(self, host_work_ms: Mapping[str, float]) -> int:
        """Optimistically reserve work-ms on target host(s); returns release token."""
        with self._lock:
            now = time.monotonic()
            self._drain_local_locked(now)
            token = self._next_token
            self._next_token += 1
            recorded: dict[str, float] = {}
            for host_id, work_ms in host_work_ms.items():
                if host_id not in self._host_rates:
                    continue
                w = max(0.0, float(work_ms))
                self._local_q[host_id] = self._local_q.get(host_id, 0.0) + w
                recorded[host_id] = recorded.get(host_id, 0.0) + w
            self._inflight[token] = recorded
            return token

    def release(self, token: int) -> None:
        """Release remaining optimistic work upon request completion."""
        with self._lock:
            recorded = self._inflight.pop(token, None)
            if not recorded:
                return
            now = time.monotonic()
            self._drain_local_locked(now)
            for host_id, work_ms in recorded.items():
                self._local_q[host_id] = max(
                    0.0, self._local_q.get(host_id, 0.0) - work_ms
                )


# ---------------------------------------------------------------------------
# twin arrival-rate sweep
# ---------------------------------------------------------------------------


def _workload_setup(profile, args):
    """Per-workload active spec, N_1 host set, fastest host, and online MDD_gate(W)."""
    from fogbus6_core.continuum import WORKLOADS, build_state, make_snapshot
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )
    from fogbus6_core.pramana import PramanaGate, feasible_hosts
    from fogbus6_core.twin import evaluate_makespan

    twin_keys, _ = _select_workloads(getattr(args, "workload_filter", ""))
    base_state = build_state(profile)
    base_snapshot = make_snapshot(base_state)
    base_spec = SymbolicAutoTunerPlugin().default_spec()
    gate = PramanaGate()
    mdd_mode = getattr(args, "mdd_mode", "scaled")
    mdd_override = getattr(args, "mdd_ms", None)
    setup = []
    order = {host: idx for idx, host in enumerate(base_state.host_ids)}
    for key in twin_keys:
        workload = WORKLOADS[key]
        graph = workload.graph
        spec = (
            replace(base_spec, tier_mask=dict(workload.tier_constraints))
            if workload.tier_constraints else base_spec
        )
        task_classes = workload.task_classes if workload.tier_constraints else None
        feasibility = feasible_hosts(
            graph, base_snapshot, spec, task_classes=task_classes
        )
        single_hosts = tuple(
            host for host in feasibility.verified_hosts
            if all(host in feasibility.hosts_by_task[task]
                   for task in graph.task_names)
        )
        if not single_hosts:
            single_hosts = tuple(feasibility.verified_hosts)
        fastest = min(
            single_hosts,
            key=lambda host: (-float(base_state.node(host).service_rate),
                              order.get(host, 0)),
        )
        base_fused_ms = float(
            evaluate_makespan(
                graph,
                {t: fastest for t in graph.task_names},
                base_state,
                dispatch_mode="fused",
            ).makespan_ms
        )
        probe_action = gate.decide(
            graph,
            base_snapshot,
            spec=spec,
            mdd_online_ms=0.0,
            task_classes=task_classes,
            fused_host=fastest,
        )
        base_dist_ms = float(probe_action.gate_decision["best_physical_ms"])
        mdd_online_ms = _resolve_mdd_ms(
            base_fused_ms,
            base_dist_ms,
            mdd_mode=mdd_mode,
            mdd_override=mdd_override,
        )
        setup.append({
            "key": key,
            "application": WORKLOAD_ID_TO_APP.get(key, workload.name),
            "workload": workload,
            "graph": graph,
            "spec": spec,
            "task_classes": task_classes,
            "single_hosts": single_hosts,
            "fastest": fastest,
            "compute_ms": dict(graph.compute_ms),
            "total_compute_ms": float(sum(graph.compute_ms.values())),
            "base_fused_ms": round(base_fused_ms, 6),
            "base_dist_ms": round(base_dist_ms, 6),
            "mdd_online_ms": round(mdd_online_ms, 6),
        })
    return base_state, setup


def _schedule_for_rate(rate: float, requests: int, seed: int) -> list[float]:
    """Inter-arrival times in seconds for a homogeneous Poisson process."""
    rng = random.Random(seed)
    return [rng.expovariate(rate) for _ in range(requests)]


def _scenario_twin(profile, args) -> dict[str, Any]:
    """Run the deterministic twin sweep for every requested arrival rate."""
    from fogbus6_core.continuum import make_snapshot
    from fogbus6_core.pramana import PramanaGate
    from fogbus6_core.scheduler import (
        TwinShield,
        reconcile_mode,
        relative_imbalance,
    )
    from fogbus6_core.twin import CapacityModel, evaluate_makespan

    base_state, setup = _workload_setup(profile, args)
    nodes_by_id = {node.host_id: node for node in base_state.nodes}
    order = {host: idx for idx, host in enumerate(base_state.host_ids)}
    rates = _parse_float_list(args.rates)
    requests = int(args.requests if args.requests is not None else args.twin_requests)
    seed = int(args.seed)
    queue_gate_ms = float(getattr(args, "queue_gate_ms", DEFAULT_QUEUE_GATE_MS))
    mdd_mode = str(getattr(args, "mdd_mode", "scaled"))
    # In --twin, default to fastest_pinned for 100% parity with the paper's
    # single-host saturation crossover sweep AND also record always_fuse_least_loaded_n1
    # in every row so both host-selection policies are transparently visible.
    always_fuse_policy = (
        getattr(args, "always_fuse_policy", None) or "fastest_pinned"
    )
    gate = PramanaGate()

    rows = []
    fog_curve = []
    fuse_curve = []

    for rate in rates:
        dts = _schedule_for_rate(rate, requests, seed)
        scenario = []
        for index, dt in enumerate(dts):
            entry = setup[index % len(setup)]
            scenario.append((dt, entry))

        def simulate(policy: str, af_mode: str = always_fuse_policy) -> dict[str, Any]:
            queue = {host: 0.0 for host in base_state.host_ids}
            latencies: list[float] = []
            iotas: list[float] = []
            distributed = 0
            reconcile_reverts = 0
            modes = {"fused": 0, "distributed": 0}
            per_wl_lat: dict[str, list[float]] = {e["key"]: [] for e in setup}
            per_wl_dist: dict[str, int] = {e["key"]: 0 for e in setup}

            for dt, entry in scenario:
                for host_id, node in nodes_by_id.items():
                    queue[host_id] = max(
                        0.0, queue[host_id] - float(node.service_rate) * dt * 1000.0
                    )
                nodes = tuple(
                    replace(node, queue_backlog_ms=float(queue[node.host_id]))
                    for node in base_state.nodes
                )
                state = base_state.advanced(nodes=nodes)
                snapshot = make_snapshot(state)
                graph = entry["graph"]
                demands = entry["compute_ms"]
                mdd_ms = float(entry["mdd_online_ms"])

                if policy == "always_fuse":
                    target = _select_fused_host_n1(
                        entry["single_hosts"],
                        queue,
                        nodes_by_id,
                        order,
                        entry["total_compute_ms"],
                        policy=af_mode,
                        fastest=entry["fastest"],
                    )
                    placement = {task: target for task in graph.task_names}
                    mode = "fused"
                    latency = float(
                        evaluate_makespan(
                            graph, placement, state, dispatch_mode="fused"
                        ).makespan_ms
                    )
                else:
                    shield = TwinShield(
                        snapshot.state,
                        entry["spec"],
                        security=snapshot.security,
                        task_classes=entry["task_classes"],
                        queue_gate_ms=queue_gate_ms,
                    )
                    def admissible_hook(
                        task, partial, _s=shield, _d=demands
                    ):
                        return _s.admissible_hosts(task, partial, _d)
                    fused_pin = (
                        entry["fastest"] if af_mode == "fastest_pinned" else None
                    )
                    action = gate.decide(
                        graph,
                        snapshot,
                        spec=entry["spec"],
                        mdd_online_ms=mdd_ms,
                        task_classes=entry["task_classes"],
                        fused_host=fused_pin,
                        admissible_hosts=admissible_hook,
                    )
                    placement = dict(action.placement.assignment)
                    if action.mode == "fused_fast_path":
                        mode = "fused"
                        latency = float(action.gate_decision["fused_ms"])
                    else:
                        reconciled = reconcile_mode(
                            graph,
                            snapshot,
                            placement,
                            fused_ms=float(action.gate_decision["fused_ms"]),
                            mdd_online_ms=mdd_ms,
                        )
                        single_ok = (
                            float(action.gate_decision.get("single_host_feasible", 1.0))
                            > 0.5
                        )
                        if reconciled["arm"] == "fused" and single_ok:
                            reconcile_reverts += 1
                            target = fused_pin or min(
                                entry["single_hosts"],
                                key=lambda h: (
                                    float(
                                        evaluate_makespan(
                                            graph,
                                            {t: h for t in graph.task_names},
                                            state,
                                            dispatch_mode="fused",
                                        ).makespan_ms
                                    ),
                                    h,
                                ),
                            )
                            placement = {task: target for task in graph.task_names}
                            mode = "fused"
                            latency = float(reconciled["fused_ms"])
                        else:
                            mode = "distributed"
                            distributed += 1
                            per_wl_dist[entry["key"]] += 1
                            latency = float(reconciled["shielded_plan_ms"])
                            for task in graph.topological_order():
                                mask = shield.security_admissible(
                                    task,
                                    task_class=(entry["task_classes"] or {}).get(task),
                                )
                                if placement[task] not in mask:  # pragma: no cover
                                    raise RuntimeError(
                                        f"distributed plan violates shield mask on {task}"
                                    )
                modes[mode] += 1
                latencies.append(float(latency))
                per_wl_lat[entry["key"]].append(float(latency))
                loads = CapacityModel(state).loads(placement, demands)
                iotas.append(float(relative_imbalance(loads)))
                for task, host in placement.items():
                    queue[host] += float(demands[task])

            summary = _summarise_latencies(latencies)
            by_workload = {}
            for entry in setup:
                k = entry["key"]
                w_lats = per_wl_lat[k]
                w_sum = _summarise_latencies(w_lats)
                w_dist = per_wl_dist[k]
                by_workload[k] = {
                    "application": entry["application"],
                    "n": len(w_lats),
                    "distributed_count": w_dist,
                    "distributed_pct": round(100.0 * w_dist / max(1, len(w_lats)), 4),
                    "mdd_online_ms": entry["mdd_online_ms"],
                    "median_ms": w_sum["median_ms"],
                    "p95_ms": w_sum["p95_ms"],
                    "mean_ms": w_sum["mean_ms"],
                }
            return {
                "n": len(latencies),
                "distributed_count": distributed,
                "distributed_pct": round(100.0 * distributed / max(1, len(latencies)), 4),
                "distributed_fraction": round(distributed / max(1, len(latencies)), 6),
                "reconcile_reverts": reconcile_reverts,
                "modes": modes,
                "median_ms": summary["median_ms"],
                "p50_ms": summary["p50_ms"],
                "p95_ms": summary["p95_ms"],
                "p95_wall_ms": summary["p95_wall_ms"],
                "p95_queue_ms": summary["p95_queue_ms"],
                "mean_ms": summary["mean_ms"],
                "max_ms": summary["max_ms"],
                "iota_median": round(statistics.median(iotas), 6) if iotas else None,
                "iota_mean": round(statistics.fmean(iotas), 6) if iotas else None,
                "max_queue_work_ms": round(max(queue.values()), 6) if queue else 0.0,
                "by_workload": by_workload,
            }

        fog = simulate("fogbus6", af_mode=always_fuse_policy)
        fuse = simulate("always_fuse", af_mode=always_fuse_policy)
        fuse_n1 = (
            fuse
            if always_fuse_policy == "least_loaded_n1"
            else simulate("always_fuse", af_mode="least_loaded_n1")
        )
        fuse_pin = (
            fuse
            if always_fuse_policy == "fastest_pinned"
            else simulate("always_fuse", af_mode="fastest_pinned")
        )
        row = {
            "arrivals_per_s": rate,
            "rate_per_s": rate,
            "requests": requests,
            "fogbus6": fog,
            "always_fuse": fuse,
            "always_fuse_least_loaded_n1": fuse_n1,
            "always_fuse_fastest_pinned": fuse_pin,
            "policies": {
                "fogbus6": fog,
                "always_fuse": fuse,
                "always_fuse_least_loaded_n1": fuse_n1,
                "always_fuse_fastest_pinned": fuse_pin,
            },
            "distributed_pct": fog["distributed_pct"],
            "fogbus6_distributed_pct": fog["distributed_pct"],
            "fogbus6_p95_ms": fog["p95_ms"],
            "always_fuse_p95_ms": fuse["p95_ms"],
            "always_fuse_least_loaded_n1_p95_ms": fuse_n1["p95_ms"],
            "always_fuse_fastest_pinned_p95_ms": fuse_pin["p95_ms"],
            "fogbus6_p95_queue_ms": fog["p95_queue_ms"],
            "always_fuse_p95_queue_ms": fuse["p95_queue_ms"],
            "p95_ms": fog["p95_ms"],
            "delta_p95_ms": (
                None if fog["p95_ms"] is None or fuse["p95_ms"] is None
                else round(fuse["p95_ms"] - fog["p95_ms"], 6)
            ),
            "by_workload": fog["by_workload"],
        }
        rows.append(row)
        fog_curve.append(fog["distributed_pct"])
        fuse_curve.append(fuse["p95_ms"])
        print(
            f"  rate={rate:5.1f} req/s fogbus6 dist={fog['distributed_pct']:6.2f}% "
            f"p95={fog['p95_ms']} ms | always_fuse({always_fuse_policy}) "
            f"p95={fuse['p95_ms']} ms | af(n1) p95={fuse_n1['p95_ms']} ms",
            flush=True,
        )

    mdd_by_workload = {e["key"]: e["mdd_online_ms"] for e in setup}
    payload = {
        "experiment": "e21_concurrent_load",
        "mode": "twin",
        "design": {
            "question": (
                "how does concurrent closed-loop arrival load change mode routing, "
                "throughput, host imbalance and tail latency?"
            ),
            "progress": "twin",
            "profile": profile.name,
            "profile_provenance": profile.provenance,
            "workloads": [e["key"] for e in setup],
            "applications": [e["application"] for e in setup],
            "rates_per_s": rates,
            "requests_per_rate": requests,
            "seed": seed,
            "mdd_mode": mdd_mode,
            "mdd_online_ms": (
                float(args.mdd_ms)
                if getattr(args, "mdd_ms", None) is not None
                else mdd_by_workload
            ),
            "mdd_by_workload_ms": mdd_by_workload,
            "queue_gate_ms": queue_gate_ms,
            "always_fuse_policy": always_fuse_policy,
            "queue_model": (
                "host queue q_j in work-ms drains at service_rate_j per ms and "
                "accumulates executed task compute; PramanaGate routes each event "
                "on the current snapshot with workload-scaled MDD_gate(W), "
                "TwinShield(queue_gate_ms=theta_q), and reconcile_mode hysteresis"
            ),
            "provenance": "twin",
        },
        "provenance": provenance({"profile": profile.name}),
        "rates": rates,
        "rows": rows,
        "summary": {
            "rates_per_s": rates,
            "fogbus6_distributed_pct": fog_curve,
            "always_fuse_p95_ms": fuse_curve,
            "always_fuse_least_loaded_n1_p95_ms": [
                row["always_fuse_least_loaded_n1_p95_ms"] for row in rows
            ],
            "always_fuse_fastest_pinned_p95_ms": [
                row["always_fuse_fastest_pinned_p95_ms"] for row in rows
            ],
            "fogbus6_p95_ms": [row["fogbus6_p95_ms"] for row in rows],
            "delta_p95_ms": [row["delta_p95_ms"] for row in rows],
        },
    }
    return payload


# ---------------------------------------------------------------------------
# live concurrency sweep: clean-room reset, persistent sessions, real queues
# ---------------------------------------------------------------------------


def _harvest_iota(fleet, fresh: Mapping[str, list[str]]) -> float | None:
    """Approximate normalized host load imbalance from fresh actor/decision logs."""
    try:
        import fleet_harness as apps

        from fogbus6_core.scheduler import relative_imbalance
        instances = apps.collect_tasks(dict(fresh), fleet)
        if not instances:
            return None
        counts: dict[str, float] = {}
        for inst in instances:
            host = inst.get("host", "unknown")
            counts[host] = counts.get(host, 0.0) + 1.0
        if len(counts) < 2:
            return 0.0
        return round(float(relative_imbalance(counts)), 6)
    except Exception:
        return None


def _route_live_mode(
    arm: str,
    workload_name: str,
    live_queues_ms: Mapping[str, float],
    gate,
    base_state,
    setup_by_key: Mapping[str, dict[str, Any]],
    *,
    queue_gate_ms: float = DEFAULT_QUEUE_GATE_MS,
    always_fuse_policy: str = "least_loaded_n1",
) -> tuple[str, str | None, dict[str, Any]]:
    """Route one live request using real Master ``q_j(t)`` telemetry.

    Returns ``(routed_mode, target_host_or_none, routing_metadata)`` where
    ``routed_mode`` is ``"fused"`` or ``"distributed"``.
    """
    from fogbus6_core.continuum import make_snapshot
    from fogbus6_core.scheduler import TwinShield, reconcile_mode

    key = APP_TO_WORKLOAD_ID.get(
        workload_name,
        "S08" if "Surveillance" in workload_name else "S09",
    )
    entry = setup_by_key[key]
    nodes_by_id = {n.host_id: n for n in base_state.nodes}
    order = {h: idx for idx, h in enumerate(base_state.host_ids)}

    if arm == "always_fuse":
        target = _select_fused_host_n1(
            entry["single_hosts"],
            live_queues_ms,
            nodes_by_id,
            order,
            entry["total_compute_ms"],
            policy=always_fuse_policy,
            fastest=entry["fastest"],
        )
        return "fused", target, {
            "workload_key": key,
            "policy": always_fuse_policy,
            "target_host": target,
            "target_queue_ms": round(float(live_queues_ms.get(target, 0.0)), 4),
            "mdd_online_ms": entry["mdd_online_ms"],
        }

    if arm in ("unshielded_dist", "twinshield_dist"):
        return "distributed", None, {
            "workload_key": key,
            "mdd_online_ms": entry["mdd_online_ms"],
        }

    # FogBus6 arm: price fused vs shielded distributed on live Master q_j(t).
    try:
        nodes = tuple(
            replace(
                node,
                queue_backlog_ms=max(0.0, float(live_queues_ms.get(node.host_id, 0.0))),
            )
            for node in base_state.nodes
        )
        state = base_state.advanced(nodes=nodes)
        snapshot = make_snapshot(state)
        graph = entry["graph"]
        demands = entry["compute_ms"]
        mdd_ms = float(entry["mdd_online_ms"])
        shield = TwinShield(
            snapshot.state,
            entry["spec"],
            security=snapshot.security,
            task_classes=entry["task_classes"],
            queue_gate_ms=queue_gate_ms,
        )
        def admissible_hook(task, partial, _s=shield, _d=demands):
            return _s.admissible_hosts(task, partial, _d)
        fused_pin = (
            entry["fastest"] if always_fuse_policy == "fastest_pinned" else None
        )
        action = gate.decide(
            graph,
            snapshot,
            spec=entry["spec"],
            mdd_online_ms=mdd_ms,
            task_classes=entry["task_classes"],
            fused_host=fused_pin,
            admissible_hosts=admissible_hook,
        )
        placement = dict(action.placement.assignment)
        reconciled_override = False
        if action.mode == "fused_fast_path":
            routed_mode = "fused"
            target_host = next(iter(placement.values()), entry["fastest"])
        else:
            reconciled = reconcile_mode(
                graph,
                snapshot,
                placement,
                fused_ms=float(action.gate_decision["fused_ms"]),
                mdd_online_ms=mdd_ms,
            )
            single_ok = (
                float(action.gate_decision.get("single_host_feasible", 1.0)) > 0.5
            )
            if reconciled["arm"] == "fused" and single_ok:
                routed_mode = "fused"
                reconciled_override = True
                target_host = _select_fused_host_n1(
                    entry["single_hosts"],
                    live_queues_ms,
                    nodes_by_id,
                    order,
                    entry["total_compute_ms"],
                    policy="least_loaded_n1",
                    fastest=entry["fastest"],
                )
            else:
                routed_mode = "distributed"
                target_host = None
        return routed_mode, target_host, {
            "workload_key": key,
            "mdd_online_ms": mdd_ms,
            "mode_gain_ms": round(float(action.gate_decision["mode_gain_ms"]), 4),
            "fused_ms": round(float(action.gate_decision["fused_ms"]), 4),
            "best_physical_ms": round(
                float(action.gate_decision["best_physical_ms"]), 4
            ),
            "reconciled_override": reconciled_override,
            "target_host": target_host,
            "placement_hosts": sorted(set(placement.values())),
        }
    except Exception as exc:
        return "fused", entry["fastest"], {
            "workload_key": key,
            "fallback_error": f"{type(exc).__name__}: {exc}",
        }


def _applications_for(arm: str, workload_name: str, routed_mode: str) -> str:
    from fleet_harness import fused_name
    return fused_name(workload_name) if routed_mode == "fused" else workload_name


def _arm_fleet_config(
    arm: str,
    *,
    always_fuse_policy: str,
    fastest_n1_host: str,
    wait_timeout: int,
    heartbeat_sec: float,
) -> tuple[str, dict[str, str]]:
    """Return ``(scheduler_name, env_overrides)`` for clean-room arm startup."""
    env = dict(os.environ)
    env["WAIT_TIMEOUT"] = str(int(wait_timeout))
    env["FB6_HEARTBEAT_SEC"] = str(float(heartbeat_sec))
    env.pop("FIXED_HOST_TARGET", None)
    if arm == "always_fuse":
        if always_fuse_policy == "fastest_pinned":
            env["FIXED_HOST_TARGET"] = fastest_n1_host
            return "FixedHost", env
        return "HEFT", env
    if arm == "unshielded_dist":
        return "Random", env
    return "HEFT", env


def _verify_zero_lingering_processes(hosts_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify 0 lingering ``user.py`` / ``taskExecutor.py`` processes across fleet."""
    import fleet_logs

    key = fleet_logs.SSH_KEY
    counts: dict[str, int] = {}
    check_cmd = (
        'u=$(id -un); '
        'pkill -9 -u "$u" -f \'[u]ser.py\' 2>/dev/null || true; '
        'pkill -9 -u "$u" -f \'[t]askExecutor.py\' 2>/dev/null || true; '
        'pgrep -u "$u" -f \'([u]ser\\.py|[t]askExecutor\\.py)\' 2>/dev/null | wc -l'
    )
    for row in hosts_rows:
        name = str(row["name"])
        target = str(row.get("ssh_target") or row["ip"])
        is_alias = bool(target) and not target[0].isdigit() and "@" not in target
        if is_alias:
            identity: list[str] = []
            dest = target
        else:
            identity = ["-i", key] if str(key).strip() else []
            dest = target if "@" in target else f"{fleet_logs.REMOTE_USER}@{target}"
        proc = subprocess.run(
            [
                "ssh", "-n", *identity,
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=20",
                "-o", "StrictHostKeyChecking=accept-new",
                dest,
                check_cmd,
            ],
            capture_output=True, text=True, timeout=30,
        )
        raw = proc.stdout.strip().splitlines()
        try:
            cnt = int(raw[-1].strip()) if raw else -1
        except ValueError:
            cnt = -1
        counts[name] = cnt
    clean = all(v == 0 for v in counts.values()) and bool(counts)
    return {"clean_verified": clean, "lingering_by_host": counts}


def _clean_room_reset(
    arm: str,
    *,
    args: argparse.Namespace,
    always_fuse_policy: str,
    fastest_n1_host: str,
) -> tuple[Any, dict[str, Any]]:
    """Stop, clean, verify 0 lingering processes, and restart the fleet cleanly."""
    import fleet_logs
    from fleet_harness import upload_helper
    from fleet_logs import Fleet

    fleet_script = Path(
        os.environ.get("FB6_FLEET_SCRIPT", str(HOSTS_DIR / "deploy_cluster.sh"))
    )
    actors_file = str(
        getattr(args, "actors", "")
        or os.environ.get("FB6_ACTORS_FILE", str(HOSTS_DIR / "actors-fb6.tsv"))
    )
    scheduler, env = _arm_fleet_config(
        arm,
        always_fuse_policy=always_fuse_policy,
        fastest_n1_host=fastest_n1_host,
        wait_timeout=int(getattr(args, "wait_timeout", 60)),
        heartbeat_sec=float(getattr(args, "heartbeat_sec", DEFAULT_HEARTBEAT_SEC)),
    )
    subprocess.run(
        ["bash", str(fleet_script), "stop", "--actors", actors_file],
        env=env, capture_output=True, text=True, timeout=180, check=False,
    )
    subprocess.run(
        ["bash", str(fleet_script), "clean", "--actors", actors_file],
        env=env, capture_output=True, text=True, timeout=180, check=False,
    )
    hosts_rows = fleet_logs.host_rows()
    verify = _verify_zero_lingering_processes(hosts_rows)
    if not verify["clean_verified"]:
        time.sleep(1.0)
        verify = _verify_zero_lingering_processes(hosts_rows)
    if not verify["clean_verified"]:
        raise RuntimeError(
            f"clean-room verification failed for arm={arm}: {verify}"
        )
    start_proc = subprocess.run(
        [
            "bash", str(fleet_script), "start",
            "--scheduler", scheduler, "--actors", actors_file,
        ],
        env=env, capture_output=True, text=True, timeout=300, check=False,
    )
    if start_proc.returncode != 0:
        raise RuntimeError(
            f"deploy_cluster.sh start failed for arm={arm} (scheduler={scheduler}): "
            f"{start_proc.stderr[-400:]}"
        )
    fleet = Fleet()
    upload_helper(fleet)
    fleet.harvest()
    return fleet, {
        "scheduler": scheduler,
        "wait_timeout": int(getattr(args, "wait_timeout", 60)),
        "heartbeat_sec": float(getattr(args, "heartbeat_sec", DEFAULT_HEARTBEAT_SEC)),
        "fixed_host_target": env.get("FIXED_HOST_TARGET"),
        "run_id": fleet.rid,
        **verify,
    }


def run_persistent_batch(
    fleet,
    application: str,
    port: int,
    count: int,
    timeout: int,
    *,
    legacy_oneshot: bool = False,
) -> list[dict[str, Any]]:
    """Run ``count`` requests over one persistent User session via ``req.sh``."""
    import fleet_logs

    master_ip = fleet_logs.master_ip()
    legacy_env = "LEGACY_ONESHOT=1 FB6_LEGACY_ONESHOT_POLL=1 " if legacy_oneshot else ""
    out = fleet.ssh(
        master_ip,
        f"REMOTE_USER={fleet_logs.REMOTE_USER} MASTER_IP={master_ip} "
        f"ROOT={fleet_logs.REMOTE_ROOT} RUN_TAG={fleet.rid} "
        f"BATCH_REQUESTS={int(count)} {legacy_env}"
        f"sh {fleet_logs.REMOTE_ROOT}/scripts/req.sh "
        f"{application} {port} {timeout} {int(count)}",
        timeout=max(int(timeout) + 30, 120),
    )
    results: list[dict[str, Any]] = []
    for line in out.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "session_result":
            results.append({
                "ok": bool(row.get("ok", True)),
                "seq": row.get("seq"),
                "request_id": row.get("request_id"),
                "data_plane_ms": row.get("elapsed_ms"),
                "total_ms": row.get("elapsed_ms"),
            })
    return results


class PersistentSessionClient:
    """Interactive SSH-backed persistent ``user.py --persistentSession`` process.

    Registers once with Master on a dedicated disjoint port and executes
    subsequent requests by writing one JSON line to stdin and reading one
    ``session_result`` JSON line from stdout, eliminating per-request User
    registration and ``systemd-run`` overhead.
    """

    def __init__(
        self,
        fleet,
        application: str,
        port: int,
        *,
        timeout: int = 90,
        legacy_oneshot: bool = False,
        control_path: str | None = None,
    ) -> None:
        import fleet_logs

        self._fleet = fleet
        self.application = application
        self.port = int(port)
        self.timeout = int(timeout)
        self.control_path = str(control_path) if control_path else None
        master_ip = fleet_logs.master_ip()
        root = fleet_logs.REMOTE_ROOT
        src = f"{root}/containers/user/sources"
        legacy_flag = "--legacy-oneshot" if legacy_oneshot else ""
        legacy_env = "FB6_LEGACY_ONESHOT_POLL=1 " if legacy_oneshot else ""
        remote_cmd = (
            f"cd {shlex.quote(src)} && exec env {legacy_env}"
            f"python3 -u user.py --bindIP {shlex.quote(master_ip)} "
            f"--bindPort {self.port} --masterIP {shlex.quote(master_ip)} "
            f"--masterPort 5001 --domainName fogbus2 "
            f"--certFile {shlex.quote(root + '/certs/server.crt')} "
            f"--keyFile {shlex.quote(root + '/certs/server.key')} "
            f"--applicationName {shlex.quote(application)} "
            f"--persistentSession {legacy_flag}"
        )
        identity = ["-i", fleet.key] if str(fleet.key).strip() else []
        mux_opts = (
            [
                "-o", "ControlMaster=auto",
                "-o", f"ControlPath={self.control_path}",
                "-o", "ControlPersist=120s",
            ]
            if self.control_path
            else []
        )
        ssh_cmd = [
            "ssh", *identity,
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=20",
            "-o", "StrictHostKeyChecking=accept-new",
            *mux_opts,
            f"{fleet_logs.REMOTE_USER}@{master_ip}",
            remote_cmd,
        ]
        self.ssh_cmd = list(ssh_cmd)
        self._proc = subprocess.Popen(
            ssh_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._lock = threading.Lock()
        self._seq = 0

    def submit(self, seed: int, timeout: int | None = None) -> dict[str, Any]:
        """Submit one request over the open session and return its timing record."""
        wait_s = int(timeout if timeout is not None else self.timeout)
        with self._lock:
            if self._proc.poll() is not None or self._proc.stdin is None or self._proc.stdout is None:
                return {"ok": False, "detail": "persistent session process exited"}
            self._seq += 1
            req_id = f"p{self.port}-{self._seq}"
            payload = json.dumps({
                "seed": int(seed),
                "requestID": req_id,
                "keepSessionOpen": True,
            })
            started = time.perf_counter()
            try:
                self._proc.stdin.write(payload + "\n")
                self._proc.stdin.flush()
            except OSError as exc:
                return {"ok": False, "detail": f"stdin write failed: {exc}"}

            fd = self._proc.stdout.fileno()
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:
                remaining = max(0.05, deadline - time.monotonic())
                ready, _, _ = select.select([fd], [], [], remaining)
                if not ready:
                    break
                line = self._proc.stdout.readline()
                if not line:
                    return {"ok": False, "detail": "EOF from persistent session"}
                stripped = line.strip()
                if not stripped.startswith("{"):
                    continue
                try:
                    msg = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if msg.get("event") == "session_result":
                    elapsed_ms = float(msg.get("elapsed_ms", (time.perf_counter() - started) * 1000.0))
                    wall_ms = (time.perf_counter() - started) * 1000.0
                    return {
                        "ok": bool(msg.get("ok", True)),
                        "request_id": msg.get("request_id", req_id),
                        "data_plane_ms": round(elapsed_ms, 3),
                        "setup_ms": round(max(0.0, wall_ms - elapsed_ms), 3),
                        "total_ms": round(wall_ms, 3),
                    }
            return {
                "ok": False,
                "detail": f"timeout waiting for persistent session on port {self.port} after {wait_s}s",
            }

    def close(self) -> None:
        with self._lock:
            stdin = self._proc.stdin
            stdout = self._proc.stdout
            if stdin is not None and not stdin.closed:
                try:
                    stdin.write("EXIT\n")
                    stdin.flush()
                except OSError:
                    pass
                try:
                    stdin.close()
                except OSError:
                    pass
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            if stdout is not None and not stdout.closed:
                try:
                    stdout.close()
                except OSError:
                    pass


def _target_applications_for_arm(
    arm: str, active_live_apps: Sequence[str]
) -> list[str]:
    """Return every deduplicated application name ``arm`` may submit for ``active_live_apps``."""
    modes = (
        ("fused",)
        if arm == "always_fuse"
        else (
            ("distributed",)
            if arm in ("unshielded_dist", "twinshield_dist")
            else ("fused", "distributed")
        )
    )
    apps: list[str] = []
    seen: set[str] = set()
    for workload in active_live_apps:
        for mode in modes:
            app = _applications_for(arm, workload, mode)
            if app not in seen:
                seen.add(app)
                apps.append(app)
    return apps


def _open_ssh_control_master(fleet, control_path: str, timeout: int = 20) -> None:
    """Establish one shared SSH ControlMaster connection before spawning workers."""
    import fleet_logs

    master_ip = fleet_logs.master_ip()
    identity = ["-i", fleet.key] if str(fleet.key).strip() else []
    cmd = [
        "ssh", "-n", *identity,
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={int(timeout)}",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ControlMaster=auto",
        "-o", f"ControlPath={control_path}",
        "-o", "ControlPersist=120s",
        f"{fleet_logs.REMOTE_USER}@{master_ip}",
        "true",
    ]
    subprocess.run(cmd, capture_output=True, text=True, timeout=max(int(timeout) + 5, 25), check=False)


def _close_ssh_control_master(fleet, control_path: str) -> None:
    """Tear down a shared SSH ControlMaster socket cleanly (best effort)."""
    import fleet_logs

    master_ip = fleet_logs.master_ip()
    identity = ["-i", fleet.key] if str(fleet.key).strip() else []
    cmd = [
        "ssh", *identity,
        "-O", "exit",
        "-o", f"ControlPath={control_path}",
        f"{fleet_logs.REMOTE_USER}@{master_ip}",
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
    except Exception:
        pass


def prewarm_sessions(
    fleet,
    concurrency: int,
    applications: Sequence[str],
    *,
    timeout: int = 90,
    control_path: str | None = None,
    bootstrap_master: bool = True,
    client_cls=PersistentSessionClient,
) -> tuple[dict[int, dict[str, Any]], dict[int, int]]:
    """Pre-create and pre-handshake all worker ``PersistentSessionClient`` tunnels.

    Called strictly before the timed cell barrier so concurrent worker threads
    never race unauthenticated SSH handshakes against OpenSSH's default
    ``MaxStartups=10:30:100`` limit.
    """
    unique_apps: list[str] = []
    seen: set[str] = set()
    for app in applications:
        if app not in seen:
            seen.add(app)
            unique_apps.append(app)
    if control_path and bootstrap_master and client_cls is PersistentSessionClient:
        _open_ssh_control_master(fleet, control_path)
    worker_sessions: dict[int, dict[str, Any]] = {}
    next_slots: dict[int, int] = {}
    for worker_id in range(int(concurrency)):
        sessions: dict[str, Any] = {}
        slot_idx = 0
        for app in unique_apps:
            slot_port = port_for(worker_id, slot_idx)
            slot_idx += 1
            sessions[app] = client_cls(
                fleet,
                app,
                slot_port,
                timeout=timeout,
                control_path=control_path,
            )
        worker_sessions[worker_id] = sessions
        next_slots[worker_id] = slot_idx
    return worker_sessions, next_slots


def _counterbalanced_blocks(
    arms: Sequence[str],
    levels: Sequence[int],
    trials: int,
) -> list[tuple[int, str, int]]:
    """Build counterbalanced ``(trial_idx, arm, concurrency)`` execution order.

    Rotates the arm order across trial blocks and alternates ascending/descending
    concurrency sweeps on odd trials to balance temporal/thermal drift.
    """
    schedule: list[tuple[int, str, int]] = []
    arm_list = list(arms)
    level_list = list(levels)
    for trial in range(max(1, int(trials))):
        shift = trial % max(1, len(arm_list))
        rotated_arms = arm_list[shift:] + arm_list[:shift]
        ordered_levels = level_list if (trial % 2 == 0) else list(reversed(level_list))
        for arm in rotated_arms:
            for c in ordered_levels:
                schedule.append((trial, arm, c))
    return schedule


def _summarise_live_records(
    records: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    concurrency: int,
    trial: int,
    elapsed_span: float | None,
    clean_meta: Mapping[str, Any] | None,
    always_fuse_policy: str,
    mdd_mode: str,
    queue_gate_ms: float,
    persistent_session: bool,
) -> dict[str, Any]:
    timed = [r for r in records if not r["warm"]]
    ok_timed = [r for r in timed if r["ok"]]
    wall_values = [r["wall_s"] for r in ok_timed]
    data_values = [r["data_ms"] for r in ok_timed if r["data_ms"] is not None]
    iota_values = [r["iota"] for r in ok_timed if r["iota"] is not None]
    fog_q_max_values = [r.get("fog_queue_max_ms") for r in timed if r.get("fog_queue_max_ms") is not None]
    fog_q_sum_values = [r.get("fog_queue_sum_ms") for r in timed if r.get("fog_queue_sum_ms") is not None]
    n1_q_sum_values = [r.get("n1_queue_sum_ms") for r in timed if r.get("n1_queue_sum_ms") is not None]
    throughput = (
        round(len(ok_timed) / elapsed_span, 4)
        if elapsed_span and elapsed_span > 0.0
        else None
    )
    distributed_count = sum(1 for r in ok_timed if r["routed_mode"] == "distributed")

    by_workload: dict[str, dict[str, Any]] = {}
    seen_workloads = sorted({str(r["workload"]) for r in timed})
    for wl_name in seen_workloads:
        wl_key = APP_TO_WORKLOAD_ID.get(wl_name, wl_name)
        w_timed = [r for r in timed if r["workload"] == wl_name]
        w_ok = [r for r in w_timed if r["ok"]]
        w_dist = sum(1 for r in w_ok if r["routed_mode"] == "distributed")
        by_workload[wl_key] = {
            "application": wl_name,
            "n_timed": len(w_ok),
            "attempted_timed": len(w_timed),
            "distributed_count": w_dist,
            "distributed_pct": round(100.0 * w_dist / max(1, len(w_ok)), 4),
            "routed_distributed_pct": round(
                100.0 * sum(1 for r in w_timed if r["routed_mode"] == "distributed")
                / max(1, len(w_timed)),
                4,
            ),
            "wall_s": _summarise_latencies([r["wall_s"] for r in w_ok]),
            "data_ms": _summarise_latencies(
                [r["data_ms"] for r in w_ok if r["data_ms"] is not None]
            ),
        }

    return {
        "trial": trial,
        "arm": arm,
        "concurrency": concurrency,
        "n_timed": len(ok_timed),
        "attempted_timed": len(timed),
        "throughput_req_per_s": throughput,
        "wall_s": _summarise_latencies(wall_values),
        "data_ms": _summarise_latencies(data_values),
        "distributed_count": distributed_count,
        "distributed_pct": round(100.0 * distributed_count / max(1, len(ok_timed)), 4),
        "routed_distributed_pct": round(
            100.0 * sum(1 for r in timed if r["routed_mode"] == "distributed")
            / max(1, len(timed)),
            4,
        ),
        "iota_mean": round(statistics.fmean(iota_values), 6) if iota_values else None,
        "iota_median": round(statistics.median(iota_values), 6) if iota_values else None,
        "live_queues_ms": {
            "fog_max_ms": _summarise_latencies(fog_q_max_values),
            "fog_sum_ms": _summarise_latencies(fog_q_sum_values),
            "n1_sum_ms": _summarise_latencies(n1_q_sum_values),
        },
        "by_workload": by_workload,
        "always_fuse_policy": always_fuse_policy,
        "mdd_mode": mdd_mode,
        "queue_gate_ms": queue_gate_ms,
        "persistent_session": persistent_session,
        "clean_room": dict(clean_meta) if clean_meta else None,
    }


def run_live(args: argparse.Namespace, out: Path) -> dict[str, Any]:
    import fleet_logs
    from fleet_harness import one_request, upload_helper
    from fleet_logs import Fleet

    from fogbus6_core.pramana import PramanaGate

    profile = load_continuum_profile(args.profile)
    host_ips = load_profile_host_ips(args.profile)
    base_state, setup = _workload_setup(profile, args)
    setup_by_key = {entry["key"]: entry for entry in setup}
    _, active_live_apps = _select_workloads(getattr(args, "workload_filter", ""))

    gate = PramanaGate()
    levels = _parse_int_list(args.concurrency)
    arms = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    requests = int(args.requests if args.requests is not None else args.live_requests)
    warmup = int(args.warmup if args.warmup is not None else args.live_warmup)
    trials = max(1, int(getattr(args, "trials", 1)))
    clean_room = bool(getattr(args, "clean_room", True))
    persistent_session = bool(getattr(args, "persistent_session", True))
    queue_gate_ms = float(getattr(args, "queue_gate_ms", DEFAULT_QUEUE_GATE_MS))
    mdd_mode = str(getattr(args, "mdd_mode", "scaled"))
    always_fuse_policy = (
        getattr(args, "always_fuse_policy", None) or "least_loaded_n1"
    )
    fastest_n1_host = setup[0]["fastest"] if setup else base_state.host_ids[0]
    fastest_n1_target = host_ips.get(fastest_n1_host, fastest_n1_host)
    schedule = _counterbalanced_blocks(arms, levels, trials)

    fleet: Any = None
    if not clean_room:
        fleet = Fleet()
        upload_helper(fleet)
        fleet.harvest()

    master_ip = fleet_logs.master_ip()
    host_rates = {n.host_id: float(n.service_rate) for n in base_state.nodes}
    queue_tracker = LiveQueueTracker(
        master_ip=master_ip,
        master_port=int(getattr(args, "master_port", DEFAULT_MASTER_PORT)),
        host_rates=host_rates,
        host_ips=host_ips,
        live_queue_json=getattr(args, "live_queue_json", None),
    )

    mdd_by_workload = {e["key"]: e["mdd_online_ms"] for e in setup}
    result = ResultSet(
        experiment="e21_concurrent_load",
        design={
            "question": (
                "how do concurrent requests change latency, throughput, "
                "mode distribution and host imbalance?"
            ),
            "progress": "live",
            "concurrency_levels": levels,
            "arms": arms,
            "trials": trials,
            "counterbalanced_schedule": [
                {"trial": t, "arm": a, "concurrency": c}
                for t, a, c in schedule
            ],
            "clean_room_reset": clean_room,
            "persistent_session": persistent_session,
            "always_fuse_policy": always_fuse_policy,
            "warmup_per_concurrency": warmup,
            "requests_per_concurrency": requests,
            "workloads": list(active_live_apps),
            "workload_ids": [e["key"] for e in setup],
            "port_blocks": {
                "first": FIRST_PORT, "last": LAST_PORT,
                "ports_per_worker": PORTS_PER_WORKER,
            },
            "profile": profile.name,
            "mdd_mode": mdd_mode,
            "mdd_online_ms": (
                float(args.mdd_ms)
                if getattr(args, "mdd_ms", None) is not None
                else mdd_by_workload
            ),
            "mdd_by_workload_ms": mdd_by_workload,
            "queue_gate_ms": queue_gate_ms,
            "queue_source": "master_tcp_actors_count_and_local_optimistic",
        },
    )

    try:
        for trial_idx, arm, c in schedule:
            if c < 1 or c > MAX_WORKERS:
                raise SystemExit(
                    f"concurrency {c} outside 1..{MAX_WORKERS} supported by the "
                    "disjoint user-port blocks 50101..50200"
                )
            clean_meta: dict[str, Any] | None = None
            if clean_room:
                fleet, clean_meta = _clean_room_reset(
                    arm,
                    args=args,
                    always_fuse_policy=always_fuse_policy,
                    fastest_n1_host=fastest_n1_target,
                )
            queue_tracker.reset()

            jobs: Queue[tuple[int, bool]] = Queue()
            for index in range(warmup + requests):
                jobs.put((index, index < warmup))
            records: list[dict[str, Any]] = []
            lock = threading.Lock()
            timed_start: list[float] = []
            timed_end: list[float] = []

            mux_dir: str | None = None
            control_path: str | None = None
            prewarmed_sessions: dict[int, dict[str, PersistentSessionClient]] = {}
            prewarmed_slots: dict[int, int] = {}
            try:
                if persistent_session:
                    mux_dir = tempfile.mkdtemp(prefix="fb6-ssh-mux-")
                    control_path = os.path.join(mux_dir, "ctrl.sock")
                    target_apps = _target_applications_for_arm(arm, active_live_apps)
                    prewarmed_sessions, prewarmed_slots = prewarm_sessions(
                        fleet,
                        c,
                        target_apps,
                        timeout=args.timeout,
                        control_path=control_path,
                    )

                cell_started = time.perf_counter()

                def worker(worker_id: int) -> None:
                    sequence = 0
                    sessions: dict[str, PersistentSessionClient] = prewarmed_sessions.setdefault(
                        worker_id, {}
                    )
                    next_slot = prewarmed_slots.get(worker_id, 0)
                    try:
                        while True:
                            try:
                                index, warm = jobs.get_nowait()
                            except Exception:
                                return
                            workload = active_live_apps[index % len(active_live_apps)]
                            wl_key = APP_TO_WORKLOAD_ID.get(workload, "S09")
                            entry = setup_by_key[wl_key]
                            live_q, q_source = queue_tracker.snapshot_queues_ms()
                            routed_mode, target_host, route_meta = _route_live_mode(
                                arm,
                                workload,
                                live_q,
                                gate,
                                base_state,
                                setup_by_key,
                                queue_gate_ms=queue_gate_ms,
                                always_fuse_policy=always_fuse_policy,
                            )
                            application = _applications_for(arm, workload, routed_mode)

                            # Reserve local optimistic work so simultaneous same-ms
                            # arrivals immediately reflect in-flight load.
                            if routed_mode == "fused" and target_host:
                                reserve_map = {target_host: entry["total_compute_ms"]}
                            else:
                                hosts = route_meta.get("placement_hosts") or list(
                                    entry["single_hosts"]
                                )
                                share = entry["total_compute_ms"] / max(1, len(hosts))
                                reserve_map = {h: share for h in hosts}
                            q_token = queue_tracker.reserve(reserve_map)

                            started = time.perf_counter()
                            port = port_for(worker_id, sequence)
                            try:
                                if persistent_session:
                                    client = sessions.get(application)
                                    if client is None:
                                        slot_port = port_for(worker_id, next_slot)
                                        next_slot += 1
                                        client = PersistentSessionClient(
                                            fleet,
                                            application,
                                            slot_port,
                                            timeout=args.timeout,
                                            control_path=control_path,
                                        )
                                        sessions[application] = client
                                    port = client.port
                                    outcome = client.submit(
                                        seed=index + 1, timeout=args.timeout
                                    )
                                    if not outcome.get("ok"):
                                        broken = sessions.pop(application, None)
                                        if broken is not None:
                                            broken.close()
                                else:
                                    sequence += 1
                                    outcome = one_request(
                                        fleet, application, port, args.timeout
                                    )
                            except Exception as error:  # noqa: BLE001
                                outcome = {
                                    "ok": False,
                                    "detail": f"{type(error).__name__}: {error}",
                                }
                            finally:
                                queue_tracker.release(q_token)

                            elapsed = time.perf_counter() - started
                            if not warm:
                                with lock:
                                    timed_start.append(max(started, cell_started))
                                    timed_end.append(started + elapsed)
                            record = {
                                "trial_block": trial_idx,
                                "arm": arm,
                                "concurrency": c,
                                "worker_id": worker_id,
                                "port": port,
                                "trial": index,
                                "warm": warm,
                                "workload": workload,
                                "workload_key": wl_key,
                                "application": application,
                                "routed_mode": routed_mode,
                                "target_host": target_host,
                                "queue_source": q_source,
                                "live_queues_ms": {
                                    h: round(float(v), 3) for h, v in live_q.items()
                                },
                                "fog_queue_max_ms": round(
                                    max(
                                        (float(v) for h, v in live_q.items() if h.startswith("fog")),
                                        default=0.0,
                                    ),
                                    3,
                                ),
                                "fog_queue_sum_ms": round(
                                    sum(float(v) for h, v in live_q.items() if h.startswith("fog")),
                                    3,
                                ),
                                "n1_queue_sum_ms": round(
                                    sum(float(live_q.get(h, 0.0)) for h in entry["single_hosts"]),
                                    3,
                                ),
                                "route_meta": route_meta,
                                "ok": bool(outcome.get("ok")),
                                "wall_s": round(elapsed, 6),
                                "data_ms": outcome.get("data_plane_ms"),
                                "setup_ms": outcome.get("setup_ms"),
                                "total_ms": outcome.get("total_ms"),
                                "iota": None,
                            }
                            if outcome.get("ok") and not persistent_session:
                                with lock:
                                    try:
                                        fresh = fleet.harvest()
                                        record["iota"] = _harvest_iota(fleet, fresh)
                                    except Exception:
                                        pass
                            with lock:
                                records.append(record)
                            if args.settle > 0 and not warm:
                                time.sleep(args.settle)
                    finally:
                        for client in list(sessions.values()):
                            client.close()
                        sessions.clear()

                with ThreadPoolExecutor(max_workers=c) as pool:
                    futures = [pool.submit(worker, worker_id) for worker_id in range(c)]
                    for future in futures:
                        future.result()
            finally:
                for sessions_map in prewarmed_sessions.values():
                    for client in list(sessions_map.values()):
                        client.close()
                    sessions_map.clear()
                if control_path is not None and fleet is not None:
                    _close_ssh_control_master(fleet, control_path)
                if mux_dir is not None:
                    shutil.rmtree(mux_dir, ignore_errors=True)

            if persistent_session and fleet is not None:
                try:
                    fresh = fleet.harvest()
                    cell_iota = _harvest_iota(fleet, fresh)
                    if cell_iota is not None:
                        for rec in records:
                            if not rec["warm"] and rec["ok"] and rec["iota"] is None:
                                rec["iota"] = cell_iota
                except Exception:
                    pass

            elapsed_span = (
                max(timed_end) - min(timed_start)
                if timed_start and timed_end and max(timed_end) > min(timed_start)
                else None
            )
            summary = _summarise_live_records(
                records,
                arm=arm,
                concurrency=c,
                trial=trial_idx,
                elapsed_span=elapsed_span,
                clean_meta=clean_meta,
                always_fuse_policy=always_fuse_policy,
                mdd_mode=mdd_mode,
                queue_gate_ms=queue_gate_ms,
                persistent_session=persistent_session,
            )
            result.header.setdefault("summary", []).append(summary)
            for record in records:
                result.add(record)
            print(
                f"  [trial {trial_idx + 1}/{trials}] {arm:16s} C={c:2d} "
                f"throughput={summary['throughput_req_per_s']} req/s "
                f"dist={summary['distributed_pct']:.1f}%",
                flush=True,
            )
            _write_live_partial(out, result, partial=True)
    finally:
        queue_tracker.close()

    payload = result.to_dict()
    payload.update({"experiment": "e21_concurrent_load", "mode": "live"})
    payload["provenance"]["timestamp"] = datetime.now(UTC).isoformat(
        timespec="seconds"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def _write_live_partial(out: Path, result: ResultSet, *, partial: bool) -> None:
    payload = result.to_dict()
    payload.update({
        "experiment": "e21_concurrent_load",
        "mode": "live",
        "partial": partial,
    })
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------


def merge_reports(live_path: Path, twin_path: Path, out: Path) -> dict[str, Any]:
    live = json.loads(live_path.read_text()) if live_path.exists() else None
    twin = json.loads(twin_path.read_text()) if twin_path.exists() else None
    if live is None and twin is None:
        raise SystemExit(
            f"neither live ({live_path}) nor twin ({twin_path}) envelope exists"
        )
    live_summary = (
        (live or {}).get("header", {}).get("summary", [])
        if isinstance((live or {}).get("header"), dict)
        else (live or {}).get("summary", [])
    )
    payload: dict[str, Any] = {
        "experiment": "e21_concurrent_load",
        "mode": "merged",
        "design": {
            "question": (
                "concurrent closed-loop load scaling and Poisson arrival mode shift"
            ),
            "progress": "merged",
            "sources": {
                "live": str(live_path) if live is not None else None,
                "twin": str(twin_path) if twin is not None else None,
            },
            "live_arms": ["always_fuse", "unshielded_dist",
                          "twinshield_dist", "fogbus6"],
            "twin_arms": ["always_fuse", "fogbus6"],
        },
        "provenance": provenance(),
        "live": live,
        "twin": twin,
        "rows": (live or {}).get("rows", []) + (twin or {}).get("rows", []),
        "live_summary": live_summary,
        "twin_summary": (twin or {}).get("summary", {}),
        "summary": {
            "live": live_summary,
            "twin": (twin or {}).get("summary", {}),
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="run the concurrent closed-loop live campaign")
    parser.add_argument("--twin", action="store_true",
                        help="run the Poisson arrival-rate twin sweep")
    parser.add_argument("--merge", action="store_true",
                        help="merge live and twin envelopes")
    parser.add_argument("--concurrency", default=DEFAULT_CONCURRENCY)
    parser.add_argument("--rates", default=DEFAULT_RATES)
    parser.add_argument("--requests", type=int, default=None,
                        help="override requests per cell (live default 60, twin 1000)")
    parser.add_argument("--warmup", type=int, default=None,
                        help="override live warm-up count (default 10)")
    parser.add_argument("--live-requests", type=int, default=DEFAULT_LIVE_REQUESTS)
    parser.add_argument("--live-warmup", type=int, default=DEFAULT_LIVE_WARMUP)
    parser.add_argument("--twin-requests", type=int, default=DEFAULT_TWIN_REQUESTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument(
        "--mdd-mode",
        choices=("scaled", "fixed", "legacy"),
        default="scaled",
        help="online MDD_gate policy: scaled=workload_scaled_gate_mdd_ms, "
             "fixed=heteroscedastic global 19.385 ms, legacy=1.457 ms",
    )
    parser.add_argument(
        "--mdd-ms",
        type=float,
        default=None,
        help="explicit online MDD override in ms (overrides --mdd-mode)",
    )
    parser.add_argument(
        "--queue-gate-ms",
        type=float,
        default=DEFAULT_QUEUE_GATE_MS,
        help="TwinShield Stage-2 fast-tier queue activation threshold theta_q (ms)",
    )
    parser.add_argument(
        "--always-fuse-policy",
        choices=("least_loaded_n1", "fastest_pinned"),
        default=None,
        help="host selection for always_fuse (default: least_loaded_n1 in --live, "
             "fastest_pinned in --twin with least_loaded_n1 also recorded)",
    )
    parser.add_argument(
        "--workload-filter",
        default="",
        help="comma-separated workload IDs or app names (e.g. 'S09' or 'CameraCapturePipeline6')",
    )
    parser.add_argument(
        "--clean-room",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reset fleet (stop, clean, verify 0 processes, start) before every live cell",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="number of counterbalanced trial blocks in --live",
    )
    parser.add_argument(
        "--persistent-session",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use persistent multiplexed User sessions in --live (default: True)",
    )
    parser.add_argument("--actors", default="",
                        help="actor TSV path for deploy_cluster.sh clean-room resets")
    parser.add_argument("--wait-timeout", type=int, default=60,
                        help="WAIT_TIMEOUT for deploy_cluster.sh start during clean-room resets")
    parser.add_argument("--heartbeat-sec", type=float, default=DEFAULT_HEARTBEAT_SEC,
                        help="FB6_HEARTBEAT_SEC passed to Actors during clean-room resets")
    parser.add_argument("--master-port", type=int, default=DEFAULT_MASTER_PORT)
    parser.add_argument("--live-queue-json", type=Path, default=None,
                        help="optional live_queues.json path fallback for --live")
    parser.add_argument("--arms", default=DEFAULT_ARMS)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--settle", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--live-out", type=Path, default=None)
    parser.add_argument("--twin-out", type=Path, default=None)
    parser.add_argument("--merge-out", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _cli().parse_args(argv)
    default_out = HERE / "results" / "e21_concurrent_load.json"
    if args.merge:
        live_path = args.live_out or HERE / "results" / "e21_concurrent_load_live.json"
        twin_path = args.twin_out or HERE / "results" / "e21_concurrent_load_twin.json"
        out = args.out or args.merge_out or default_out
        payload = merge_reports(live_path, twin_path, out)
        print(f"wrote {out}: mode={payload['mode']} "
              f"live={payload['live'] is not None} twin={payload['twin'] is not None}")
        return 0
    if not args.live and not args.twin:
        args.twin = True
    if args.twin:
        out = args.out or args.twin_out or default_out
        arg_profile = load_continuum_profile(args.profile)
        payload = _scenario_twin(arg_profile, args)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, sort_keys=True))
        print(f"wrote {out}: {len(payload['rows'])} rate points")
        return 0
    out = args.out or args.live_out or default_out
    payload = run_live(args, out)
    print(f"wrote {out}: {len(payload.get('rows', []))} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""One high-resolution line per request, whatever the scheduler.

The framework's own telemetry log is a DRL feature: the online learner records a
``dispatch -> result`` interval per application because it trains on it. The
scheduler comparison therefore has two clocks and only one of them for every arm
--- the user's log, which is stamped to the millisecond, so a 3 ms and a 6 ms
median are one and two lines wide.

This module closes that gap without touching any schedule: when
``MASTER_REQUEST_TELEMETRY`` names a file, the master appends one JSON line per
completed request with the monotonic interval from the request's first sensory
message to its final result. It is a *measurement*, not an instrumentation
feature: no task metric is emitted, no message is added, and the run's behaviour
is identical to one with the variable unset, which is what lets the same arm be
compared across the two clocks.

The clock is ``time.monotonic`` in milliseconds --- the same function the twin
and the commit gate time themselves with. It is not comparable across hosts and
is never compared with the user's wall clock, whose epoch and resolution differ.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from threading import Lock
from time import monotonic, time
from typing import Any

#: Fallback task work demands (in reference work-ms) when ``fogbus6_core``
#: workload tables are not importable in a standalone container image.
DEFAULT_TASK_WORK_MS = 15.0
DEFAULT_FUSED_WORK_MS = 75.0

#: Default host service rates (work-ms drained per wall-ms) by tier when no
#: calibrated profile (``FB6_HEFT_PROFILE_JSON``) is loaded.
DEFAULT_TIER_MU: dict[str, float] = {
    "fog": 1.39,
    "cloud": 0.85,
    "edge": 0.38,
}

#: Minimum interval between disk flushes of ``live_queues.json`` during bursts.
LIVE_QUEUE_WRITE_DEBOUNCE_S = 0.02


def _strip_task_label(name: str) -> str:
    """Remove the ``-<label>`` suffix appended by ``Application.copy``."""
    text = str(name or "").strip()
    if not text:
        return ""
    head, dash, _tail = text.partition("-")
    return head if dash else text


class _WorkloadCostCache:
    """Lazy, fail-safe lookup for declared task compute from ``fogbus6_core``."""

    def __init__(self) -> None:
        self._loaded = False
        self._task_ms: dict[str, float] = {}
        self._app_total_ms: dict[str, float] = {}
        self._mu_by_key: dict[str, float] = {}
        self._mu_profile_src: str = ""
        self._lock = Lock()

    def _ensure_workloads_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            try:
                from fogbus6_core.continuum import (
                    ALIBABA_LIVE_WORKLOADS,
                    WORKLOADS,
                )

                for wid, workload in {
                    **WORKLOADS,
                    **ALIBABA_LIVE_WORKLOADS,
                }.items():
                    total = 0.0
                    for task_name, compute_ms in workload.graph.compute_ms.items():
                        val = float(compute_ms)
                        self._task_ms[str(task_name)] = val
                        self._task_ms.setdefault(f"{wid}_{task_name}", val)
                        total += val
                        # Also index suffix after SXX_ prefix if unique
                        if "_" in str(task_name):
                            _, suffix = str(task_name).split("_", 1)
                            self._task_ms.setdefault(suffix, val)
                    self._app_total_ms[str(workload.name)] = total
            except Exception:
                pass
            self._loaded = True

    def _refresh_mu_profile(self) -> None:
        raw = str(os.environ.get("FB6_HEFT_PROFILE_JSON", "") or "").strip()
        if raw == self._mu_profile_src:
            return
        with self._lock:
            if raw == self._mu_profile_src:
                return
            self._mu_profile_src = raw
            self._mu_by_key = {}
            if not raw:
                return
            try:
                payload = (
                    json.loads(raw)
                    if raw.startswith(("{", "["))
                    else json.loads(Path(raw).read_text(encoding="utf-8"))
                )
                profile = payload.get("profile", payload)
                for row in profile.get("hosts", ()):
                    mu = row.get("mu", row.get("service_rate"))
                    if mu is None:
                        continue
                    rate = float(mu)
                    if rate <= 0.0:
                        continue
                    for field in ("host", "host_id", "ip"):
                        val = row.get(field)
                        if val:
                            self._mu_by_key[str(val)] = rate
            except Exception:
                pass

    def task_compute_ms(self, task_name: str, app_name: str = "") -> float:
        self._ensure_workloads_loaded()
        bare = _strip_task_label(task_name)
        bare_app = _strip_task_label(app_name)
        if bare.startswith("Fused"):
            base_app = bare[len("Fused"):]
            if base_app in self._app_total_ms:
                return self._app_total_ms[base_app]
            if bare_app.startswith("Fused"):
                alt = bare_app[len("Fused"):]
                if alt in self._app_total_ms:
                    return self._app_total_ms[alt]
            return DEFAULT_FUSED_WORK_MS
        if bare in self._task_ms:
            return self._task_ms[bare]
        return DEFAULT_TASK_WORK_MS

    def service_rate(
        self,
        host_id: str = "",
        ip: str = "",
        tier: str = "",
    ) -> float:
        self._refresh_mu_profile()
        for key in (host_id, ip):
            if key and key in self._mu_by_key:
                return self._mu_by_key[key]
        tier_key = str(tier or "").strip().lower()
        return DEFAULT_TIER_MU.get(tier_key, 1.0)


_COST_CACHE = _WorkloadCostCache()


class RequestTelemetry:
    """Append-only request latency telemetry plus atomic per-Actor queue estimator."""

    def __init__(
        self,
        path: str | None = None,
        live_queue_path: str | None = None,
    ) -> None:
        configured = (
            path if path is not None
            else os.environ.get("MASTER_REQUEST_TELEMETRY", "")
        )
        stripped = str(configured).strip()
        self._path = Path(stripped) if stripped else None
        self._configured_live_queue_path = live_queue_path
        self._started: dict[Any, float] = {}
        self._lock = Lock()
        self._counter = 0
        # Real-time per-Actor remaining-work estimator q_j(t) (work-ms).
        self._queues: dict[str, dict[str, Any]] = {}
        self._ip_to_host: dict[str, str] = {}
        # Active reservations keyed by (user_key, res_key) -> (host_id, work_ms, req_id)
        self._reservations: dict[tuple[Any, str], tuple[str, float, str | None]] = {}
        self._last_queue_write_monotonic = 0.0
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return self._path is not None

    @staticmethod
    def _started_key(user: Any, request_id: str | None) -> Any:
        uid = id(user)
        return (uid, str(request_id)) if request_id is not None else uid

    def started(self, user: Any, request_id: str | None = None) -> None:
        """Record the monotonic start of a request, keyed by user (and request_id)."""
        if self._path is None:
            return
        with self._lock:
            self._started[self._started_key(user, request_id)] = monotonic() * 1000.0

    def finished(
        self,
        user: Any,
        success: bool = True,
        request_id: str | None = None,
    ) -> None:
        """Write the interval if this user's request started and has not ended."""
        if self._path is None:
            return
        with self._lock:
            key = self._started_key(user, request_id)
            started = self._started.pop(key, None)
            if started is None and request_id is not None:
                started = self._started.pop(id(user), None)
            if started is None:
                # A result can arrive for a request whose start this master never
                # saw (a user that joined mid-run); recording one would invent a
                # start, so it is counted as a miss instead.
                return
            ended = monotonic() * 1000.0
            self._counter += 1
            record = {
                "request": self._counter,
                "elapsed_ms": ended - started,
                "started_ms": started,
                "ended_ms": ended,
                "success": bool(success),
            }
            if request_id is not None:
                record["request_id"] = str(request_id)
            try:
                with self._path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, sort_keys=True) + "\n")
            except OSError:
                # Telemetry must never fail a request: a full disk turns the
                # measurement off, not the deployment.
                self._path = None

    # ------------------------------------------------------------------
    # Real-time atomic Master queue estimator q_j(t) & cgroup v2 state
    # ------------------------------------------------------------------

    @staticmethod
    def _actor_fields(actor: Any) -> tuple[str, str, str]:
        host_id = str(getattr(actor, "hostID", "") or "").strip()
        addr = getattr(actor, "addr", None)
        ip = ""
        if isinstance(addr, (tuple, list)) and addr:
            ip = str(addr[0] or "").strip()
        if not host_id:
            host_id = ip or str(getattr(actor, "componentID", "") or "unknown")
        tier = str(getattr(actor, "tier", "") or "").strip().lower()
        return host_id, ip, tier

    def _ensure_entry_locked(
        self,
        host_id: str,
        *,
        ip: str = "",
        tier: str = "",
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = monotonic() if now is None else now
        canonical = host_id or self._ip_to_host.get(ip, ip) or "unknown"
        entry = self._queues.get(canonical)
        if entry is None:
            mu = _COST_CACHE.service_rate(canonical, ip, tier)
            entry = {
                "host_id": canonical,
                "ip": ip,
                "tier": tier,
                "mu": mu,
                "q_ms": 0.0,
                "updated_at": ts,
                "in_flight_tasks": 0,
                "local_active_executors": None,
                "cgroup_v2": {},
                "last_heartbeat_unix": None,
            }
            self._queues[canonical] = entry
        else:
            if ip and not entry["ip"]:
                entry["ip"] = ip
            if tier and not entry["tier"]:
                entry["tier"] = tier
                entry["mu"] = _COST_CACHE.service_rate(
                    canonical, entry["ip"], entry["tier"]
                )
        if entry["ip"]:
            self._ip_to_host[entry["ip"]] = canonical
        return entry

    @staticmethod
    def _drain_entry_locked(entry: dict[str, Any], now: float) -> None:
        dt_ms = max(0.0, (now - float(entry["updated_at"])) * 1000.0)
        if dt_ms > 0.0:
            mu = max(1e-6, float(entry.get("mu", 1.0)))
            entry["q_ms"] = max(0.0, float(entry["q_ms"]) - mu * dt_ms)
            entry["updated_at"] = now

    def register_actor(self, actor: Any) -> None:
        """Register an actor in the live queue table at q_j = 0.0 ms."""
        host_id, ip, tier = self._actor_fields(actor)
        with self._lock:
            now = monotonic()
            entry = self._ensure_entry_locked(host_id, ip=ip, tier=tier, now=now)
            entry["mu"] = _COST_CACHE.service_rate(host_id, ip, tier)
            self._maybe_write_live_queues_locked(force=True)

    def deregister_actor(self, actor: Any) -> None:
        """Remove a deregistered actor from the live queue table."""
        host_id, ip, _ = self._actor_fields(actor)
        with self._lock:
            canonical = host_id or self._ip_to_host.get(ip, "")
            entry = self._queues.pop(canonical, None)
            if entry and entry.get("ip"):
                self._ip_to_host.pop(entry["ip"], None)
            if ip:
                self._ip_to_host.pop(ip, None)
            self._maybe_write_live_queues_locked(force=True)

    def reserve_task(
        self,
        actor: Any,
        user: Any,
        task_name: str,
        task_token: str,
        request_id: str | None = None,
    ) -> float:
        """Optimistically add declared task compute to ``actor``'s queue backlog."""
        host_id, ip, tier = self._actor_fields(actor)
        app = getattr(user, "application", None)
        app_name = str(getattr(app, "name", "") or "")
        work_ms = _COST_CACHE.task_compute_ms(task_name, app_name=app_name)
        user_key = getattr(user, "componentID", None) or id(user)
        res_key = (user_key, str(task_token or task_name))
        with self._lock:
            if res_key in self._reservations:
                return 0.0
            now = monotonic()
            entry = self._ensure_entry_locked(host_id, ip=ip, tier=tier, now=now)
            self._drain_entry_locked(entry, now)
            entry["q_ms"] = float(entry["q_ms"]) + work_ms
            entry["in_flight_tasks"] = int(entry["in_flight_tasks"]) + 1
            self._reservations[res_key] = (
                entry["host_id"],
                work_ms,
                None if request_id is None else str(request_id),
            )
            self._maybe_write_live_queues_locked(force=False)
            return work_ms

    def reserve_user_executors(
        self,
        user: Any,
        request_id: str | None = None,
    ) -> float:
        """Reserve declared work for a persistent-session subsequent request.

        On request #1 of a user session, ``dispatchDecision`` already reserved
        the tasks under their ``taskToken`` keys; this method detects active
        unreleased reservations for ``user`` (when ``request_id`` is absent or
        matches an active initial dispatch) and avoids double-counting. On
        request #2+ of a persistent session (after ``handleResult`` released
        the previous request), it reserves the full DAG work on the assigned
        ``taskNameToExecutor`` hosts.
        """
        user_key = getattr(user, "componentID", None) or id(user)
        exec_map = getattr(user, "taskNameToExecutor", None) or {}
        if not isinstance(exec_map, dict) or not exec_map:
            return 0.0
        app = getattr(user, "application", None)
        app_name = str(getattr(app, "name", "") or "")
        req_tag = None if request_id is None else str(request_id)
        # Precompute declared work outside the timestamp window so lazy
        # fogbus6_core import latency cannot backdate entry["updated_at"].
        task_work = [
            (task_name, te, _COST_CACHE.task_compute_ms(task_name, app_name=app_name))
            for task_name, te in exec_map.items()
        ]
        added = 0.0
        with self._lock:
            # If initial dispatch reservations (req_id is None) are still active
            # for this user, re-tag them with req_tag (if given) and do not
            # double-count request #1.
            existing_initial = [
                k for k, v in self._reservations.items()
                if k[0] == user_key and v[2] is None
            ]
            if existing_initial:
                if req_tag is not None:
                    for k in existing_initial:
                        h_id, w_ms, _ = self._reservations[k]
                        self._reservations[k] = (h_id, w_ms, req_tag)
                return 0.0

            now = monotonic()
            for task_name, te, work_ms in task_work:
                host_id = str(getattr(te, "hostID", "") or "").strip()
                addr = getattr(te, "addr", None)
                ip = (
                    str(addr[0] or "").strip()
                    if isinstance(addr, (tuple, list)) and addr
                    else ""
                )
                if not host_id:
                    host_id = self._ip_to_host.get(ip, ip)
                if not host_id:
                    continue
                res_key = (user_key, f"{req_tag or 'req'}::{task_name}")
                if res_key in self._reservations:
                    continue
                entry = self._ensure_entry_locked(host_id, ip=ip, now=now)
                self._drain_entry_locked(entry, now)
                entry["q_ms"] = float(entry["q_ms"]) + work_ms
                entry["in_flight_tasks"] = int(entry["in_flight_tasks"]) + 1
                self._reservations[res_key] = (entry["host_id"], work_ms, req_tag)
                added += work_ms
            if added > 0.0:
                self._maybe_write_live_queues_locked(force=False)
        return added

    def release_task(
        self,
        user: Any,
        task_token: str,
        host_id: str | None = None,
    ) -> float:
        """Decrement a single rejected/cancelled task reservation."""
        user_key = getattr(user, "componentID", None) or id(user)
        res_key = (user_key, str(task_token))
        with self._lock:
            rec = self._reservations.pop(res_key, None)
            if rec is None:
                return 0.0
            rec_host, work_ms, _ = rec
            target = host_id or rec_host
            entry = self._queues.get(target)
            if entry is not None:
                now = monotonic()
                self._drain_entry_locked(entry, now)
                entry["q_ms"] = max(0.0, float(entry["q_ms"]) - work_ms)
                entry["in_flight_tasks"] = max(0, int(entry["in_flight_tasks"]) - 1)
                self._maybe_write_live_queues_locked(force=False)
            return work_ms

    def release_user(
        self,
        user: Any,
        request_id: str | None = None,
    ) -> float:
        """Decrement remaining reserved work for a completed or abandoned request."""
        if user is None:
            return 0.0
        user_key = getattr(user, "componentID", None) or id(user)
        req_tag = None if request_id is None else str(request_id)
        released = 0.0
        with self._lock:
            to_pop = [
                k for k, v in self._reservations.items()
                if k[0] == user_key
                and (req_tag is None or v[2] == req_tag or v[2] is None)
            ]
            if not to_pop:
                return 0.0
            now = monotonic()
            for k in to_pop:
                rec_host, work_ms, _ = self._reservations.pop(k)
                entry = self._queues.get(rec_host)
                if entry is not None:
                    self._drain_entry_locked(entry, now)
                    entry["q_ms"] = max(0.0, float(entry["q_ms"]) - work_ms)
                    entry["in_flight_tasks"] = max(
                        0, int(entry["in_flight_tasks"]) - 1
                    )
                released += work_ms
            self._maybe_write_live_queues_locked(force=False)
        return released

    def reconcile_heartbeat(
        self,
        host_id: str,
        *,
        ip: str = "",
        tier: str = "",
        local_active_executors: int | None = None,
        cgroup_v2: dict[str, Any] | None = None,
        parked_executors: int = 0,
    ) -> float:
        """Reconcile per-Actor backlog against an Actor ``HOST_RESOURCES`` heartbeat."""
        with self._lock:
            now = monotonic()
            entry = self._ensure_entry_locked(host_id, ip=ip, tier=tier, now=now)
            self._drain_entry_locked(entry, now)
            if local_active_executors is not None:
                try:
                    entry["local_active_executors"] = int(local_active_executors)
                except (TypeError, ValueError):
                    pass
            if isinstance(cgroup_v2, dict):
                entry["cgroup_v2"] = {
                    "path": str(cgroup_v2.get("path", "")),
                    "usage_usec": int(cgroup_v2.get("usage_usec") or 0),
                    "nr_throttled": int(cgroup_v2.get("nr_throttled") or 0),
                    "throttled_usec": int(cgroup_v2.get("throttled_usec") or 0),
                    "memory_current_bytes": cgroup_v2.get("memory_current_bytes"),
                    "memory_max_bytes": cgroup_v2.get("memory_max_bytes"),
                }
            entry["last_heartbeat_unix"] = time()
            # Clamp residual estimator drift to 0.0 when the Actor reports no
            # active non-parked executors and Master has zero in-flight tasks.
            active_now = entry.get("local_active_executors")
            idle_actor = (
                active_now == 0
                or (
                    active_now is not None
                    and parked_executors > 0
                    and active_now <= parked_executors
                )
            )
            if idle_actor and int(entry.get("in_flight_tasks", 0)) == 0:
                entry["q_ms"] = 0.0
            q_ms = float(entry["q_ms"])
            self._maybe_write_live_queues_locked(force=True)
            return q_ms

    def snapshot_queues(self) -> dict[str, float]:
        """Return drained per-Actor backlogs ``q_j(t)`` keyed by hostID and IP."""
        with self._lock:
            now = monotonic()
            out: dict[str, float] = {}
            for host_id, entry in self._queues.items():
                self._drain_entry_locked(entry, now)
                q_val = round(float(entry["q_ms"]), 4)
                out[host_id] = q_val
                ip = entry.get("ip")
                if ip and ip != host_id:
                    out[ip] = q_val
            return out

    def snapshot_cgroup(self) -> dict[str, dict[str, Any]]:
        """Return per-Actor queue + cgroup v2 telemetry for auditing/routing."""
        with self._lock:
            now = monotonic()
            out: dict[str, dict[str, Any]] = {}
            for host_id, entry in self._queues.items():
                self._drain_entry_locked(entry, now)
                cg = dict(entry.get("cgroup_v2") or {})
                row = {
                    "host_id": host_id,
                    "ip": entry.get("ip", ""),
                    "tier": entry.get("tier", ""),
                    "mu": round(float(entry.get("mu", 1.0)), 4),
                    "q_ms": round(float(entry["q_ms"]), 4),
                    "in_flight_tasks": int(entry.get("in_flight_tasks", 0)),
                    "local_active_executors": entry.get("local_active_executors"),
                    "nr_throttled": int(cg.get("nr_throttled") or 0),
                    "throttled_usec": int(cg.get("throttled_usec") or 0),
                    "usage_usec": int(cg.get("usage_usec") or 0),
                    "memory_current_bytes": cg.get("memory_current_bytes"),
                    "memory_max_bytes": cg.get("memory_max_bytes"),
                }
                out[host_id] = row
                ip = entry.get("ip")
                if ip and ip != host_id:
                    out[ip] = row
            return out

    def reset_queues(self) -> None:
        """Clear in-memory queue estimates (for tests / clean resets)."""
        with self._lock:
            self._queues.clear()
            self._ip_to_host.clear()
            self._reservations.clear()

    def _resolve_live_queue_path(self) -> Path | None:
        if self._configured_live_queue_path is not None:
            raw = str(self._configured_live_queue_path).strip()
            if not raw or raw.lower() in ("none", "off", "0"):
                return None
            return Path(raw)
        env_raw = os.environ.get("FB6_LIVE_QUEUE_JSON")
        if env_raw is not None:
            stripped = str(env_raw).strip()
            if not stripped or stripped.lower() in ("none", "off", "0"):
                return None
            return Path(stripped)
        default_path = Path("../../logs/live_queues.json")
        # Only write to the implicit relative default when the fleet logs
        # directory already exists (avoid creating stray ../../logs in pytest).
        if default_path.parent.is_dir():
            return default_path
        return None

    def _maybe_write_live_queues_locked(self, *, force: bool = False) -> None:
        target = self._resolve_live_queue_path()
        if target is None:
            return
        now = monotonic()
        if not force and (now - self._last_queue_write_monotonic) < LIVE_QUEUE_WRITE_DEBOUNCE_S:
            return
        self._last_queue_write_monotonic = now
        queues_ms: dict[str, float] = {}
        actors: dict[str, dict[str, Any]] = {}
        for host_id, entry in self._queues.items():
            self._drain_entry_locked(entry, now)
            q_val = round(float(entry["q_ms"]), 4)
            queues_ms[host_id] = q_val
            ip = entry.get("ip")
            if ip and ip != host_id:
                queues_ms[ip] = q_val
            actors[host_id] = {
                "host_id": host_id,
                "ip": ip or "",
                "tier": entry.get("tier", ""),
                "mu": round(float(entry.get("mu", 1.0)), 4),
                "q_ms": q_val,
                "in_flight_tasks": int(entry.get("in_flight_tasks", 0)),
                "local_active_executors": entry.get("local_active_executors"),
                "cgroup_v2": dict(entry.get("cgroup_v2") or {}),
            }
        payload = {
            "timestamp_unix": round(time(), 6),
            "monotonic_s": round(now, 6),
            "queues_ms": queues_ms,
            "actors": actors,
        }
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.parent / (
                f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
            os.replace(tmp, target)
        except OSError:
            pass


#: One instance per master process, created at import so the environment is read
#: once and a run cannot change its mind halfway through.
TELEMETRY = RequestTelemetry()

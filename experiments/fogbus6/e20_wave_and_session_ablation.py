#!/usr/bin/env python3
"""Live Wave-Parallel Fusion and Registration Poll / Session Mode Ablation.

Produces ``results/e20_wave_and_session_ablation.json`` on ``fog1``
(``FIXED_HOST_TARGET`` pinned to ``fog1``'s bind IP, ``WAIT_TIMEOUT=60``,
``CPUQuota=200%``):

1. Wave-Parallel Fusion:
   - ``FusedSurveillanceCascade9`` (2 warmups + 15 timed requests) with
     ``FB6_FUSED_WAVE_WORKERS=1`` (sequential single-container fusion) vs.
     ``FB6_FUSED_WAVE_WORKERS=2`` (2-worker topological-wave single-container
     fusion inside ``fog1``'s ``CPUQuota=200%``).

2. Client Registration Poll & Session Mode:
   - ``FusedCameraCapturePipeline6`` across three client session modes:
     (i)   ``legacy_oneshot`` (``FB6_LEGACY_ONESHOT_POLL=1``, ~2.08 s FogBus2
           registration poll; 2 warmups + 15 timed requests);
     (ii)  ``event_driven_oneshot`` (event-driven one-shot; 2 warmups + 15 timed
           requests);
     (iii) ``persistent_multiplexed_batch`` (``BATCH_REQUESTS=30`` via
           ``req.sh``, reporting per-request ``elapsed_ms`` and achieved
           throughput ``req/s``).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
HOSTS_DIR = HERE.parent / "hosts"
sys.path.insert(0, str(HERE))

import fleet_logs  # noqa: E402
from common import bootstrap_ci, provenance  # noqa: E402
from e21_concurrent_load import run_persistent_batch  # noqa: E402
from fleet_harness import one_request, stamp_of, upload_helper  # noqa: E402
from fleet_logs import Fleet, parse_master_decisions  # noqa: E402

RESAMPLES = 2000


def _quantile(values: Sequence[float], q: float) -> float | None:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return round(ordered[0], 6)
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    w = pos - lo
    return round(ordered[lo] * (1.0 - w) + ordered[hi] * w, 6)


def _summarise(values: Sequence[float | None], *, seed: int = 7) -> dict[str, Any]:
    sample = [float(v) for v in values if v is not None]
    if not sample:
        return {
            "n": 0, "median": None, "mean": None, "p95": None,
            "ci95": [None, None], "ci95_low": None, "ci95_high": None,
            "min": None, "max": None,
        }
    lo, hi = bootstrap_ci(sample, resamples=RESAMPLES, seed=seed)
    return {
        "n": len(sample),
        "median": round(statistics.median(sample), 4),
        "mean": round(statistics.fmean(sample), 4),
        "p95": round(_quantile(sample, 0.95) or 0.0, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "min": round(min(sample), 4),
        "max": round(max(sample), 4),
    }


def _fog1_ip() -> str:
    for row in fleet_logs.host_rows():
        if row["name"] == "fog1":
            return str(row["ip"])
    raise RuntimeError("fog1 not found in FB6_HOSTS")


def _restart_fleet_pinned(
    target_ip: str,
    *,
    wave_workers: int = 1,
    wait_timeout: int = 60,
) -> Fleet:
    fleet_sh = Path(os.environ.get("FB6_FLEET_SCRIPT", str(HOSTS_DIR / "deploy_cluster.sh")))
    actors_file = os.environ.get("FB6_ACTORS_FILE", str(HOSTS_DIR / "actors-3site-continuum.tsv"))
    env = dict(os.environ)
    env["WAIT_TIMEOUT"] = str(int(wait_timeout))
    env["FIXED_HOST_TARGET"] = str(target_ip)
    env["FB6_FUSED_WAVE_WORKERS"] = str(int(wave_workers))
    subprocess.run(
        ["bash", str(fleet_sh), "clean", "--actors", actors_file],
        env=env, check=True, timeout=180,
    )
    subprocess.run(
        ["bash", str(fleet_sh), "start", "--scheduler", "FixedHost", "--actors", actors_file],
        env=env, check=True, timeout=240,
    )
    rid = fleet_logs.run_id()
    master_ssh = os.environ.get("FB6_MASTER", "fb6-master")
    rroot = os.environ.get("FB6_REMOTE_ROOT", "/opt/fogbus6")
    for _ in range(40):
        proc = subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", master_ssh,
             f"grep -q 'Serving' {rroot}/logs/fb6-master-{rid}.log 2>/dev/null"],
            capture_output=True, text=True, timeout=20,
        )
        if proc.returncode == 0:
            time.sleep(1.0)
            break
        time.sleep(1.0)
    else:
        raise RuntimeError(f"Master did not reach Serving for rid={rid}")
    fleet = Fleet()
    upload_helper(fleet)
    fleet.harvest()
    return fleet


def _one_legacy_request(fleet: Fleet, application: str, port: int, timeout: int) -> dict[str, Any]:
    master_ip = fleet_logs.master_ip()
    out = fleet.ssh(
        master_ip,
        f"REMOTE_USER={fleet_logs.REMOTE_USER} MASTER_IP={master_ip} "
        f"ROOT={fleet_logs.REMOTE_ROOT} RUN_TAG={fleet.rid} "
        f"LEGACY_ONESHOT=1 FB6_LEGACY_ONESHOT_POLL=1 "
        f"sh {fleet_logs.REMOTE_ROOT}/scripts/req.sh "
        f"{application} {port} {timeout}",
        timeout=timeout + 30,
    ).strip()
    if not out.startswith("OK "):
        return {"ok": False, "detail": out[-400:]}
    fields = [part.strip() for part in out[3:].split("|")]
    if len(fields) < 2:
        return {"ok": False, "detail": f"unparsed: {out[-200:]}"}
    sent, result = stamp_of(fields[0]), stamp_of(fields[1])
    first = stamp_of(fields[2]) if len(fields) > 2 and fields[2] != "none" else None
    if sent is None or result is None:
        return {"ok": False, "detail": f"unparsed: {out[-200:]}"}
    data_ms = (result - sent).total_seconds() * 1000.0
    rec: dict[str, Any] = {
        "ok": data_ms > 0.0,
        "data_plane_ms": round(data_ms, 3),
        "sent": sent.isoformat(),
        "result": result.isoformat(),
    }
    if first is not None:
        rec["setup_ms"] = round((sent - first).total_seconds() * 1000.0, 3)
        rec["total_ms"] = round((result - first).total_seconds() * 1000.0, 3)
        rec["start"] = first.isoformat()
    return rec


def _run_wave_arm(
    fog1_ip: str,
    *,
    wave_workers: int,
    warmup: int,
    requests: int,
    timeout: int,
) -> dict[str, Any]:
    app = "FusedSurveillanceCascade9"
    print(f"\n== [wave-fusion] {app} on fog1 ({fog1_ip}) FB6_FUSED_WAVE_WORKERS={wave_workers} "
          f"({warmup} warmup + {requests} timed) ==", flush=True)
    fleet = _restart_fleet_pinned(fog1_ip, wave_workers=wave_workers, wait_timeout=60)
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    port = 50130
    for trial in range(warmup + requests):
        warm = trial < warmup
        outcome = one_request(fleet, app, port, timeout)
        port = 50130 if port >= 50199 else port + 1
        time.sleep(0.3)
        fresh = fleet.harvest()
        decs = parse_master_decisions(fresh.get("master", []))
        assigned_hosts = sorted({
            str(h) for d in decs for h in (d.get("assignment") or {}).values()
        })
        row = {
            "trial": trial,
            "warm": warm,
            "application": app,
            "wave_workers": wave_workers,
            "target_host": "fog1",
            "target_ip": fog1_ip,
            "assigned_hosts": assigned_hosts,
            **outcome,
        }
        if not outcome.get("ok"):
            failures.append(row)
            print(f"  {trial + 1:2d}/{warmup + requests} FAILED {outcome}", flush=True)
            continue
        rows.append(row)
        print(
            f"  {trial + 1:2d}/{warmup + requests} {'warm' if warm else 'TIMED':5s} "
            f"data={row['data_plane_ms']:.1f}ms setup={row.get('setup_ms', 0):.1f}ms "
            f"wall={row.get('total_ms', 0):.1f}ms hosts={assigned_hosts}",
            flush=True,
        )
    timed = [r for r in rows if not r["warm"]]
    return {
        "arm": f"wave_workers_{wave_workers}",
        "application": app,
        "wave_workers": wave_workers,
        "target_host": "fog1",
        "target_ip": fog1_ip,
        "run_id": fleet.rid,
        "warmup": warmup,
        "requests": requests,
        "n_timed": len(timed),
        "failures": failures,
        "rows": rows,
        "summary": {
            "data_ms": _summarise([r.get("data_plane_ms") for r in timed], seed=10 + wave_workers),
            "setup_ms": _summarise([r.get("setup_ms") for r in timed], seed=20 + wave_workers),
            "wall_ms": _summarise([r.get("total_ms") for r in timed], seed=30 + wave_workers),
        },
    }


def _run_session_modes(
    fog1_ip: str,
    *,
    warmup: int,
    requests: int,
    batch_requests: int,
    timeout: int,
) -> dict[str, Any]:
    app = "FusedCameraCapturePipeline6"
    print(f"\n== [session-mode] {app} session modes on fog1 ({fog1_ip}) ==", flush=True)
    fleet = _restart_fleet_pinned(fog1_ip, wave_workers=1, wait_timeout=60)
    port = 50130
    modes_out: dict[str, Any] = {}

    # (i) legacy_oneshot (~2.08 s FogBus2 registration poll)
    for mode_name, fn in (
        ("legacy_oneshot", _one_legacy_request),
        ("event_driven_oneshot", one_request),
    ):
        print(f"  -- {mode_name}: {warmup} warmup + {requests} timed --", flush=True)
        rows: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        t0_timed: float | None = None
        for trial in range(warmup + requests):
            warm = trial < warmup
            if not warm and t0_timed is None:
                t0_timed = time.perf_counter()
            outcome = fn(fleet, app, port, timeout)
            port = 50130 if port >= 50199 else port + 1
            row = {"trial": trial, "warm": warm, "mode": mode_name, "application": app, **outcome}
            if not outcome.get("ok"):
                failures.append(row)
                print(f"    {trial + 1:2d}/{warmup + requests} FAILED {outcome}", flush=True)
                continue
            rows.append(row)
            print(
                f"    {trial + 1:2d}/{warmup + requests} {'warm' if warm else 'TIMED':5s} "
                f"setup={row.get('setup_ms', 0):.1f}ms data={row.get('data_plane_ms', 0):.1f}ms "
                f"wall={row.get('total_ms', 0):.1f}ms",
                flush=True,
            )
        t1_timed = time.perf_counter()
        timed = [r for r in rows if not r["warm"]]
        span_s = max(1e-6, (t1_timed - (t0_timed or t1_timed)))
        modes_out[mode_name] = {
            "mode": mode_name,
            "application": app,
            "target_host": "fog1",
            "target_ip": fog1_ip,
            "run_id": fleet.rid,
            "n_timed": len(timed),
            "failures": failures,
            "rows": rows,
            "wall_span_s": round(span_s, 4),
            "throughput_req_per_s": round(len(timed) / span_s, 4) if timed else 0.0,
            "summary": {
                "setup_ms": _summarise([r.get("setup_ms") for r in timed], seed=101),
                "setup_s": _summarise(
                    [(r["setup_ms"] / 1000.0) if r.get("setup_ms") is not None else None for r in timed],
                    seed=102,
                ),
                "data_ms": _summarise([r.get("data_plane_ms") for r in timed], seed=103),
                "wall_ms": _summarise([r.get("total_ms") for r in timed], seed=104),
                "wall_s": _summarise(
                    [(r["total_ms"] / 1000.0) if r.get("total_ms") is not None else None for r in timed],
                    seed=105,
                ),
            },
        }

    # (iii) persistent multiplexed batch (BATCH_REQUESTS=30 via req.sh)
    print(f"  -- persistent_multiplexed_batch: BATCH_REQUESTS={batch_requests} --", flush=True)
    # Prime warm executor with 1 quick call if needed (already primed from event_driven_oneshot)
    t0 = time.perf_counter()
    batch_rows = run_persistent_batch(fleet, app, port, batch_requests, timeout)
    t1 = time.perf_counter()
    batch_wall_s = max(1e-6, t1 - t0)
    ok_batch = [r for r in batch_rows if r.get("ok") and r.get("data_plane_ms") is not None]
    elapsed_list = [float(r["data_plane_ms"]) for r in ok_batch]
    sum_elapsed_s = sum(elapsed_list) / 1000.0 if elapsed_list else 0.0
    throughput_wall = round(len(ok_batch) / batch_wall_s, 4) if ok_batch else 0.0
    throughput_steady = round(len(ok_batch) / sum_elapsed_s, 4) if sum_elapsed_s > 0 else 0.0
    print(
        f"    batch ok={len(ok_batch)}/{batch_requests} "
        f"elapsed_median={statistics.median(elapsed_list) if elapsed_list else None}ms "
        f"wall_s={batch_wall_s:.3f}s wall_tput={throughput_wall:.2f} req/s "
        f"steady_tput={throughput_steady:.2f} req/s",
        flush=True,
    )
    modes_out["persistent_multiplexed_batch"] = {
        "mode": "persistent_multiplexed_batch",
        "application": app,
        "target_host": "fog1",
        "target_ip": fog1_ip,
        "run_id": fleet.rid,
        "batch_requested": batch_requests,
        "n_timed": len(ok_batch),
        "rows": batch_rows,
        "batch_wall_s": round(batch_wall_s, 4),
        "sum_elapsed_s": round(sum_elapsed_s, 4),
        "throughput_req_per_s": throughput_wall,
        "steady_state_throughput_req_per_s": throughput_steady,
        "summary": {
            "elapsed_ms": _summarise(elapsed_list, seed=201),
            "data_ms": _summarise(elapsed_list, seed=201),
        },
    }
    return modes_out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--requests", type=int, default=15)
    parser.add_argument("--batch-requests", type=int, default=30)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument(
        "--out", type=Path,
        default=HERE / "results" / "e20_wave_and_session_ablation.json",
    )
    args = parser.parse_args(argv)

    fog1_ip = _fog1_ip()
    wave1 = _run_wave_arm(
        fog1_ip, wave_workers=1, warmup=args.warmup,
        requests=args.requests, timeout=args.timeout,
    )
    wave2 = _run_wave_arm(
        fog1_ip, wave_workers=2, warmup=args.warmup,
        requests=args.requests, timeout=args.timeout,
    )
    w1_med = wave1["summary"]["data_ms"]["median"]
    w2_med = wave2["summary"]["data_ms"]["median"]
    wave_speedup = (
        round(w1_med / w2_med, 4) if (w1_med and w2_med and w2_med > 0) else None
    )
    wave_saving_ms = round(w1_med - w2_med, 4) if (w1_med is not None and w2_med is not None) else None
    wave_saving_pct = (
        round(100.0 * (w1_med - w2_med) / w1_med, 2) if (w1_med and w2_med is not None) else None
    )

    session_modes = _run_session_modes(
        fog1_ip,
        warmup=args.warmup,
        requests=args.requests,
        batch_requests=args.batch_requests,
        timeout=args.timeout,
    )
    leg_setup = session_modes["legacy_oneshot"]["summary"]["setup_ms"]["median"]
    evt_setup = session_modes["event_driven_oneshot"]["summary"]["setup_ms"]["median"]
    setup_speedup = (
        round(leg_setup / evt_setup, 2) if (leg_setup and evt_setup and evt_setup > 0) else None
    )

    payload = {
        "experiment": "e20_wave_and_session_ablation",
        "design": {
            "target_host": "fog1",
            "target_ip": fog1_ip,
            "fog1_cpu_quota": "200%",
            "wait_timeout_s": 60,
            "warmup": args.warmup,
            "requests": args.requests,
            "batch_requests": args.batch_requests,
            "wave_application": "FusedSurveillanceCascade9",
            "session_application": "FusedCameraCapturePipeline6",
            "provenance": "live",
        },
        "provenance": {
            **provenance(),
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        },
        "wave_parallel_fusion": {
            "workers_1": wave1,
            "workers_2": wave2,
            "comparison": {
                "workers_1_data_ms_median": w1_med,
                "workers_2_data_ms_median": w2_med,
                "speedup_x": wave_speedup,
                "saving_ms": wave_saving_ms,
                "saving_pct": wave_saving_pct,
            },
        },
        "session_modes": session_modes,
        "session_comparison": {
            "legacy_oneshot_setup_ms_median": leg_setup,
            "event_driven_oneshot_setup_ms_median": evt_setup,
            "setup_reduction_x": setup_speedup,
            "legacy_oneshot_wall_ms_median": session_modes["legacy_oneshot"]["summary"]["wall_ms"]["median"],
            "event_driven_oneshot_wall_ms_median": session_modes["event_driven_oneshot"]["summary"]["wall_ms"]["median"],
            "persistent_batch_elapsed_ms_median": session_modes["persistent_multiplexed_batch"]["summary"]["elapsed_ms"]["median"],
            "persistent_batch_throughput_req_per_s": session_modes["persistent_multiplexed_batch"]["throughput_req_per_s"],
            "persistent_batch_steady_throughput_req_per_s": session_modes["persistent_multiplexed_batch"]["steady_state_throughput_req_per_s"],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\nwrote {args.out}")
    print("WAVE COMPARISON:", json.dumps(payload["wave_parallel_fusion"]["comparison"], indent=2))
    print("SESSION COMPARISON:", json.dumps(payload["session_comparison"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

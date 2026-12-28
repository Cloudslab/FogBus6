#!/usr/bin/env python3
"""E17: per-request wall, CPU and memory cost on the fb6-* fleet.

One campaign runs one precommit mode (``off`` or ``enforce``) and two execution
modes (distributed and fused) for three applications.  A cgroup probe samples
every runtime unit on every host at 20 Hz; each request's window is bracketed by
the user log's first line, its "Data has sent" marker and its "The result is"
marker, so CPU and memory are attributed to setup and data plane separately.

The unit of every CPU number is **seconds of CPU time** (user+system), summed
over hosts.  Memory is the sum of per-unit ``memory.current`` maxima; that is a
footprint upper bound, not a simultaneous peak, and the result rows say so.

The runtime must already be started with the requested ``PRECOMMIT_MODE``:

    export FB6_ACTORS_FILE=$PWD/experiments/hosts/actors-3site.example.tsv
    PRECOMMIT_MODE=off      ./experiments/hosts/deploy_cluster.sh start
    python3 experiments/fogbus6/e17_resources.py --precommit off

    PRECOMMIT_MODE=enforce  ./experiments/hosts/deploy_cluster.sh start
    python3 experiments/fogbus6/e17_resources.py --precommit enforce

The probe itself is ``resource_probe.py``; this driver deploys it, starts one
copy per host, runs warm-ups and timed requests, stops the probes, fetches their
JSONL and parses the windows.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import ResultSet, quantiles  # noqa: E402

MELB = UTC
SSH_KEY = Path.home() / ".ssh" / "fb6-cluster"
HOSTS_FILE = HERE.parent / "hosts" / "hosts.example.tsv"
PROBE = HERE / "resource_probe.py"
REMOTE_ROOT = Path(os.environ.get("FB6_REMOTE_ROOT", "/opt/fogbus6"))
RUNID = time.strftime("%Y%m%d-%H%M%S")

#: Workload -> (distributed application, fused application).
APPS = {
    "micro": ("NaiveFormulaSerialized", "FusedNaiveFormulaSerialized"),
    "cascade": ("SurveillanceCascade9", "FusedSurveillanceCascade9"),
    "camera": ("CameraCapturePipeline6", "FusedCameraCapturePipeline6"),
    "wearable": ("WearableECG6", "FusedWearableECG6"),
    "inference": ("SplitInference5", "FusedSplitInference5"),
    "game": ("CloudGameLoop6", "FusedCloudGameLoop6"),
    "uav": ("UAVSurveyFlight6", "FusedUAVSurveyFlight6"),
    "surtrac": ("SurtracTraffic5", "FusedSurtracTraffic5"),
}


def _is_ssh_alias(host: str) -> bool:
    return bool(host) and not host[0].isdigit() and "@" not in host


def _ssh_identity_args(host: str) -> list[str]:
    if _is_ssh_alias(host):
        return []
    return ["-i", str(SSH_KEY)]


def ssh(host: str, command: str, *, timeout: int = 240) -> str:
    return subprocess.run(
        ["ssh", "-n", *_ssh_identity_args(host), "-o", "BatchMode=yes",
         "-o", "ConnectTimeout=15", host, command],
        check=True, capture_output=True, text=True, timeout=timeout,
    ).stdout


def scp_to(host: str, local: Path, remote: str) -> None:
    subprocess.run(
        ["scp", *_ssh_identity_args(host), "-o", "BatchMode=yes",
         "-o", "StrictHostKeyChecking=accept-new", str(local), f"{host}:{remote}"],
        check=True, capture_output=True, text=True, timeout=120,
    )


def scp_from(host: str, remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["scp", *_ssh_identity_args(host), "-o", "BatchMode=yes",
         "-o", "StrictHostKeyChecking=accept-new", f"{host}:{remote}", str(local)],
        check=True, capture_output=True, text=True, timeout=120,
    )


def hosts() -> list[tuple[str, str]]:
    """(role, tailnet IP) for every host in the fb6 inventory."""
    rows: list[tuple[str, str]] = []
    for line in HOSTS_FILE.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 3:
            rows.append((parts[0], parts[2].strip()))
    return rows


@dataclass(frozen=True)
class Request:
    workload: str
    exec_mode: str
    app: str
    port: int
    first: str
    sent: str
    result: str
    ok: bool

    def epoch(self, stamp: str) -> float:
        # The runtime prints ``%(msecs)d`` unpadded: ",72" is 72 ms, not 720 ms.
        # ``strptime("%f")`` pads on the right and would make the result precede
        # the send.  Pad left instead, then add the fraction explicitly.
        main, millis = stamp.split(",")
        base = datetime.strptime(main, "%Y-%m-%d %H:%M:%S").replace(tzinfo=MELB)
        return base.timestamp() + int(millis.zfill(3)) / 1000.0


def parse_request(line: str) -> tuple[str, str, str] | None:
    """Parse req.sh's ``OK <sent> | <result> | <first>`` line."""
    if not line.startswith("OK "):
        return None
    payload = line[3:].strip()
    parts = [part.strip() for part in payload.split("|")]
    if len(parts) < 3:
        return None
    return parts[0], parts[1], parts[2]


def run_request(host: str, app: str, port: int, timeout: int) -> Request | None:
    command = f"{REMOTE_ROOT}/req.sh {app} {port} {timeout}"
    try:
        out = ssh(host, command, timeout=timeout + 60).strip()
    except subprocess.SubprocessError as error:
        print(f"  request failed: {error}", file=sys.stderr)
        return None
    parsed = parse_request(out)
    if parsed is None:
        print(f"  request returned: {out[:160]}", file=sys.stderr)
        return None
    sent, result, first = parsed
    if "none" in {sent.lower(), result.lower(), first.lower()}:
        print(f"  request returned no first marker: {out[:160]}", file=sys.stderr)
        return None
    return Request(
        workload="", exec_mode="", app=app, port=port,
        first=first, sent=sent, result=result, ok=True,
    )


# ---------------------------------------------------------------------------
# probe parsing
# ---------------------------------------------------------------------------


def load_probe(path: Path) -> dict[str, list[tuple[float, int | None, int | None]]]:
    """unit -> sorted [(t, cpu_us, mem_bytes)] for one host."""
    series: dict[str, list[tuple[float, int | None, int | None]]] = {}
    if not path.exists():
        return series
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        timestamp = float(record.get("t", 0.0))
        for name, values in (record.get("units") or {}).items():
            series.setdefault(name, []).append(
                (timestamp, values.get("cpu_us"), values.get("mem"))
            )
    for rows in series.values():
        rows.sort(key=lambda row: row[0])
    return series


def value_at(
    rows: list[tuple[float, int | None, int | None]],
    moment: float,
    *,
    end: bool = False,
) -> tuple[float, int | None, int | None] | None:
    """Nearest sample at or before ``moment``; for a start, the first after it."""
    before = [row for row in rows if row[0] <= moment]
    if before:
        return before[-1]
    after = [row for row in rows if row[0] >= moment]
    if after:
        return after[0] if end else after[0]
    return None


def max_mem(rows, start: float, stop: float) -> int:
    values = [row[2] for row in rows if start <= row[0] <= stop and row[2]]
    return max(values) if values else 0


def unit_role(name: str) -> str | None:
    if name.startswith("fb6-master-"):
        return "master"
    if name.startswith("fb6-logger-"):
        return "logger"
    if name.startswith("fb6-actor-"):
        return "actor"
    if name.startswith("fogbus-req-"):
        return "user"
    return None


def role_of(series: dict[str, list[tuple[float, int | None, int | None]]]) -> dict[str, str]:
    return {name: role for name in series if (role := unit_role(name))}


def window_metrics(
    series: dict[str, list[tuple[float, int | None, int | None]]],
    start: float,
    sent: float,
    stop: float,
    baseline: dict[str, float],
) -> dict:
    """CPU seconds and memory footprint for one request on one host.

    CPU is the cgroup delta between the boundary samples; a unit created inside
    the window (the user request) uses its first sample as the start.  Baseline
    is the idle CPU rate of persistent units, subtracted from the total; the
    user unit has no idle baseline.
    """
    by_role: dict[str, float] = {}
    setup_by_role: dict[str, float] = {}
    data_by_role: dict[str, float] = {}
    mem_by_unit: dict[str, int] = {}
    mem_setup: dict[str, int] = {}
    mem_data: dict[str, int] = {}
    raw_total = 0.0
    net_total = 0.0
    setup_raw = 0.0
    data_raw = 0.0
    for name, rows in series.items():
        role = unit_role(name)
        if role is None:
            continue
        start_row = value_at(rows, start, end=False)
        sent_row = value_at(rows, sent, end=False)
        end_row = value_at(rows, stop, end=True)
        if start_row is None or end_row is None:
            continue
        start_cpu = start_row[1]
        end_cpu = end_row[1]
        if start_cpu is None or end_cpu is None:
            continue
        delta = max(0.0, (end_cpu - start_cpu) / 1.0e6)
        raw_total += delta
        by_role[role] = by_role.get(role, 0.0) + delta
        rate = baseline.get(name, 0.0)
        net_total += max(0.0, delta - rate * max(0.0, stop - start))
        if sent_row is not None and sent_row[1] is not None:
            setup = max(0.0, (sent_row[1] - start_cpu) / 1.0e6)
            data = max(0.0, (end_cpu - sent_row[1]) / 1.0e6)
            setup_raw += setup
            data_raw += data
            setup_by_role[role] = setup_by_role.get(role, 0.0) + setup
            data_by_role[role] = data_by_role.get(role, 0.0) + data
        mem = max_mem(rows, start, stop)
        if mem:
            mem_by_unit[name] = mem
            mem_setup[name] = max_mem(rows, start, sent)
            mem_data[name] = max_mem(rows, sent, stop)
    return {
        "cpu_s_raw": raw_total,
        "cpu_s_net": net_total,
        "cpu_s_setup": setup_raw,
        "cpu_s_data": data_raw,
        "cpu_s_by_role": by_role,
        "cpu_s_setup_by_role": setup_by_role,
        "cpu_s_data_by_role": data_by_role,
        "mem_peak_by_unit": mem_by_unit,
        "mem_peak_sum_mb": sum(mem_by_unit.values()) / 1.0e6,
        "mem_peak_max_mb": max(mem_by_unit.values(), default=0) / 1.0e6,
        "mem_setup_sum_mb": sum(mem_setup.values()) / 1.0e6,
        "mem_data_sum_mb": sum(mem_data.values()) / 1.0e6,
    }


def baseline_rates(series_by_host: dict[str, dict], start: float, stop: float) -> dict[str, dict[str, float]]:
    """Idle CPU rate per unit between two samples, for persistent units."""
    rates: dict[str, dict[str, float]] = {}
    for host, series in series_by_host.items():
        host_rates = {}
        for name, rows in series.items():
            a = value_at(rows, start, end=False)
            b = value_at(rows, stop, end=True)
            if a is None or b is None or a[1] is None or b[1] is None:
                continue
            dt = max(1.0e-6, b[0] - a[0])
            host_rates[name] = max(0.0, (b[1] - a[1]) / 1.0e6 / dt)
        rates[host] = host_rates
    return rates


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precommit", choices=("off", "enforce"), required=True)
    parser.add_argument("--workloads", default="micro,cascade,camera")
    parser.add_argument("--requests", type=int, default=15)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--port-base", type=int, default=50101)
    parser.add_argument("--baseline-s", type=float, default=20.0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--probe-dir", default=None)
    args = parser.parse_args(argv)

    workload_keys = [key.strip() for key in args.workloads.split(",") if key.strip()]
    for key in workload_keys:
        if key not in APPS:
            raise SystemExit(f"unknown workload {key!r}; known {sorted(APPS)}")
    if args.requests < 1:
        raise SystemExit("--requests must be positive")

    hosts_list = hosts()
    master = next((ip for role, ip in hosts_list if role == "master"), None)
    if master is None:
        raise SystemExit(f"no master in {HOSTS_FILE}")
    # The ssh aliases are the stable names; use the master alias directly.
    master_alias = "fb6-master"
    runid = f"e17-{args.precommit}-{RUNID}"
    probe_dir = Path(args.probe_dir) if args.probe_dir else (
        HERE / "results" / "e17_probe" / runid
    )
    probe_dir.mkdir(parents=True, exist_ok=True)

    result = ResultSet(
        experiment=f"e17_resources_{args.precommit}",
        design={
            "experiment": "per-request resource cost on the fb6-* fleet",
            "fleet": "7 VMs: 1 master, 2 cloud, 2 fog, 2 edge",
            "precommit_mode": args.precommit,
            "workloads": workload_keys,
            "exec_modes": ["distributed", "fused"],
            "requests_per_cell": args.requests,
            "warmups_per_cell": args.warmups,
            "probe_interval_s": 0.05,
            "baseline_s": args.baseline_s,
            "memory_note": (
                "mem_peak_sum_mb sums per-unit memory.current maxima; it is a "
                "footprint upper bound, not a simultaneous peak"
            ),
            "cpu_note": (
                "cpu_s is user+system CPU time summed over units and hosts; "
                "cpu_s_net subtracts the idle CPU rate measured before the run"
            ),
            "provenance": "live",
        },
    )

    # Deploy and start one probe per host.
    for role, ip in hosts_list:
        scp_to(ip, PROBE, f"{REMOTE_ROOT}/resource_probe.py")
        ssh(ip, f"mkdir -p {REMOTE_ROOT}/logs; "
                f"sudo pkill -f '[r]esource_probe.py' 2>/dev/null || true")
        probe_path = f"{REMOTE_ROOT}/logs/probe-{runid}.jsonl"
        ssh(ip, f"sudo nohup python3 {REMOTE_ROOT}/resource_probe.py "
                f"--interval 0.05 --out {probe_path} >/dev/null 2>&1 & echo started")
        print(f"probe started on {role} {ip}")

    try:
        print(f"idle baseline {args.baseline_s:.0f}s ...")
        time.sleep(args.baseline_s)
        baseline_start = time.time()
        time.sleep(1.0)
        baseline_stop = time.time()

        request_id = 0
        port = args.port_base
        for workload in workload_keys:
            dist_app, fused_app = APPS[workload]
            for exec_mode, app in (("distributed", dist_app), ("fused", fused_app)):
                for _ in range(args.warmups):
                    port = args.port_base + (request_id % 100)
                    run_request(master_alias, app, port, args.timeout)
                    request_id += 1
                    time.sleep(1.0)
                successes = 0
                attempts = 0
                while successes < args.requests and attempts < args.requests * 2:
                    attempts += 1
                    port = args.port_base + (request_id % 100)
                    request = run_request(master_alias, app, port, args.timeout)
                    request_id += 1
                    if request is None:
                        time.sleep(1.0)
                        continue
                    request = Request(
                        workload=workload, exec_mode=exec_mode, app=app,
                        port=port, first=request.first, sent=request.sent,
                        result=request.result, ok=True,
                    )
                    result.add({
                        "kind": "request",
                        "request_id": request_id,
                        "workload": workload,
                        "exec_mode": exec_mode,
                        "app": app,
                        "port": port,
                        "first": request.first,
                        "sent": request.sent,
                        "result": request.result,
                        "wall_s": request.epoch(request.result) - request.epoch(request.first),
                        "setup_s": request.epoch(request.sent) - request.epoch(request.first),
                        "data_ms": (request.epoch(request.result) - request.epoch(request.sent)) * 1000.0,
                    })
                    successes += 1
                    print(f"  {workload:8s} {exec_mode:11s} {successes:2d}/{args.requests} "
                          f"wall {result.rows[-1]['wall_s']:.2f}s")
                    time.sleep(0.8)
                if successes < args.requests:
                    result.fail(
                        {"workload": workload, "exec_mode": exec_mode},
                        RuntimeError(f"only {successes}/{args.requests} requests succeeded"),
                    )
    finally:
        for role, ip in hosts_list:
            ssh(ip, "sudo pkill -f '[r]esource_probe.py' 2>/dev/null || true")
        for role, ip in hosts_list:
            local = probe_dir / f"{ip}.jsonl"
            try:
                scp_from(ip, f"{REMOTE_ROOT}/logs/probe-{runid}.jsonl", local)
            except subprocess.SubprocessError as error:
                print(f"could not fetch probe from {ip}: {error}", file=sys.stderr)

    # Parse the probe files and attach the resource metrics.
    series_by_host = {
        ip: load_probe(probe_dir / f"{ip}.jsonl") for _, ip in hosts_list
    }
    rates = baseline_rates(series_by_host, baseline_start, baseline_stop)
    enriched = []
    for row in result.rows:
        request = Request(
            workload=row["workload"], exec_mode=row["exec_mode"], app=row["app"],
            port=row["port"], first=row["first"], sent=row["sent"],
            result=row["result"], ok=True,
        )
        start, sent, stop = (
            request.epoch(request.first),
            request.epoch(request.sent),
            request.epoch(request.result),
        )
        total = {
            "cpu_s_raw": 0.0, "cpu_s_net": 0.0,
            "cpu_s_setup": 0.0, "cpu_s_data": 0.0,
            "mem_peak_sum_mb": 0.0, "mem_peak_max_mb": 0.0,
            "mem_setup_sum_mb": 0.0, "mem_data_sum_mb": 0.0,
        }
        role_cpu: dict[str, float] = {}
        for _, ip in hosts_list:
            metrics = window_metrics(
                series_by_host.get(ip, {}), start, sent, stop, rates.get(ip, {})
            )
            for key in total:
                total[key] += metrics.get(key, 0.0)
            for role, value in metrics.get("cpu_s_by_role", {}).items():
                role_cpu[role] = role_cpu.get(role, 0.0) + value
        row.update(total)
        row["cpu_s_by_role"] = role_cpu
        row["cpu_s_per_s"] = (
            total["cpu_s_net"] / row["wall_s"] if row["wall_s"] > 0 else None
        )
        enriched.append(row)
    result.rows = enriched

    # Summary by (workload, exec_mode).
    cells: dict[tuple[str, str], list[dict]] = {}
    for row in result.rows:
        cells.setdefault((row["workload"], row["exec_mode"]), []).append(row)
    summary = {}
    for (workload, exec_mode), rows in sorted(cells.items()):
        if not rows:
            continue
        summary[f"{workload}/{exec_mode}"] = {
            "n": len(rows),
            "wall_s_median": statistics.median(row["wall_s"] for row in rows),
            "setup_s_median": statistics.median(row["setup_s"] for row in rows),
            "data_ms_median": statistics.median(row["data_ms"] for row in rows),
            "cpu_s_net_median": statistics.median(row["cpu_s_net"] for row in rows),
            "cpu_s_raw_median": statistics.median(row["cpu_s_raw"] for row in rows),
            "cpu_s_setup_median": statistics.median(row["cpu_s_setup"] for row in rows),
            "cpu_s_data_median": statistics.median(row["cpu_s_data"] for row in rows),
            "mem_peak_sum_mb_median": statistics.median(
                row["mem_peak_sum_mb"] for row in rows
            ),
            "cpu_over_wall": statistics.median(
                (row["cpu_s_net"] / row["wall_s"]) for row in rows if row["wall_s"]
            ),
            "quantiles": {
                "wall_s": quantiles([row["wall_s"] for row in rows]),
                "cpu_s_net": quantiles([row["cpu_s_net"] for row in rows]),
                "mem_peak_sum_mb": quantiles([row["mem_peak_sum_mb"] for row in rows]),
            },
        }
    result.header["summary"] = summary
    result.header["probe_dir"] = str(probe_dir)
    path = result.write(out=args.out)
    print(f"wrote {path}")
    print(f"rows {len(result.rows)}  failures {len(result.failures)}")
    print()
    print(f"{'cell':22s} {'n':>3s} {'wall s':>8s} {'setup s':>8s} {'data ms':>8s} "
          f"{'cpu s':>7s} {'rss MB':>7s} {'cores':>6s}")
    for key, cell in summary.items():
        print(f"{key:22s} {cell['n']:3d} {cell['wall_s_median']:8.2f} "
              f"{cell['setup_s_median']:8.2f} {cell['data_ms_median']:8.1f} "
              f"{cell['cpu_s_net_median']:7.2f} {cell['mem_peak_sum_mb_median']:7.1f} "
              f"{cell['cpu_over_wall']:6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Shared live-cluster and calibration helpers for FogBus6 experiment drivers.

Consolidates SSH request submission, warm-executor lifecycle parsing, actor
cleanup, security feed publishing, and calibrated service-rate helpers so every
live and twin driver uses a single canonical implementation.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import fleet_logs
from fleet_logs import Fleet, parse_actor_lines

HERE = Path(__file__).resolve().parent
HOSTS_DIR = HERE.parent / "hosts"
RESULTS = HERE / "results"

FIRST_PORT, LAST_PORT = 50130, 50199

MASTER = os.environ.get("FB6_MASTER", "fb6-master")
REMOTE_ROOT = os.environ.get("FB6_REMOTE_ROOT", "/opt/fogbus6")
REMOTE_USER = os.environ.get("FB6_REMOTE_USER", "ubuntu")
HOSTS_FILE = Path(os.environ.get("FB6_HOSTS", HOSTS_DIR / "hosts.local.tsv"))
ACTORS_FILE = Path(
    os.environ.get("FB6_ACTORS_FILE", HOSTS_DIR / "actors-3site.local.tsv")
)
TSV = os.environ.get("FB6_ACTORS_FILE", "actors-3site.local.tsv")
FLEET = Path(os.environ.get("FB6_FLEET_SCRIPT", HOSTS_DIR / "deploy_cluster.sh"))
HELPER = f"{REMOTE_ROOT}/scripts/req.sh"

MAX_AGE_MS = 5_000.0
FEED_PATH = f"{REMOTE_ROOT}/output/security_state.json"
FEED_URI = f"file://{FEED_PATH}"
RISKY_SCORE = 0.9

SPAWN_RE = re.compile(r"Init TaskExecutor on host")
REUSE_RE = re.compile(r"Re-registering for")
PARKED_RE = re.compile(r"Parked for reuse")
COOL_PERIOD_RE = re.compile(r"--taskExecutorCoolPeriod (\d+)")

ACTOR_TIERS: dict[str, str] = {
    "edge0": "edge",
    "edge1": "edge",
    "fog0": "fog",
    "fog1": "fog",
    "cloud0": "cloud",
    "cloud1": "cloud",
}


def find_fogbus6_root() -> Path:
    """Locate the FogBus6 runtime root portably across runtime and paper repos."""
    env = os.environ.get("FOGBUS6_ROOT")
    if env:
        return Path(env).resolve()
    repo = HERE.parents[1]
    if (repo / "fogbus6_core").is_dir():
        return repo
    if (repo / "fogbus6" / "fogbus6_core").is_dir():
        return (repo / "fogbus6").resolve()
    return repo


def parse_stamp(text: str) -> datetime | None:
    """Parse ``YYYY-MM-DD HH:MM:SS,<milliseconds>`` with unpadded ms support."""
    if not text or text == "none":
        return None
    try:
        return fleet_logs.parse_stamp(text)
    except ValueError:
        return None


def stamp_of(text: str) -> datetime | None:
    """Extract and parse a plain log timestamp from request helper output."""
    match = fleet_logs.PLAIN_STAMP.search(text)
    if not match:
        return None
    return fleet_logs.parse_stamp(match.group(1))


def timestamp_ms(text: str) -> float | None:
    """Parse a timestamp string and return milliseconds since Unix epoch."""
    parsed = parse_stamp(text)
    if parsed is None:
        return None
    return parsed.timestamp() * 1000.0


def fused_name(application: str) -> str:
    """Return the live task name of an application's single-container fused mode."""
    return f"Fused{application}"


def _resolve_helper_source() -> Path:
    for candidate in ("req.sh", "req_fb6.sh"):
        path = HOSTS_DIR / candidate
        if path.is_file():
            return path
    raise FileNotFoundError(f"request helper not found under {HOSTS_DIR}")


def upload_helper(fleet: Fleet) -> None:
    """Push the request helper script to the master host."""
    key = fleet.key
    source = _resolve_helper_source().read_bytes()
    remote_helper = f"{fleet_logs.REMOTE_ROOT}/scripts/req.sh"
    for row in fleet.hosts:
        if row["role"] != "master":
            continue
        cmd = ["ssh"]
        if key:
            cmd += ["-i", str(key)]
        cmd += [
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=20",
            "-o", "StrictHostKeyChecking=accept-new",
            f"{fleet_logs.REMOTE_USER}@{row['ip']}",
            f"mkdir -p {fleet_logs.REMOTE_ROOT}/scripts && cat > {remote_helper} && chmod +x {remote_helper}",
        ]
        result = subprocess.run(cmd, input=source, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(f"pushing req.sh failed: {result.stderr[-300:]}")


def one_request(fleet: Fleet, application: str, port: int, timeout: int) -> dict:
    """Submit one request via the master host and return its three boundaries."""
    master_ip = fleet_logs.master_ip()
    remote_helper = f"{fleet_logs.REMOTE_ROOT}/scripts/req.sh"
    out = fleet.ssh(
        master_ip,
        f"REMOTE_USER={fleet_logs.REMOTE_USER} MASTER_IP={master_ip} "
        f"ROOT={fleet_logs.REMOTE_ROOT} RUN_TAG={fleet.rid} "
        f"sh {remote_helper} {application} {port} {timeout}",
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
    interval_ms = (result - sent).total_seconds() * 1000.0
    if interval_ms <= 0.0:
        return {
            "ok": False,
            "error": "timing_inversion",
            "interval_ms": round(interval_ms, 3),
            "sent": sent.isoformat(),
            "result": result.isoformat(),
        }
    record = {
        "ok": True,
        "data_plane_ms": round(interval_ms, 3),
        "sent": sent.isoformat(),
        "result": result.isoformat(),
    }
    if first is not None:
        record["setup_ms"] = round((sent - first).total_seconds() * 1000.0, 3)
        record["total_ms"] = round((result - first).total_seconds() * 1000.0, 3)
        record["start"] = first.isoformat()
    return record


def collect_tasks(fresh: dict[str, list[str]], fleet: Fleet) -> list[dict]:
    """Extract every executor instance observed across the actor logs."""
    instances = []
    for name, lines in fresh.items():
        if name == "master":
            continue
        row = fleet.by_name(name)
        for instance in parse_actor_lines(lines, name, row["ip"]):
            record = instance.as_dict()
            record["tier"] = row["tier"]
            record["quota"] = row["quota"]
            instances.append(record)
    return instances


def master_cool_period(fleet: Fleet) -> int | None:
    """Read the master's ``--taskExecutorCoolPeriod`` from its process command line."""
    master = fleet.by_name("master")["ip"]
    try:
        out = fleet.ssh(master, "ps -eo args | grep -m1 '[m]aster.py'", timeout=30)
    except Exception:
        return None
    match = COOL_PERIOD_RE.search(out or "")
    return int(match.group(1)) if match else 0


def counts(lines: list[str]) -> dict[str, int]:
    """Count task executor spawns, warm reuses, and parked events in actor logs."""
    text = "\n".join(lines)
    return {
        "spawned": len(SPAWN_RE.findall(text)),
        "reused": len(REUSE_RE.findall(text)),
        "parked": len(PARKED_RE.findall(text)),
    }


def _resolve_actors_path(actors_file: str | Path) -> Path:
    path = Path(actors_file)
    if path.is_file():
        return path
    return HOSTS_DIR / path


def actor_hosts(name: str | Path) -> list[str]:
    """Return host identifiers listed in a pipe-delimited actors inventory file."""
    path = _resolve_actors_path(name)
    hosts: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        hosts.append(line.split("|")[0].strip())
    return hosts


def actor_addresses(actors_file: str | Path) -> list[str]:
    """Return bind IP addresses listed in a pipe-delimited actors inventory file."""
    path = _resolve_actors_path(actors_file)
    addresses: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        _host, ip, _quota, _port, _tier = line.split("|")[:5]
        addresses.append(ip.strip())
    return addresses


def clean_executors(hosts: Iterable[str]) -> dict[str, str]:
    """Terminate stray taskExecutor processes on the given actor hosts."""
    hosts_list = list(hosts)
    if not hosts_list:
        return {}

    def _clean_one(host: str) -> tuple[str, str | None]:
        result = subprocess.run(
            [
                "ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host,
                'pkill -9 -u "$(id -un)" -f \'[t]askExecutor.py\' 2>/dev/null || true',
            ],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            return host, result.stderr.strip()[-200:]
        return host, None

    failed: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=min(16, len(hosts_list))) as pool:
        for host, err in pool.map(_clean_one, hosts_list):
            if err is not None:
                failed[host] = err
    return failed


def ssh_master(
    command: str, timeout: int = 400, input: str | None = None
) -> str:
    """Execute one SSH command on the master host."""
    stdin = ["-n"] if input is None else []
    master = os.environ.get("FB6_MASTER", MASTER)
    result = subprocess.run(
        ["ssh", *stdin, "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", master, command],
        input=input, capture_output=True, text=True, timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ssh {master} failed: {result.stderr[-300:]}")
    return result.stdout


def publish(feed_kind: str | None, hosts: list[str]) -> dict:
    """Publish a security-feed document on the master host for live precommit tests."""
    import time

    if feed_kind is None:
        return {"kind": "none"}
    remote_root = os.environ.get("FB6_REMOTE_ROOT", REMOTE_ROOT)
    feed_path = f"{remote_root}/output/security_state.json"
    ssh_master(f"mkdir -p {remote_root}/output")
    if feed_kind == "missing":
        ssh_master(f"rm -f {feed_path}")
        return {"kind": "missing", "path": feed_path}
    now_ms = time.time() * 1000.0
    if feed_kind == "stale":
        detected = now_ms - 10.0 * MAX_AGE_MS
        risk: dict[str, float] = {}
    elif feed_kind == "risky":
        detected = now_ms
        risk = {host: RISKY_SCORE for host in hosts}
    elif feed_kind == "fresh":
        detected = now_ms
        risk = {}
    else:
        raise SystemExit(f"unknown feed kind {feed_kind!r}")
    payload = {
        "schema_version": 1,
        "risk_by_host": risk,
        "quarantined": [],
        "unsigned_images": [],
        "events": [],
        "detected_at_ms": detected,
    }
    ssh_master(f"cat > {feed_path}", input=json.dumps(payload))
    return {
        "kind": feed_kind,
        "path": feed_path,
        "detected_at_ms": detected,
        "age_ms_at_write": now_ms - detected,
        "risk_by_host": risk,
    }


def _master_ip_from_hosts() -> str:
    override = os.environ.get("FB6_MASTER_IP", "").strip()
    if override:
        return override
    hosts_file = Path(os.environ.get("FB6_HOSTS", str(HOSTS_FILE)))
    for line in hosts_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        role, _name, ip = line.split("\t")[:3]
        if role == "master":
            return ip
    raise SystemExit(f"no master row in {hosts_file}")


def fleet_env() -> dict[str, str]:
    """Build the environment dictionary for cluster lifecycle commands."""
    env = dict(os.environ)
    env.setdefault("MASTER_SSH", os.environ.get("FB6_MASTER", MASTER))
    env.setdefault("MASTER_IP", _master_ip_from_hosts())
    env.setdefault("ROOT", os.environ.get("FB6_REMOTE_ROOT", REMOTE_ROOT))
    env.setdefault("REMOTE_USER", os.environ.get("FB6_REMOTE_USER", REMOTE_USER))
    return env


_fleet_env = fleet_env


def _geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def fleet_rates() -> dict[str, float]:
    """Return six-actor calibrated service rates from task-body calibration envelopes."""
    bodies_path = RESULTS / "m1_task_bodies.json"
    if bodies_path.is_file():
        payload = json.loads(bodies_path.read_text(encoding="utf-8"))
        by_host: dict[str, list[float]] = {}
        tier_of: dict[str, str] = {}
        for row in payload["rows"]:
            by_host.setdefault(row["host"], []).append(row["ratio_declared_over_cpu"])
            tier_of[row["host"]] = row["tier"]
        per_host = {h: _geometric_mean(vals) for h, vals in by_host.items()}
    else:
        profile_path = RESULTS / "continuum_3site_profile.json"
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        per_host = {str(h["host_id"]): float(h["mu"]) for h in profile["profile"]["hosts"]}
        tier_of = {str(h["host_id"]): str(h["tier"]) for h in profile["profile"]["hosts"]}

    by_tier: dict[str, list[float]] = {}
    for host, rate in per_host.items():
        by_tier.setdefault(tier_of[host], []).append(rate)
    per_tier = {tier: _geometric_mean(vals) for tier, vals in by_tier.items()}

    rates: dict[str, float] = {}
    for tier in ("edge", "fog", "cloud"):
        boards = sorted(h for h in per_host if tier_of[h] == tier)
        actors = sorted(a for a, t in ACTOR_TIERS.items() if t == tier)
        for actor, board in zip(actors, boards):
            rates[actor] = per_host[board]
        for actor in actors[len(boards):]:
            rates[actor] = per_tier[tier]
    return rates

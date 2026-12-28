#!/usr/bin/env python3
"""Sample per-unit CPU and memory on a fleet host for one campaign.

Reads the cgroup-v2 counters of the runtime's transient systemd units:

* ``fb6-master-<runid>.service``
* ``fb6-logger-<runid>.service``
* ``fb6-actor-<runid>.service``
* ``fogbus-req-<port>.service`` (the user request, transient)

and appends one JSON line every ``--interval`` seconds::

    {"t": 1762..., "units": {"fb6-master-...": {"cpu_us": ..., "mem": ..., "pids": ...}}}

CPU time is additive and comes from ``cpu.stat``; memory is ``memory.current``,
sampled.  ``memory.peak`` is deliberately not used: on a long-lived unit it is a
lifetime high-water mark, not a per-request figure.

Run as root (the cgroup files are root-readable), with stdout redirected to a
file.  ``e17_resources.py`` deploys, starts and stops this probe.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

CGROUP_FS_ROOT = Path("/sys/fs/cgroup")
CGROUP_ROOT = CGROUP_FS_ROOT / "system.slice"
PATTERNS = ("fb6-master-*.service", "fb6-logger-*.service",
            "fb6-actor-*.service", "fogbus-req-*.service")
PID_PATTERNS = ("fb6-master-*.pid", "fb6-logger-*.pid",
                "fb6-actor-*.pid", "fogbus-req-*.pid")


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _cpu_usage_us(path: Path) -> int | None:
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("usage_usec "):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def _cgroup_v2_path(pid: int | str = "self") -> Path | None:
    """Resolve the cgroup-v2 directory for ``pid`` (or ``self``) from ``/proc``."""
    try:
        lines = Path(f"/proc/{pid}/cgroup").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("0::"):
            rel = line[3:].strip().lstrip("/")
            path = CGROUP_FS_ROOT / rel if rel else CGROUP_FS_ROOT
            if path.is_dir():
                return path
    return None


def _read_proc_stat(pid: int) -> tuple[int, int] | None:
    """Return ``(ppid, cpu_us)`` for ``pid`` from ``/proc/<pid>/stat``."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen == -1:
        return None
    fields = raw[rparen + 2:].split()
    if len(fields) < 15:
        return None
    try:
        ppid = int(fields[1])
        ticks = (
            int(fields[11]) + int(fields[12])
            + int(fields[13]) + int(fields[14])
        )
    except ValueError:
        return None
    clk_tck = os.sysconf("SC_CLK_TCK") or 100
    return ppid, int(ticks * 1_000_000 // clk_tck)


def _read_proc_rss_bytes(pid: int) -> int | None:
    """Return resident memory in bytes for ``pid`` from ``/proc/<pid>/statm``."""
    try:
        fields = Path(f"/proc/{pid}/statm").read_text().split()
    except OSError:
        return None
    if len(fields) < 2:
        return None
    try:
        rss_pages = int(fields[1])
    except ValueError:
        return None
    return rss_pages * (os.sysconf("SC_PAGE_SIZE") or 4096)


def _proc_snapshot() -> tuple[dict[int, list[int]], dict[int, int]]:
    """Single pass over ``/proc`` returning ``(children_map, cpu_us_map)``."""
    children: dict[int, list[int]] = {}
    cpu_map: dict[int, int] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return children, cpu_map
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        stat = _read_proc_stat(pid)
        if stat is None:
            continue
        ppid, cpu_us = stat
        children.setdefault(ppid, []).append(pid)
        cpu_map[pid] = cpu_us
    return children, cpu_map


def _proc_tree_stats(
    root_pid: int,
    children: dict[int, list[int]],
    cpu_map: dict[int, int],
) -> tuple[int | None, int | None, int]:
    """Sum CPU microseconds, RSS bytes, and PID count across a process tree."""
    if root_pid not in cpu_map:
        return None, None, 0
    visited: set[int] = set()
    stack = [root_pid]
    total_cpu = 0
    total_rss = 0
    rss_seen = False
    while stack:
        pid = stack.pop()
        if pid in visited:
            continue
        visited.add(pid)
        cpu_val = cpu_map.get(pid)
        if cpu_val is not None:
            total_cpu += cpu_val
        rss_val = _read_proc_rss_bytes(pid)
        if rss_val is not None:
            total_rss += rss_val
            rss_seen = True
        for child in children.get(pid, ()):
            if child not in visited:
                stack.append(child)
    return total_cpu, (total_rss if rss_seen else None), len(visited)


def _pidfile_units(log_dirs: list[Path]) -> dict[str, dict[str, int | None]]:
    """Fallback unit discovery via ``$FB6_LOG_DIR/fb6-*.pid`` process trees."""
    entries: list[tuple[str, int, Path | None]] = []
    seen_units: set[str] = set()
    for directory in log_dirs:
        if not directory.is_dir():
            continue
        for pattern in PID_PATTERNS:
            for pid_file in sorted(glob.glob(str(directory / pattern))):
                pid = _read_int(Path(pid_file))
                if pid is None or pid <= 0 or not Path(f"/proc/{pid}").is_dir():
                    continue
                unit_name = f"{Path(pid_file).stem}.service"
                if unit_name in seen_units:
                    continue
                seen_units.add(unit_name)
                entries.append((unit_name, pid, _cgroup_v2_path(pid)))
    if not entries:
        return {}

    cg_counts: dict[Path, int] = {}
    for _, _, cg_path in entries:
        if cg_path is not None:
            cg_counts[cg_path] = cg_counts.get(cg_path, 0) + 1

    proc_cache: tuple[dict[int, list[int]], dict[int, int]] | None = None
    found: dict[str, dict[str, int | None]] = {}
    for unit_name, pid, cg_path in entries:
        cpu_us: int | None = None
        mem: int | None = None
        pids: int | None = None
        if cg_path is not None and cg_counts.get(cg_path, 0) == 1:
            cpu_us = _cpu_usage_us(cg_path / "cpu.stat")
            mem = _read_int(cg_path / "memory.current")
            pids = _read_int(cg_path / "pids.current")
        if cpu_us is None or mem is None or pids is None:
            if proc_cache is None:
                proc_cache = _proc_snapshot()
            t_cpu, t_mem, t_pids = _proc_tree_stats(pid, proc_cache[0], proc_cache[1])
            if cpu_us is None:
                cpu_us = t_cpu
            if mem is None:
                mem = t_mem
            if pids is None:
                pids = t_pids
        found[unit_name] = {"cpu_us": cpu_us, "mem": mem, "pids": pids}
    return found


def _self_cgroup_units() -> dict[str, dict[str, int | None]]:
    """Fallback to ``/proc/self/cgroup`` (e.g. unprivileged Slurm cgroup v2)."""
    cg_path = _cgroup_v2_path("self")
    if cg_path is None:
        return {}
    cpu_us = _cpu_usage_us(cg_path / "cpu.stat")
    mem = _read_int(cg_path / "memory.current")
    pids = _read_int(cg_path / "pids.current")
    if cpu_us is None and mem is None and pids is None:
        return {}
    unit_name = (
        os.environ.get("FB6_PROBE_UNIT", "").strip()
        or f"fb6-actor-{cg_path.name or 'cgroup'}.service"
    )
    return {unit_name: {"cpu_us": cpu_us, "mem": mem, "pids": pids}}


def units(log_dir: Path | None = None) -> dict[str, dict[str, int | None]]:
    found: dict[str, dict[str, int | None]] = {}
    for pattern in PATTERNS:
        for directory in glob.glob(str(CGROUP_ROOT / pattern)):
            name = os.path.basename(directory)
            path = Path(directory)
            found[name] = {
                "cpu_us": _cpu_usage_us(path / "cpu.stat"),
                "mem": _read_int(path / "memory.current"),
                "pids": _read_int(path / "pids.current"),
            }
    if found:
        return found

    log_dirs: list[Path] = []
    env_log_dir = os.environ.get("FB6_LOG_DIR", "").strip()
    if env_log_dir:
        log_dirs.append(Path(env_log_dir))
    if log_dir is not None and log_dir not in log_dirs:
        log_dirs.append(log_dir)
    default_logs = Path(__file__).resolve().parent / "logs"
    if default_logs not in log_dirs:
        log_dirs.append(default_logs)

    found = _pidfile_units(log_dirs)
    if found:
        return found

    return _self_cgroup_units()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--out", default=None)
    parser.add_argument("--log-dir", default=None)
    args = parser.parse_args(argv)
    interval = max(0.01, float(args.interval))
    log_dir: Path | None = None
    if args.log_dir:
        log_dir = Path(args.log_dir)
    elif args.out:
        log_dir = Path(args.out).resolve().parent

    stream = open(args.out, "a", buffering=1) if args.out else None
    try:
        while True:
            record = {"t": time.time(), "units": units(log_dir=log_dir)}
            line = json.dumps(record, separators=(",", ":"))
            if stream is not None:
                stream.write(line + "\n")
            else:
                print(line, flush=True)
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0
    finally:
        if stream is not None:
            stream.close()


if __name__ == "__main__":
    raise SystemExit(main())

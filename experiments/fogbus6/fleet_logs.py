"""Read the fleet's own logs, so a request can be decomposed without instrumenting it.

A real-host measurement has two records of every request: the user application's
actuator log, which is the interval the paper reports, and the components' logs on
the seven VMs, which say what that interval was made of. This module reads the
second, and it reads it without changing the runtime: every timestamp comes from a
line FogBus already writes.

Two rules keep the reading honest.

* **Attribution is positional, not temporal.** The campaign runs one request at a
  time and harvests each host's log before the next request starts, so the lines
  that appeared since the previous harvest are exactly the lines that request
  produced. Nothing here assumes that the seven machines share a clock.
* **Every interval is single-host.** A spawn->registered dispatch is timed by the
  actor that spawned the executor; an executor's own lifecycle is timed by that
  executor. Clock offset between machines therefore cannot enter any number this
  module reports, which is why no cross-host subtraction appears below.

The master's ``Scheduling Summary`` block gives the third record: the scheduler's
own decision time and the assignment it chose, task by task. That is what lets a
live placement be compared with what the twin said it would cost.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOSTS_DIR = HERE.parent / "hosts"
#: Identity file for the harvest. The tailnet VMs take one key and the boards
#: take the ssh configuration's own per-host keys, so an empty value means
#: "let ssh decide" rather than "no authentication".
SSH_KEY = os.environ.get(
    "FB6_SSH_KEY", str(Path.home() / ".ssh" / "fb6-cluster"))
# Remote deployment root and user are pinned per campaign through
# the environment so an old artefact and a new run cannot be confused.
REMOTE_ROOT = os.environ.get("FB6_REMOTE_ROOT", "/opt/fogbus6")
REMOTE_USER = os.environ.get("FB6_REMOTE_USER", "ubuntu")
HOSTS_FILE = Path(os.environ.get("FB6_HOSTS", HOSTS_DIR / "hosts.tsv"))
#: The launcher writes the run id it just started to ``.runid-fb6``
#: (``deploy_cluster.sh``), while the retired ``fleet.sh`` wrote ``.runid``. Reading the
#: wrong one pointed ``log_path`` at a log from an older run: ``harvest`` returned
#: nothing from it, so every ``decision_ms`` was None and the merged artefact
#: crashed the manuscript check on a subtraction from None. Prefer the live file,
#: keep ``FB6_RUNID`` as the explicit override.
RUNID_FILE = Path(
    os.environ.get(
        "FB6_RUNID",
        HOSTS_DIR / ".runid-fb6"
        if (HOSTS_DIR / ".runid-fb6").exists()
        else HOSTS_DIR / ".runid",
    )
)
#: Unit and log prefix. The retired fleet's launcher wrote ``fogbus-*``; the
#: tailnet fleet's launcher writes ``fb6-*``, and reading the wrong one silently
#: returns an empty log, which is how a campaign of 144 requests was archived
#: with zero task executors.
UNIT_PREFIX = os.environ.get("FB6_UNIT_PREFIX", "fb6")
CONTROL_DIR = Path("/tmp/fogbus6-cm")

STAMP = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+)\]")

#: The same timestamp without the log line's brackets, which is how ``req.sh``
#: prints the three boundaries it reads out of the user application's log.
PLAIN_STAMP = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+)")

#: Actor-side line that starts one task executor: it names the port the executor
#: will listen on, which is the only field unique to a single instance on a host.
SPAWN = re.compile(
    r"--bindPort (\d+) --bindIP [\d.]+ --masterIP [\d.]+ --masterPort \d+ "
    r"--userID \d+ --taskName (\S+)"
)

#: Executor-side component name, e.g.
#: ``TaskExecutor-S09_tone_map-N/A-5_User-1-198.51.100.21-50201_Master-?...``.
EXEC_NAME = re.compile(
    r"TaskExecutor-(?P<task>.+?)-N/A-\d+_User-\d+_(?P<ip>[\d.]+)-(?P<port>\d+)_Master"
)

DECISION_MS = re.compile(r"Scheduling used time:\s*([\d.]+) ms")
#: The scheduler's name is the token immediately before "Scheduling used time".
#: It is *not* at the start of the line: the runtime's formatter prefixes every
#: line with ``[timestamp][source path][component][level]``, so anchoring this at
#: ``^`` matched nothing at all and every parsed decision was discarded by the
#: caller's ``if d.get("scheduler")`` filter. That made ``decision_ms`` None in
#: the merged artefact and crashed the manuscript check on the subtraction.
DECISION_SCHEDULER = re.compile(r"(\S+) Scheduling used time")
ESTIMATED_MS = re.compile(r"ResponseTime for (\S+):\s*([\d.]+) ms")
ASSIGNMENT = re.compile(r"'([^']+)': '([^']+)'")
BLOCK_END = "========================================"


#: The runtime's log formatter writes milliseconds as ``%(msecs)d`` --- unpadded ---
#: so a stamp can read ``13:44:13,82`` and mean 82 ms, not 820. This pattern is the
#: only place that knowledge is allowed to live: ``strptime`` with ``%f`` treats the
#: digits after the comma as a *fraction*, so ``,82`` becomes 0.82 s and every
#: interval touching such a stamp is wrong by up to 0.9 s. Roughly one stamp in ten
#: has a millisecond field below 100, which made the error look like a measurement
#: artefact --- negative intervals, wild dispatch times --- rather than a parsing
#: bug, and it survived several campaigns before being traced here.
STAMP_PATTERN = re.compile(
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{1,3})"
)


def parse_stamp(text: str) -> datetime:
    """Parse a log stamp whose millisecond field may be unpadded."""
    match = STAMP_PATTERN.search(text)
    if match is None:
        raise ValueError(f"not a log stamp: {text!r}")
    milliseconds = int(match.group(2))
    return datetime.strptime(
        f"{match.group(1)},{milliseconds:03d}", "%Y-%m-%d %H:%M:%S,%f"
    )


def host_rows() -> list[dict]:
    """The fleet layout, from the same file the orchestration reads.

    Supports optional trailing columns ``ssh_target``, ``remote_root``, and
    ``unit_suffix`` for SSH-relayed HPC nodes and multi-actor hosts while
    remaining 100% compatible with 6-column TSVs.
    """
    rows = []
    for line in HOSTS_FILE.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        role, name, ip, quota, cores, tier = parts[:6]
        ssh_target = parts[6].strip() if len(parts) > 6 and parts[6].strip() else ip
        remote_root = parts[7].strip() if len(parts) > 7 and parts[7].strip() else REMOTE_ROOT
        unit_suffix = parts[8].strip() if len(parts) > 8 and parts[8].strip() else ""
        rows.append({
            "role": role,
            "name": name,
            "ip": ip,
            "quota": quota,
            "cores": int(cores),
            "tier": tier,
            "ssh_target": ssh_target,
            "remote_root": remote_root,
            "unit_suffix": unit_suffix,
        })
    return rows


def master_ip() -> str:
    """The address the client binds and dials on the master host.

    ``FB6_MASTER_IP`` wins, because a hosts file may name the master by its ssh
    alias, and a name is not an address the client can bind: the request then
    runs through the user port range and reaches no master, which looks exactly
    like a slow experiment. The board hosts file names the master that way, so
    the override is the ordinary path there rather than an exception.
    """
    override = os.environ.get("FB6_MASTER_IP", "").strip()
    if override:
        return override
    for row in host_rows():
        if row.get("role") != "master":
            continue
        ip = str(row.get("ip", "")).strip()
        if ip and ip[0].isdigit():
            return ip
        raise RuntimeError(
            f"the master row names {ip!r}, which is not an address; "
            "set FB6_MASTER_IP")
    raise RuntimeError(f"no master row in {HOSTS_FILE}; set FB6_MASTER_IP")


def run_id() -> str:
    return RUNID_FILE.read_text().strip()


@dataclass
class TaskInstance:
    """One task executor process, timed by the host that ran it."""

    task: str
    host: str
    ip: str
    port: int
    spawned_at: datetime | None = None
    registered_at: datetime | None = None
    receiving_at: datetime | None = None
    exited_at: datetime | None = None

    @staticmethod
    def _ms(later: datetime | None, earlier: datetime | None) -> float | None:
        if later is None or earlier is None:
            return None
        return (later - earlier).total_seconds() * 1000.0

    @property
    def dispatch_ms(self) -> float | None:
        """Spawning one Python process per task: interpreter, imports, socket."""
        return self._ms(self.registered_at, self.spawned_at)

    @property
    def wait_ms(self) -> float | None:
        """Registered -> first data: the executor waiting for its parent."""
        return self._ms(self.receiving_at, self.registered_at)

    @property
    def active_ms(self) -> float | None:
        """First data -> exit: this task's share of the request itself."""
        return self._ms(self.exited_at, self.receiving_at)

    @property
    def life_ms(self) -> float | None:
        return self._ms(self.exited_at, self.spawned_at)

    def as_dict(self) -> dict:
        return {
            "task": self.task,
            "host": self.host,
            "ip": self.ip,
            "port": self.port,
            "spawned_at": self.spawned_at.isoformat() if self.spawned_at else None,
            "dispatch_ms": self.dispatch_ms,
            "wait_ms": self.wait_ms,
            "active_ms": self.active_ms,
            "life_ms": self.life_ms,
        }


def parse_actor_lines(lines: list[str], host: str, ip: str) -> list[TaskInstance]:
    """Task executors described by one host's freshly written log lines.

    Instances are keyed by listening port, because an actor gives every executor
    it starts a distinct one. Repeated lines are harmless: each field keeps the
    first timestamp seen for its port.
    """
    spawns: dict[int, tuple[datetime, str]] = {}
    instances: dict[int, TaskInstance] = {}

    def touch(port: int, task: str) -> TaskInstance:
        if port not in instances:
            instances[port] = TaskInstance(task=task, host=host, ip=ip, port=port)
        return instances[port]

    for line in lines:
        match = STAMP.search(line)
        if not match:
            continue
        stamp = parse_stamp(match.group(1))

        if "actor/initiator/taskExecutor.py" in line:
            found = SPAWN.search(line)
            if found:
                port, task = int(found.group(1)), found.group(2)
                if port not in spawns:
                    spawns[port] = (stamp, task)
                    instance = touch(port, task)
                    if instance.spawned_at is None:
                        instance.spawned_at = stamp
            continue

        found = EXEC_NAME.search(line)
        if not found:
            continue
        port, task = int(found.group("port")), found.group("task")
        instance = touch(port, task)
        if "KEEP RECEIVING" in line and instance.receiving_at is None:
            instance.receiving_at = stamp
        elif "Exiting: User Deregistered" in line and instance.exited_at is None:
            instance.exited_at = stamp
        elif "Registered." in line and instance.registered_at is None:
            instance.registered_at = stamp

    return [instances[port] for port in sorted(instances)]


def parse_master_decisions(lines: list[str]) -> list[dict]:
    """The scheduler's summary blocks: decision time, estimate, assignment.

    The block is one multi-line log record, so its only timestamp is on the line
    that opens the record; every decision reported here is that record's time.
    """
    decisions = []
    for index, line in enumerate(lines):
        found = DECISION_MS.search(line)
        if not found:
            continue
        opened_at = None
        for back in range(index, -1, -1):
            match = STAMP.search(lines[back])
            if match:
                opened_at = parse_stamp(match.group(1))
                break
        scheduler = DECISION_SCHEDULER.search(line)
        assignment = {}
        estimated = None
        for forward in range(index + 1, min(len(lines), index + 40)):
            if lines[forward].startswith(BLOCK_END) or BLOCK_END in lines[forward]:
                break
            if estimated is None:
                estimate = ESTIMATED_MS.search(lines[forward])
                if estimate:
                    estimated = {"application": estimate.group(1),
                                 "ms": float(estimate.group(2))}
            for name, actor in ASSIGNMENT.findall(lines[forward]):
                assignment[name] = actor
        decisions.append({
            "at": opened_at.isoformat() if opened_at else None,
            "scheduler": scheduler.group(1) if scheduler else None,
            "decision_ms": float(found.group(1)),
            "estimated": estimated,
            "assignment": assignment,
        })
    return decisions


class Fleet:
    """One ssh session set over the seven VMs, plus per-host log positions."""

    def __init__(self, key: str = SSH_KEY):
        self.key = key
        self.hosts = host_rows()
        self.rid = run_id()
        self.position = {row["name"]: 0 for row in self.hosts}
        CONTROL_DIR.mkdir(parents=True, exist_ok=True)

    # -- transport ---------------------------------------------------------
    def _ssh_args(self, target: str) -> list[str]:
        # ControlPersist keeps the channel open between harvests. When `target`
        # is an SSH config alias (does not start with a digit and has no '@'),
        # let ~/.ssh/config supply per-host User, IdentityFile, and ProxyJump.
        is_alias = bool(target) and not target[0].isdigit() and "@" not in target
        if is_alias:
            identity: list[str] = []
            dest = target
        else:
            identity = ["-i", self.key] if str(self.key).strip() else []
            dest = target if "@" in target else f"{REMOTE_USER}@{target}"
        return [
            "ssh", "-n", *identity,
            "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={CONTROL_DIR}/%r@%h:%p",
            "-o", "ControlPersist=900",
            dest,
        ]

    def target_for(self, row: dict) -> str:
        return str(row.get("ssh_target") or row["ip"])

    def ssh(self, ip: str, *command: str, timeout: int = 300) -> str:
        result = subprocess.run(self._ssh_args(ip) + list(command),
                                capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0:
            raise RuntimeError(
                f"ssh {ip} {' '.join(command)[:120]} failed: {result.stderr[-300:]}")
        return result.stdout

    def by_name(self, name: str) -> dict:
        for row in self.hosts:
            if row["name"] == name:
                return row
        raise KeyError(name)

    def log_path(self, name: str) -> str:
        try:
            row = self.by_name(name)
        except KeyError:
            row = {}
        rroot = row.get("remote_root") or REMOTE_ROOT
        usfx = row.get("unit_suffix") or ""
        if name == "master":
            return f"{rroot}/logs/{UNIT_PREFIX}-master-{self.rid}.log"
        return f"{rroot}/logs/{UNIT_PREFIX}-actor{usfx}-{self.rid}.log"

    # -- harvest -----------------------------------------------------------
    def harvest(self) -> dict[str, list[str]]:
        """The lines each host wrote since the previous harvest."""
        fresh: dict[str, list[str]] = {}
        for row in self.hosts:
            name, path = row["name"], self.log_path(row["name"])
            seen = self.position[name]
            command = (
                f"if [ -f {path} ]; then "
                f"echo \"###TOTAL $(wc -l < {path})\"; awk -v s={seen} 'NR>s' {path}; "
                f"else echo '###TOTAL 0'; fi")
            # A harvest must never block a campaign: one unreachable host used
            # to cost its full ssh timeout, and with seven hosts a single
            # wedged connection could stall a run with no message at all.
            # An empty read is reported as an empty read.
            try:
                text = self.ssh(self.target_for(row), command, timeout=20)
            except Exception:
                text = ""
            total, lines = 0, []
            for line in text.splitlines():
                if line.startswith("###TOTAL"):
                    total = int(line.split()[1])
                else:
                    lines.append(line)
            if total < seen:
                # The run id changed under us (a restart), so the file is a
                # different one and the old position is meaningless.
                self.position[name] = 0
                lines = []
            else:
                self.position[name] = total
            fresh[name] = lines
        return fresh

    def snapshot_clock(self) -> dict[str, float]:
        """Offset of each host's wall clock from this driver's, in milliseconds.

        Nothing in the analysis needs this --- every interval above is single-host
        --- but a reader is entitled to know whether the timestamps could have been
        compared, and a synchronised fleet is part of the apparatus description.
        """
        offsets = {}
        for row in self.hosts:
            before = datetime.now().timestamp() * 1000.0
            text = self.ssh(self.target_for(row), "date +%s%3N").strip()
            after = datetime.now().timestamp() * 1000.0
            offsets[row["name"]] = float(text) - (before + after) / 2.0
        return offsets

    def capacity(self) -> list[dict]:
        """The cgroup cap actually in force, read back rather than assumed."""
        rows = []
        for row in self.hosts:
            usfx = row.get("unit_suffix") or ""
            units = (f"{UNIT_PREFIX}-master-{self.rid} {UNIT_PREFIX}-logger-{self.rid}"
                     if row["role"] == "master"
                     else f"{UNIT_PREFIX}-actor{usfx}-{self.rid}")
            command = (
                f"for u in {units}; do "
                f"q=$(systemctl show $u -p CPUQuotaPerSecUSec --value 2>/dev/null); "
                f"q2=$(systemctl show $u -p CPUQuota --value 2>/dev/null); "
                f"echo \"$u quota_us=$q\"; done")
            text = self.ssh(self.target_for(row), command, timeout=60)
            rows.append({"name": row["name"], "tier": row["tier"],
                         "declared_quota": row["quota"], "systemd": text.strip()})
        return rows

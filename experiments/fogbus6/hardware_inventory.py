#!/usr/bin/env python3
"""Harvest the rig's hardware facts from the machines themselves.

The manuscript prints a table of the fifteen machines the campaigns run on. The
host inventories carry each host's role, tier and core count, and a campaign
manifest carries each VM's processor, but memory was recorded nowhere --- so the
table's RAM cells had no artefact behind them, while the paper's own rule is that
every printed number traces to one. This harvest reads each host's total memory,
its core count and its model over ssh and stores them with the command that
produced them.

It changes nothing: every remote command reads ``/proc`` or the device tree.

    python3 hardware_inventory.py             # harvest and write results/
    python3 hardware_inventory.py --dry-run   # print, write nothing

The ssh targets are the repository's own conventions. The tailnet fleet rows in
``hosts.example.tsv`` are reached as ``fb6-<name>``; the board rows in
``hosts.example.tsv`` are reached by their own names, which are ssh aliases. The
boards file also names a master, but the board campaigns share the tailnet master
(see ``results/campaigns/*-board-*/manifest.json``: the last board campaign's
inventory names ``fb6-master``), so the master comes from the tailnet file
alone and the boards file contributes its eight actors.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOSTS = HERE.parent / "hosts"
RESULTS = HERE / "results"
OUTPUT = RESULTS / "hardware_inventory.json"

#: One ssh round trip per host: total memory, cores, the x86 model string and the
#: device-tree model the boards answer with. The two model lines are exclusive to
#: the two kinds of machine, so an empty one names the kind.
REMOTE = (
    "awk '/MemTotal/ {print $2}' /proc/meminfo; "
    "nproc; "
    "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2; "
    "cat /proc/device-tree/model 2>/dev/null; echo"
)

SSH_TIMEOUT = 20


def read_hosts(name: str) -> list[dict]:
    """A host inventory, the way the fleet orchestration reads it."""
    rows = []
    for line in (HOSTS / name).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.strip().split("\t")
        if len(parts) < 6:
            continue
        role, host, _ip, _quota, cores, tier = parts[:6]
        rows.append({"role": role, "name": host, "cores": int(cores),
                     "tier": tier})
    return rows


def ssh_target(row: dict, kind: str) -> str:
    """The alias the repository reaches this host by."""
    if kind == "vm":
        return f"fb6-{row['name']}"
    return row["name"]


def board_class(model: str) -> str:
    """The manuscript's name for a board, from its device-tree model."""
    if "Raspberry Pi 5" in model:
        return "RPi 5B"
    if "Raspberry Pi 4" in model:
        return "RPi 4B"
    return "unknown"


def harvest(target: str) -> dict:
    out = subprocess.run(
        ["ssh", "-n", "-o", "BatchMode=yes",
         "-o", f"ConnectTimeout={SSH_TIMEOUT}", target, REMOTE],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or f"ssh to {target} failed")
    lines = out.stdout.splitlines()
    memory_kb = int(lines[0].strip()) if lines and lines[0].strip() else None
    cores = int(lines[1].strip()) if len(lines) > 1 and lines[1].strip() else None
    # grep emits no line at all when it finds nothing, so the two model strings
    # cannot be read by position: the boards answer with a "Raspberry Pi" line,
    # the VMs with an x86 model name, and either may be missing.
    cpu_model = ""
    board_model = ""
    for line in lines[2:]:
        text = line.strip()
        if not text:
            continue
        if "Raspberry Pi" in text:
            board_model = text
        else:
            cpu_model = text
    return {"mem_total_kb": memory_kb, "cores": cores,
            "cpu_model": cpu_model or None, "board_model": board_model or None}


def build() -> dict:
    rows = []
    vms = read_hosts("hosts.example.tsv")
    boards = [row for row in read_hosts("hosts.example.tsv")
              if row["role"] == "actor"]
    for kind, hosts in (("vm", vms), ("board", boards)):
        for row in hosts:
            target = ssh_target(row, kind)
            facts = harvest(target)
            entry = {
                "name": row["name"],
                "kind": kind,
                "role": row["role"],
                "tier": row["tier"],
                "ssh": target,
                **facts,
            }
            if facts["mem_total_kb"]:
                entry["mem_gib"] = round(facts["mem_total_kb"] / 1024 / 1024, 2)
            if kind == "board":
                entry["class"] = board_class(facts["board_model"] or "")
            else:
                entry["class"] = "VM"
            if facts["cores"] != row["cores"]:
                entry["inventory_core_mismatch"] = row["cores"]
            rows.append(entry)
    return {
        "experiment": "hardware_inventory",
        "question": "what are the fifteen machines' memory, cores and models?",
        "provenance": {
            "command": ("ssh -n -o BatchMode=yes <host> "
                        "\"awk '/MemTotal/ {print $2}' /proc/meminfo; nproc; "
                        "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2; "
                        "cat /proc/device-tree/model\""),
            "hosts_files": ["experiments/hosts/hosts.example.tsv",
                            "experiments/hosts/hosts.example.tsv"],
            "ssh_targets": "fb6-<name> for the tailnet VMs, the name itself "
                           "for the boards",
            "captured_utc": dt.datetime.now(dt.UTC)
                              .strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "rows": rows,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the harvest without writing results/")
    args = parser.parse_args(argv[1:])
    payload = build()
    if not args.dry_run:
        OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote {OUTPUT}")
    for row in payload["rows"]:
        print(f"  {row['name']:10s} {row['class']:6s} {row['tier']:6s} "
              f"{row['cores']} cores  {row.get('mem_gib', '?'):>5} GiB  "
              f"{row['cpu_model'] or row['board_model']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

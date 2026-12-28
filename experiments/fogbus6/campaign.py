#!/usr/bin/env python3
"""Run one campaign and archive everything needed to reuse it later.

A campaign is a command (a driver, a shell script, a sweep) plus the state of the
apparatus at the moment it ran. This wrapper records both, because a result file
without its apparatus is not reusable: the fleet is rebuilt, the link matrix is
injected, the quotas are read back, and six months later the only way to know
what produced a number is the manifest written here.

Layout of a run directory, under ``results/campaigns/<runid>/``:

    command.txt        the exact command line, one argv per line
    env.json           the environment variables that were set for the run
    manifest.json      git state, host inventory, clocks, quotas, links, qdiscs
    logs/              the fleet's own logs, gzipped, one file per host
    artefacts/         copies of every results/*.json the run touched
    stdout.txt         combined stdout and stderr of the command
    status.json        exit code, wall clock, start and end timestamps
    README.md          a human summary, written after the run

The index at ``results/campaigns/INDEX.json`` lists every run in order.

Usage:
    campaign.py run --name m1-calibration -- python3 m1_calibration.py --out ...
    campaign.py list

The wrapper never edits a result file and never retries a failed command: a
failed campaign is archived as failed, which is the only honest thing to do with
it. It exits with the command's exit code.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOSTS_DIR = HERE.parent / "hosts"
RESULTS = HERE / "results"
CAMPAIGNS = RESULTS / "campaigns"
INDEX = CAMPAIGNS / "INDEX.json"
RUNTIME = Path(os.environ.get("FOGBUS6_ROOT", Path(__file__).resolve().parents[2]))
REMOTE_ROOT = os.environ.get("FB6_REMOTE_ROOT", "/opt/fogbus6")
MASTER = os.environ.get("FB6_MASTER", "fb6-master")
ACTORS_FILE = Path(os.environ.get("FB6_ACTORS_FILE", HOSTS_DIR / "actors-3site.example.tsv"))
HOSTS_FILE = Path(os.environ.get("FB6_HOSTS", HOSTS_DIR / "hosts.example.tsv"))

#: Defaults every campaign runs under. They name the live apparatus once, so a
#: driver cannot silently measure the retired fleet: the remote user and root
#: differ between the two, and the run id file does too.
DEFAULTS = {
    "FB6_MASTER": "fb6-master",
    "FB6_REMOTE_ROOT": "/opt/fogbus6",
    "FB6_REMOTE_USER": "ubuntu",
    "FB6_HOSTS": str(HOSTS_DIR / "hosts.example.tsv"),
    "FB6_RUNID": str(HOSTS_DIR / ".runid-fb6"),
    "FB6_ACTORS_FILE": str(HOSTS_DIR / "actors-3site.example.tsv"),
    "FOGBUS6_ROOT": str(RUNTIME),
}


def log(message: str) -> None:
    print(f"[campaign] {message}", file=sys.stderr, flush=True)


def run(command: list[str], *, stdin_text: str | None = None,
        timeout: float | None = 120.0,
        env: dict[str, str] | None = None) -> tuple[int, str]:
    """Run a command and return (exit code, combined output). Never raises."""
    try:
        proc = subprocess.run(
            command, capture_output=True, text=True, input=stdin_text,
            timeout=timeout, check=False, env=env,
        )
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout}s"
    except FileNotFoundError as exc:
        return 127, str(exc)


def ssh(host: str, command: str, timeout: float = 60.0) -> tuple[int, str]:
    return run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                host, command], timeout=timeout)


def git_state(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path), "present": False}
    code, head = run(["git", "-C", str(path), "rev-parse", "HEAD"], timeout=20)
    _, status = run(["git", "-C", str(path), "status", "--porcelain"], timeout=20)
    _, log_line = run(["git", "-C", str(path), "log", "-1", "--format=%cI %s"],
                      timeout=20)
    return {
        "path": str(path),
        "present": True,
        "head": head.strip() if code == 0 else None,
        "dirty": bool(status.strip()),
        "dirty_paths": status.strip().splitlines()[:40],
        "head_commit": log_line.strip(),
    }


def deployed_runtime() -> dict:
    """What the master is actually running, not what the checkout holds.

    The manifest used to name only the local head, so a campaign that started
    after a commit but before a deploy recorded a commit the fleet had never
    seen. The deploy script writes ``<head> <timestamp>`` to
    ``$REMOTE_ROOT/.deployed-commit`` on every host, which is what this reads.
    """
    marker = f"{REMOTE_ROOT}/.deployed-commit"
    code, out = ssh(MASTER, f"cat {marker} 2>/dev/null")
    if code != 0 or not out.strip():
        return {"present": False, "marker": marker}
    fields = out.split()
    return {
        "present": True,
        "marker": marker,
        "head": fields[0] if fields else None,
        "deployed_at": fields[1] if len(fields) > 1 else None,
    }


def hosts() -> list[dict]:
    rows = []
    for line in HOSTS_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        role, name, ip, quota, cores, tier = parts[:6]
        rows.append({"role": role, "name": name, "ip": ip.strip(),
                     "quota": quota, "cores": int(cores), "tier": tier})
    return rows


def ssh_name(row: dict) -> str:
    """How to reach a host from the host file's own address column.

    The tailnet fleet stores an IP there and is reached through the
    ``fb6-<name>`` aliases; the boards store the alias itself. Rewriting
    every non-master to the tailnet prefix made all eight boards unreachable in
    their manifests, whose clock and qdisc fields then recorded the ssh error
    text as if it were apparatus state.
    """
    if row["role"] == "master":
        return MASTER
    address = str(row.get("ip") or "").strip()
    if address and not _IPV4.match(address):
        return address
    return f"fb6-{row['name']}"


_IPV4 = re.compile(r"^\d+\.\d+\.\d+\.\d+$")


def collect_manifest(runid: str, env: dict | None = None) -> dict:
    rows = hosts()
    inventory = []
    for row in rows:
        host = ssh_name(row)
        rec = dict(row)
        code, out = ssh(host, "hostname; uname -r; nproc; "
                              "awk -F: '/model name/ {print $2; exit}' /proc/cpuinfo; "
                              "python3 --version; command -v tc; command -v tailscale")
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        rec.update({
            "ssh": host,
            "reachable": code == 0,
            "hostname": lines[0] if len(lines) > 0 else None,
            "kernel": lines[1] if len(lines) > 1 else None,
            "vcpu": lines[2] if len(lines) > 2 else None,
            "cpu_model": lines[3] if len(lines) > 3 else None,
            "python": lines[4] if len(lines) > 4 else None,
        })
        _, clock = ssh(host, "chronyc tracking 2>/dev/null | "
                             "awk '/System time|RMS offset/ {print}'")
        rec["clock"] = clock.strip().splitlines()
        _, quota = ssh(host, "systemctl show 'fb6-actor-*' -p CPUQuotaPerSecUSec "
                             "--value 2>/dev/null | head -3")
        rec["cpu_quota_per_sec_usec"] = [line for line in quota.split() if line]
        _, qdisc = ssh(host, "sudo tc qdisc show dev tailscale0 2>/dev/null")
        rec["tailscale0_qdisc"] = qdisc.strip().splitlines()[:6]
        _, ts = ssh(host, "tailscale status --json 2>/dev/null | "
                          "python3 -c 'import json,sys;d=json.load(sys.stdin);"
                          "print(d.get(\"BackendState\"))'")
        rec["tailscale_state"] = ts.strip()
        inventory.append(rec)

    _, ts_full = run(["tailscale", "status"], timeout=20)
    _, netcheck = run(["tailscale", "netcheck"], timeout=40)
    links = RESULTS / "tailnet_baseline.json"
    return {
        "runid": runid,
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": {
            "runtime": git_state(RUNTIME),
            "runtime_deployed": deployed_runtime(),
            "paper": git_state(HERE.parent.parent),
        },
        "hosts_file": str(HOSTS_FILE),
        "actors_file": str(ACTORS_FILE),
        "inventory": inventory,
        "tailscale_status": ts_full.strip().splitlines()[:40],
        "tailscale_netcheck": netcheck.strip().splitlines()[:30],
        "link_matrix": json.loads(links.read_text()) if links.exists() else None,
        "env": env if env is not None else {**DEFAULTS},
    }


def fetch_logs(runid_dir: Path, rows: list[dict]) -> list[str]:
    """Copy the fleet's own logs for the current run id, gzipped."""
    out_dir = runid_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    rid = (HOSTS_DIR / ".runid-fb6").read_text().strip() if \
        (HOSTS_DIR / ".runid-fb6").exists() else ""
    fetched = []
    for row in rows:
        host = ssh_name(row)
        pattern = (f"{REMOTE_ROOT}/logs/fb6-master-{rid}.log" if row["role"] == "master"
                   else f"{REMOTE_ROOT}/logs/fb6-actor-{rid}.log")
        code, data = ssh(host, f"sudo cat {pattern} 2>/dev/null", timeout=90)
        if code == 0 and data:
            path = out_dir / f"{row['name']}.log.gz"
            with gzip.open(path, "wt") as handle:
                handle.write(data)
            fetched.append(str(path.relative_to(runid_dir)))
    return fetched


#: The files a campaign may write into ``results/``: the envelopes, and the
#: verify reports that prove the regime a block ran under. The reports were not
#: archived before, so an archive could show a matrix block's timings but not
#: whether its qdiscs had bound.
ARTEFACT_PATTERNS = ("*.json", "*verify*.txt")


def post_run_qdiscs(manifest: dict) -> dict[str, list[str]]:
    """The shaping still applied to each host when the run ended."""
    shaped = {}
    for host in manifest.get("inventory") or []:
        code, out = ssh(ssh_name(host),
                         "sudo tc qdisc show dev tailscale0 2>/dev/null | "
                         "head -3", timeout=30)
        shaped[host["name"]] = out.strip().splitlines() if code == 0 else []
    return shaped


def snapshot_results() -> dict[str, float]:
    return {path.name: path.stat().st_mtime
            for pattern in ARTEFACT_PATTERNS for path in RESULTS.glob(pattern)}


def copy_artefacts(runid_dir: Path, before: dict[str, float]) -> list[str]:
    """Copy every result file the run created or rewrote."""
    out_dir = runid_dir / "artefacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for pattern in ARTEFACT_PATTERNS:
        for path in sorted(RESULTS.glob(pattern)):
            if before.get(path.name) != path.stat().st_mtime:
                shutil.copy2(path, out_dir / path.name)
                copied.append(path.name)
    return copied


def git_describe() -> str:
    code, out = run(["git", "-C", str(HERE.parent.parent), "describe", "--always",
                     "--dirty"], timeout=20)
    return out.strip() if code == 0 else "unknown"


def runtime_on_fleet(manifest: dict) -> str:
    """The deployed head, and a warning when it is not the checkout's."""
    deployed = (manifest.get("git") or {}).get("runtime_deployed") or {}
    runtime = (manifest.get("git") or {}).get("runtime") or {}
    if not deployed.get("present"):
        return "unrecorded (no deploy marker; redeploy to record it)"
    head = deployed.get("head") or "unknown"
    checkout = runtime.get("head")
    if checkout and not str(head).startswith(str(checkout)[:12]):
        return f"{head} at {deployed.get('deployed_at')} (NOT the checkout head {checkout[:12]})"
    return f"{head} at {deployed.get('deployed_at')}"


def write_readme(runid_dir: Path, manifest: dict, status: dict) -> None:
    lines = [
        f"# Campaign {manifest['runid']}",
        "",
        f"- started: {status['started']}",
        f"- ended: {status['ended']}",
        f"- wall clock: {status['duration_s']:.1f} s",
        f"- exit code: {status['exit_code']}",
        f"- paper commit: `{manifest['git']['paper']['head']}`"
        f" ({'dirty' if manifest['git']['paper']['dirty'] else 'clean'})",
        f"- runtime commit (checkout): `{manifest['git']['runtime']['head']}`"
        f" ({'dirty' if manifest['git']['runtime']['dirty'] else 'clean'})",
        f"- runtime on the fleet: `{runtime_on_fleet(manifest)}`",
        "",
        "## Command",
        "",
        "```",
        " ".join(shlex.quote(a) for a in status["argv"]),
        "```",
        "",
        "## Hosts",
        "",
        "| name | tier | quota | tailnet | reachable | clock |",
        "|---|---|---|---|---|---|",
    ]
    for host in manifest["inventory"]:
        clock = " ".join(host.get("clock") or [])[:60]
        lines.append(f"| {host['name']} | {host['tier']} | {host['quota']} | "
                     f"{host['ip']} | {host['reachable']} | {clock} |")
    lines += ["", "## Files", ""]
    for key in ("artefacts", "logs"):
        for name in status.get(key, []):
            lines.append(f"- `{key}/{name}`")
    (runid_dir / "README.md").write_text("\n".join(lines) + "\n")


def cmd_run(name: str, argv: list[str], overrides: dict | None = None) -> int:
    runid = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + name
    runid_dir = CAMPAIGNS / runid
    runid_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    t0 = time.time()
    before = snapshot_results()

    # One environment for the run and for its record. DEFAULTS name the live
    # apparatus for anything unset; an exported variable and an explicit flag
    # both beat them, in that order. The run used to merge os.environ below
    # DEFAULTS while the manifest recorded the opposite precedence, so the
    # archived environment could name a fleet the run had not touched.
    run_env = {**DEFAULTS,
               **{k: v for k, v in os.environ.items()
                  if k.startswith(("FB6_", "PRECOMMIT_", "TASK_TIER_MASK",
                                   "FIXED_HOST", "FOGBUS6_"))},
               **(overrides or {})}
    # The manifest, the inventory, the log fetch and the run must all read the
    # same apparatus. These were module-level constants bound from the importing
    # shell's environment, so a --master or --hosts flag reached the driver but
    # not the archive, and the board campaign's inventory probes went to the
    # tailnet aliases.
    global MASTER, REMOTE_ROOT, HOSTS_FILE, ACTORS_FILE
    MASTER = run_env.get("FB6_MASTER", MASTER)
    REMOTE_ROOT = run_env.get("FB6_REMOTE_ROOT", REMOTE_ROOT)
    HOSTS_FILE = Path(run_env.get("FB6_HOSTS", str(HOSTS_FILE)))
    ACTORS_FILE = Path(run_env.get("FB6_ACTORS_FILE", str(ACTORS_FILE)))
    manifest = collect_manifest(runid, env=run_env)
    (runid_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    (runid_dir / "command.txt").write_text("\n".join(argv) + "\n")
    (runid_dir / "env.json").write_text(
        json.dumps(run_env, indent=1, sort_keys=True) + "\n")
    log(f"{runid}: manifest written, running {argv[0]}")
    code, output = run(argv, timeout=None, env=run_env)
    duration = time.time() - t0
    (runid_dir / "stdout.txt").write_text(output)
    if output:
        sys.stderr.write(output if output.endswith("\n") else output + "\n")

    status = {
        "argv": argv,
        "exit_code": code,
        "started": started,
        "ended": datetime.now(UTC).isoformat(timespec="seconds"),
        "duration_s": round(duration, 1),
        "artefacts": copy_artefacts(runid_dir, before),
    }
    # The inventory above is taken before the run, so its qdisc column shows the
    # fleet unshaped. A run that ends with the matrix still applied would leave
    # no record of the state its last block actually ran under.
    status["post_run_qdisc"] = post_run_qdiscs(manifest)
    status["logs"] = fetch_logs(runid_dir, hosts())
    (runid_dir / "status.json").write_text(
        json.dumps(status, indent=1, sort_keys=True) + "\n")
    write_readme(runid_dir, manifest, status)

    index = json.loads(INDEX.read_text()) if INDEX.exists() else {"runs": []}
    index["runs"].append({
        "runid": runid,
        "name": name,
        "started": started,
        "duration_s": status["duration_s"],
        "exit_code": code,
        "argv": argv,
        "git_describe": git_describe(),
        "artefacts": status["artefacts"],
    })
    INDEX.write_text(json.dumps(index, indent=1) + "\n")
    log(f"{runid}: exit {code} after {status['duration_s']} s, "
        f"{len(status['artefacts'])} artefacts, {len(status['logs'])} logs")
    return code


def cmd_list() -> int:
    if not INDEX.exists():
        print("no campaigns yet")
        return 0
    for entry in json.loads(INDEX.read_text())["runs"]:
        print(f"{entry['runid']:40s} exit={entry['exit_code']:3d} "
              f"{entry['duration_s']:8.1f}s  {entry['name']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="run and archive one campaign")
    run_p.add_argument("--name", required=True)
    run_p.add_argument("--hosts", help="FB6_HOSTS for this run (default: the tailnet fleet)")
    run_p.add_argument("--actors-file", help="FB6_ACTORS_FILE for this run")
    run_p.add_argument("--master", help="FB6_MASTER ssh alias for this run")
    run_p.add_argument("--master-ip", help="FB6_MASTER_IP the client binds and dials")
    run_p.add_argument("--ssh-key", help="FB6_SSH_KEY for the log harvest; pass an "
                                         "empty value to let ssh use its own config")
    run_p.add_argument("argv", nargs=argparse.REMAINDER)
    sub.add_parser("list", help="list archived campaigns")
    args = parser.parse_args()
    if args.command == "list":
        return cmd_list()
    argv = args.argv
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        parser.error("run needs a command after --")
    overrides = {}
    for flag, variable in (
        ("hosts", "FB6_HOSTS"),
        ("actors_file", "FB6_ACTORS_FILE"),
        ("master", "FB6_MASTER"),
        ("master_ip", "FB6_MASTER_IP"),
        ("ssh_key", "FB6_SSH_KEY"),
    ):
        value = getattr(args, flag)
        if value is not None:
            overrides[variable] = value
    return cmd_run(args.name, argv, overrides)


if __name__ == "__main__":
    sys.exit(main())

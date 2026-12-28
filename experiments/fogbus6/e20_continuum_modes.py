#!/usr/bin/env python3
"""Campaign N1b: cold vs warm pools across the nine live applications.

The driver runs every published IoT/systems application in the live Fleet in one
of two execution modes (``distributed`` or ``fused``). The master's own
``--taskExecutorCoolPeriod`` decides the pool arm: zero is a Cold Spawn and a
positive period is a Warm Pool. Both the requested mode and the detected cool
period are recorded in every row and in the output filename so an arm can never
be mislabelled.

Four source envelopes are produced (``{cold,warm} x {distributed,fused}``) and
combined by ``--merge`` into ``results/e20_continuum_modes.json``. The merge
computes median, mean and 95% bootstrap confidence intervals for setup latency,
active data-plane latency, wall time, executor spawn/reuse counts and, when the
optional cgroup probe ran, per-request CPU seconds and peak summed RSS. Partial
checkpoints are written after every application cell so an interrupted campaign
keeps all completed cells.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import ResultSet, bootstrap_ci, provenance  # noqa: E402

APPS = (
    ("S08", "SurveillanceCascade9", 9),
    ("S09", "CameraCapturePipeline6", 6),
    ("S10", "SplitInference5", 5),
    ("S15", "CloudGameLoop6", 6),
    ("S41", "WearableECG6", 6),
    ("S46", "UAVSurveyFlight6", 6),
    ("S47", "SurtracTraffic5", 5),
    ("S50", "DeFogTrafficONNX5", 5),
    ("S51", "PhysioNetMITBIH6", 6),
)

ARMS = ("cold", "warm")
MODES = ("distributed", "fused")
FIRST_PORT, LAST_PORT = 50130, 50199
DEFAULT_WARMUP = 3
DEFAULT_REQUESTS = 30
RESAMPLES = 2000

#: Metrics summarised per source cell. Optional metrics are skipped when absent.
SUMMARY_METRICS = (
    "setup_s", "data_ms", "wall_s", "spawned", "reused", "parked",
    "cpu_s_net", "mem_peak_sum_mb",
)


def _median(values: Sequence[float]) -> float | None:
    values = [float(v) for v in values if v is not None]
    return round(statistics.median(values), 6) if values else None


def summarise(values: Iterable[float | None], *, seed: int = 0) -> dict[str, Any]:
    """Median, mean and 95% percentile bootstrap CI for one metric."""
    sample = [float(v) for v in values if v is not None]
    if not sample:
        return {"n": 0, "median": None, "mean": None, "ci95": [None, None]}
    low, high = bootstrap_ci(sample, resamples=RESAMPLES, seed=seed)
    return {
        "n": len(sample),
        "median": round(statistics.median(sample), 6),
        "mean": round(statistics.fmean(sample), 6),
        "ci95_low": round(low, 6),
        "ci95_high": round(high, 6),
        "ci95": [round(low, 6), round(high, 6)],
        "min": round(min(sample), 6),
        "max": round(max(sample), 6),
    }


def _row_is_timed(row: Mapping[str, Any]) -> bool:
    return not bool(row.get("warm", False))


def _app_id_of(row: Mapping[str, Any]) -> str:
    return str(row.get("app_id") or row.get("id") or "")


def _normalise_row(row: Mapping[str, Any], arm: str, mode: str,
                   source: str) -> dict[str, Any]:
    out = dict(row)
    out.setdefault("arm", arm)
    out.setdefault("mode", mode)
    out.setdefault("source_file", source)
    if "application" not in out and out.get("id"):
        out["application"] = out.get("application")
    if "data_plane_ms" in out and "data_ms" not in out:
        out["data_ms"] = out["data_plane_ms"]
    if "data_ms" in out and "data_plane_ms" not in out:
        out["data_plane_ms"] = out["data_ms"]
    if "setup_ms" in out and "setup_s" not in out and out["setup_ms"] is not None:
        out["setup_s"] = round(float(out["setup_ms"]) / 1000.0, 6)
    if "total_ms" in out and "wall_s" not in out and out["total_ms"] is not None:
        out["wall_s"] = round(float(out["total_ms"]) / 1000.0, 6)
    if "wall_s" in out and "total_ms" not in out and out["wall_s"] is not None:
        out["total_ms"] = round(float(out["wall_s"]) * 1000.0, 6)
    if "setup_s" in out and "setup_ms" not in out and out["setup_s"] is not None:
        out["setup_ms"] = round(float(out["setup_s"]) * 1000.0, 6)
    return out


def summarise_rows(rows: Sequence[Mapping[str, Any]], *,
                   fallback_arm: str | None = None,
                   fallback_mode: str | None = None) -> list[dict[str, Any]]:
    """Build per-(arm, mode, application) summaries with bootstrap CIs."""
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        if not _row_is_timed(row):
            continue
        arm = str(fallback_arm or row.get("arm") or "cold")
        mode = str(fallback_mode or row.get("mode") or "distributed")
        app_id = _app_id_of(row)
        if not app_id:
            continue
        grouped.setdefault((arm, mode, app_id), []).append(row)

    meta = {app_id: (application, tasks) for app_id, application, tasks in APPS}
    summary: list[dict[str, Any]] = []
    for (arm, mode, app_id), cell_rows in sorted(grouped.items()):
        application, tasks = meta.get(app_id, (app_id, None))
        entry: dict[str, Any] = {
            "arm": arm,
            "mode": mode,
            "app_id": app_id,
            "application": application,
            "declared_tasks": tasks,
            "n": len(cell_rows),
        }
        for metric in SUMMARY_METRICS:
            values = [row.get(metric) for row in cell_rows]
            values = [v for v in values if v is not None]
            if values:
                entry[metric] = summarise(values)
            else:
                entry[metric] = {"n": 0, "median": None, "mean": None,
                                 "ci95": [None, None]}
        # Keep a flat median for convenience in figures/tables.
        for metric in SUMMARY_METRICS:
            entry[f"{metric}_median"] = entry[metric].get("median")
        entry["rows"] = len(cell_rows)
        summary.append(entry)
    return summary


# ===========================================================================
# resource probing (optional)
# ===========================================================================


class ResourceProbe:
    """Best-effort deployment of ``resource_probe.py`` for one campaign arm."""

    def __init__(self, fleet, runid: str) -> None:
        self.fleet = fleet
        self.runid = runid
        self.dir = HERE / "results" / "e20_probe" / runid
        self.started = False
        self.note = "probe not started"
        self.baseline_start: float | None = None
        self.baseline_stop: float | None = None
        self._has_sudo: dict[str, bool] = {}

    def _check_sudo(self, target: str) -> bool:
        if target in self._has_sudo:
            return self._has_sudo[target]
        try:
            out = self.fleet.ssh(
                target,
                "sudo -n true 2>/dev/null && echo YES || echo NO",
                timeout=20,
            ).strip()
            ok = out.endswith("YES")
        except Exception:
            ok = False
        self._has_sudo[target] = ok
        return ok

    def start(self, baseline_s: float = 10.0) -> None:
        try:
            import e17_resources as e17

            self.dir.mkdir(parents=True, exist_ok=True)
            errors: list[str] = []
            for row in self.fleet.hosts:
                target = self.fleet.target_for(row)
                root = str(row.get("remote_root") or e17.REMOTE_ROOT)
                remote_probe = f"{root}/resource_probe.py"
                out = f"{root}/logs/probe-{self.runid}.jsonl"
                try:
                    use_sudo = self._check_sudo(target)
                    self.fleet.ssh(
                        target,
                        f"{'sudo ' if use_sudo else ''}mkdir -p {root}/logs",
                        timeout=30,
                    )
                    e17.scp_to(target, e17.PROBE, remote_probe)
                    if use_sudo:
                        self.fleet.ssh(
                            target,
                            "sudo pkill -f '[r]esource_probe.py' 2>/dev/null || true",
                            timeout=30,
                        )
                        self.fleet.ssh(
                            target,
                            f"sudo nohup python3 {remote_probe} --interval 0.05 "
                            f"--log-dir {root}/logs --out {out} >/dev/null 2>&1 & echo started",
                            timeout=30,
                        )
                    else:
                        py_cmd = (
                            "PY=$(command -v python3 || echo /opt/fogbus6/.venv/bin/python3)"
                        )
                        self.fleet.ssh(
                            target,
                            'pkill -u "$(id -un)" -f \'[r]esource_probe.py\' 2>/dev/null || true',
                            timeout=30,
                        )
                        self.fleet.ssh(
                            target,
                            f"{py_cmd}; nohup \"$PY\" {remote_probe} --interval 0.05 "
                            f"--log-dir {root}/logs --out {out} >/dev/null 2>&1 < /dev/null & echo started",
                            timeout=30,
                        )
                except Exception as error:  # noqa: BLE001 - recorded note
                    errors.append(f"{target}: {error}")
            import time as _time

            _time.sleep(max(0.0, float(baseline_s)))
            self.baseline_start = time.time()
            time.sleep(1.0)
            self.baseline_stop = time.time()
            self.started = True
            self.note = "ok" if not errors else "; ".join(errors[:4])
        except Exception as error:  # noqa: BLE001
            self.note = f"probe unavailable: {type(error).__name__}: {error}"

    def stop_and_fetch(self) -> dict[str, Any]:
        if not self.started:
            return {"available": False, "note": self.note}
        try:
            import e17_resources as e17

            errors: list[str] = []
            for row in self.fleet.hosts:
                target = self.fleet.target_for(row)
                ip = row["ip"]
                root = str(row.get("remote_root") or e17.REMOTE_ROOT)
                use_sudo = self._has_sudo.get(target, False)
                try:
                    kill_cmd = (
                        "sudo pkill -f '[r]esource_probe.py' 2>/dev/null || true"
                        if use_sudo
                        else 'pkill -u "$(id -un)" -f \'[r]esource_probe.py\' 2>/dev/null || true'
                    )
                    self.fleet.ssh(target, kill_cmd, timeout=30)
                except Exception:
                    pass
                try:
                    local = self.dir / f"{ip}.jsonl"
                    e17.scp_from(target, f"{root}/logs/probe-{self.runid}.jsonl", local)
                except Exception as error:  # noqa: BLE001
                    errors.append(f"fetch {target}: {error}")
            if errors:
                self.note = "; ".join(errors[:4])
            return {"available": True, "dir": str(self.dir), "note": self.note}
        except Exception as error:  # noqa: BLE001
            return {"available": False, "note": f"{type(error).__name__}: {error}"}

    def enrich(self, rows: list[dict[str, Any]]) -> None:
        if not self.started:
            return
        try:
            import e17_resources as e17

            series_by_host = {
                row["ip"]: e17.load_probe(self.dir / f"{row['ip']}.jsonl")
                for row in self.fleet.hosts
            }
            rates = e17.baseline_rates(
                series_by_host,
                self.baseline_start or 0.0,
                self.baseline_stop or 0.0,
            )
            for row in rows:
                first = row.get("first") or row.get("start")
                sent = row.get("sent")
                result = row.get("result_stamp") or row.get("result")
                if not (first and sent and result):
                    continue
                try:
                    start = datetime.fromisoformat(first).timestamp()
                    mid = datetime.fromisoformat(sent).timestamp()
                    stop = datetime.fromisoformat(result).timestamp()
                except Exception:
                    continue
                total = {
                    "cpu_s_raw": 0.0, "cpu_s_net": 0.0,
                    "cpu_s_setup": 0.0, "cpu_s_data": 0.0,
                    "mem_peak_sum_mb": 0.0, "mem_peak_max_mb": 0.0,
                }
                for row_host in self.fleet.hosts:
                    ip = row_host["ip"]
                    metrics = e17.window_metrics(
                        series_by_host.get(ip, {}), start, mid, stop,
                        rates.get(ip, {}),
                    )
                    for key in total:
                        total[key] += metrics.get(key, 0.0)
                row.update({
                    "cpu_s_net": round(total["cpu_s_net"], 6),
                    "cpu_s_raw": round(total["cpu_s_raw"], 6),
                    "cpu_s_setup": round(total["cpu_s_setup"], 6),
                    "cpu_s_data": round(total["cpu_s_data"], 6),
                    "mem_peak_sum_mb": round(total["mem_peak_sum_mb"], 6),
                    "mem_peak_max_mb": round(total["mem_peak_max_mb"], 6),
                })
        except Exception as error:  # noqa: BLE001
            self.note = f"probe enrich failed: {type(error).__name__}: {error}"


def _checkpoint(out: Path, rows: list[dict], failures: list[dict],
                design: Mapping[str, Any], *, partial: bool = True) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "experiment": "e20_continuum_modes",
        "partial": bool(partial),
        "design": dict(design),
        "provenance": provenance(),
        "rows": rows,
        "failures": failures,
        "counts": {"rows": len(rows), "failures": len(failures),
                   "attempted": len(rows) + len(failures)},
    }
    if not partial:
        payload["summary"] = summarise_rows(rows)
        payload["provenance"]["timestamp"] = datetime.now(UTC).isoformat(
            timespec="seconds"
        )
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))


# ===========================================================================
# live run
# ===========================================================================


def _collect_tasks_for_request(fresh: dict[str, list[str]], fleet) -> list[dict]:
    """Count executors of this request, ignoring previous apps' idle-park expiry.

    A warm-pool executor from an earlier application can hit its 60 s idle park
    deadline inside the next request's harvest window and write two lines whose
    component name parses as another ``TaskExecutor`` instance. Those lines do
    not represent work on the current request (spawned/reused counts already
    prove the requested task count), so filter them before parsing.
    """
    from fleet_harness import collect_tasks

    filtered: dict[str, list[str]] = {}
    for name, lines in fresh.items():
        if name == "master":
            filtered[name] = lines
            continue
        filtered[name] = [
            line for line in lines
            if "Idle park expired" not in line
            and "Exiting: User cancelled" not in line
        ]
    return collect_tasks(filtered, fleet)


def run_live(args: argparse.Namespace) -> int:
    from fleet_harness import (
        actor_hosts,
        clean_executors,
        fused_name,
        master_cool_period,
        one_request,
        upload_helper,
    )
    from fleet_logs import Fleet

    fleet = Fleet()
    cool_period = master_cool_period(fleet)
    detected_arm = "warm" if (cool_period or 0) > 0 else "cold"
    arm = args.arm or detected_arm
    if args.arm and args.arm != detected_arm:
        print(f"warning: --arm {args.arm} overrides detected arm {detected_arm} "
              f"(cool period {cool_period})", file=sys.stderr)
    out = args.out
    if out is None:
        out = HERE / "results" / f"e20_continuum_modes_{arm}_{args.mode}.json"

    upload_helper(fleet)
    clock = fleet.snapshot_clock()
    capacity = fleet.capacity()
    fleet.harvest()
    probe = ResourceProbe(fleet, fleet.rid) if args.probe_resources else None
    if probe is not None:
        probe.start(baseline_s=args.baseline_s)

    design = {
        "question": ("what do the nine live continuum applications cost across "
                     "cold and warm executor pools and distributed vs fused modes?"),
        "progress": "live",
        "arm": arm,
        "detected_arm": detected_arm,
        "mode": args.mode,
        "master_cool_period_s": cool_period,
        "requests_per_app": args.requests,
        "warmup_per_app": args.warmup,
        "protocol": ("identical repeat protocol: warm-up requests discarded, "
                     "then timed requests; partial checkpoints after each app"),
        "boundaries": {
            "setup": "user log first line -> 'Data has sent'",
            "data_plane": "'Data has sent' -> 'The result is'",
            "wall": "user log first line -> 'The result is'",
        },
        "resource_probe": bool(args.probe_resources),
        "hosts": (
            Path(os.environ.get("FB6_HOSTS", str(HERE.parent / "hosts" / "hosts-ts.tsv"))).read_text().strip().splitlines()
            if Path(os.environ.get("FB6_HOSTS", str(HERE.parent / "hosts" / "hosts-ts.tsv"))).exists()
            else []
        ),
        "run_id": fleet.rid,
    }
    rows: list[dict] = []
    failures: list[dict] = []
    port = args.first_port
    wanted = {a.strip() for a in args.apps.split(",") if a.strip()}
    selected = [row for row in APPS if "all" in wanted or row[0] in wanted]
    if not selected:
        raise SystemExit(f"no application matched {args.apps!r}")

    for app_id, application, tasks in selected:
        submitted = application if args.mode == "distributed" else fused_name(application)
        live_tasks = tasks if args.mode == "distributed" else 1
        print(f"== {app_id} {submitted} ({live_tasks} task), mode={args.mode}, "
              f"arm={arm} cool={cool_period}s, "
              f"{args.warmup} warm-up + {args.requests} timed", flush=True)
        for trial in range(args.warmup + args.requests):
            warm = trial < args.warmup
            cell = {
                "id": app_id, "app_id": app_id, "application": submitted,
                "app": application, "mode": args.mode, "arm": arm,
                "master_cool_period_s": cool_period,
                "trial": trial, "warm": warm,
                "declared_tasks": live_tasks, "port": port,
            }
            try:
                outcome = one_request(fleet, submitted, port, args.timeout)
            except Exception as error:  # noqa: BLE001
                failures.append({**cell, "error": type(error).__name__,
                                 "detail": str(error)[:300]})
                outcome = {"ok": False}
            port = args.first_port if port >= args.last_port else port + 1
            time.sleep(args.settle)
            try:
                fresh = fleet.harvest()
            except Exception:
                fresh = {}
            cleanup_failed = None
            if arm == "cold":
                try:
                    cleanup_failed = clean_executors(actor_hosts(args.actors)) or None
                except Exception as error:  # noqa: BLE001
                    cleanup_failed = f"{type(error).__name__}: {error}"
            try:
                from fleet_harness import counts as lifecycle_counts
                structure = lifecycle_counts(
                    [line for lines in fresh.values() for line in lines]
                )
            except Exception:
                structure = {"spawned": None, "reused": None, "parked": None}
            family = _collect_tasks_for_request(fresh, fleet) if fresh else []
            family_tasks = {str(inst.get("task")) for inst in family}
            row = {**cell, **outcome, **structure,
                   "observed_tasks": len(family),
                   "observed_distinct_tasks": len(family_tasks),
                   "cleanup_failed": cleanup_failed}
            if not outcome.get("ok"):
                failures.append(row)
                _checkpoint(out, rows, failures, design)
                print(f"  {trial + 1:3d}/{args.warmup + args.requests} FAILED "
                      f"{str(outcome)[:110]}", flush=True)
                continue
            # Actor logs key executors by port. In a cold pool a requested port
            # can be temporarily busy (or reused by a finishing process), so
            # the requested spawn port and listening port produced by a port
            # scan can be parsed as separate instances of the same task. The
            # master-side lifecycle counts (spawned + reused) are unambiguous,
            # so accept the cell when they match the declared task count.
            lifecycle_total = None
            if (structure.get("spawned") is not None
                    and structure.get("reused") is not None):
                lifecycle_total = (int(structure["spawned"])
                                   + int(structure["reused"]))
            if family and len(family_tasks) != live_tasks:
                if lifecycle_total != live_tasks:
                    row["error"] = "task_instance_count"
                    row["detail"] = (f"observed {len(family)} task executors "
                                     f"({len(family_tasks)} distinct tasks), "
                                     f"lifecycle spawned+reused={lifecycle_total}, "
                                     f"the graph declares {live_tasks}")
                    failures.append(row)
                    _checkpoint(out, rows, failures, design)
                    continue
            row.update({
                "setup_s": round(outcome.get("setup_ms", 0.0) / 1000.0, 6),
                "wall_s": round(outcome.get("total_ms", 0.0) / 1000.0, 6),
                "data_ms": round(outcome.get("data_plane_ms", 0.0), 6),
            })
            rows.append(row)
            # Partial checkpoint after every measured request keeps cells safe.
            _checkpoint(out, rows, failures, design)
            print(f"  {trial + 1:3d}/{args.warmup + args.requests} "
                  f"{'warm' if warm else 'TIMED':5s} "
                  f"setup={row['setup_s']:.3f}s data={row['data_ms']:.1f}ms "
                  f"wall={row['wall_s']:.3f}s spawn={row['spawned']} "
                  f"reuse={row['reused']}", flush=True)
        _checkpoint(out, rows, failures, design)
        print(f"  checkpoint wrote {out} after {app_id}", flush=True)

    probe_info = None
    if probe is not None:
        probe_info = probe.stop_and_fetch()
        probe.enrich(rows)
        design["resource_probe_note"] = probe.note

    summary = summarise_rows(rows, fallback_arm=arm, fallback_mode=args.mode)
    result = ResultSet(
        experiment="e20_continuum_modes",
        design={**design, "provenance_kind": "live"},
        rows=rows,
        failures=failures,
        header={
            "summary": summary,
            "resource_probe": probe_info,
            "apparatus": {"clock_offset_ms": clock, "capacity": capacity},
        },
    )
    payload = result.to_dict()
    payload["provenance"]["timestamp"] = datetime.now(
        UTC
    ).isoformat(timespec="seconds")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\nwrote {out}: {len(rows)} rows, {len(failures)} failures")
    return 0


# ===========================================================================
# merge four arms into one campaign envelope
# ===========================================================================


def source_paths(directory: Path) -> dict[tuple[str, str], Path]:
    return {
        (arm, mode): directory / f"e20_continuum_modes_{arm}_{mode}.json"
        for arm in ARMS for mode in MODES
    }


def _source_key_from_name(name: str) -> tuple[str, str] | None:
    match = None
    for arm in ARMS:
        for mode in MODES:
            if f"_{arm}_{mode}" in name:
                match = (arm, mode)
    return match


def _source_key_from_payload(payload: Mapping[str, Any]) -> tuple[str, str] | None:
    design = payload.get("design")
    arm = design.get("arm") if isinstance(design, Mapping) else None
    mode = design.get("mode") if isinstance(design, Mapping) else None
    rows = payload.get("rows")
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, Mapping):
                arm = arm or row.get("arm")
                mode = mode or row.get("mode")
                if arm and mode:
                    break
    if arm in ARMS and mode in MODES:
        return str(arm), str(mode)
    return None


def merge_results(directory: Path, out: Path,
                  explicit: Sequence[Path] | None = None) -> dict[str, Any]:
    """Combine partial arm/mode envelopes into one e20 campaign envelope.

    Multiple files with the same arm/mode tag are combined in input order, so
    incremental runs restricted with ``--apps S50,S51`` merge cleanly with the
    existing seven-application envelopes into one nine-application result.
    """
    default_paths = source_paths(Path(directory))
    grouped: dict[tuple[str, str], list[Path]] = {
        (arm, mode): [] for arm in ARMS for mode in MODES
    }
    missing: list[str] = []
    if explicit:
        seen: set[Path] = set()
        for key, path in default_paths.items():
            if path.exists():
                resolved = path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    grouped[key].append(path)
        for raw in explicit:
            path = Path(raw)
            key = _source_key_from_name(path.name)
            if key is None and path.exists():
                try:
                    payload = json.loads(path.read_text())
                    if isinstance(payload, Mapping):
                        key = _source_key_from_payload(payload)
                except Exception:
                    key = None
            if key is None:
                missing.append(str(path))
                continue
            resolved = path.resolve() if path.exists() else None
            if resolved is not None and resolved in seen:
                continue
            if resolved is not None:
                seen.add(resolved)
            grouped[key].append(path)
    else:
        for key, path in default_paths.items():
            if path.exists():
                grouped[key].append(path)
            else:
                missing.append(str(path))
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for (arm, mode), path_list in grouped.items():
        if not path_list:
            default_path = str(default_paths[(arm, mode)])
            if default_path not in missing:
                missing.append(default_path)
            continue
        for path in path_list:
            if not path.exists():
                missing.append(str(path))
                continue
            payload = json.loads(path.read_text())
            src_rows = [_normalise_row(row, arm, mode, str(path))
                        for row in payload.get("rows", [])]
            if not src_rows:
                for entry in payload.get("summary", []) or []:
                    src_rows.append(_normalise_row(entry, arm, mode, str(path)))
            rows.extend(src_rows)
            src_failures = payload.get("failures", []) or []
            failures.extend(src_failures)
            sources.append({
                "arm": arm, "mode": mode, "path": str(path),
                "rows": len(src_rows),
                "failures": len(src_failures),
            })
    summary = summarise_rows(rows)
    payload: dict[str, Any] = {
        "experiment": "e20_continuum_modes",
        "design": {
            "question": ("cold vs warm executor pools and distributed vs fused "
                         "modes across the live continuum applications"),
            "progress": "merged",
            "arms": list(ARMS),
            "modes": list(MODES),
            "applications": [{"app_id": a, "application": b, "tasks": c}
                             for a, b, c in APPS],
            "protocol": ("3 warm-up requests discarded + 30 timed requests per "
                         "application cell, medians with 95% bootstrap CIs "
                         "(2000 resamples)"),
            "missing_sources": missing,
        },
        "provenance": provenance(),
        "sources": sources,
        "rows": rows,
        "failures": failures,
        "summary": summary,
        "cells": {
            f"{entry['arm']}/{entry['mode']}/{entry['app_id']}": entry
            for entry in summary
        },
        "counts": {"rows": len(rows), "failures": len(failures),
                   "sources": len(sources)},
    }
    if not rows:
        raise SystemExit("no source rows found to merge in " + str(directory))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return payload

def _cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="distributed")
    parser.add_argument("--arm", choices=ARMS, default=None,
                        help="override auto-detected pool arm (default: detect)")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--requests", type=int, default=DEFAULT_REQUESTS)
    parser.add_argument("--apps", default="all")
    parser.add_argument("--first-port", type=int, default=FIRST_PORT)
    parser.add_argument("--last-port", type=int, default=LAST_PORT)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--settle", type=float, default=0.6)
    parser.add_argument("--actors", default=os.environ.get("FB6_ACTORS_FILE", "actors-3site.local.tsv"))
    parser.add_argument("--probe-resources", action="store_true",
                        help="attach resource_probe.py to this run")
    parser.add_argument("--baseline-s", type=float, default=10.0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--merge", action="store_true",
                        help="combine the four arm/mode envelopes into one")
    parser.add_argument("--dir", "--merge-dir", dest="merge_dir",
                        default=str(HERE / "results"))
    parser.add_argument("--inputs", nargs="*", default=None,
                        help="explicit source files for --merge")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _cli().parse_args(argv)
    if args.merge:
        merge_out = args.out or (HERE / "results" / "e20_continuum_modes.json")
        payload = merge_results(
            Path(args.merge_dir), merge_out,
            [Path(p) for p in args.inputs] if args.inputs else None,
        )
        print(f"wrote {merge_out}: {payload['counts']['rows']} rows from "
              f"{payload['counts']['sources']} source files")
        if payload["design"]["missing_sources"]:
            print("missing sources: " + ", ".join(payload["design"]["missing_sources"]))
        return 0
    return run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())

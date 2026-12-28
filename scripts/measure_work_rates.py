"""Measure the per-core cost of every catalogue work kind on this machine.

This is the provenance of ``fogbus6_core.executor.catalogue.WORK_RATES``. The
catalogue's declared compute is a design input; the work kind's rate turns that
declared millisecond figure into units of work whose *measured* cost on the
reference host matches that figure. Measuring directly under the single-thread
per-core convention keeps that correspondence exact.

Protocol (the same one ``scripts/calibrate_task_bodies.py`` uses for the paper's
M1 host calibration, so the two tables mean the same thing):

* ``OPENBLAS_NUM_THREADS``/``OMP_NUM_THREADS``/``MKL_NUM_THREADS`` are assigned
  to ``1`` before numpy is imported. The declared costs are per-core
  milliseconds; a matmul measured with the default thread pool reports the
  aggregate CPU of every worker (20-30x the single-core time on the reference host) and a
  rate derived from it would be wrong by that factor.
* CPU time via ``time.process_time()`` --- not wall time, and not the process's
  aggregate worker CPU.
* Steady state. The fleet's task executor is a long-lived process
  (``containers/taskExecutor`` handles one message stream for the life of the
  pod) and ``scripts/calibrate_task_bodies.py`` warms every body before timing
  it, so the buffer kinds are measured with their input buffer already built;
  the one-time construction cost is reported separately as ``cold_ms``.
* Several sizes. The matmul body's cost is a product plus an O(n^2) input
  generation, so its effective cells/ms rises with n; the script reports the
  curve and the rate at the sizes the catalogue actually uses.

The sizes are not an arbitrary grid: they are exactly the sizes
:func:`fogbus6_core.executor.catalogue.work_plan` chooses for every declared
stage in ``fogbus6_core.continuum.catalogue.CATALOGUE``. So each row is a
validation of the table against the runnable bodies the fleet would execute,
at the sizes it would execute them.

Run from the repository root::

    .venv/bin/python scripts/measure_work_rates.py           # human table
    .venv/bin/python scripts/measure_work_rates.py --json    # machine output
    .venv/bin/python scripts/measure_work_rates.py --reps 9  # tighter median

The output is JSON-serialisable and keeps the raw samples' summary (median and
minimum), because a summary that cannot be re-derived is not evidence.
"""

from __future__ import annotations

import os

# Assigned, not defaulted, before numpy is imported below. The calibration
# script for the paper's M1 host table uses the same override for the same
# reason: CPU time with four BLAS workers counts four cores.
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_variable] = "1"
del _thread_variable

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fogbus6_core.continuum.catalogue import CATALOGUE  # noqa: E402
from fogbus6_core.executor.catalogue import (  # noqa: E402
    _BASE,
    KINDS,
    MAX_BYTES,
    MAX_CELLS,
    MAX_ELEMENTS,
    MAX_WINDOWS,
    WORK_RATES,
    CatalogueTask,
    _matmul,
    work_plan,
)

#: A product size that fits the catalogue's matmul range, used for the curve.
CURVE_N = (400, 600, 876, 1000, 1150, 1260)

#: Buffer kinds whose input buffer is cached per (size, seed); their cold cost
#: is the one-time construction that the steady-state rate deliberately excludes.
CACHED_KINDS = ("capture", "copy", "hash")


def _catalogue_stages():
    """Every (application, task, kind, declared ms, plan) in the catalogue."""
    rows = []
    for application_id, row in CATALOGUE.items():
        for name, kind, declared, _payload in row["stages"]:
            size, repeats = work_plan(kind, declared)
            rows.append(
                {
                    "application": application_id,
                    "task": name,
                    "kind": kind,
                    "declared_ms": float(declared),
                    "size": int(size),
                    "repeats": int(repeats),
                }
            )
    return rows


def _units(kind: str, size: int) -> int:
    """The body's work units: cells for matmul, windows for conv, else size."""
    if kind == "matmul":
        return int(size) ** 3
    return int(size)


def _time_calls(call, reps: int) -> tuple[float, float, float, float]:
    """Return (cpu_median_ms, cpu_min_ms, wall_median_ms, wall_min_ms)."""
    cpu, wall = [], []
    for _ in range(reps):
        cpu_start = time.process_time()
        wall_start = time.perf_counter()
        call()
        wall.append((time.perf_counter() - wall_start) * 1000.0)
        cpu.append((time.process_time() - cpu_start) * 1000.0)
    cpu.sort()
    wall.sort()
    middle = len(cpu) // 2
    cpu_median = (
        cpu[middle] if len(cpu) % 2 else (cpu[middle - 1] + cpu[middle]) / 2.0
    )
    wall_median = (
        wall[middle] if len(wall) % 2 else (wall[middle - 1] + wall[middle]) / 2.0
    )
    return cpu_median, cpu[0], wall_median, wall[0]


def measure_stage(task: CatalogueTask, reps: int) -> dict:
    """Time one catalogue body ``reps`` times after one warm run.

    ``CatalogueTask.execute`` runs the body once per repeat, so a stage above the
    single-product bound is measured as the repeated product it is.
    """
    task.execute({"seed": 0})  # warm: populate the buffer cache, compile BLAS
    cpu_median, cpu_min, wall_median, wall_min = _time_calls(
        lambda: task.execute({"seed": 0}), reps
    )
    units = _units(task.kind, task.size) * task.repeats
    return {
        "cpu_median_ms": cpu_median,
        "cpu_min_ms": cpu_min,
        "wall_median_ms": wall_median,
        "wall_min_ms": wall_min,
        "units": units,
        "measured_rate": units / cpu_median,
    }


def measure_cold(kind: str, size: int) -> float:
    """First-call CPU cost of a cached buffer kind (input construction paid)."""
    _BASE.clear()
    started = time.process_time()
    KINDS[kind]({"seed": 0}, size)
    return (time.process_time() - started) * 1000.0


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _load() -> str:
    try:
        return Path("/proc/loadavg").read_text().strip()
    except OSError:
        return "unknown"


def collect(reps: int) -> dict:
    stages = _catalogue_stages()

    # One measurement per distinct body; eight S33 branches are the same body.
    distinct: dict[tuple[str, int, int], CatalogueTask] = {}
    for row in stages:
        key = (row["kind"], row["size"], row["repeats"])
        distinct.setdefault(
            key,
            CatalogueTask(f"{row['kind']}-{row['size']}x{row['repeats']}",
                          row["kind"], row["size"], row["repeats"]),
        )

    measured: dict[tuple[str, int, int], dict] = {}
    for key, task in distinct.items():
        measured[key] = measure_stage(task, reps)

    rows = []
    for row in stages:
        key = (row["kind"], row["size"], row["repeats"])
        sample = measured[key]
        model_ms = sample["units"] / WORK_RATES[row["kind"]]
        rows.append(
            {
                **row,
                "units": sample["units"],
                "cpu_median_ms": sample["cpu_median_ms"],
                "cpu_min_ms": sample["cpu_min_ms"],
                "wall_median_ms": sample["wall_median_ms"],
                "measured_rate": sample["measured_rate"],
                "model_ms": model_ms,
                "measured_over_declared": sample["cpu_median_ms"] / row["declared_ms"],
            }
        )

    by_kind: dict[str, dict] = {}
    for kind in WORK_RATES:
        kind_rows = [row for row in rows if row["kind"] == kind]
        rates = [row["measured_rate"] for row in kind_rows]
        errors = [row["measured_over_declared"] - 1.0 for row in kind_rows]
        by_kind[kind] = {
            "declared_ms": [row["declared_ms"] for row in kind_rows],
            "size": [row["size"] for row in kind_rows],
            "repeats": [row["repeats"] for row in kind_rows],
            "measured_rate_median": sorted(rates)[len(rates) // 2],
            "measured_rate_min": min(rates),
            "measured_rate_max": max(rates),
            "table_rate": WORK_RATES[kind],
            "worst_measured_error": max(errors, key=abs),
        }

    curve = []
    for n in CURVE_N:
        _matmul({"seed": 0}, n)
        cpu_median, cpu_min, _wall, _wmin = _time_calls(
            lambda n=n: _matmul({"seed": 0}, n), reps
        )
        curve.append(
            {
                "n": n,
                "cells": n**3,
                "cpu_median_ms": cpu_median,
                "cpu_min_ms": cpu_min,
                "cells_per_ms": n**3 / cpu_median,
            }
        )

    cold = {
        kind: measure_cold(kind, max(
            row["size"] for row in rows if row["kind"] == kind))
        for kind in CACHED_KINDS
    }

    return {
        "machine": {
            "host": platform.node(),
            "platform": platform.platform(),
            "cpu": _cpu_model(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "load_before": _load(),
        },
        "protocol": {
            "threads": {name: os.environ.get(name) for name in (
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "cpu_time": "time.process_time()",
            "warm": "one warm run before timing; buffer cache kept",
            "reps": reps,
            "sizes": "work_plan() for every declared CATALOGUE stage",
        },
        "caps": {
            "MAX_BYTES": MAX_BYTES,
            "MAX_ELEMENTS": MAX_ELEMENTS,
            "MAX_CELLS": MAX_CELLS,
            "MAX_WINDOWS": MAX_WINDOWS,
        },
        "stages": rows,
        "by_kind": by_kind,
        "matmul_curve": curve,
        "cold_first_call_ms": cold,
        "load_after": _load(),
    }


def _print_human(result: dict) -> None:
    print("machine:", result["machine"]["cpu"], "|", result["machine"]["platform"])
    print("load:", result["machine"]["load_before"], "->", result["load_after"])
    print()
    print("kind      table rate   measured median      min..max        n stages  worst error")
    for kind, summary in result["by_kind"].items():
        print(
            f"{kind:9s} {summary['table_rate']:>11.4g} {summary['measured_rate_median']:>15.4g}"
            f" {summary['measured_rate_min']:>10.4g}..{summary['measured_rate_max']:<10.4g}"
            f" {len(summary['declared_ms']):>7d}  {100 * summary['worst_measured_error']:>+7.1f}%"
        )
    print()
    print("application task               kind     declared ms  size    rep  measured ms  error")
    for row in result["stages"]:
        print(
            f"{row['application']:11s} {row['task']:18s} {row['kind']:8s}"
            f" {row['declared_ms']:>10.3f} {row['size']:>7d} {row['repeats']:>4d}"
            f" {row['cpu_median_ms']:>12.3f} {100 * (row['measured_over_declared'] - 1):>+7.1f}%"
        )
    print()
    print("matmul curve (whole body, one core):")
    for point in result["matmul_curve"]:
        print(
            f"  n={point['n']:>5d}  {point['cpu_median_ms']:>9.3f} ms"
            f"  {point['cells_per_ms']:>10.4g} cells/ms"
        )
    print()
    print("cold first call (input construction, excluded from the rate):")
    for kind, cold_ms in result["cold_first_call_ms"].items():
        print(f"  {kind:8s} {cold_ms:>9.3f} ms")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--json", action="store_true", help="print JSON only")
    args = parser.parse_args(argv)
    if args.reps < 1:
        parser.error("--reps must be at least 1")
    result = collect(args.reps)
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
    else:
        _print_human(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""E19: what one offline certificate costs in CPU, RSS and wall time.

The online gate is priced separately in E18; this driver prices the analysis a
designer runs before deployment.  Each cell is one ``pramana.certify`` call on a
fixed workload and candidate-set size.  The offline certificate enumerates (or
samples) placements and evaluates both model forms, so its cost grows with the
placement space; the point of the experiment is to make that growth explicit and
to separate it from the sub-millisecond online decision.

Cells:

* W1 all placements (1,296 at six actors) and W1 fused (6);
* W2 all placements (46,656) and W2 fused (6);
* W3 all, sampled to 1,500 of a much larger space, and W3 fused;
* a 4-task and a 6-task synthetic serial DAG on three actors (81 and 729).

CPU is process user+system time, single-threaded; RSS is sampled at 2 kHz.
"""

from __future__ import annotations

import os

# Keep the certificate and torch single-threaded: this experiment prices one
# core of work, and an OpenBLAS thread pool would make CPU time exceed wall
# time without the runtime doing any more useful work.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import resource
import statistics
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNTIME = REPO / "fogbus6" if (REPO / "fogbus6" / "fogbus6_core").is_dir() else REPO
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(RUNTIME))

try:
    import psutil  # noqa: E402
except ImportError:
    psutil = None  # type: ignore[assignment]


def _current_rss_bytes() -> int:
    if psutil is not None:
        return int(psutil.Process().memory_info().rss)
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage) if sys.platform == "darwin" else int(usage) * 1024
from common import ResultSet, quantiles  # noqa: E402
from external.base import spec_for_workload, task_classes_for  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    ContinuumProfile,
    build_state,
    get_workload,
    make_snapshot,
)
from fogbus6_core.intelligence.symbolic_advisor import (  # noqa: E402
    SymbolicAutoTunerPlugin,
)
from fogbus6_core.pramana import build_workload, certify  # noqa: E402


class RSSSampler(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.process = psutil.Process() if psutil is not None else None
        self.values: list[int] = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self.process is not None:
                    self.values.append(self.process.memory_info().rss)
                else:
                    self.values.append(_current_rss_bytes())
            except Exception:  # noqa: BLE001
                break
            self._stop_event.wait(0.002)

    def stop(self) -> list[int]:
        self._stop_event.set()
        self.join(timeout=2.0)
        return self.values


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--out", default=str(HERE / "results" / "e19_certificate_cost.json"))
    args = parser.parse_args(argv)

    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    base_spec = SymbolicAutoTunerPlugin().default_spec()

    cells = []
    for key, limit in (("W1", 1296), ("W2", 46656), ("W3", 1500)):
        workload = get_workload(key)
        spec = spec_for_workload(base_spec, workload, spec_id=f"e19-{key}")
        task_classes = task_classes_for(workload)
        cells.append({
            "label": f"{key}-all",
            "graph": workload.graph,
            "spec": spec,
            "task_classes": task_classes,
            "limit": limit,
        })
        cells.append({
            "label": f"{key}-fused",
            "graph": workload.graph,
            "spec": spec,
            "task_classes": task_classes,
            "limit": 16,
            "family": "fused",
        })
    for tasks in (4, 6):
        point = build_workload(
            shape="serial", tasks=tasks, actors_per_tier=1,
            heterogeneity=6.0, transfer_bytes=0.0, compute_ms=1.0,
        )
        cells.append({
            "label": f"serial{tasks}-3actors-all",
            "graph": point.graph,
            "spec": base_spec,
            "task_classes": None,
            "limit": 3 ** tasks,
            "snapshot": make_snapshot(point.state),
        })

    result = ResultSet(
        experiment="e19_certificate_cost",
        design={
            "experiment": "offline certificate resource cost versus candidate set",
            "profile": "emulated",
            "reps": args.reps,
            "sigma_ep_ms": 0.7354,
            "n_samples": 4,
            "cpu_note": "process user+system time, single-threaded",
            "rss_note": "RSS sampled at 2 kHz during the call",
            "provenance": "twin",
        },
    )

    for cell in cells:
        cell_snapshot = cell.get("snapshot", snapshot)
        family = cell.get("family", "all")
        samples_by_rep: list[tuple[float, float, float]] = []
        rss_values: list[int] = []
        last = None
        for _ in range(args.reps):
            sampler = RSSSampler()
            sampler.start()
            cpu0 = time.process_time()
            wall0 = time.perf_counter()
            report = certify(
                cell["graph"], cell_snapshot, cell["spec"],
                task_classes=cell["task_classes"],
                sigma_ep_ms=0.7354,
                n_samples=4,
                placement_sample_limit=cell["limit"],
                candidate_family=family,
                shield_yield_rule="normalised",
                require_separable=False,
            )
            wall1 = time.perf_counter()
            cpu1 = time.process_time()
            rss_values.extend(sampler.stop())
            samples_by_rep.append(
                ((wall1 - wall0) * 1000.0, (cpu1 - cpu0) * 1000.0,
                 float(report.detail["placement_set"]["space_size"]))
            )
            last = report
        walls = [row[0] for row in samples_by_rep]
        cpus = [row[1] for row in samples_by_rep]
        rss_mb = [value / 1.0e6 for value in rss_values]
        result.add({
            "kind": "certificate",
            "cell": cell["label"],
            "family": family,
            "space_size": int(last.detail["placement_set"]["space_size"]),
            "evaluated": int(last.samples),
            "sampled": bool(last.detail["placement_set"]["sampled"]),
            "verdict": str(last.detail["separation"]),
            "wall_ms_median": statistics.median(walls),
            "cpu_ms_median": statistics.median(cpus),
            "wall_ms_p95": quantiles(walls, (0.95,)).get("p95"),
            "cpu_ms_p95": quantiles(cpus, (0.95,)).get("p95"),
            "rss_mb_max": max(rss_mb) if rss_mb else None,
            "rss_mb_median": statistics.median(rss_mb) if rss_mb else None,
            "reps": args.reps,
        })
        print(
            f"{cell['label']:22s} space {last.detail['placement_set']['space_size']:7d} "
            f"eval {last.samples:6d}  cpu {statistics.median(cpus)/1000:7.2f} s  "
            f"wall {statistics.median(walls)/1000:7.2f} s  "
            f"rss {max(rss_mb):7.1f} MB  {last.detail['separation']}"
        )

    result.write(out=args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""E18: CPU, RSS and wall cost of one placement decision.

Measures each external arm and the FogBus6 online gate on the same twin
snapshots, on one idle host, after a warm-up:

* wall time and user+system CPU time per decision (median and p95);
* process RSS during the timed loop (median and max);
* for the gate, the routing mode it returns.

The learned arm is loaded from a checkpoint; this experiment prices *inference*,
not training.  Training cost belongs in a separate table because a learned arm's
inference footprint and its training footprint are different claims.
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
from external.heft import CPOPPolicy, HEFTPolicy  # noqa: E402
from external.rtsane import RTSANEPolicy  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    ContinuumProfile,
    build_state,
    get_workload,
    make_snapshot,
)
from fogbus6_core.intelligence.symbolic_advisor import (  # noqa: E402
    SymbolicAutoTunerPlugin,
)
from fogbus6_core.pramana.online_gate import PramanaGate  # noqa: E402


class RSSSampler(threading.Thread):
    """Sample the process RSS at 1 kHz while a decision loop runs."""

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
            self._stop_event.wait(0.001)

    def stop(self) -> list[int]:
        self._stop_event.set()
        self.join(timeout=2.0)
        return self.values


def summarise(values: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(values),
        "p95": quantiles(values, (0.95,)).get("p95", float("nan")),
        "min": min(values),
        "max": max(values),
        "n": len(values),
    }


def main(argv=None) -> int:
    default_checkpoint = HERE / "results" / "gadrl_w1w2w3.pt"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", default="W1,W2,W3")
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out", default=str(HERE / "results" / "e18_decision_resources.json"))
    args = parser.parse_args(argv)

    checkpoint_path = (
        Path(args.checkpoint) if args.checkpoint is not None else default_checkpoint
    )
    checkpoint_loaded = checkpoint_path.is_file()
    if args.checkpoint is not None and not checkpoint_loaded:
        raise FileNotFoundError(f"GA-DRL checkpoint not found: {checkpoint_path}")

    workloads = [get_workload(key.strip()) for key in args.workloads.split(",") if key.strip()]
    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    base_spec = SymbolicAutoTunerPlugin().default_spec()
    gate = PramanaGate()

    def make_gadrl():
        # Imported lazily so the heuristic and gate arms are measured without
        # torch's RSS in their process footprint.
        from external.gadrl import GADRLConfig, GADRLPolicy

        policy = GADRLPolicy(GADRLConfig(seed=7))
        if checkpoint_loaded:
            policy.load(str(checkpoint_path))
        return policy

    result = ResultSet(
        experiment="e18_decision_resources",
        design={
            "experiment": "resource cost of one placement decision",
            "workloads": [workload.name for workload in workloads],
            "reps": args.reps,
            "warmups": args.warmups,
            "checkpoint": str(checkpoint_path) if checkpoint_loaded else None,
            "threads": 1,
            "cpu_note": "decision CPU is process user+system time; one thread",
            "rss_note": "RSS sampled at 1 kHz during the timed loop",
            "provenance": "twin",
        },
    )

    for workload in workloads:
        spec = spec_for_workload(base_spec, workload, spec_id=f"e18-{workload.name}")
        task_classes = task_classes_for(workload)
        arms = [
            ("HEFT", HEFTPolicy(), lambda arm: arm.place(
                workload.graph, snapshot, spec, task_classes=task_classes)),
            ("CPOP", CPOPPolicy(), lambda arm: arm.place(
                workload.graph, snapshot, spec, task_classes=task_classes)),
            ("RT-SANE", RTSANEPolicy(), lambda arm: arm.place(
                workload.graph, snapshot, spec, task_classes=task_classes)),
            ("GA-DRL", None, lambda arm: arm.place(
                workload.graph, snapshot, spec, task_classes=task_classes)),
        ]
        for name, arm, call in arms:
            if name == "GA-DRL":
                try:
                    arm = make_gadrl()
                except ImportError:
                    print(
                        f"{workload.name:22s} {name:8s} skipped (optional 'torch' not installed)",
                        file=sys.stderr,
                    )
                    continue

            def invoke():
                return call(arm)

            # Warm up outside the timed loop; first-call model construction and
            # torch lazy initialisation are not per-decision costs.
            for _ in range(args.warmups):
                invoke()
            baseline_rss = _current_rss_bytes() / 1.0e6
            walls: list[float] = []
            cpus: list[float] = []
            modes: dict[str, int] = {}
            for _ in range(args.reps):
                cpu0 = time.process_time()
                wall0 = time.perf_counter()
                output = invoke()
                wall1 = time.perf_counter()
                cpu1 = time.process_time()
                walls.append((wall1 - wall0) * 1000.0)
                cpus.append((cpu1 - cpu0) * 1000.0)
                mode = getattr(output, "mode", None)
                if mode is not None:
                    modes[str(mode)] = modes.get(str(mode), 0) + 1
            # RSS is sampled in a separate, untimed loop: the sampler thread is
            # part of the process and would inflate the CPU time it measures.
            sampler = RSSSampler()
            sampler.start()
            for _ in range(min(50, args.reps)):
                invoke()
            rss_values = [value / 1.0e6 for value in sampler.stop()]
            row = {
                "kind": "decision",
                "workload": workload.name,
                "arm": name,
                "wall_ms": summarise(walls),
                "cpu_ms": summarise(cpus),
                "rss_mb": summarise(rss_values) if rss_values else None,
                "rss_baseline_mb": baseline_rss,
                "rss_delta_mb": (
                    (max(rss_values) - baseline_rss)
                    if rss_values else None
                ),
                "modes": modes,
                "reps": args.reps,
            }
            result.add(row)
            print(
                f"{workload.name:22s} {name:8s} "
                f"wall {row['wall_ms']['median']:8.3f} ms  "
                f"cpu {row['cpu_ms']['median']:8.3f} ms  "
                f"rss {row['rss_mb']['max'] if row['rss_mb'] else float('nan'):7.1f} MB"
            )

        # The gate is not an ArmDecision; it has its own call signature.
        gate_walls: list[float] = []
        gate_cpus: list[float] = []
        gate_modes: dict[str, int] = {}
        baseline_rss = _current_rss_bytes() / 1.0e6
        for _ in range(args.warmups):
            gate.decide(
                workload.graph, snapshot, spec=spec,
                mdd_online_ms=1.4568, task_classes=task_classes,
            )
        for _ in range(args.reps):
            cpu0 = time.process_time()
            wall0 = time.perf_counter()
            action = gate.decide(
                workload.graph, snapshot, spec=spec,
                mdd_online_ms=1.4568, task_classes=task_classes,
            )
            wall1 = time.perf_counter()
            cpu1 = time.process_time()
            gate_walls.append((wall1 - wall0) * 1000.0)
            gate_cpus.append((cpu1 - cpu0) * 1000.0)
            mode = str(getattr(action, "mode", "unknown"))
            gate_modes[mode] = gate_modes.get(mode, 0) + 1
        sampler = RSSSampler()
        sampler.start()
        for _ in range(min(50, args.reps)):
            gate.decide(
                workload.graph, snapshot, spec=spec,
                mdd_online_ms=1.4568, task_classes=task_classes,
            )
        rss_values = [value / 1.0e6 for value in sampler.stop()]
        row = {
            "kind": "decision",
            "workload": workload.name,
            "arm": "FogBus6-gate",
            "wall_ms": summarise(gate_walls),
            "cpu_ms": summarise(gate_cpus),
            "rss_mb": summarise(rss_values) if rss_values else None,
            "rss_baseline_mb": baseline_rss,
            "rss_delta_mb": (
                (max(rss_values) - baseline_rss)
                if rss_values else None
            ),
            "modes": gate_modes,
            "reps": args.reps,
        }
        result.add(row)
        print(
            f"{workload.name:22s} {'gate':8s} "
            f"wall {row['wall_ms']['median']:8.3f} ms  "
            f"cpu {row['cpu_ms']['median']:8.3f} ms  "
            f"rss {row['rss_mb']['max'] if row['rss_mb'] else float('nan'):7.1f} MB"
        )

    result.write(out=args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

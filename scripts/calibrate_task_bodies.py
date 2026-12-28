"""Measure the live task bodies in-process on the host this runs on.

Every absolute millisecond the twin contributes is scaled by a constant measured on
a developer machine, and the fleet's own measurement says that constant differs by
a factor of several on ARM. This script measures it directly: each catalogue task
body is executed in-process, with CPU time and wall time recorded, so the ratio of
declared compute to measured CPU time is a property of the host rather than of the
twin's profile.

Run it from the repository root on the host under test::

    python3 scripts/calibrate_task_bodies.py --reps 30 --warmups 3 > out.json

``OPENBLAS_NUM_THREADS=1`` (and ``OMP_NUM_THREADS``/``MKL_NUM_THREADS``) is
assigned before numpy is imported, overwriting any inherited value, so the
matmul and conv bodies do not silently use every core on a five-watt board and
``process_time`` does not count BLAS workers the ratio is supposed to exclude.
The output is JSON with the raw samples kept, because a summary that cannot be
re-derived is not evidence. ``--tasks`` resolves a name against both the
catalogue table and the extra bodies (the micro chain, the S08 cascade, and
the public-dataset S50 and S51 applications), and records ``requested`` plus
``complete`` so a partial run cannot pose as a host calibration.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import dotenv

# Single-threaded linear algebra, assigned (not defaulted) before numpy is
# imported below. ``setdefault`` let an inherited OMP/OPENBLAS/MKL thread count
# through, and `time.process_time()` is process-wide CPU time: with 4 BLAS
# workers a matmul body reported 174.7 ms CPU / 42.7 ms wall instead of
# 61.2/61.2, so the declared/cpu ratio was wrong by up to the worker count.
for _thread_variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"
del _thread_variable

REPO_ROOT = Path(__file__).resolve().parent.parent
EXECUTOR_SOURCES = REPO_ROOT / "containers" / "taskExecutor" / "sources"
sys.path.insert(0, str(EXECUTOR_SOURCES))

# Importing the task package executes ``utils/__init__.py``, whose config
# modules read port ranges from a local ``.env``. That file is gitignored and
# absent in a fresh checkout, and calibration never binds a port, so fill in the
# documented defaults when ``.env`` does not provide them.
_DEFAULT_DOTENV = {
    "MASTER_PORT_RANGE": "5001-5010",
    "ACTOR_PORT_RANGE": "50000-50100",
    "USER_PORT_RANGE": "50101-50200",
    "TASK_EXECUTOR_PORT_RANGE": "50201-60000",
    "REMOTE_LOGGER_PORT_RANGE": "5000-5000",
}
_dotenv_values = dotenv.dotenv_values


def _dotenv_values_with_defaults(*args, **kwargs):
    values = dict(_DEFAULT_DOTENV)
    values.update(_dotenv_values(*args, **kwargs))
    return values


dotenv.dotenv_values = _dotenv_values_with_defaults

from utils.taskExecutor.tasks.catalogueTasks import (  # noqa: E402
    TASK_TABLE,
    CatalogueTask,
)
from utils.taskExecutor.tasks.fusedNaiveFormulaSerialized import (  # noqa: E402
    FusedNaiveFormulaSerialized,
)
from utils.taskExecutor.tasks.naiveFormula0 import NaiveFormula0  # noqa: E402
from utils.taskExecutor.tasks.naiveFormula1 import NaiveFormula1  # noqa: E402
from utils.taskExecutor.tasks.naiveFormula2 import NaiveFormula2  # noqa: E402
from utils.taskExecutor.tasks.naiveFormula3 import NaiveFormula3  # noqa: E402
from utils.taskExecutor.tasks.publicApplications import (  # noqa: E402
    S50_decode_frame,
    S50_emit_alert,
    S50_letterbox_blob,
    S50_nms_associate,
    S50_onnx_infer,
    S51_arrhythmia_score,
    S51_bandpass_qrs,
    S51_clinical_alert,
    S51_decode_mit212,
    S51_hrv_morphology,
    S51_rpeak_segment,
)
from utils.taskExecutor.tasks.surveillanceCascade9 import (  # noqa: E402
    SurveillanceAlert,
    SurveillanceCapture,
    SurveillanceClassify,
    SurveillanceDetect,
    SurveillanceDownscale,
    SurveillanceMotionGate,
    SurveillanceNms,
    SurveillanceSceneStats,
    SurveillanceTrack,
)


def _micro_chain_payload() -> dict:
    """The payload the deployed W1 chain hands to its fourth stage.

    ``NaiveFormula3.exec`` takes an early return unless the payload already
    carries ``resultPart0/1/2``; feeding it the bare ``{"a","b","c"}`` dict
    measured the guard, not the stage (0.000875 ms vs 0.001212 ms on the
    calibration host, ~38 % low). The factory runs outside the timed region, so
    the chain work is setup, not measured cost.
    """
    payload = {"a": 2.0, "b": 3.0, "c": 1.0}
    payload = NaiveFormula0().exec(payload)
    payload = NaiveFormula1().exec(payload)
    payload = NaiveFormula2().exec(payload)
    return payload


#: Precomputed once: the chain's output is deterministic and the per-rep copy
#: is what keeps the timed region free of setup work.
_MICRO_CHAIN_BASE = _micro_chain_payload()

#: Bodies outside the catalogue table: the micro chain and the S08 cascade.
#: Each entry is (factory, input factory), because these tasks consume and
#: mutate a payload dict rather than reading a (kind, size) pair.
EXTRA_BODIES = {
    "NaiveFormula0": (NaiveFormula0, lambda: {"a": 2.0, "b": 3.0, "c": 1.0}),
    "NaiveFormula1": (NaiveFormula1, lambda: {"a": 2.0, "b": 3.0, "c": 1.0}),
    "NaiveFormula2": (NaiveFormula2, lambda: {"a": 2.0, "b": 3.0, "c": 1.0}),
    "NaiveFormula3": (NaiveFormula3, lambda: dict(_MICRO_CHAIN_BASE)),
    "FusedNaiveFormulaSerialized": (
        FusedNaiveFormulaSerialized, lambda: {"a": 2.0, "b": 3.0, "c": 1.0}),
    "SurveillanceCapture": (SurveillanceCapture, lambda: {"seed": 1}),
    "SurveillanceDownscale": (SurveillanceDownscale, lambda: {"seed": 1}),
    "SurveillanceMotionGate": (SurveillanceMotionGate, lambda: {"seed": 1}),
    "SurveillanceDetect": (SurveillanceDetect, lambda: {"seed": 1}),
    "SurveillanceSceneStats": (SurveillanceSceneStats, lambda: {"seed": 1}),
    "SurveillanceNms": (SurveillanceNms, lambda: {"seed": 1}),
    "SurveillanceTrack": (SurveillanceTrack, lambda: {"seed": 1}),
    "SurveillanceClassify": (SurveillanceClassify, lambda: {"seed": 1}),
    "SurveillanceAlert": (SurveillanceAlert, lambda: {"seed": 1}),
    "S50_decode_frame": (S50_decode_frame, lambda: {"seed": 1}),
    "S50_letterbox_blob": (S50_letterbox_blob, lambda: {"seed": 1}),
    "S50_onnx_infer": (S50_onnx_infer, lambda: {"seed": 1}),
    "S50_nms_associate": (S50_nms_associate, lambda: {"seed": 1}),
    "S50_emit_alert": (S50_emit_alert, lambda: {"seed": 1}),
    "S51_decode_mit212": (S51_decode_mit212, lambda: {"seed": 1}),
    "S51_bandpass_qrs": (S51_bandpass_qrs, lambda: {"seed": 1}),
    "S51_rpeak_segment": (S51_rpeak_segment, lambda: {"seed": 1}),
    "S51_hrv_morphology": (S51_hrv_morphology, lambda: {"seed": 1}),
    "S51_arrhythmia_score": (S51_arrhythmia_score, lambda: {"seed": 1}),
    "S51_clinical_alert": (S51_clinical_alert, lambda: {"seed": 1}),
}


def measure_extra(task_name: str, reps: int, warmups: int) -> dict:
    """Measure a body that consumes a payload dict rather than a (kind, size)."""
    factory, input_factory = EXTRA_BODIES[task_name]
    task = factory()
    for _ in range(warmups):
        task.exec(input_factory())
    cpu_ms: list[float] = []
    wall_ms: list[float] = []
    for _ in range(reps):
        payload = input_factory()
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        task.exec(payload)
        cpu_ms.append((time.process_time() - cpu_start) * 1000.0)
        wall_ms.append((time.perf_counter() - wall_start) * 1000.0)
    return {
        "kind": "extra",
        "size": 0,
        "repeats": 1,
        "declared_task_name": task_name,
        "cpu_ms": cpu_ms,
        "wall_ms": wall_ms,
        "cpu_median_ms": statistics.median(cpu_ms),
        "cpu_min_ms": min(cpu_ms),
        "wall_median_ms": statistics.median(wall_ms),
        "wall_min_ms": min(wall_ms),
    }


def measure(task_name: str, reps: int, warmups: int) -> dict:
    """Run one task body ``reps`` times after ``warmups`` discarded runs."""
    task = CatalogueTask(task_name)
    for _ in range(warmups):
        task.exec({"seed": 1})
    cpu_ms: list[float] = []
    wall_ms: list[float] = []
    for _ in range(reps):
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        task.exec({"seed": 1})
        cpu_ms.append((time.process_time() - cpu_start) * 1000.0)
        wall_ms.append((time.perf_counter() - wall_start) * 1000.0)
    return {
        "kind": task.kind,
        "size": task.size,
        "repeats": getattr(task, "repeats", 1),
        "declared_task_name": task_name,
        "cpu_ms": cpu_ms,
        "wall_ms": wall_ms,
        "cpu_median_ms": statistics.median(cpu_ms),
        "cpu_min_ms": min(cpu_ms),
        "wall_median_ms": statistics.median(wall_ms),
        "wall_min_ms": min(wall_ms),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help=(
            "restrict to these body names, resolved against both the catalogue "
            "table and the extra bodies (micro chain + S08 cascade); without "
            "the flag every body is measured and the row is 'complete'"
        ),
    )
    args = parser.parse_args(argv)

    catalogue_names = list(TASK_TABLE)
    extra_names = list(EXTRA_BODIES)
    every_body = set(catalogue_names) | set(extra_names)
    if args.tasks:
        requested = list(args.tasks)
        unknown = [
            name
            for name in requested
            if name not in TASK_TABLE and name not in EXTRA_BODIES
        ]
        if unknown:
            parser.error(
                "--tasks names body(ies) that are in neither the catalogue "
                f"table nor the extra bodies: {unknown}; known: "
                f"{sorted(every_body)}"
            )
    else:
        requested = catalogue_names + extra_names

    host = platform.node()
    result = {
        "experiment": "M1-task-body-calibration",
        "host": host,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "reps": args.reps,
        "warmups": args.warmups,
        "requested": requested,
        "complete": set(requested) == every_body,
        "started_at_unix": time.time(),
        "samples": {},
    }
    for name in requested:
        if name in TASK_TABLE:
            result["samples"][name] = measure(name, args.reps, args.warmups)
        else:
            result["samples"][name] = measure_extra(
                name, args.reps, args.warmups)
    result["finished_at_unix"] = time.time()
    json.dump(result, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

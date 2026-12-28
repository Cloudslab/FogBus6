"""The fused execution mode, deployed, for every application the fleet runs.

Why this file exists
--------------------
``FusedNaiveFormulaSerialized`` demonstrates the fused mode on W1, whose work is
microseconds: enough to show the coordination cost disappearing, not enough to show
the mode working on an application anyone would deploy. Every claim the paper makes
about fusing a real workload --- that a nine-stage cascade runs in one process, that
a fan-out becomes two sequential calls, that the summed compute is the number the
twin prices --- was, until this file, made only by the twin.

So each implemented application gets a fused counterpart: the same vendored task
classes, in a valid topological order, called in one interpreter. Nothing is
re-implemented, for the reason ``fusedNaiveFormulaSerialized`` gives --- a
hand-written "equivalent" that tidied up an asymmetry would compute a different
answer and no experiment would notice.

What fusing changes, and what it does not
-----------------------------------------
It removes the per-task process boundary, and with it three costs: one dispatch per
task, one actor-side receive->finish per task, and one inter-process hop per
dependency edge. It does **not** change the arithmetic: the same classes run over
the same payload object in the same order.

A DAG with a fan-out collapses to that order. S08 branches after ``motion_gate``
into ``detect -> nms`` and ``scene_stats``, which one interpreter can only run one
after the other; the twin says the same thing, and the live fused number is what
tests whether it is true.
"""

import math
import os
import queue
import threading
from functools import partial
from time import time

from .base import BaseTask
from .catalogueTasks import APP_TABLE, APP_WAVES_TABLE, CatalogueTask
from .publicApplications import (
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
from .surveillanceCascade9 import (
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

#: Application name -> zero-argument factories in topological order, one per stage.
#:
#: Catalogue applications are serial chains, so the task list is already the order.
#: S08 fans out after ``motion_gate``; a single interpreter serialises the branches,
#: which is what the twin's fused mode assumes.
FUSED_CHAINS: dict[str, tuple] = {
    app_name: tuple(partial(CatalogueTask, task_name) for task_name in task_names)
    for app_name, (task_names, _app_id) in APP_TABLE.items()
}
FUSED_CHAINS['SurveillanceCascade9'] = (
    SurveillanceCapture,
    SurveillanceDownscale,
    SurveillanceMotionGate,
    SurveillanceDetect,
    SurveillanceNms,
    SurveillanceSceneStats,
    SurveillanceTrack,
    SurveillanceClassify,
    SurveillanceAlert,
)
FUSED_CHAINS['DeFogTrafficONNX5'] = (
    S50_decode_frame,
    S50_letterbox_blob,
    S50_onnx_infer,
    S50_nms_associate,
    S50_emit_alert,
)
FUSED_CHAINS['PhysioNetMITBIH6'] = (
    S51_decode_mit212,
    S51_bandpass_qrs,
    S51_rpeak_segment,
    S51_hrv_morphology,
    S51_arrhythmia_score,
    S51_clinical_alert,
)

#: Default peak fused RSS estimate (MB) for applications without an explicit entry.
DEFAULT_FUSED_RSS_MB: float = 160.0

#: Estimated peak single-container fused RSS in MB per application (derived from
#: ``e20_continuum_modes.json`` container memory profiles and <= 24 MiB bounded
#: ``work_plan`` buffers, keeping all new catalogue/Alibaba DAGs <= 192 MB).
ESTIMATED_FUSED_RSS_MB: dict[str, float] = {
    'CameraCapturePipeline6': 185.0,
    'SplitInference5': 170.0,
    'CloudGameLoop6': 175.0,
    'WearableECG6': 160.0,
    'UAVSurveyFlight6': 180.0,
    'SurtracTraffic5': 165.0,
    'SurveillanceCascade9': 215.0,
    'DeFogTrafficONNX5': 240.0,
    'PhysioNetMITBIH6': 160.0,
    'VideoOcrPipeline6': 184.0,
    'MedicalStreamAnalytics8': 186.0,
    'BlobAudit5': 168.0,
    'ParallelWide8': 188.0,
    'FedAvgRound8': 182.0,
    **{
        app_name: round(min(188.0, 160.0 + 1.2 * len(task_names)), 1)
        for app_name, (task_names, _wid) in APP_TABLE.items()
        if app_name.startswith('AlibabaLive')
    },
}

_SPECIAL_STAGE_FACTORIES: dict[str, object] = {
    'SurveillanceCapture': SurveillanceCapture,
    'SurveillanceDownscale': SurveillanceDownscale,
    'SurveillanceMotionGate': SurveillanceMotionGate,
    'SurveillanceDetect': SurveillanceDetect,
    'SurveillanceSceneStats': SurveillanceSceneStats,
    'SurveillanceNms': SurveillanceNms,
    'SurveillanceTrack': SurveillanceTrack,
    'SurveillanceClassify': SurveillanceClassify,
    'SurveillanceAlert': SurveillanceAlert,
    'S50_decode_frame': S50_decode_frame,
    'S50_letterbox_blob': S50_letterbox_blob,
    'S50_onnx_infer': S50_onnx_infer,
    'S50_nms_associate': S50_nms_associate,
    'S50_emit_alert': S50_emit_alert,
    'S51_decode_mit212': S51_decode_mit212,
    'S51_bandpass_qrs': S51_bandpass_qrs,
    'S51_rpeak_segment': S51_rpeak_segment,
    'S51_hrv_morphology': S51_hrv_morphology,
    'S51_arrhythmia_score': S51_arrhythmia_score,
    'S51_clinical_alert': S51_clinical_alert,
}


def _stage_factory(entry):
    if callable(entry):
        return entry
    if isinstance(entry, str):
        if entry in _SPECIAL_STAGE_FACTORIES:
            return _SPECIAL_STAGE_FACTORIES[entry]
        return partial(CatalogueTask, entry)
    raise TypeError(f'Unsupported fused wave stage entry: {entry!r}')


def _instantiate_wave(wave: tuple) -> tuple[tuple, ...]:
    """Normalize a wave of stage names or branch tuples into instantiated branches."""
    branches = []
    for item in wave:
        if isinstance(item, (tuple, list)):
            branches.append(tuple(_stage_factory(sub)() for sub in item))
        else:
            branches.append((_stage_factory(item)(),))
    return tuple(branches)


#: Topological-wave DAG metadata for fork-join and multi-branch applications.
#:
#: Each entry is a sequence of topological level waves ``tuple[tuple[str, ...], ...]``
#: (or multi-stage sub-branches where needed). Single-branch waves run inline;
#: multi-branch waves execute concurrently when ``wave_workers > 1`` (or
#: ``FB6_FUSED_WAVE_WORKERS > 1``).
FUSED_WAVES: dict[str, tuple[tuple, ...]] = {
    'SurveillanceCascade9': (
        ('SurveillanceCapture',),
        ('SurveillanceDownscale',),
        ('SurveillanceMotionGate',),
        (
            ('SurveillanceDetect', 'SurveillanceNms'),
            'SurveillanceSceneStats',
        ),
        ('SurveillanceTrack',),
        ('SurveillanceClassify',),
        ('SurveillanceAlert',),
    ),
    **APP_WAVES_TABLE,
}


def fused_fits_memory(
    application_name: str,
    memory_max_mb: float | None,
    safety_factor: float = 1.15,
) -> bool:
    """Return True if ``application_name`` fits inside ``memory_max_mb``.

    Returns True when ``memory_max_mb`` is ``None`` or ``+inf`` (unlimited cgroup
    memory). Rejects non-positive, NaN, or insufficient budgets below
    ``ESTIMATED_FUSED_RSS_MB[application_name] * safety_factor``.
    """
    if isinstance(safety_factor, bool) or not isinstance(safety_factor, (int, float)):
        raise ValueError(f'safety_factor must be numeric, got {safety_factor!r}')
    factor = float(safety_factor)
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError(f'safety_factor must be finite and positive, got {factor!r}')
    if memory_max_mb is None:
        return True
    if isinstance(memory_max_mb, bool) or not isinstance(memory_max_mb, (int, float)):
        raise ValueError(f'memory_max_mb must be numeric or None, got {memory_max_mb!r}')
    limit = float(memory_max_mb)
    if math.isnan(limit) or limit <= 0.0:
        return False
    if math.isinf(limit):
        return limit > 0.0
    estimated = float(ESTIMATED_FUSED_RSS_MB.get(application_name, DEFAULT_FUSED_RSS_MB))
    return limit >= estimated * factor


def _resolve_wave_workers(wave_workers: int | None) -> int:
    if wave_workers is not None:
        if isinstance(wave_workers, bool) or not isinstance(wave_workers, int) or wave_workers < 1:
            raise ValueError(f'wave_workers must be a positive int, got {wave_workers!r}')
        return int(wave_workers)
    raw = os.environ.get('FB6_FUSED_WAVE_WORKERS', '1').strip()
    try:
        parsed = int(raw)
    except ValueError:
        return 1
    return max(1, parsed)


def _run_branch(branch: tuple, payload: dict) -> tuple[dict, list[tuple[str, float]]]:
    data = dict(payload)
    timings: list[tuple[str, float]] = []
    for task in branch:
        started = time()
        data = task.exec(data)
        timings.append((task.taskName, round((time() - started) * 1000.0, 3)))
    return data, timings


def fused_task_name(application_name: str) -> str:
    """The live task name of an application's fused counterpart."""
    return f'Fused{application_name}'


def fused_application_of(task_name: str) -> str | None:
    """The application a fused task name stands for, or ``None``."""
    if not task_name.startswith('Fused'):
        return None
    application_name = task_name[len('Fused'):]
    return application_name if application_name in FUSED_CHAINS else None


class _WaveThreadPool:
    """Lightweight persistent daemon pool immune to main-thread exit _shutdown."""

    def __init__(self, max_workers: int, name_prefix: str) -> None:
        self._q: queue.Queue = queue.Queue()
        self._closed = False
        self._threads = []
        for idx in range(max(1, int(max_workers))):
            t = threading.Thread(
                target=self._worker,
                name=f'{name_prefix}-{idx}',
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            fn, args, slot, idx, done_evt = item
            try:
                slot[idx] = (True, fn(*args))
            except BaseException as exc:  # noqa: BLE001
                slot[idx] = (False, exc)
            finally:
                done_evt.set()

    def run_all(self, fn, arg_tuples):
        n = len(arg_tuples)
        slots = [None] * n
        events = [threading.Event() for _ in range(n)]
        for i, args in enumerate(arg_tuples):
            self._q.put((fn, args, slots, i, events[i]))
        out = []
        for i, evt in enumerate(events):
            evt.wait()
            ok, val = slots[i]
            if not ok:
                raise val
            out.append(val)
        return out

    def shutdown(self) -> None:
        if not self._closed:
            self._closed = True
            for _ in self._threads:
                self._q.put(None)


class FusedApplication(BaseTask):
    """Run every stage of ``application_name`` in this task's own process."""

    def __init__(self, application_name: str, wave_workers: int | None = None):
        if application_name not in FUSED_CHAINS:
            raise KeyError(f'{application_name!r} has no fused chain')
        super().__init__(
            # 150+ is the fused application family; the naive formula chain keeps
            # 112, which its own reconciliation test asserts.
            taskID=150 + sorted(FUSED_CHAINS).index(application_name),
            taskName=fused_task_name(application_name))
        self.application_name = application_name
        self.wave_workers = _resolve_wave_workers(wave_workers)
        self._wave_pool: _WaveThreadPool | None = None
        if application_name in FUSED_WAVES:
            self._waves = tuple(
                _instantiate_wave(wave)
                for wave in FUSED_WAVES[application_name]
            )
            # One instance per stage, created once per task process, in the exact
            # topological order of FUSED_CHAINS.
            self.chain = tuple(
                stage
                for wave in self._waves
                for branch in wave
                for stage in branch
            )
        else:
            self.chain = tuple(make() for make in FUSED_CHAINS[application_name])
            self._waves = tuple((((stage,),),) for stage in self.chain)
        self._has_parallel_waves = any(len(wave) > 1 for wave in self._waves)
        if self.wave_workers > 1 and self._has_parallel_waves:
            self._wave_pool = _WaveThreadPool(
                max_workers=self.wave_workers,
                name_prefix=f'fb6-wave-{application_name}',
            )

    def close(self) -> None:
        if self._wave_pool is not None:
            self._wave_pool.shutdown()
            self._wave_pool = None

    def exec(self, inputData):
        stages = {}
        if self.wave_workers <= 1:
            for task in self.chain:
                started = time()
                inputData = task.exec(inputData)
                stages[task.taskName] = round((time() - started) * 1000.0, 3)
            # The stage split is the evidence that a fused request is the same
            # computation: its sum is what the request cost, and each stage has a
            # distributed counterpart measured by the same work function.
            inputData['fused_stages_ms'] = stages
            inputData['fused_stage_count'] = len(stages)
            return inputData

        for wave in self._waves:
            if len(wave) == 1 or self._wave_pool is None:
                for branch in wave:
                    for task in branch:
                        started = time()
                        inputData = task.exec(inputData)
                        stages[task.taskName] = round((time() - started) * 1000.0, 3)
            else:
                baseline = dict(inputData)
                branch_results = self._wave_pool.run_all(
                    _run_branch, [(branch, baseline) for branch in wave]
                )
                for branch_out, branch_timings in branch_results:
                    for key, value in branch_out.items():
                        if key not in baseline or baseline[key] != value:
                            inputData[key] = value
                    for task_name, elapsed_ms in branch_timings:
                        stages[task_name] = elapsed_ms

        inputData['fused_stages_ms'] = stages
        inputData['fused_stage_count'] = len(stages)
        inputData['fused_wave_workers'] = self.wave_workers
        return inputData

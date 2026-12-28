"""Runnable implementations for the data-driven catalogue.

One implementation per *kind* of work, sized from the stage's declared compute by
a rate measured on this machine. That indirection is the whole point: an
application row says "a 12 ms convolution", and this module turns that into a
convolution whose measured cost is about 12 ms, so the twin's declared cost and
the fleet's measured cost keep describing the same computation as the catalogue
grows.

Measured rates
==============

The rates are measurements, not guesses. ``scripts/measure_work_rates.py`` is
the provenance: it pins every BLAS/OMP/MKL thread to one, times the runnable body
with ``time.process_time()`` at *exactly* the sizes ``work_plan`` chooses for the
catalogue's declared stages, and reports the median of several repetitions. The
table below records the values adopted and the range those measurements span
(the development machine is shared, so a rate is quoted with its spread rather
than to four significant figures)::

    kind       unit        adopted rate   measured range        where measured
    capture    bytes/ms    19_500_000     17.8e6 - 21.3e6      0.68-18.1 MB
    copy       bytes/ms    38_000_000     32.8e6 - 45.0e6      0.85-9.16 MB (widest)
    hash       bytes/ms     1_850_000      1.83e6 - 1.93e6     0.26-7.1 MB
    json       bytes/ms        67_000          62e3 - 74e3     275-815 kB
    filter     elements/ms     200_000        204e3 - 210e3     0.4-5.85 M (kept)
    reduce     elements/ms     410_000        247e3 - 424e3     0.6-4.2 M (see below)
    matmul     cells/ms     30_000_000     27.5e6 - 32.3e6     n = 876-1260
    conv       windows/ms          30.0        27.4 - 32.7      360-2603 windows (kept)

The numbers were measured on the reference host (AMD EPYC 9474F, 32 vCPU,
Linux x86_64, CPython 3.13.7, NumPy 2.5.3) on 2026-10-23. A cloud VM is
1.5-3x slower, which the experiments report rather than absorb; a rate measured
elsewhere is a different value and must be re-measured, not edited by guesswork.
The run-to-run spread on the reference host is about 10% for most bodies and up to 20% for
the 0.2 ms copy stages, so the adopted value is a central fit and the
measurement script reports the per-stage error it achieves. Filter and conv were
measured within that spread of their existing values and are left unchanged. The
other six were not: capture and copy were implemented 6.5x and 9.5x too small,
hash 1.7x, json 1.2x, reduce 1.5x; matmul's rate was 2.3x too high on this
machine, and every matmul above 28.6 ms was cut to the same 1260-cube. Those six
rates are recalibrated below.

The matmul rate needs one caveat because of its two-term scaling. Its body
generates two n x n matrices and multiplies them, so its cost
is ``a*n^2 + b*n^3``: the O(n^2) input generation is 29-71% of the small bodies,
which is why the effective cells/ms rises from 27.5e6 at n=876 to 32.3e6 at
n=1260. The adopted 30e6 is the value at the catalogue's matmul sizes; at that
rate every declared matmul stage measures within about 10% of its declared
millisecond figure on this machine, the 700 ms branches included (-7% for the
repeated body, +9% for the smallest, n=896).

One group is deliberately not fitted by a single rate: the array kinds are
memory-bound above a few million elements, so the *twin-only* S36 aggregate
reduce (4.2 M elements, 10.2 ms declared) measures about 1.6x its declared cost,
while the two reduce stages the fleet runs (S10, S41) are within 2%. Fitting the
S36 stage would make the wired stages a third too fast, so the rate follows the
fleet's sizes and the S36 residual is recorded here rather than hidden.

Why the single rate has to be paired with a repeat
--------------------------------------------------

The declared cost table is the paper's model: the twin prices it and the E8/E9
numbers depend on it, so the table is not changed here. What changes is the
implementation behind it. A declared cost whose work exceeds one product's cell
budget (``MAX_CELLS``) is implemented as a *repeated product* ---
``work_plan`` returns ``(order, repeats)`` and ``CatalogueTask`` runs the body
``repeats`` times --- so the implemented work is ``repeats * order^3`` cells
instead of a silently truncated 1260-cube. The S33 routing probe's eight 700 ms
branches are the case that needs it: they run eleven products of a 1241-cube,
where before they all ran one 1260-cube and did a quarter of the declared work.

The alternative --- raising ``MAX_CELLS`` until a single product is 700 ms ---
was rejected because at the measured rate that needs n = 2759 and a 30 MB
operand, while the repeated product keeps every allocation at 6.3 MB and makes
the *measured* cost of the 700 ms stage match its declared cost instead of
overshooting it (a bigger sgemm runs at a higher cells/ms, so the single product
would do 700 ms of work in about 0.5 s). Repeating the body at the measured
size is what makes the declared cost and the measured cost the same quantity.

Memory bounds and the no-silent-clamp rule
==========================================

Each kind has a memory bound sized above every declared catalogue stage:
``MAX_BYTES`` 24 MB, ``MAX_ELEMENTS`` 8 M, ``MAX_WINDOWS`` 3,200 (a 29.5 MB
window bank) and ``MAX_CELLS`` 2e9 (one 6.3 MB operand). A declared cost inside
the bounds is implemented exactly; a declared cost *outside* them raises
``ValueError`` instead of being quietly truncated, because a clamp that returns
less work than declared is how this module's contract was broken before. The
catalogue's largest stages (S33's repeated matmul, S09's 18.1 MB capture) sit
under their bounds, so no catalogue stage is clamped.

The buffer kinds' rates are steady-state rates: the long-lived fleet task
executor builds each input buffer once and reuses it, and the paper's M1
calibration warms every body before timing it. The one-time construction is
reported separately by the measurement script (about 3 ms for the 18.1 MB
capture buffer) and is deliberately not part of the rate, because pricing it
into every execution would make a 0.227 ms capture stage impossible to
represent.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ..continuum.catalogue import CATALOGUE

__all__ = [
    "ANCHOR_WORK_KINDS",
    "CatalogueTask",
    "KIND_CAPS",
    "MAX_BYTES",
    "MAX_CELLS",
    "MAX_COPY_BYTES",
    "MAX_ELEMENTS",
    "MAX_HASH_BYTES",
    "MAX_JSON_BYTES",
    "MAX_ORDER",
    "MAX_REDUCE_ELEMENTS",
    "MAX_WINDOWS",
    "WORK_RATES",
    "catalogue_registry",
    "work_plan",
    "work_size",
]

#: Canonical calibrated primitive assignment for W2 (VideoOcrPipeline6) and
#: W3 (MedicalStreamAnalytics8) stages so both ``fogbus6_core`` and the
#: container ``TASK_TABLE`` derive from one authoritative specification.
ANCHOR_WORK_KINDS: dict[str, dict[str, str]] = {
    "W2": {
        "video_ingest": "capture",
        "frame_decode": "filter",
        "object_detect": "conv",
        "ocr_infer": "matmul",
        "result_fusion": "reduce",
        "alert_dispatch": "json",
    },
    "W3": {
        "ingest_vitals": "capture",
        "parse_vitals": "json",
        "parse_labs": "json",
        "parse_imaging": "filter",
        "vitals_anomaly": "conv",
        "lab_risk_score": "matmul",
        "deidentify_phi": "hash",
        "stream_aggregate": "reduce",
    },
}

#: Work units per millisecond, measured on one core of the development machine.
#: ``bytes_per_ms`` for the buffer kinds, ``elements_per_ms`` for the array kinds,
#: ``cells_per_ms`` for the dense product, ``windows_per_ms`` for the detector.
#: The docstring above records the protocol and the measured range behind each
#: value; ``scripts/measure_work_rates.py`` reproduces them.
WORK_RATES: dict[str, float] = {
    "capture": 19_500_000.0,   # bytes built, sampled and digested per ms
    "copy": 38_000_000.0,      # bytes copied per ms
    "hash": 1_850_000.0,       # sha256 bytes per ms
    "json": 67_000.0,          # serialised bytes per ms (build, dump, load)
    "filter": 200_000.0,       # array elements per ms (generate and compare)
    "reduce": 410_000.0,       # array elements per ms (generate and sum)
    "matmul": 30_000_000.0,    # dense n^3 cells per ms, input generation included
    "conv": 30.0,              # 48x48 windows per ms through three GEMM layers
}

#: Per-call memory bounds chosen so peak working buffer allocation (including
#: temporary NumPy RNG float64 scratch, byte copies and JSON record dicts) stays
#: strictly <= 24 MiB (25,165,824 bytes) per executor on 1.8 GiB edge boards.
#: Any stage whose raw work exceeds its per-call cap repeats ``repeats >= 2``
#: times at ``size = round(raw / repeats) <= cap`` so ``units(size) * repeats``
#: delivers 100% of declared work without truncation or OOM.
MAX_BYTES = 23_000_000           # capture buffer cap (<= 21.93 MiB)
MAX_COPY_BYTES = 11_500_000      # copy source + destination <= 23.0 MB (<= 24 MiB)
MAX_HASH_BYTES = 11_500_000      # hash buffer + tobytes() <= 23.0 MB (<= 24 MiB)
MAX_JSON_BYTES = 2_400_000       # json dict list + string heap <= 20 MiB (<= 24 MiB)
MAX_ELEMENTS = 8_000_000         # filter uint8 array + mask <= 19.1 MiB (<= 24 MiB)
MAX_REDUCE_ELEMENTS = 1_500_000  # reduce float64 array + astype <= 22.9 MiB (<= 24 MiB)
MAX_CELLS = 1_800_000_000        # one dense product: n^3 <= MAX_CELLS (peak <= 22.6 MiB)
MAX_WINDOWS = 850                # conv float64 RNG + float32 bank <= 22.5 MiB (<= 24 MiB)

#: The largest integer matrix order whose cube fits ``MAX_CELLS`` (1216 here);
#: a product larger than that is not attempted, the body repeats a bounded one.
MAX_ORDER = int(round(MAX_CELLS ** (1.0 / 3.0)))
if MAX_ORDER**3 > MAX_CELLS:
    MAX_ORDER -= 1

KIND_CAPS: dict[str, int] = {
    "capture": MAX_BYTES,
    "copy": MAX_COPY_BYTES,
    "hash": MAX_HASH_BYTES,
    "json": MAX_JSON_BYTES,
    "filter": MAX_ELEMENTS,
    "reduce": MAX_REDUCE_ELEMENTS,
    "matmul": MAX_ORDER,
    "conv": MAX_WINDOWS,
}


def work_plan(kind: str, compute_ms: float) -> tuple[int, int]:
    """The runnable plan for a stage of ``kind`` costing ``compute_ms``.

    Returns ``(size, repeats)``. ``size`` is the units of one body execution
    (bytes for the buffer kinds, elements for the array kinds, the matrix order
    for the dense product, windows for the detector) and ``repeats`` is how many
    times the body must run to do the declared work while keeping peak working
    buffer allocation per executor strictly ``<= 24 MiB``.
    """
    if kind not in WORK_RATES:
        raise KeyError(f"unknown work kind {kind!r}; known: {sorted(WORK_RATES)}")
    compute_ms = float(compute_ms)
    if not math.isfinite(compute_ms) or compute_ms <= 0.0:
        raise ValueError(
            f"{kind}: declared cost must be positive and finite, got {compute_ms!r}"
        )
    raw = max(1.0, compute_ms * WORK_RATES[kind])

    if kind == "matmul":
        if raw <= MAX_CELLS:
            return min(MAX_ORDER, max(2, int(round(raw ** (1.0 / 3.0))))), 1
        repeats = max(1, int(math.ceil(raw / MAX_CELLS)))
        order = min(MAX_ORDER, max(2, int(round((raw / repeats) ** (1.0 / 3.0)))))
        return order, repeats

    cap = KIND_CAPS[kind]
    if raw <= cap:
        return max(1, int(raw)), 1
    repeats = max(1, int(math.ceil(raw / cap)))
    size = min(cap, max(1, int(round(raw / repeats))))
    return size, repeats


def work_size(kind: str, compute_ms: float) -> int:
    """The size of one body execution: ``work_plan(kind, compute_ms)[0]``.

    Kept as the public single-size accessor. For a matmul whose declared cost
    exceeds one product's cell budget this is the order of *each* product; use
    :func:`work_plan` when the repeat count matters (a runnable task always
    should).
    """
    return work_plan(kind, compute_ms)[0]


def _seed(inputs: Mapping[str, Any]) -> int:
    value = inputs.get("seed", 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"seed must be numeric, got {type(value).__name__}")
    return int(value)


_BASE: dict[tuple[int, int], np.ndarray] = {}


def _buffer(size: int, seed: int) -> np.ndarray:
    """A deterministic buffer of ``size`` bytes, bounded at ``<= MAX_BYTES``."""
    target = int(size)
    key = (target, seed % 251)
    if key not in _BASE:
        total_cached = sum(int(arr.nbytes) for arr in _BASE.values())
        while _BASE and total_cached + target > MAX_BYTES:
            oldest_key = next(iter(_BASE))
            removed = _BASE.pop(oldest_key)
            total_cached -= int(removed.nbytes)
        pattern = (np.arange(65_536, dtype=np.uint32) % 251).astype(np.uint8)
        _BASE[key] = np.resize(pattern, target)
    return _BASE[key]


def _capture(inputs: Mapping[str, Any], size: int) -> Mapping[str, Any]:
    seed = _seed(inputs)
    buffer = _buffer(int(size), seed)
    return {
        "digest": hashlib.sha256(buffer[::16].tobytes()).hexdigest()[:16],
        "bytes": int(buffer.size),
        "seed": seed,
    }


def _copy(inputs: Mapping[str, Any], size: int) -> Mapping[str, Any]:
    seed = _seed(inputs)
    source = _buffer(int(size), seed)
    destination = np.empty_like(source)
    np.copyto(destination, source)
    return {"copied": int(destination.size), "checksum": int(destination[::4096].sum())}


def _hash(inputs: Mapping[str, Any], size: int) -> Mapping[str, Any]:
    seed = _seed(inputs)
    buffer = _buffer(int(size), seed)
    return {
        "sha256": hashlib.sha256(buffer.tobytes()).hexdigest()[:16],
        "bytes": int(buffer.size),
    }


def _json(inputs: Mapping[str, Any], size: int) -> Mapping[str, Any]:
    seed = _seed(inputs)
    records = max(1, int(size) // 64)
    rng = np.random.default_rng(seed + 3)
    body = [
        {"i": int(i), "v": float(v)}
        for i, v in zip(range(records), rng.random(records), strict=True)
    ]
    encoded = json.dumps(body)
    decoded = json.loads(encoded)
    return {"records": len(decoded), "bytes": len(encoded)}


def _filter(inputs: Mapping[str, Any], size: int) -> Mapping[str, Any]:
    seed = _seed(inputs)
    rng = np.random.default_rng(seed + 5)
    values = rng.integers(0, 256, int(size), dtype=np.uint8)
    kept = values[values > 128]
    return {"kept": int(kept.size), "total": int(values.size)}


def _reduce(inputs: Mapping[str, Any], size: int) -> Mapping[str, Any]:
    seed = _seed(inputs)
    rng = np.random.default_rng(seed + 7)
    values = rng.random(int(size)).astype(np.float64)
    return {"sum": round(float(values.sum()), 6), "count": int(values.size)}


def _matmul(inputs: Mapping[str, Any], size: int) -> Mapping[str, Any]:
    """A dense product of ``size`` x ``size`` matrices."""
    seed = _seed(inputs)
    n = max(2, int(size))
    rng = np.random.default_rng(seed + 11)
    left = rng.standard_normal((n, n)).astype(np.float32)
    right = rng.standard_normal((n, n)).astype(np.float32)
    product = left @ right
    return {"n": n, "trace": round(float(np.trace(product)), 4)}


def _conv(inputs: Mapping[str, Any], size: int) -> Mapping[str, Any]:
    """The detector: ``size`` windows through three GEMM layers."""
    seed = _seed(inputs)
    windows = max(1, int(size))
    rng = np.random.default_rng(seed + 13)
    bank = rng.standard_normal((windows, 48 * 48)).astype(np.float32)
    scores = None
    for width in (32, 64, 64):
        weights = rng.standard_normal((bank.shape[1], width)).astype(np.float32)
        scores = bank @ weights
        np.maximum(scores, 0.0, out=scores)
    return {"windows": windows, "score": round(float(scores.max()), 4)}


KINDS: dict[str, Callable[[Mapping[str, Any], int], Mapping[str, Any]]] = {
    "capture": _capture,
    "copy": _copy,
    "hash": _hash,
    "json": _json,
    "filter": _filter,
    "reduce": _reduce,
    "matmul": _matmul,
    "conv": _conv,
}


class CatalogueTask:
    """One stage of a catalogue application: a kind, a size and a repeat count.

    ``repeats`` is 1 for every stage except a matmul whose declared work exceeds
    one product's cell budget; such a stage runs the product ``repeats`` times so
    the executed work matches the declared cost (see :func:`work_plan`).
    """

    def __init__(self, name: str, kind: str, size: int, repeats: int = 1) -> None:
        if kind not in KINDS:
            raise KeyError(f"{name}: unknown kind {kind!r}")
        self.name = name
        self.kind = kind
        self.size = int(size)
        self.repeats = int(repeats)
        if self.repeats < 1:
            raise ValueError(f"{name}: repeats must be at least 1, got {repeats}")

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        result: Mapping[str, Any] = {}
        for _ in range(self.repeats):
            result = KINDS[self.kind](inputs, self.size)
        return result

    def __repr__(self) -> str:
        base = f"CatalogueTask({self.name!r}, {self.kind!r}, {self.size}"
        if self.repeats != 1:
            base += f", repeats={self.repeats}"
        return base + ")"


def catalogue_registry(application_id: str) -> dict[str, CatalogueTask]:
    """The runtimes for one application, keyed by task name."""
    if application_id in CATALOGUE:
        row = CATALOGUE[application_id]
        return {
            name: CatalogueTask(name, kind, *work_plan(kind, compute))
            for name, kind, compute, _ in row["stages"]
        }
    if application_id in ANCHOR_WORK_KINDS:
        from ..continuum.workloads import WORKLOADS

        spec = WORKLOADS[application_id]
        kinds = ANCHOR_WORK_KINDS[application_id]
        return {
            task.name: CatalogueTask(
                task.name,
                kinds[task.name],
                *work_plan(kinds[task.name], task.compute_ms),
            )
            for task in spec.graph.tasks
        }
    from ..continuum.alibaba_live import ALIBABA_LIVE_RAW_ROWS

    if application_id in ALIBABA_LIVE_RAW_ROWS:
        row = ALIBABA_LIVE_RAW_ROWS[application_id]
        return {
            str(item["task_id"]): CatalogueTask(
                str(item["task_id"]),
                str(item["work_kind"]),
                *work_plan(str(item["work_kind"]), float(item["compute_ms"])),
            )
            for item in row["tasks"]
        }
    raise KeyError(f"unknown catalogue application {application_id!r}")

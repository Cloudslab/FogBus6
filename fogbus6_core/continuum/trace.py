"""Experiment trace records: a stamped header, then one row per episode.

Why a module and not just ``dump_records``
==========================================

``contracts.dump_records`` writes JSONL and ``load_records`` reads it; that is
the common envelope every experiment uses. What unvalidated benchmark logs
lacked was **provenance on the envelope**: a trace of twin predictions could be
read back as if it were measured, and a 29-episode static trace was billed as
live coverage. This module adds the two missing rules and nothing else:

1. **Every trace starts with a header that declares its provenance.** The
   vocabulary is ``live`` (numbers measured on actors), ``twin`` (numbers
   predicted by the digital twin) and ``synthetic`` (numbers produced by an
   emulated continuum or an injector). A file whose first record is not such a
   header, or whose header has no ``provenance`` field, is rejected on read --
   an unstamped trace is not a trace.
2. **Provenance may be downgraded per record, never upgraded.** A live run may
   contain twin-predicted episodes inside it (the ``is_virtual`` distinction
   the learner already makes), so a header stamped ``live`` may carry ``twin``
   and ``synthetic`` rows. But a ``synthetic`` header can never carry a
   ``live`` row: that is precisely the mislabelling this module exists to
   prevent. Both the writer and the reader enforce the ordering.

Twin output is sealed, not asserted
-----------------------------------

A critical measurement pitfall is computing a number from a model and then
reported as measured. Asking every caller to remember ``provenance="twin"``
would reproduce that failure the first time someone forgot, so the
twin-evaluation path seals its own provenance:
``PlacementRange.trace_metrics()`` returns a :class:`TraceMetrics` stamped
``twin``, and a writer refuses to stamp such a record ``live`` even when a
caller explicitly asks. A plain mapping
still exists for genuinely measured numbers (the live deployment's own
latencies), where the caller *is* the evidence.

Format (JSONL, one object per line)::

    {"kind": "fogbus6.trace", "version": 1, "provenance": "synthetic", ...}
    {"kind": "episode", "episode": 0, "timestamp_ms": 0.0,
     "provenance": "synthetic", "metrics": {...}}
    ...

The header's ``detail`` mapping is free-form and should carry the regime
description (``ContinuumProfile.describe()``, ``WorkloadSpec.describe()``,
``ScenarioSchedule.describe()``) so a trace is self-describing without a
side-channel.

Time is milliseconds. No numpy, no torch, no wall clock: ``created_at_ms`` is a
parameter, so writing the same records twice produces the same bytes.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fogbus6_core.contracts import dump_records, load_records

__all__ = [
    "HEADER_KIND",
    "TRACE_PROVENANCES",
    "Trace",
    "TraceFormatError",
    "TraceHeader",
    "TraceMetrics",
    "TraceRecord",
    "TraceWriter",
    "read_trace",
    "twin_metrics",
    "write_trace",
]

#: The header kind that must open every trace file.
HEADER_KIND = "fogbus6.trace"

#: The provenance vocabulary of a trace. ``live`` > ``twin`` > ``synthetic``:
#: a trace may contain rows of its own or lower provenance, never higher.
TRACE_PROVENANCES: tuple[str, ...] = ("live", "twin", "synthetic")

_PROVENANCE_RANK: dict[str, int] = {
    "synthetic": 0,
    "twin": 1,
    "live": 2,
}


class TraceFormatError(ValueError):
    """A trace input is malformed; the message names the field."""


def _finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TraceFormatError(
            f"{field_name} must be numeric, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise TraceFormatError(f"{field_name} must be finite, got {number!r}")
    return number


def _provenance(value: Any, field_name: str) -> str:
    if value is None or value == "":
        raise TraceFormatError(
            f"{field_name} is missing; an artifact must be stamped "
            f"{TRACE_PROVENANCES} and an unstamped trace cannot be recorded"
        )
    if value not in TRACE_PROVENANCES:
        raise TraceFormatError(
            f"{field_name} must be one of {TRACE_PROVENANCES}, got {value!r}"
        )
    return str(value)


def _check_downgrade(record: str, header: str, *, where: str) -> None:
    if _PROVENANCE_RANK[record] > _PROVENANCE_RANK[header]:
        raise TraceFormatError(
            f"{where}: a {header!r} trace cannot contain a {record!r} record; "
            "provenance may be downgraded per episode but never upgraded"
        )


def _weaker(first: str, second: str) -> str:
    """The less-grounded of two provenance stamps (the weakest link)."""
    if _PROVENANCE_RANK[first] <= _PROVENANCE_RANK[second]:
        return first
    return second


def _json_safe_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(metrics, Mapping):
        raise TraceFormatError(
            "TraceRecord.metrics must be a mapping of names to JSON values, "
            f"got {type(metrics).__name__}"
        )
    payload = dict(metrics)
    for key in payload:
        if not isinstance(key, str) or not key:
            raise TraceFormatError(
                "TraceRecord.metrics keys must be non-empty strings, got "
                f"{key!r}"
            )
    try:
        json.dumps(payload, sort_keys=True)
    except TypeError as error:
        raise TraceFormatError(
            f"TraceRecord.metrics is not JSON-serialisable: {error}"
        ) from error
    return payload


# ---------------------------------------------------------------------------
# sealed metric provenance
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TraceMetrics:
    """A metrics mapping sealed with the provenance of its computation.

    A plain mapping passed to :meth:`TraceWriter.add_episode` carries no
    origin: the writer stamps it with the trace header's provenance, which is
    a claim the caller makes. ``TraceMetrics`` makes the claim explicit and
    *sealed*, so a path that computed its numbers with the twin model can
    stamp them once and a caller cannot later record them as ``live`` -- the
    writer refuses any stamp stronger than the sealed provenance, and uses the
    weaker of the sealed provenance and the header when the caller does not
    pass one. That is how ``PlacementRange.trace_metrics()`` makes forgetting
    impossible.

    ``provenance`` is one of :data:`TRACE_PROVENANCES`; ``values`` is a flat
    JSON-safe mapping, validated here rather than at write time.
    """

    values: Mapping[str, Any]
    provenance: str = "twin"

    def __post_init__(self) -> None:
        _provenance(self.provenance, "TraceMetrics.provenance")
        object.__setattr__(self, "values", _json_safe_metrics(self.values))

    @classmethod
    def from_twin(cls, values: Mapping[str, Any]) -> TraceMetrics:
        """Seal metrics predicted by the twin model (never ``live``)."""
        return cls(values=values, provenance="twin")

    @classmethod
    def from_synthetic(cls, values: Mapping[str, Any]) -> TraceMetrics:
        """Seal metrics produced by an emulated/synthetic run."""
        return cls(values=values, provenance="synthetic")

    @classmethod
    def from_live(cls, values: Mapping[str, Any]) -> TraceMetrics:
        """Seal metrics measured on live actors."""
        return cls(values=values, provenance="live")


def twin_metrics(values: Mapping[str, Any]) -> TraceMetrics:
    """Seal ``values`` as twin-model output; convenience for the module above.

    This is the single entry point the twin-evaluation path should use: the
    returned object carries ``provenance="twin"`` itself, so a writer cannot
    stamp it ``live`` even if the caller asks.
    """
    return TraceMetrics.from_twin(values)


# ---------------------------------------------------------------------------
# header and episode records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TraceHeader:
    """The stamped first record: what this trace is, and how it was produced.

    ``provenance`` is required and has no safe default. ``workload`` names the
    workload (``WorkloadSpec.name``), ``seed`` the experiment seed and
    ``created_at_ms`` the run clock. ``detail`` should carry the regime
    description -- profile, workload and schedule dictionaries -- so the file
    is self-describing. ``source`` names the producing harness or script.
    """

    provenance: str
    workload: str
    seed: int = 0
    created_at_ms: float = 0.0
    source: str = ""
    detail: Mapping[str, Any] = field(default_factory=dict)
    version: int = 1

    def __post_init__(self) -> None:
        _provenance(self.provenance, "TraceHeader.provenance")
        if not isinstance(self.workload, str) or not self.workload:
            raise TraceFormatError(
                "TraceHeader.workload must be a non-empty workload name"
            )
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise TraceFormatError(
                f"TraceHeader.seed must be a non-negative integer, got "
                f"{self.seed!r}"
            )
        stamp = _finite(self.created_at_ms, "TraceHeader.created_at_ms")
        if stamp < 0.0:
            raise TraceFormatError(
                f"TraceHeader.created_at_ms must be non-negative, got {stamp}"
            )
        if not isinstance(self.source, str):
            raise TraceFormatError("TraceHeader.source must be a string")
        if not isinstance(self.detail, Mapping):
            raise TraceFormatError("TraceHeader.detail must be a mapping")
        if isinstance(self.version, bool) or self.version != 1:
            raise TraceFormatError(
                f"unsupported TraceHeader.version {self.version!r}; this "
                "reader understands version 1"
            )

    def to_dict(self) -> dict[str, Any]:
        """The JSON-safe header record (``kind`` marks it as a trace)."""
        return {
            "kind": HEADER_KIND,
            "version": self.version,
            "provenance": self.provenance,
            "workload": self.workload,
            "seed": self.seed,
            "created_at_ms": float(self.created_at_ms),
            "source": self.source,
            "detail": dict(self.detail),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TraceHeader:
        """Validate and rebuild a header; raises when unstamped or unknown."""
        if not isinstance(payload, Mapping):
            raise TraceFormatError(
                f"trace header must be a mapping, got {type(payload).__name__}"
            )
        provenance = _provenance(
            payload.get("provenance"), "trace header provenance"
        )
        workload = payload.get("workload")
        if not isinstance(workload, str) or not workload:
            raise TraceFormatError(
                "trace header lacks workload; a trace must name the workload "
                "it recorded"
            )
        return cls(
            provenance=provenance,
            workload=workload,
            seed=int(payload.get("seed", 0)),
            created_at_ms=float(payload.get("created_at_ms", 0.0)),
            source=str(payload.get("source", "")),
            detail=dict(payload.get("detail", {})),
            version=int(payload.get("version", 1)),
        )


@dataclass(frozen=True, slots=True)
class TraceRecord:
    """One episode's row: probe metrics stamped with their provenance.

    ``metrics`` is a flat mapping of probe name to JSON value (typically
    numbers: response time, makespan, load percentiles). ``provenance`` is
    stamped on every row, not inherited implicitly, so a row lifted out of a
    file still says what produced it.
    """

    episode: int
    timestamp_ms: float
    provenance: str
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            isinstance(self.episode, bool)
            or not isinstance(self.episode, int)
            or self.episode < 0
        ):
            raise TraceFormatError(
                f"TraceRecord.episode must be a non-negative integer, got "
                f"{self.episode!r}"
            )
        stamp = _finite(self.timestamp_ms, "TraceRecord.timestamp_ms")
        if stamp < 0.0:
            raise TraceFormatError(
                f"TraceRecord.timestamp_ms must be non-negative, got {stamp}"
            )
        _provenance(self.provenance, "TraceRecord.provenance")
        object.__setattr__(self, "metrics", _json_safe_metrics(self.metrics))

    def to_dict(self) -> dict[str, Any]:
        """The JSON-safe episode record."""
        return {
            "kind": "episode",
            "episode": self.episode,
            "timestamp_ms": float(self.timestamp_ms),
            "provenance": self.provenance,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TraceRecord:
        """Validate and rebuild one episode record."""
        if not isinstance(payload, Mapping):
            raise TraceFormatError(
                "trace episode record must be a mapping, got "
                f"{type(payload).__name__}"
            )
        return cls(
            episode=int(payload["episode"]),
            timestamp_ms=float(payload["timestamp_ms"]),
            provenance=_provenance(
                payload.get("provenance"), "trace episode provenance"
            ),
            metrics=dict(payload.get("metrics", {})),
        )


# ---------------------------------------------------------------------------
# writer
# ---------------------------------------------------------------------------


class TraceWriter:
    """Buffer a stamped header and episode records, then write them once.

    The writer exists to make mislabelling hard:

    * ``provenance`` has no default and is validated at construction, so
      there is no call that "just records" without saying what the numbers
      are;
    * an episode stamped above the header's provenance raises immediately;
    * a :class:`TraceMetrics` whose values were computed by the twin model is
      recorded as ``twin`` (or weaker) even when the caller asks for ``live``:
      the sealed provenance caps the stamp, so the twin-evaluation path cannot
      be recorded as a live measurement;
    * an existing path is refused unless ``overwrite=True``, because appending
      a second header to a trace would make the file ambiguous.

    Call :meth:`close` (or use the writer as a context manager) to write the
    file through ``contracts.dump_records``.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        provenance: str | None = None,
        workload: str,
        seed: int = 0,
        created_at_ms: float = 0.0,
        source: str = "",
        detail: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> None:
        self._path = Path(path)
        self._overwrite = bool(overwrite)
        self._header = TraceHeader(
            provenance=_provenance(provenance, "TraceWriter.provenance"),
            workload=workload,
            seed=seed,
            created_at_ms=created_at_ms,
            source=source,
            detail=dict(detail or {}),
        )
        self._records: list[TraceRecord] = []
        self._closed = False

    @property
    def path(self) -> Path:
        """Destination path."""
        return self._path

    @property
    def header(self) -> TraceHeader:
        """The header that will be written first."""
        return self._header

    @property
    def provenance(self) -> str:
        """The trace's declared provenance."""
        return self._header.provenance

    @property
    def records(self) -> tuple[TraceRecord, ...]:
        """Episode records buffered so far."""
        return tuple(self._records)

    def add_episode(
        self,
        episode: int,
        *,
        timestamp_ms: float,
        metrics: Mapping[str, Any] | TraceMetrics | None = None,
        provenance: str | None = None,
    ) -> TraceRecord:
        """Buffer one episode row, respecting sealed metric provenance.

        With a plain ``metrics`` mapping the row is stamped with the header's
        provenance (or the explicit ``provenance``, which must not exceed the
        header's). With :class:`TraceMetrics` the row is stamped with the
        weaker of the header's and the metrics' sealed provenance, so a
        twin-computed metric inside a live trace is recorded ``twin``, never
        ``live``; an explicit ``provenance`` stronger than that ceiling is
        rejected.

        Raises:
            TraceFormatError: the writer is closed, the declared provenance is
                absent or unknown, the record's provenance is higher than the
                header's, or it is stronger than a sealed metric's provenance.
        """
        if self._closed:
            raise TraceFormatError(
                "TraceWriter is closed; create a new writer for a new trace"
            )
        if provenance is not None:
            _provenance(provenance, "TraceRecord.provenance")
        if isinstance(metrics, TraceMetrics):
            ceiling = _weaker(self._header.provenance, metrics.provenance)
            if (
                provenance is not None
                and _PROVENANCE_RANK[provenance] > _PROVENANCE_RANK[ceiling]
            ):
                raise TraceFormatError(
                    "TraceWriter.add_episode: metrics computed by "
                    f"{metrics.provenance!r} cannot be recorded as "
                    f"{provenance!r} in a {self._header.provenance!r} trace; "
                    f"the strongest truthful stamp is {ceiling!r}"
                )
            stamp = ceiling if provenance is None else provenance
            values: Mapping[str, Any] = metrics.values
        else:
            if metrics is not None and not isinstance(metrics, Mapping):
                raise TraceFormatError(
                    "TraceWriter.add_episode metrics must be a mapping or a "
                    f"TraceMetrics, got {type(metrics).__name__}"
                )
            values = {} if metrics is None else metrics
            stamp = (
                self._header.provenance if provenance is None else provenance
            )
            assert stamp is not None  # narrower for type checkers
            _check_downgrade(
                stamp,
                self._header.provenance,
                where="TraceWriter.add_episode",
            )
        record = TraceRecord(
            episode=episode,
            timestamp_ms=timestamp_ms,
            provenance=stamp,
            metrics=values,
        )
        self._records.append(record)
        return record

    def close(self) -> int:
        """Write header + records to disk; returns the number of line records.

        Raises:
            TraceFormatError: the destination already exists (and
                ``overwrite`` was not set), or the writer was already closed.
        """
        if self._closed:
            raise TraceFormatError(
                "TraceWriter is already closed; writing twice would append a "
                "second header to the trace"
            )
        if self._path.exists() and not self._overwrite:
            raise TraceFormatError(
                f"trace path {str(self._path)!r} already exists; pass "
                "overwrite=True to replace a trace and never append a second "
                "header to one"
            )
        if self._path.exists():
            self._path.unlink()
        written = dump_records([self._header, *self._records], str(self._path))
        self._closed = True
        return written

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        if exc_info and exc_info[0] is not None:
            # A failed episode must not leave a trace claiming to be complete.
            self._closed = True
            return
        self.close()


def write_trace(
    path: str | Path,
    *,
    provenance: str | None = None,
    workload: str,
    episodes: Iterable[TraceRecord],
    seed: int = 0,
    created_at_ms: float = 0.0,
    source: str = "",
    detail: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> int:
    """Write one trace file; convenience wrapper over :class:`TraceWriter`.

    Returns the number of records written including the header. ``provenance``
    is required exactly as for the writer.
    """
    writer = TraceWriter(
        path,
        provenance=provenance,
        workload=workload,
        seed=seed,
        created_at_ms=created_at_ms,
        source=source,
        detail=detail,
        overwrite=overwrite,
    )
    for record in episodes:
        if not isinstance(record, TraceRecord):
            raise TraceFormatError(
                "write_trace episodes must be TraceRecord instances, got "
                f"{type(record).__name__}"
            )
        writer.add_episode(
            record.episode,
            timestamp_ms=record.timestamp_ms,
            metrics=record.metrics,
            provenance=record.provenance,
        )
    return writer.close()


# ---------------------------------------------------------------------------
# reader
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Trace:
    """A read-back trace: its validated header and its episode rows."""

    path: Path
    header: TraceHeader
    records: tuple[TraceRecord, ...]

    @property
    def provenance(self) -> str:
        """The trace's declared provenance."""
        return self.header.provenance

    def at(self, episode: int) -> TraceRecord:
        """The record for ``episode``; raises naming the requested episode."""
        for record in self.records:
            if record.episode == episode:
                return record
        raise TraceFormatError(
            f"trace {str(self.path)!r} has no record for episode {episode}"
        )

    def metrics(self) -> dict[int, Mapping[str, Any]]:
        """Episode index -> metrics mapping (episode order preserved)."""
        return {record.episode: record.metrics for record in self.records}


def read_trace(path: str | Path) -> Trace:
    """Load and validate a trace file.

    The first record must be a ``fogbus6.trace`` header that declares its
    provenance; every later record must be an episode row whose provenance is
    no higher than the header's. A plain JSONL dump produced without this
    module is rejected rather than guessed at.

    Raises:
        TraceFormatError: the file is empty, the header is missing or
            unstamped, a record is malformed, or a record upgrades the
            header's provenance.
    """
    trace_path = Path(path)
    payloads = load_records(str(trace_path))
    if not payloads:
        raise TraceFormatError(
            f"trace {str(trace_path)!r} is empty; a trace must start with a "
            f"{HEADER_KIND!r} header record carrying provenance"
        )
    first = payloads[0]
    if not isinstance(first, Mapping) or first.get("kind") != HEADER_KIND:
        raise TraceFormatError(
            f"trace {str(trace_path)!r} must start with a {HEADER_KIND!r} "
            "header record carrying provenance; found "
            "kind="
            f"{first.get('kind') if isinstance(first, Mapping) else None!r}"
        )
    header = TraceHeader.from_dict(first)
    records: list[TraceRecord] = []
    for index, payload in enumerate(payloads[1:], start=1):
        if not isinstance(payload, Mapping):
            raise TraceFormatError(
                f"trace {str(trace_path)!r} record {index} is not an object"
            )
        if payload.get("kind") != "episode":
            raise TraceFormatError(
                f"trace {str(trace_path)!r} record {index} has kind "
                f"{payload.get('kind')!r}; expected 'episode'"
            )
        record = TraceRecord.from_dict(payload)
        _check_downgrade(
            record.provenance,
            header.provenance,
            where=f"trace {str(trace_path)!r} record {index}",
        )
        records.append(record)
    return Trace(path=trace_path, header=header, records=tuple(records))

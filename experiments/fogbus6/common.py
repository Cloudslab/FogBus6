"""Shared plumbing for the FogBus6 experiments.

Every experiment writes the same envelope so that results are comparable across
E1-E6 and so that a reader can tell, from the file alone, what produced it. The
rules the protocol sets out in ``README.md`` are enforced here rather than left to
each driver:

* the git commit of both repositories is recorded in the header;
* provenance is stamped per record and never upgraded;
* a failed cell is recorded as a failed cell, not dropped from the denominator;
* every table carries the seed and the threshold that produced it.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

RESULTS = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------


def _git_head(path: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:  # pragma: no cover - git absent
        return "unknown"


def _git_dirty(path: Path) -> bool:
    """Whether the tree had uncommitted changes when the result was written.

    Recording the dirty flag alongside the git commit makes uncommitted local
    modifications explicit in the result provenance header.
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        )
        return bool(out.stdout.strip())
    except Exception:  # pragma: no cover - git absent
        return True


def provenance(extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Identify the exact code, interpreter and invocation behind a result.

    This describes the moment of writing. A dirty tree means the commit id does
    not identify the code that ran.
    """
    runtime = Path(os.environ.get("FOGBUS6_ROOT", Path(__file__).resolve().parents[2]))
    paper = Path(__file__).resolve().parents[2]
    payload: dict[str, Any] = {
        "runtime_commit": _git_head(runtime),
        "runtime_dirty": _git_dirty(runtime),
        "paper_commit": _git_head(paper),
        "paper_dirty": _git_dirty(paper),
        "driver": Path(sys.argv[0]).name if sys.argv else None,
        "argv": list(sys.argv[1:]),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    if extra:
        payload.update(extra)
    return payload


# ---------------------------------------------------------------------------
# result envelopes
# ---------------------------------------------------------------------------


@dataclass
class ResultSet:
    """A named collection of rows plus the header that explains them.

    ``failures`` is separate from ``rows`` on purpose: a cell that raised is
    information, and folding it into a shorter list of rows would hide it from
    the denominator.
    """

    experiment: str
    design: Mapping[str, Any]
    rows: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    header: dict[str, Any] = field(default_factory=dict)

    def add(self, row: Mapping[str, Any]) -> None:
        self.rows.append(dict(row))

    def fail(self, cell: Mapping[str, Any], error: BaseException) -> None:
        self.failures.append(
            {"cell": dict(cell), "error": type(error).__name__, "message": str(error)}
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "experiment": self.experiment,
            "design": dict(self.design),
            "provenance": provenance(),
            "rows": self.rows,
            "failures": self.failures,
            "counts": {
                "rows": len(self.rows),
                "failures": len(self.failures),
                "attempted": len(self.rows) + len(self.failures),
            },
        }
        payload.update(self.header)
        return payload

    def write(self, name: str | None = None, *, out: str | Path | None = None) -> Path:
        """Serialise the envelope, by default to ``results/<experiment>.json``.

        ``out`` names an explicit file path instead, so a caller that only wants
        to exercise the driver (a test, say) cannot overwrite the committed
        result a paper number comes from.
        """
        if out is None:
            path = RESULTS / f"{name or self.experiment}.json"
        else:
            path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))
        return path


def timer() -> perf_counter:
    """Alias kept for readability at call sites that measure a cell."""
    return perf_counter()


# ---------------------------------------------------------------------------
# statistics the experiments share
# ---------------------------------------------------------------------------


def quantiles(values: Sequence[float], points: Iterable[float] = (0.05, 0.5, 0.95)) -> dict[str, float]:
    """Empirical quantiles with linear interpolation; empty-safe."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return {}
    out: dict[str, float] = {}
    for point in points:
        if len(ordered) == 1:
            out[f"p{int(point * 100)}"] = ordered[0]
            continue
        position = point * (len(ordered) - 1)
        low = int(position)
        high = min(low + 1, len(ordered) - 1)
        weight = position - low
        out[f"p{int(point * 100)}"] = ordered[low] * (1 - weight) + ordered[high] * weight
    return out


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def bootstrap_ci(
    values: Sequence[float],
    *,
    resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap of the mean. Returns (low, high)."""
    import random

    sample = [float(v) for v in values]
    if len(sample) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        draw = [sample[rng.randrange(len(sample))] for _ in range(len(sample))]
        means.append(sum(draw) / len(draw))
    means.sort()
    lo = int(alpha / 2 * (len(means) - 1))
    hi = int((1 - alpha / 2) * (len(means) - 1))
    return (means[lo], means[hi])

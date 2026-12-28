"""The runtime's unpadded milliseconds must not become padded ones.

``req.sh`` prints the logging stamp with ``%(msecs)d``: ``,72`` is 72 ms, not
720 ms.  The first E17 run used ``strptime('%f')``, which pads on the right and
made some send times later than their results; the parser is now explicit and
this test pins it.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "fogbus6"))
sys.path.insert(0, str(REPO / "experiments"))

from e17_resources import Request  # noqa: E402

MELB = UTC


def _expected(main: str, milliseconds: str) -> float:
    base = datetime.strptime(main, "%Y-%m-%d %H:%M:%S").replace(tzinfo=MELB)
    return base.timestamp() + int(milliseconds.zfill(3)) / 1000.0


def test_unpadded_milliseconds_are_not_padded_on_the_right():
    request = Request(
        workload="micro", exec_mode="distributed", app="x", port=1,
        first="2026-11-11 15:31:44,72",
        sent="2026-11-11 15:31:44,5",
        result="2026-11-11 15:31:44,805",
        ok=True,
    )
    assert request.epoch(request.first) == _expected("2026-11-11 15:31:44", "72")
    assert request.epoch(request.sent) == _expected("2026-11-11 15:31:44", "5")
    assert request.epoch(request.result) == _expected("2026-11-11 15:31:44", "805")


def test_result_follows_send_for_sub_millisecond_fields():
    request = Request(
        workload="micro", exec_mode="distributed", app="x", port=1,
        first="2026-11-11 15:31:44,0",
        sent="2026-11-11 15:31:44,72",
        result="2026-11-11 15:31:44,805",
        ok=True,
    )
    assert request.epoch(request.result) > request.epoch(request.sent) > request.epoch(request.first)

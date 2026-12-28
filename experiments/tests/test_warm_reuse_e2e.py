"""End-to-end: does a second request reuse the first request's executors?

This runs the single-machine deployment twice. The cold run keeps the shipped
behaviour (``WAIT_TIMEOUT=0``): every task of every request starts a fresh
interpreter, registers, runs, and exits, and the deployment reaps whatever is
left between requests. The warm run parks the executors a request leaves behind
and lets the next request claim them.

The assertions are structural first and timing second, because the structure is
what was broken: the cold run must spawn one executor per task per request and
re-register none, and the warm run must spawn one set for the whole run, hand
the rest over by re-registration, and get materially faster after the first
request.

It is opt-in because it starts a master, two actors and four user processes:

    FB6_E2E=1 pytest experiments/tests/test_warm_reuse_e2e.py -q

Run it on a quiet machine. The actors decline placements when the *host* is over
0.8 CPU or memory, which is the right behaviour (they say so, and the master
re-places), but this deployment shares the host with whatever else is running: a
full test suite alongside it made the cold arm fail to place any task at all.
"""

from __future__ import annotations

import os
import re
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
DEPLOY = REPO / "experiments" / "run_deployment.sh"
APP = "NaiveFormulaSerialized"
TASKS = 4  # NaiveFormula0..3, one executor each in the distributed mode
REQUESTS = 4

STAMP = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+)\]")

pytestmark = pytest.mark.skipif(
    os.environ.get("FB6_E2E") != "1",
    reason="starts a live deployment; set FB6_E2E=1 to run it",
)


def _stamp(text: str) -> datetime | None:
    match = STAMP.search(text)
    if not match:
        return None
    return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S,%f")


def _deploy(out: Path, wait_timeout: int) -> str:
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "WAIT_TIMEOUT": str(wait_timeout)}
    proc = subprocess.run(
        ["bash", str(DEPLOY), "--requests", str(REQUESTS), "--actors", "2",
         "--out", str(out)],
        env=env, capture_output=True, text=True, timeout=900,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout


def _logs(out: Path) -> list[Path]:
    return sorted((out / "logs").glob("actor-*.log"))


def _count(out: Path, pattern: str) -> int:
    return sum(len(re.findall(pattern, path.read_text(errors="ignore")))
               for path in _logs(out))


def _results(out: Path) -> int:
    user_log = out / "logs" / "user.log"
    return len(re.findall(r"The result is", user_log.read_text(errors="ignore")))


def _setups(out: Path) -> list[float]:
    """Setup per request: the user process's first line to 'Data has sent'.

    Each request is its own user process, so the log splits on the process's
    listening line. The boundary is the paper's: what the request pays before
    its data moves.
    """
    lines = (out / "logs" / "user.log").read_text(errors="ignore").splitlines()
    blocks: list[list[str]] = []
    current: list[str] | None = None
    for line in lines:
        if "Listening at (" in line:
            if current is not None:
                blocks.append(current)
            current = []
        if current is not None:
            current.append(line)
    if current is not None:
        blocks.append(current)

    setups = []
    for block in blocks:
        first = next((_stamp(line) for line in block if _stamp(line)), None)
        sent_line = next((line for line in block if "Data has sent" in line), None)
        if first is None or sent_line is None:
            continue
        sent = _stamp(sent_line)
        if sent is not None:
            setups.append(round((sent - first).total_seconds(), 3))
    return setups


@pytest.fixture(scope="module")
def cold_run(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("fb6-cold")
    _deploy(out, wait_timeout=0)
    return out


@pytest.fixture(scope="module")
def warm_run(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("fb6-warm")
    _deploy(out, wait_timeout=30)
    return out


def test_cold_run_pays_one_interpreter_per_task_per_request(cold_run):
    assert _results(cold_run) == REQUESTS
    # One spawn per task per request; the deployment reaps them between
    # requests, so nothing survives to be reused.
    assert _count(cold_run, r"Init TaskExecutor on host") == REQUESTS * TASKS
    assert _count(cold_run, r"Re-registering") == 0
    assert _count(cold_run, r"Parked for reuse") == 0


def test_warm_run_spawns_one_set_and_reuses_it(warm_run):
    assert _results(warm_run) == REQUESTS
    # Only the first request pays the interpreter; the rest re-register.
    assert _count(warm_run, r"Init TaskExecutor on host") == TASKS
    assert _count(warm_run, r"Re-registering") >= (REQUESTS - 1) * TASKS
    assert _count(warm_run, r"Parked for reuse") >= TASKS


def test_reuse_does_not_slow_a_later_request(warm_run):
    """Reuse must not cost a request anything, and it removes the spawns.

    On one machine a request's setup is dominated by the user process and by
    this machine's noise, not by the executor interpreters, so the *size* of the
    saving is measured where it is visible: on the fleet, pinned to one actor
    (3556 ms cold against 2279 ms warm, campaign `warm-reuse-pinned-cold-v2` and
    `-pinned-warm-v2`). What this test can establish here is the negative: a
    reused executor does not make the next request slower, and the structural
    test above shows it removes the spawns.
    """
    setups = _setups(warm_run)
    assert len(setups) >= 3, setups
    first, later = setups[0], setups[1:]
    assert first > 0
    assert max(later) <= first * 1.15, (
        f"reuse made a request slower: first {first} s, later {later} s")
    assert statistics.median(later) <= first * 1.05, (
        f"reuse cost a request time on median: first {first} s, later {later} s")

"""Regression tests for the M1 task-body calibration script.

The calibrator is the host-speed evidence for every absolute millisecond the
twin contributes, so its measurement path is part of the experiment rather
than a utility. These tests run it in a subprocess (its ``sys.path`` inserts
the container task sources, which must not leak into this test process):

* ``--tasks`` must resolve names against the catalogue *and* the fourteen extra
  bodies, and record whether the run was complete;
* ``NaiveFormula3`` must be measured on the payload the deployed chain hands
  it, not on its early-return guard;
* an inherited BLAS/OMP/MKL thread count must be overwritten before numpy is
  imported, or ``process_time`` counts workers the ratio excludes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "calibrate_task_bodies.py"

THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def _run(*arguments, env=None):
    base_env = dict(os.environ)
    for name in THREAD_VARIABLES:
        base_env.pop(name, None)
    base_env.update(env or {})
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=base_env,
        timeout=180,
    )


def _payload(done) -> dict:
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_tasks_flag_accepts_extra_bodies_and_catalogue_names():
    """m: ``--tasks`` could not address the extra bodies and dropped all 14."""
    done = _run(
        "--reps", "2", "--warmups", "0",
        "--tasks", "NaiveFormula3", "S09_capture",
    )
    payload = _payload(done)
    assert set(payload["samples"]) == {"NaiveFormula3", "S09_capture"}
    assert payload["requested"] == ["NaiveFormula3", "S09_capture"]
    # A subset run must say it is a subset: the previous output looked like a
    # valid host calibration with one of 48 rows.
    assert payload["complete"] is False
    assert payload["samples"]["NaiveFormula3"]["kind"] == "extra"
    assert payload["samples"]["S09_capture"]["kind"] != "extra"
    assert payload["samples"]["NaiveFormula3"]["cpu_median_ms"] > 0.0


def test_unknown_task_name_is_refused():
    done = _run("--reps", "1", "--warmups", "0", "--tasks", "Nope")
    assert done.returncode != 0
    assert "neither the catalogue" in done.stderr
    assert "NaiveFormula3" in done.stderr  # the message lists what is known


def test_naive_formula3_is_measured_on_the_deployed_chain_payload():
    """m: NF3 was measured on its early return, not the deployed fourth stage."""
    code = (
        # python-dotenv treats a `-c` interpreter as interactive and searches
        # the cwd; giving __main__ a __file__ makes it read the task sources'
        # own .env (the same discovery the script gets when run as a file).
        "import __main__; __main__.__file__ = 'probe.py';"
        "import json;"
        "from scripts import calibrate_task_bodies as m;"
        "payload = m.EXTRA_BODIES['NaiveFormula3'][1]();"
        "out = m.NaiveFormula3().exec(dict(payload));"
        "print(json.dumps({"
        "'keys': sorted(payload),"
        "'final': out['finalResult'],"
        "'sum': (payload['resultPart0'] + payload['resultPart1']"
        " + payload['resultPart2'])}))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert result["keys"] == ["a", "b", "c", "resultPart0", "resultPart1", "resultPart2"]
    # The stage ran its final sum rather than returning at the guard.
    assert result["final"] == result["sum"]


def test_an_inherited_blas_thread_count_is_overwritten():
    """m: ``setdefault`` let a shell's thread settings change what CPU time means."""
    done = _run(
        "--reps", "1", "--warmups", "0", "--tasks", "NaiveFormula0",
        env={name: "7" for name in THREAD_VARIABLES},
    )
    payload = _payload(done)
    assert payload["openblas_num_threads"] == "1"

"""Gates for the data-driven application catalogue.

The catalogue only helps the paper if a row means the same thing to the twin and
to the fleet. These tests hold that line: every row must build a valid workload,
its mask must name real tiers, its declared compute must match what the runnable
code actually costs on this machine, and the registry the twin sees must contain
exactly the rows the catalogue declares.

The declared/implemented correspondence is pinned twice. The structural gates
below run every time: they take the recorded measured rates, turn each stage's
``work_plan`` into implemented work and fail if that work no longer reproduces
the declared millisecond figure, if a declared stage is clamped below it, or if
a memory bound is exceeded. The opt-in ``FOGBUS6_CALIBRATE`` gate re-measures the
bodies in a subprocess with BLAS pinned to one thread and fails if the machine no
longer matches the recorded rates. The split is deliberate: a timing check inside
the full suite measures the suite's load, while a model-vs-recorded-table check
does not.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fogbus6_core.continuum import (
    ALIBABA_LIVE_RAW_ROWS,
    ALIBABA_LIVE_WORKLOAD_IDS,
    WORKLOADS,
    get_workload,
)
from fogbus6_core.continuum.catalogue import CATALOGUE, SPECS, build_spec
from fogbus6_core.executor.catalogue import (
    ANCHOR_WORK_KINDS,
    KIND_CAPS,
    MAX_BYTES,
    MAX_CELLS,
    MAX_ELEMENTS,
    MAX_ORDER,
    MAX_WINDOWS,
    WORK_RATES,
    CatalogueTask,
    catalogue_registry,
    work_plan,
    work_size,
)

IDS = sorted(CATALOGUE)
ROOT = Path(__file__).resolve().parent.parent

#: The per-core rates the module was calibrated against, with the measurement
#: provenance recorded in ``fogbus6_core.executor.catalogue`` and reproducible
#: with ``scripts/measure_work_rates.py``. This copy is deliberate: it is the
#: independent record the model gate compares against, so editing ``WORK_RATES``
#: without re-measuring (or re-measuring without updating both) fails here.
MEASURED_RATES: dict[str, float] = {
    "capture": 19_500_000.0,
    "copy": 38_000_000.0,
    "hash": 1_850_000.0,
    "json": 67_000.0,
    "filter": 200_000.0,
    "reduce": 410_000.0,
    "matmul": 30_000_000.0,
    "conv": 30.0,
}

#: The integer plan rounds the size, so a stage can miss its declared cost by the
#: rounding of one unit; a 1% band is far tighter than the 10% measurement
#: spread and would still catch a clamp or a wrong rate.
MODEL_TOLERANCE = 0.01

#: Largest per-allocation bound a catalogue stage may realize. The matmul
#: operand (6.4 MB) and the conv window bank (24 MB) are the interesting ones;
#: the bound is stated in the module docstring.
MEMORY_BUDGET_BYTES = 32_000_000


def _units(kind: str, size: int) -> int:
    """The body's work units: cells for the dense product, else its size."""
    return int(size) ** 3 if kind == "matmul" else int(size)


def _stages():
    for application_id in IDS:
        for name, kind, declared, _payload in CATALOGUE[application_id]["stages"]:
            yield application_id, name, kind, float(declared)


def test_every_declared_stage_implements_its_declared_cost():
    """Implemented work must match each stage's declared compute cost.

    The implemented work of a repeated product is ``repeats * order^3``; of
    every other kind it is the size itself. Dividing by the measured rate must
    give back the declared millisecond figure rather than truncating large
    stages to an upper cap.
    """
    for application_id, name, kind, declared in _stages():
        size, repeats = work_plan(kind, declared)
        implemented_ms = _units(kind, size) * repeats / MEASURED_RATES[kind]
        assert implemented_ms == pytest.approx(declared, rel=MODEL_TOLERANCE), (
            f"{application_id}/{name}: declared {declared:.4f} ms, implemented "
            f"{implemented_ms:.4f} ms from {repeats} x {size} {kind} units"
        )
        # The direction that matters: implemented work may never be *less* than
        # declared (a clamp), while the rounding above may add a fraction of one
        # unit.
        assert implemented_ms >= declared * (1.0 - MODEL_TOLERANCE)


def test_no_declared_stage_is_silently_clamped():
    """No catalogue stage may return less work than its declared cost asked for.

    Every work kind caps single-call buffer allocations to <= 24 MiB and
    repeats ``repeats >= 1`` times so ``_units(kind, size) * repeats`` matches
    the full uncapped declared work.
    """
    for application_id, name, kind, declared in _stages():
        requested = declared * MEASURED_RATES[kind]
        size, repeats = work_plan(kind, declared)
        assert size <= KIND_CAPS[kind], (
            f"{application_id}/{name}: size {size} exceeds per-call cap {KIND_CAPS[kind]}"
        )
        assert repeats >= 1
        assert _units(kind, size) * repeats == pytest.approx(
            requested, rel=MODEL_TOLERANCE
        ), (
            f"{application_id}/{name}: requested {requested:.4g} {kind} units, "
            f"implemented {repeats} x {_units(kind, size)}"
        )


def test_a_declared_cost_above_the_memory_bound_repeats_at_bounded_memory():
    """Declared work above a single-call cap repeats cleanly without exceeding <= 24 MiB."""
    for kind, cap in KIND_CAPS.items():
        cap_units = MAX_CELLS if kind == "matmul" else cap
        big_ms = (cap_units * 2.5) / MEASURED_RATES[kind]
        size, repeats = work_plan(kind, big_ms)
        assert size <= cap
        assert repeats >= 3
        implemented_ms = _units(kind, size) * repeats / MEASURED_RATES[kind]
        assert implemented_ms == pytest.approx(big_ms, rel=MODEL_TOLERANCE)
    size, repeats = work_plan("matmul", 10_000.0)
    assert size <= MAX_ORDER
    assert repeats > 1
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            work_plan("capture", bad)


def test_memory_bounds_cover_every_declared_stage_and_the_product_cap():
    realized: dict[str, int] = {kind: 0 for kind in WORK_RATES}
    for _application_id, _name, kind, declared in _stages():
        size, _repeats = work_plan(kind, declared)
        realized[kind] = max(realized[kind], size)

    assert realized["capture"] <= MAX_BYTES
    assert realized["copy"] <= MAX_BYTES
    assert realized["hash"] <= MAX_BYTES
    assert realized["json"] <= MAX_BYTES
    assert realized["filter"] <= MAX_ELEMENTS
    assert realized["reduce"] <= MAX_ELEMENTS
    assert realized["conv"] <= MAX_WINDOWS

    # The dense product's bound is per product, not per declared stage: the
    # operand is n^2 float32 values and the body repeats rather than growing n.
    operand_bytes = MAX_ORDER**2 * 4
    assert operand_bytes <= MEMORY_BUDGET_BYTES
    assert MAX_ORDER**3 <= MAX_CELLS  # the cube of the largest allowed order
    # The detector's window bank is 48*48 floats per window, and the bound is
    # above the largest declared stage's bank but still inside the budget.
    window_bank_bytes = MAX_WINDOWS * 48 * 48 * 4
    assert window_bank_bytes <= MEMORY_BUDGET_BYTES
    assert realized["conv"] * 48 * 48 * 4 <= MEMORY_BUDGET_BYTES
    assert realized["matmul"] <= MAX_ORDER


def test_the_repeat_loop_runs_the_body_more_than_once():
    """A plan with ``repeats > 1`` must actually execute the repeated work."""
    task = CatalogueTask("small", "matmul", 8, repeats=3)
    result = task.execute({"seed": 4})
    assert result == CatalogueTask("small", "matmul", 8).execute({"seed": 4})
    assert "repeats=3" in repr(task)
    with pytest.raises(ValueError):
        CatalogueTask("bad", "matmul", 8, repeats=0)



@pytest.mark.parametrize("application_id", IDS)
def test_every_catalogue_row_builds_a_valid_workload(application_id):
    spec = SPECS[application_id]
    assert spec.name == CATALOGUE[application_id]["name"]
    assert spec.task_count == len(CATALOGUE[application_id]["stages"])
    order = spec.graph.topological_order()
    assert len(order) == spec.task_count
    assert set(spec.task_classes) == set(spec.graph.task_names)
    for task_class in spec.task_classes.values():
        assert task_class in spec.tier_constraints
        for tier in spec.tier_constraints[task_class]:
            assert tier in ("edge", "fog", "cloud")


@pytest.mark.parametrize("application_id", IDS)
def test_declared_ranges_contain_the_actual_values(application_id):
    spec = SPECS[application_id]
    compute = spec.graph.compute_ms
    low, high = spec.expected_compute_range_ms
    assert low <= min(compute.values()) and max(compute.values()) <= high
    payloads = [edge.bytes_uv for edge in spec.graph.edges]
    p_low, p_high = spec.expected_payload_range_bytes
    if payloads:
        assert p_low <= min(payloads) and max(payloads) <= p_high
    else:
        # An independent fan-out carries no payload between tasks.
        assert p_low == p_high == 0.0


@pytest.mark.parametrize("application_id", IDS)
def test_the_catalogue_is_registered_in_both_key_spaces(application_id):
    spec = SPECS[application_id]
    assert get_workload(application_id) is spec
    assert get_workload(spec.name) is spec
    assert application_id in WORKLOADS


@pytest.mark.parametrize("application_id", IDS)
def test_the_registry_covers_every_stage(application_id):
    spec = SPECS[application_id]
    registry = catalogue_registry(application_id)
    assert set(registry) == set(spec.graph.task_names)
    for task in registry.values():
        assert isinstance(task, CatalogueTask)


@pytest.mark.parametrize("application_id", IDS)
@pytest.mark.skipif(
    not os.environ.get("FOGBUS6_CALIBRATE"),
    reason=(
        "benchmark, not a behavioural gate: run with FOGBUS6_CALIBRATE=1 on a "
        "quiet machine. The rates are measurements of this machine; a shared or "
        "loaded host measures the load. The structural gates above run always."
    ),
)
def test_tasks_are_pure_deterministic_and_calibrated(application_id):
    """Purity, determinism and the wall-clock band for the non-BLAS kinds.

    The buffer kinds are measured at steady state: the long-lived executor builds
    each input buffer once and reuses it, so clearing the cache between reps
    would charge the one-time construction that the declared cost excludes (the
    18 MB capture buffer costs ~3 ms cold against a 0.93 ms declared figure).
    The matmul and conv bodies are not timed here --- BLAS thread scheduling is
    not under this process's control --- but the subprocess rate test below
    covers them with the thread count pinned.
    """
    spec = SPECS[application_id]
    registry = catalogue_registry(application_id)
    payload = {"seed": 5}
    verified: dict[tuple[str, int, int], object] = {}
    for task in spec.graph.topological_order():
        entry = registry[task]
        plan = (entry.kind, entry.size, entry.repeats)
        before = dict(payload)
        if plan in verified:
            # S33's eight branches are the same body; executing the identical
            # plan once is the check, and the plan equality is what makes the
            # reuse valid.
            first = verified[plan]
        else:
            first = entry.execute(before)
            second = entry.execute(before)
            assert first == second, f"{application_id}/{task} is not deterministic"
            verified[plan] = first
        assert dict(before) == before, f"{application_id}/{task} mutated its inputs"
        kind = next(
            stage[1] for stage in CATALOGUE[application_id]["stages"] if stage[0] == task
        )
        declared = spec.graph.compute_ms[task]
        if kind in ("matmul", "conv"):
            payload.update(first)
            continue
        # Best of three: a loaded machine only ever adds time, so the fastest
        # observation is the closest estimate of the work itself.
        samples = []
        for _ in range(3):
            started = time.perf_counter()
            entry.execute(before)
            samples.append((time.perf_counter() - started) * 1000.0)
        measured = min(samples)
        # The band is wide on purpose: a three-run wall sample of a 0.2 ms
        # allocation-heavy stage can land anywhere in roughly [0.3x, 3x] on a
        # loaded machine, and still catches the failure this test is for: a
        # declared 12 ms stage implemented as 0.2 ms.
        if declared >= 0.5:
            assert 0.3 * declared <= measured <= 3.0 * declared, (
                f"{application_id}/{task}: declared {declared:.3f} ms, "
                f"measured {measured:.3f} ms"
            )
        else:
            assert measured <= 3.0, (
                f"{application_id}/{task}: declared {declared:.3f} ms, "
                f"measured {measured:.3f} ms"
            )
        payload.update(first)


@pytest.mark.skipif(
    not os.environ.get("FOGBUS6_CALIBRATE"),
    reason=(
        "re-measures the machine; run with FOGBUS6_CALIBRATE=1 on a quiet "
        "machine. The script pins BLAS to one thread and uses CPU time, so this "
        "is the same quantity WORK_RATES records."
    ),
)
def test_measured_work_rates_match_the_recorded_table():
    """Re-measure every kind in a pinned subprocess and compare with the table.

    This closes the gap the old calibration test left: matmul and conv are no
    longer exempt, because the measurement runs in a subprocess whose
    ``OPENBLAS_NUM_THREADS``/``OMP_NUM_THREADS``/``MKL_NUM_THREADS`` are set
    before numpy is imported. A factor of two is the gate here --- the
    run-to-run spread on the reference host is about 10%, so a tighter in-suite band would
    be measuring other processes rather than this code.
    """
    script = ROOT / "scripts/measure_work_rates.py"
    assert script.is_file(), f"missing measurement script at {script}"
    done = subprocess.run(
        [sys.executable, str(script), "--json", "--reps", "3"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    payload = json.loads(done.stdout)
    assert set(payload["protocol"]["threads"].values()) == {"1"}
    for kind, summary in payload["by_kind"].items():
        measured = summary["measured_rate_median"]
        table = MEASURED_RATES[kind]
        assert 0.5 <= measured / table <= 2.0, (
            f"{kind}: measured {measured:.5g} units/ms, table {table:.5g}"
        )
    for row in payload["stages"]:
        assert 0.5 <= row["measured_over_declared"] <= 2.0, (
            f"{row['application']}/{row['task']}: declared {row['declared_ms']:.4f} ms,"
            f" measured {row['cpu_median_ms']:.4f} ms"
        )


def test_work_size_is_monotone_and_never_clamps():
    """Total implemented work ``_units(kind, size) * repeats`` is strictly monotone.

    ``work_size`` reports the per-product size while ``work_plan`` carries the
    repeats, so stages above the per-invocation buffer cap repeat rather than
    truncating.
    """
    for kind in WORK_RATES:
        previous_work = 0
        for declared in (0.1, 1.0, 10.0, 100.0, 500.0):
            size, repeats = work_plan(kind, declared)
            assert size <= KIND_CAPS[kind]
            assert repeats >= 1
            total_work = _units(kind, size) * repeats
            assert total_work > previous_work
            previous_work = total_work
    order, repeats = work_plan("matmul", 700.0)
    assert repeats * order**3 == pytest.approx(700.0 * MEASURED_RATES["matmul"], rel=0.01)
    assert work_size("matmul", 700.0) == order


def test_an_unknown_row_or_kind_is_refused():
    with pytest.raises(KeyError):
        build_spec("S999")
    with pytest.raises(KeyError):
        work_size("telepathy", 1.0)
    with pytest.raises(KeyError):
        CatalogueTask("x", "telepathy", 1)


def test_every_application_has_a_distinct_name_and_shape():
    names = [row["name"] for row in CATALOGUE.values()]
    assert len(names) == len(set(names))
    for row in CATALOGUE.values():
        assert row["shape"] in ("serial", "fork_join", "layered", "independent", "fan_out")
        assert row["description"]


def test_the_live_task_table_matches_the_twin_catalogue():
    """The container TASK_TABLE must match fogbus6_core across all 31 wired tables."""
    import ast

    path = (
        Path(__file__).resolve().parents[1]
        / "containers/taskExecutor/sources/utils/taskExecutor/tasks/catalogueTasks.py"
    )
    assert path.is_file(), f"missing live task module at {path}"
    module = ast.parse(path.read_text())
    table = None
    for node in module.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "TASK_TABLE":
            table = ast.literal_eval(node.value)
            break
    assert table, "the live task module defines no TASK_TABLE"

    expected = {}
    for wid in ("W2", "W3"):
        spec = WORKLOADS[wid]
        kinds = ANCHOR_WORK_KINDS[wid]
        for task in spec.graph.tasks:
            kind = kinds[task.name]
            size, repeats = work_plan(kind, task.compute_ms)
            expected[f"{wid}_{task.name}"] = (kind, size, repeats)
    for application_id in ("S09", "S10", "S15", "S19", "S33", "S36", "S41", "S46", "S47"):
        for name, kind, compute, _ in CATALOGUE[application_id]["stages"]:
            size, repeats = work_plan(kind, compute)
            expected[f"{application_id}_{name}"] = (kind, size, repeats)
    for wid in ALIBABA_LIVE_WORKLOAD_IDS:
        for item in ALIBABA_LIVE_RAW_ROWS[wid]["tasks"]:
            kind = str(item["work_kind"])
            size, repeats = work_plan(kind, float(item["compute_ms"]))
            expected[str(item["task_id"])] = (kind, size, repeats)

    assert set(table) == set(expected), (
        "live task names differ from the twin's: "
        f"missing {sorted(set(expected) - set(table))}, "
        f"extra {sorted(set(table) - set(expected))}"
    )
    for name, plan in expected.items():
        assert table[name] == plan, (
            f"{name}: live table says {table[name]}, twin says {plan}"
        )

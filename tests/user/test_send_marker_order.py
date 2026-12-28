"""The send marker must come before the send, not after it.

FogBus2's applications queue the request and then log ``Data has sent``. The log
line is therefore a *post-send* marker, and the interval the paper reports --- that
line to ``The result is`` --- inverts whenever the result comes back before the
logging thread is rescheduled: the result line is written first, the send line
second, and the measured interval is negative. On the real fleet this happened on
roughly one request in twelve, and it was not random: the affected requests were the
fast ones, so treating them as failures biases every median upward.

A negative interval is not a slow request and not a clock skew --- both timestamps
are written by one process on one host. It is a boundary on the wrong side of the
operation whose duration it claims to measure. These tests pin the ordering for
every application the fleet can run, because the defect is invisible until a fast
result races the marker and it will come back if someone copies the legacy
pattern into a new application.

The check is static (the order of the two calls in the source, read with ``ast``)
rather than a timed test: a timing assertion would be flaky, and what can regress is
the order, not the speed.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

USER_APPS = (
    Path(__file__).resolve().parents[2]
    / "containers" / "user" / "sources" / "utils" / "user" / "applications"
)

#: Every application the fleet submits, including the fused modes.
APPLICATIONS = (
    "naiveFormulaSerialized.py",
    "naiveFormulaParallelized.py",
    "fusedNaiveFormulaSerialized.py",
    "surveillanceCascade9.py",
    "catalogueApplications.py",
)


def _run_statements(path: Path) -> list[ast.stmt]:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_run":
            return list(node.body)
    raise AssertionError(f"{path.name} has no _run method")


def _statement_index(statements: list[ast.stmt], predicate) -> int | None:
    for index, statement in enumerate(statements):
        if predicate(statement):
            return index
    return None


def _is_queue_put(statement: ast.stmt) -> bool:
    """``self.dataToSubmit.put(...)``, the moment the request leaves the app."""
    for node in ast.walk(statement):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "put"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "dataToSubmit"
        ):
            return True
    return False


def _is_send_marker(statement: ast.stmt) -> bool:
    """The ``Data has sent`` log call, which defines the reported boundary."""
    for node in ast.walk(statement):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.startswith("Data has sent"):
                return True
    return False


@pytest.mark.parametrize("name", APPLICATIONS)
def test_send_marker_precedes_the_queue_put(name: str) -> None:
    statements = _run_statements(USER_APPS / name)
    marker = _statement_index(statements, _is_send_marker)
    put = _statement_index(statements, _is_queue_put)
    assert marker is not None, f"{name}: no 'Data has sent' marker in _run"
    assert put is not None, f"{name}: no dataToSubmit.put in _run"
    assert marker < put, (
        f"{name}: the send marker is emitted after the queue put, so a fast result "
        f"can be logged before the send it belongs to and the measured interval "
        f"inverts (see the module docstring)"
    )


@pytest.mark.parametrize("name", APPLICATIONS)
def test_the_timer_starts_no_later_than_the_marker(name: str) -> None:
    """The app's own responseTime must start at the marker, not at the put."""
    statements = _run_statements(USER_APPS / name)
    marker = _statement_index(statements, _is_send_marker)
    timer = _statement_index(
        statements,
        lambda statement: any(
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "lastDataSentTime"
                for target in node.targets
            )
            for node in ast.walk(statement)
        ),
    )
    assert timer is not None, f"{name}: no lastDataSentTime assignment in _run"
    assert marker is not None
    assert timer <= marker, (
        f"{name}: the response timer starts after the send marker, so the app's own "
        f"responseTime and the log interval measure different things"
    )

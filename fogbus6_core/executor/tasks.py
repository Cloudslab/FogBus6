"""Task registry: what each node of a ``TaskGraph`` actually computes.

The twin reasons about a :class:`~fogbus6_core.twin.TaskGraph` as demands in
milliseconds. It cannot say what a node *does*, and a speedup claim that
compares two execution paths must run the same computation through both, so
the execution plane needs a separate registry of task semantics. This module
is it.

Three things live here:

``NaiveFormula0..3``
    Faithful ports of the vendored FogBus2 task implementations that the
    deployed W1 workload runs (``containers/taskExecutor/sources/utils/
    taskExecutor/tasks/naiveFormula0.py`` .. ``naiveFormula3.py``). The ports
    are checked against the vendored sources themselves by
    ``tests/test_fogbus6_executor.py``, not only against a hand-written
    expectation, because "the fused path runs the same computation" is the
    load-bearing claim of the whole fast path.
``BusyTask``
    An honest, deliberately artificial CPU burn. Task size is the variable
    that decides whether placement is identifiable at all (Section 4.3: the
    placement range grows with the demand, the minimum detectable difference
    does not), so the experiments must be able to sweep it. A ``BusyTask``
    makes no claim about any real application: it exists so that a run whose
    *modelled* demand is 40 ms also really consumes 40 ms of CPU when the
    measurement is what matters.
``TaskRegistry``
    Name -> implementation, refusing unknown and duplicate names out loud.

Units: every ``*_ms`` quantity is milliseconds. Times reported by ``BusyTask``
are wall clock and always travel in a field whose name says ``measured``; the
model's costs never do.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "NAIVE_FORMULA_CHAIN",
    "BusyTask",
    "DuplicateTaskRegistrationError",
    "MalformedTaskInputError",
    "MissingTaskImplementationError",
    "NaiveFormula0",
    "NaiveFormula1",
    "NaiveFormula2",
    "NaiveFormula3",
    "TaskRegistry",
    "TaskRegistryError",
    "TaskRuntime",
    "UnknownTaskNameError",
]


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


class TaskRegistryError(ValueError):
    """Base class for every way a registry or a task implementation can fail.

    A ``ValueError`` so that a caller which only knows the registry is
    misconfigured can catch one type, and every concrete subclass names the
    offending key or task in its message.
    """


class UnknownTaskNameError(TaskRegistryError):
    """A task name was resolved that the registry does not implement."""


class MissingTaskImplementationError(TaskRegistryError):
    """A task graph names tasks the registry cannot run."""


class DuplicateTaskRegistrationError(TaskRegistryError):
    """A name was registered twice; overriding silently would be a bug."""


class MalformedTaskInputError(TaskRegistryError):
    """A task implementation was handed inputs it cannot consume."""


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class TaskRuntime(Protocol):
    """A runnable task: takes the payload, returns the keys it wrote.

    ``execute`` receives the accumulated request payload (everything the
    tasks placed before it in topological order produced, plus the caller's
    initial inputs) and returns a mapping that the executor merges into that
    payload. It must be a pure function of ``inputs``: no wall-clock value may
    leak into the returned mapping, and no state may be carried between calls,
    because both execution paths must produce identical terminal outputs and
    the comparison is only meaningful if a task's output is determined by its
    inputs.

    ``inputs`` must not be mutated. A runtime that wants the vendored FogBus2
    idiom of mutating ``inputData`` in place should copy it first; the
    executors pass the shared payload object to every task.
    """

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        """Run the task on ``inputs``; return the keys written, in any order."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _numeric(inputs: Mapping[str, Any], task: str, key: str) -> Any:
    """Read one required numeric input, naming the task and the key on error."""
    if key not in inputs:
        raise MalformedTaskInputError(
            f"{task}: input {key!r} is missing; got keys "
            f"{sorted(map(str, inputs))}"
        )
    value = inputs[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MalformedTaskInputError(
            f"{task}: input {key!r} must be numeric, got "
            f"{type(value).__name__} ({value!r})"
        )
    if not math.isfinite(float(value)):
        raise MalformedTaskInputError(
            f"{task}: input {key!r} must be finite, got {value!r}"
        )
    return value


def _triple(inputs: Mapping[str, Any], task: str) -> tuple[Any, Any, Any]:
    return (
        _numeric(inputs, task, "a"),
        _numeric(inputs, task, "b"),
        _numeric(inputs, task, "c"),
    )


def _bumped(outputs: dict[str, Any], a: Any, b: Any, c: Any) -> None:
    """Apply the vendored ``inputData['a'] += 1`` (and ``b``, ``c``)."""
    outputs["a"] = a + 1
    outputs["b"] = b + 1
    outputs["c"] = c + 1


# ---------------------------------------------------------------------------
# faithful ports of the vendored NaiveFormula chain
# ---------------------------------------------------------------------------
#
# Source of truth, read line by line when these ports were written:
#   containers/taskExecutor/sources/utils/taskExecutor/tasks/naiveFormula0.py
#   containers/taskExecutor/sources/utils/taskExecutor/tasks/naiveFormula1.py
#   containers/taskExecutor/sources/utils/taskExecutor/tasks/naiveFormula2.py
#   containers/taskExecutor/sources/utils/taskExecutor/tasks/naiveFormula3.py
#
# Two quirks of the vendored code are load-bearing and are preserved:
#
# * ``NaiveFormula2`` does *not* increment ``a``/``b``/``c`` while 0 and 1 do,
#   so the arithmetic of the chain depends on which task wrote the payload;
# * ``NaiveFormula3`` reads the three ``resultPart*`` keys and writes
#   ``finalResult`` as their sum.
#
# One deviation is deliberate and documented where it happens: the vendored
# ``NaiveFormula3`` caches the three parts on ``self``. A second call on the
# same instance would silently reuse the first call's values, so the cache can
# only ever be exercised *wrongly*; the deployed runtime spawns a fresh
# interpreter per task, so the cache is never exercised at all.


class NaiveFormula0:
    """``resultPart0 = a + b + c``; then ``a``, ``b``, ``c`` each ``+= 1``.

    Port of ``naiveFormula0.py`` (vendored ``NaiveFormula0``, ``taskID=108``).
    """

    name = "NaiveFormula0"

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        a, b, c = _triple(inputs, self.name)
        outputs = dict(inputs)
        outputs["resultPart0"] = a + b + c
        _bumped(outputs, a, b, c)
        return outputs

    def __repr__(self) -> str:
        return "NaiveFormula0()"


class NaiveFormula1:
    """``resultPart1 = a*a / (b*b + c*c)``; then ``a``, ``b``, ``c`` ``+= 1``.

    Port of ``naiveFormula1.py`` (vendored ``NaiveFormula1``, ``taskID=109``).
    The vendored code would raise ``ZeroDivisionError`` when ``b == c == 0``;
    the port raises :class:`MalformedTaskInputError` naming the values and the
    vendored behaviour instead, because a number-free ``ZeroDivisionError`` is
    not diagnosable from a run report.
    """

    name = "NaiveFormula1"

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        a, b, c = _triple(inputs, self.name)
        denominator = b * b + c * c
        if denominator == 0:
            raise MalformedTaskInputError(
                f"{self.name}: b*b + c*c == 0 (b={b!r}, c={c!r}); the "
                "vendored naiveFormula1.exec raises ZeroDivisionError here"
            )
        outputs = dict(inputs)
        outputs["resultPart1"] = a * a / denominator
        _bumped(outputs, a, b, c)
        return outputs

    def __repr__(self) -> str:
        return "NaiveFormula1()"


class NaiveFormula2:
    """``resultPart2 = 1/a + 2/b + 3/c``; **no** bump of ``a``, ``b``, ``c``.

    Port of ``naiveFormula2.py`` (vendored ``NaiveFormula2``, ``taskID=110``).
    The missing increment is the vendored code's, not an omission here.
    """

    name = "NaiveFormula2"

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        a, b, c = _triple(inputs, self.name)
        for key, value in (("a", a), ("b", b), ("c", c)):
            if value == 0:
                raise MalformedTaskInputError(
                    f"{self.name}: input {key!r} == 0, and the formula divides "
                    "by it; the vendored naiveFormula2.exec raises "
                    "ZeroDivisionError here"
                )
        outputs = dict(inputs)
        outputs["resultPart2"] = 1 / a + 2 / b + 3 / c
        return outputs

    def __repr__(self) -> str:
        return "NaiveFormula2()"


class NaiveFormula3:
    """``finalResult = resultPart0 + resultPart1 + resultPart2``.

    Port of ``naiveFormula3.py`` (vendored ``NaiveFormula3``, ``taskID=111``).
    The vendored implementation returns ``None`` (no result at all) when a
    ``resultPart*`` key is absent; that early return is the runtime saying "my
    dependencies have not arrived", which the DAG makes impossible. The port
    raises :class:`MalformedTaskInputError` naming the missing key rather than
    returning ``None``: a silent no-op would be a fallback, and the executor's
    contract is that a task either writes its outputs or fails loudly.

    The vendored instance attributes ``self.resultPart0..2`` are read only
    from ``inputs`` here; see the module comment for why porting the cache
    would be a bug rather than fidelity.
    """

    name = "NaiveFormula3"

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        parts: dict[str, float] = {}
        for key in ("resultPart0", "resultPart1", "resultPart2"):
            value = _numeric(inputs, self.name, key)
            parts[key] = value
        outputs = dict(inputs)
        outputs["resultPart0"] = parts["resultPart0"]
        outputs["resultPart1"] = parts["resultPart1"]
        outputs["resultPart2"] = parts["resultPart2"]
        outputs["finalResult"] = (
            parts["resultPart0"] + parts["resultPart1"] + parts["resultPart2"]
        )
        return outputs

    def __repr__(self) -> str:
        return "NaiveFormula3()"


#: The four task names of the deployed W1 micro-workload, in dependency order.
NAIVE_FORMULA_CHAIN: tuple[str, ...] = (
    "NaiveFormula0",
    "NaiveFormula1",
    "NaiveFormula2",
    "NaiveFormula3",
)


# ---------------------------------------------------------------------------
# artificial compute
# ---------------------------------------------------------------------------


class BusyTask:
    """Burn ``compute_ms`` milliseconds of CPU in a real busy loop.

    Deliberately artificial. Nothing here models an application: the point is
    that the *modelled* demand of a task (``Task.compute_ms``) and the CPU the
    task really consumes can be made to agree whenever a measurement needs
    them to, which is the only way to sweep task size and study when placement
    becomes identifiable (Section 4.3).

    ``execute`` spins on :func:`time.perf_counter` instead of sleeping, so the
    task occupies a core exactly as a compute-bound task would. The returned
    mapping contains only the *declared* demand, never the elapsed time, so the
    value-level outputs stay deterministic; the measurement is exposed
    separately as :attr:`last_elapsed_ms` and, for a whole run, as
    ``RunReport.measured_execute_ms``.

    Parameters:
        name: task name; informational only (the registry owns the mapping).
        compute_ms: CPU time to burn, in milliseconds; must be positive.
        payload_key: key the declared demand is written to, so the run's
            terminal outputs show that the task ran.
    """

    def __init__(
        self,
        compute_ms: float,
        *,
        name: str = "BusyTask",
        payload_key: str = "busyTask_ms",
    ) -> None:
        if not name:
            raise TaskRegistryError("BusyTask.name must be non-empty")
        if isinstance(compute_ms, bool) or not isinstance(
            compute_ms, (int, float)
        ):
            raise TaskRegistryError(
                "BusyTask.compute_ms must be numeric, got "
                f"{type(compute_ms).__name__}"
            )
        if not math.isfinite(float(compute_ms)) or float(compute_ms) <= 0.0:
            raise TaskRegistryError(
                f"BusyTask.compute_ms must be finite and positive, got "
                f"{compute_ms!r}"
            )
        if not payload_key:
            raise TaskRegistryError("BusyTask.payload_key must be non-empty")
        self.name = name
        self.compute_ms = float(compute_ms)
        self.payload_key = payload_key
        self.last_elapsed_ms: float | None = None
        self.last_steps: int | None = None
        self.invocations = 0

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        """Spin for :attr:`compute_ms` milliseconds, then report the demand."""
        budget_s = self.compute_ms / 1000.0
        started = time.perf_counter()
        deadline = started + budget_s
        accumulator = 0
        steps = 0
        while time.perf_counter() < deadline:
            # Genuine integer work; CPython cannot elide it.
            accumulator = (accumulator * 1103515245 + 12345) & 0x7FFFFFFF
            steps += 1
        self.last_elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.last_steps = steps
        self.invocations += 1
        # The payload carries the *declared* demand only. ``steps`` and
        # ``last_elapsed_ms`` are machine-speed dependent, so putting either in
        # the returned mapping would make two runs of the same DAG disagree for
        # reasons unrelated to the execution path.
        outputs = dict(inputs)
        outputs[self.payload_key] = self.compute_ms
        return outputs

    def __repr__(self) -> str:
        return f"BusyTask({self.name!r}, compute_ms={self.compute_ms!r})"


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


class TaskRegistry:
    """A closed name -> :class:`TaskRuntime` map.

    Closed on purpose: a task name the registry does not implement must fail
    at the edge of the run, with the name in the message, rather than fall
    back to a stub or to zero work. Ten lines of silent fallback is how a
    benchmark stops measuring what it claims to measure.
    """

    def __init__(
        self, runtimes: Mapping[str, TaskRuntime] | None = None
    ) -> None:
        self._runtimes: dict[str, TaskRuntime] = {}
        for name, runtime in (runtimes or {}).items():
            self.register(name, runtime)

    # -- construction -----------------------------------------------------

    @classmethod
    def naive_formula_chain(cls) -> TaskRegistry:
        """The registry for the vendored W1 workload (``NaiveFormula0..3``)."""
        return cls(
            {
                "NaiveFormula0": NaiveFormula0(),
                "NaiveFormula1": NaiveFormula1(),
                "NaiveFormula2": NaiveFormula2(),
                "NaiveFormula3": NaiveFormula3(),
            }
        )

    @classmethod
    def with_busy_tasks(
        cls, names: Iterable[str], compute_ms: float
    ) -> TaskRegistry:
        """One :class:`BusyTask` per name, all burning ``compute_ms``."""
        return cls({name: BusyTask(compute_ms, name=name) for name in names})

    # -- registration -----------------------------------------------------

    def register(self, name: str, runtime: TaskRuntime) -> None:
        """Bind ``name`` to ``runtime``; duplicate names raise."""
        if not isinstance(name, str) or not name:
            raise TaskRegistryError(
                f"task names must be non-empty strings, got {name!r}"
            )
        if name in self._runtimes:
            raise DuplicateTaskRegistrationError(
                f"task {name!r} is already registered; overriding it silently "
                "would hide a configuration error"
            )
        execute = getattr(runtime, "execute", None)
        if not callable(execute):
            raise TaskRegistryError(
                f"runtime for task {name!r} has no callable execute(); got "
                f"{type(runtime).__name__}"
            )
        self._runtimes[name] = runtime

    # -- lookup -----------------------------------------------------------

    def resolve(self, name: str) -> TaskRuntime:
        """Return the runtime for ``name``; unknown names raise, naming it."""
        try:
            return self._runtimes[name]
        except KeyError:
            raise UnknownTaskNameError(
                f"unknown task name {name!r}; the registry implements "
                f"{sorted(self._runtimes)}"
            ) from None

    def missing(self, names: Iterable[str]) -> tuple[str, ...]:
        """Which of ``names`` the registry cannot run, in the order given."""
        missing: list[str] = []
        for name in names:
            if name not in self._runtimes and name not in missing:
                missing.append(name)
        return tuple(missing)

    def require(self, names: Iterable[str]) -> None:
        """Raise :class:`MissingTaskImplementationError` if a name is absent."""
        ordered = tuple(names)
        missing = self.missing(ordered)
        if missing:
            raise MissingTaskImplementationError(
                f"no implementation registered for task(s) {list(missing)}; "
                f"the registry implements {sorted(self._runtimes)} and the "
                f"graph needs {list(ordered)}"
            )

    def names(self) -> tuple[str, ...]:
        """Registered task names in registration order."""
        return tuple(self._runtimes)

    def __contains__(self, name: object) -> bool:
        return name in self._runtimes

    def __len__(self) -> int:
        return len(self._runtimes)

    def __repr__(self) -> str:
        return f"TaskRegistry({sorted(self._runtimes)})"

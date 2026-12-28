"""Commit-time revalidation on the live dispatch path (``ValidAtDispatch``).

The paper's third admission question is whether the state a placement was
planned against is still current when the runtime commits. The check itself
lives in :func:`fogbus6_core.security.precommit.valid_at_dispatch`; this module is
the live side of it: it turns the actors the master has registered and the
placement the scheduler has just produced into the three contracts that
function takes, runs it, and reports the verdict with its own wall-clock cost.

Three rules hold here, and they are the reason the module exists:

* **The state is live, and it is the registration.** Nodes are built from the
  actors the master currently has registered (tier, cores, capacity), with the
  current timestamp. The snapshot is the collection's live registration set,
  not its backing map: a deregistered actor leaves its object key in that map,
  so reading the map certifies hosts the registry no longer has.
* **Only the hosts under decision are built.** ``valid_at_dispatch`` judges the
  placement, so the state is built for the placement's hosts. One unlabelled
  or spare actor elsewhere in the fleet must not decide this request.
* **No live security view means no verdict.** When no SIEM feed is configured,
  or the feed cannot answer, the gate returns ``deny_no_live_state`` rather
  than inventing a trusted view. A check that passes because it had nothing to
  check is the failure this project exists to prevent.
* **The costs are measured separately, not modelled.** ``check_ms`` is
  ``valid_at_dispatch``'s own wall-clock time; ``build_ms`` and ``feed_ms`` time
  the state assembly and the (possibly blocking) feed fetch. ``elapsed_ms``
  remains the gate's end-to-end time, so a report that quotes it as "the
  check" is quoting state assembly plus a network round trip, not the check.

The gate runs in one of three modes, read from ``PRECOMMIT_MODE``:

``off`` (default)
    No call, no cost, no log line.
``audit``
    Run the check and log the verdict and its cost, but never block dispatch.
    This is how the check is exercised before a SIEM feed is trusted.
``enforce``
    Run the check and refuse dispatch when it returns a ``deny_*`` verdict.

``PRECOMMIT_MODE`` is parsed strictly: an unset or empty value means ``off``,
and any other token that is not one of the three modes raises rather than
falling back to a mode the operator did not ask for.

A check that cannot run is never reported as an allow. :func:`not_checked`
returns a ``PrecommitDecision`` with ``allowed=False`` and
``verdict="not_checked"``; the dispatcher refuses it in ``enforce`` mode and
logs it as "not checked" in ``audit`` mode. ``None`` now means only "the mode
is off".
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from time import perf_counter

from fogbus6_core.contracts import (
    Action,
    ContinuumState,
    NodeState,
    Placement,
    RoutingMode,
    SecurityState,
    SecurityVerdict,
)
from fogbus6_core.security.precommit import (
    DEFAULT_QUARANTINE_THRESHOLD,
    DEFAULT_RISK_LIMIT,
    valid_at_dispatch,
)

logger = logging.getLogger(__name__)

#: Environment variable selecting the gate's mode.
PRECOMMIT_MODE_ENV = "PRECOMMIT_MODE"

MODE_OFF = "off"
MODE_AUDIT = "audit"
MODE_ENFORCE = "enforce"
MODES = (MODE_OFF, MODE_AUDIT, MODE_ENFORCE)

#: Delivered wall-clock capacity per 1000 ms accounting window, by tier.
#:
#: Every number is the deployment's own ``cpu.max`` reading, not a modelling
#: choice (paper main.tex: "cpu.max readings were 50000/100000 for edge,
#: 100000/100000 for fog and max for cloud"):
#:
#: ``edge``  500 ms --- 50% of one core (50000/100000), the half-core budget
#:           the boards were measured at.
#: ``fog``   1000 ms --- one full core-period per window (100000/100000 on a
#:           two-vCPU host), the quota the paper's fleet records for fog. It is
#:           1000, not 2000: the cgroup reading is one core's worth of time per
#:           1000 ms regardless of how many vCPUs the host advertises, so
#:           counting "two cores" here would double the measured budget.
#: ``cloud`` 4000 ms --- the four-vCPU machine ceiling (``cpu.max = max``,
#:           uncapped), i.e. what the host can actually deliver.
#:
#: A tier missing from this table is a deployment error: the gate refuses
#: rather than guessing a capacity.
CAPACITY_MS_BY_TIER: dict[str, float] = {
    "edge": 500.0,
    "fog": 1000.0,
    "cloud": 4000.0,
}

#: The check's own verdict when there is no live security view to judge.
VERDICT_NO_LIVE_STATE = "deny_no_live_state"

#: The verdict of a check that could not run at all. It is not a denial ---
#: the gate never saw the placement --- but it must never be read as an allow.
VERDICT_NOT_CHECKED = "not_checked"


class LivePrecommitError(RuntimeError):
    """The live state cannot be built well enough to run the check."""


@dataclass(frozen=True)
class PrecommitDecision:
    """One commit-time verdict and what it cost.

    Timing is reported in three separate fields because the live numbers are
    not the check: ``check_ms`` is ``valid_at_dispatch`` itself (the quantity the
    E5 synthetic measurement reports), while ``build_ms`` and ``feed_ms`` are
    the state assembly and the security-feed round trip that wrap it.
    ``elapsed_ms`` is the gate end-to-end sum, kept so nothing that quoted it
    silently changes meaning.
    """

    allowed: bool
    verdict: str
    reasons: tuple[str, ...]
    elapsed_ms: float
    state_available: bool
    #: False when the check could not run (bad mode, unbuildable state, missing
    #: fogbus6_core, import error). ``allowed`` is False too, so no consumer
    #: can read this as a pass by accident.
    checked: bool = True
    check_ms: float = 0.0
    build_ms: float = 0.0
    feed_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "allowed": self.allowed,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
            "elapsed_ms": self.elapsed_ms,
            "state_available": self.state_available,
            "checked": self.checked,
            "check_ms": self.check_ms,
            "build_ms": self.build_ms,
            "feed_ms": self.feed_ms,
        }


def not_checked(reason: str) -> PrecommitDecision:
    """The explicit "this check did not run" result.

    It is a value, not ``None``. ``None`` used to cover both "the mode is off"
    and "the state could not be built", and the dispatch path read both as
    "allowed", which made enforce mode fail open exactly when the gate could
    not do its job.
    """
    return PrecommitDecision(
        allowed=False,
        verdict=VERDICT_NOT_CHECKED,
        reasons=(str(reason),),
        elapsed_ms=0.0,
        state_available=False,
        checked=False,
    )


def mode_from_env(default: str = MODE_OFF) -> str:
    """Read ``PRECOMMIT_MODE`` strictly, falling back to ``default``.

    An unset or empty value resolves to ``default`` (``off`` unless a caller
    says otherwise). Every other value must name a mode exactly: an unknown
    token is a configuration error and is raised rather than silently treated
    as ``off``, because a campaign that believes it is enforcing must not run
    in audit (let alone off) because of a typo.
    """
    raw = os.environ.get(PRECOMMIT_MODE_ENV)
    if raw is None or not str(raw).strip():
        mode = str(default).strip().lower()
    else:
        mode = str(raw).strip().lower()
    if mode not in MODES:
        raise LivePrecommitError(
            "{} must be one of {}, got {!r}".format(
                PRECOMMIT_MODE_ENV, MODES, mode))
    return mode


def _actor_snapshot(actors) -> list:
    """The live actor objects, from a mapping, a collection or a sequence.

    ``registeredManager.actors`` is a custom collection whose ``dict`` backing
    map keeps an actor-object key that ``_delitem`` never removes, so
    ``dict.values()`` still yields actors that have deregistered. The live
    registration set is ``allItems`` and the collection exposes it through
    ``copyAll``; use it when present. The backing map is a last resort for
    duck-typed stand-ins only.
    """
    if isinstance(actors, Mapping):
        return list(actors.values())
    copy_all = getattr(actors, "copyAll", None)
    if callable(copy_all):
        return list(copy_all())
    backing = getattr(actors, "dict", None)
    if isinstance(backing, Mapping):
        return list(backing.values())
    return list(actors)


def live_registrations(actors) -> dict[str, object]:
    """The hosts currently registered, keyed by host ID, in registration order.

    The value for a host is the actor object the collection currently maps to
    that host ID when that mapping exists (the current registration), so a
    reconnect reports its new tier/cores/capacity rather than the previous
    registration's. A host with no live registration is absent, which is what
    lets the placement guard produce ``deny_no_actor`` instead of certifying a
    departed host.
    """
    current: dict[str, object] = {}
    for actor in _actor_snapshot(actors):
        host_id = str(getattr(actor, "hostID", "") or "")
        if not host_id:
            raise LivePrecommitError("an actor has no hostID")
        current[host_id] = actor
    backing = getattr(actors, "dict", None)
    if not isinstance(actors, Mapping) and isinstance(backing, Mapping):
        # Keyed by the current registration: the backing map's host-ID key is
        # written on registration and deleted on deregistration, so a live
        # host's entry there is the newest registration of that host.
        for host_id in list(current):
            registered = backing.get(host_id)
            if registered is not None:
                current[host_id] = registered
    return current


def _cpu_cores(actor, host_id: str) -> int:
    """The actor's CPU core count, from the resources it registered.

    ``utils.types.hostProfiles.cpu.CPU`` exposes ``cores``; ``total`` never
    existed on the live class. The historical alias is still honoured for
    registrations serialised by older agents, but neither a missing value nor
    a zero is turned into a plausible 1: a host that cannot state its cores
    cannot be certified.
    """
    resources = getattr(actor, "actorResources", None)
    cpu = getattr(resources, "cpu", None) if resources is not None else None
    if cpu is None:
        raise LivePrecommitError(
            "actor {!r} registered no CPU resources; the gate cannot certify "
            "its core count".format(host_id))
    raw = getattr(cpu, "cores", None)
    if raw is None:
        raw = getattr(cpu, "total", None)
    try:
        cores = int(raw)
    except (TypeError, ValueError):
        cores = 0
    if cores <= 0:
        raise LivePrecommitError(
            "actor {!r} reported no CPU core count ({!r})".format(host_id, raw))
    return cores


def nodes_from_actors(
        actors,
        host_ids: Iterable[str] | None = None) -> tuple[NodeState, ...]:
    """Build continuum nodes from the actors currently registered.

    ``tier`` is what the actor reported at registration (``utils`` stores it on
    the actor). An actor without a tier cannot be placed in a capacity table,
    so it raises: certifying an unlabelled host would mean choosing its
    capacity on its behalf.

    ``host_ids`` scopes the build to the hosts a placement is about. Without
    it every registered host is built, which is the right default for a
    diagnostic but not for dispatch: an unlabelled spectator actor must not
    decide someone else's request.
    """
    wanted = None if host_ids is None else {str(host) for host in host_ids}
    current = live_registrations(actors)
    selected = [
        (host_id, actor) for host_id, actor in current.items()
        if wanted is None or host_id in wanted
    ]
    nodes: list[NodeState] = []
    for host_id, actor in selected:
        tier = str(getattr(actor, "tier", "") or "").strip().lower()
        if tier not in CAPACITY_MS_BY_TIER:
            raise LivePrecommitError(
                "actor {!r} has no recognised tier ({!r}); the gate cannot "
                "assign it a capacity".format(host_id, tier))
        nodes.append(
            NodeState(
                host_id=host_id,
                tier=tier,
                cpu_cores=_cpu_cores(actor, host_id),
                # The service rate is the twin's declaration, not a live
                # measurement; 1.0 keeps the load term in wall-clock units,
                # which is what the capacity table above is quoted in.
                service_rate=1.0,
                capacity_ms=CAPACITY_MS_BY_TIER[tier],
            )
        )
    if wanted is not None and not nodes:
        raise LivePrecommitError(
            "none of the hosts under decision are registered: {}".format(
                sorted(wanted)))
    if not nodes:
        raise LivePrecommitError("no actors are registered")
    return tuple(nodes)


class LivePrecommitGate:
    """Run ``valid_at_dispatch`` against the live state for one placement.

    Args:
        feed: callable returning the current :class:`SecurityState`, or
            ``None`` when it cannot be read. ``None`` (no callable at all) is
            the no-feed configuration and yields the fail-closed verdict.
        mode: one of ``MODES``.
        risk_limit: ``epsilon_sec`` for the check.
        quarantine_threshold: risk at which a host is quarantined.
    """

    def __init__(
            self,
            feed: Callable[[], SecurityState | None] | None = None,
            mode: str = MODE_OFF,
            risk_limit: float = DEFAULT_RISK_LIMIT,
            quarantine_threshold: float = DEFAULT_QUARANTINE_THRESHOLD) -> None:
        if mode not in MODES:
            raise LivePrecommitError(
                "mode must be one of {}, got {!r}".format(MODES, mode))
        if feed is None:
            # A configured feed URI is part of the deployment, so it is read
            # here rather than passed by every caller.
            from .feeds import feed_from_env

            feed = feed_from_env()
        self._feed = feed
        self.mode = mode
        self._risk_limit = risk_limit
        self._quarantine_threshold = quarantine_threshold
        self._generation = 0

    @property
    def enabled(self) -> bool:
        return self.mode != MODE_OFF

    def check(
            self,
            assignments: Mapping[str, str],
            actors,
            *,
            mode: str = RoutingMode.TWIN_SHIELDED_DRL) -> PrecommitDecision:
        """Build the contracts for the placement's hosts and run the check.

        Only the hosts this placement names are built: the check judges this
        request, so an unrelated unlabelled or spare actor does not get to
        decide it. A host that is no longer registered yields the explicit
        ``deny_no_actor`` verdict rather than a state that certifies it.
        """
        if not assignments:
            raise LivePrecommitError("the placement is empty")
        started = perf_counter()
        hosts = sorted({str(host) for host in assignments.values()})
        current = live_registrations(actors)
        missing = [host for host in hosts if host not in current]

        nodes: tuple[NodeState, ...] = ()
        if not missing:
            nodes = nodes_from_actors(actors, host_ids=hosts)
        build_ms = (perf_counter() - started) * 1000.0
        if missing:
            # The target left the registry between scheduling and commit. That
            # is a refusal, and one the gate can state without a security view.
            return PrecommitDecision(
                allowed=False,
                verdict=SecurityVerdict.DENY_NO_ACTOR,
                reasons=(
                    "the placement names hosts that are no longer registered: "
                    "{}".format(missing),
                ),
                elapsed_ms=(perf_counter() - started) * 1000.0,
                state_available=False,
                build_ms=build_ms,
            )
        self._generation += 1
        state = ContinuumState(
            generation=self._generation - 1,
            timestamp_ms=time.time() * 1000.0,
            nodes=nodes,
            provenance="live",
        )
        action = Action(
            mode=mode,
            placement=Placement(assignment=dict(assignments)),
        )

        security: SecurityState | None = None
        feed_ms = 0.0
        if self._feed is not None:
            feed_started = perf_counter()
            security = self._feed()
            feed_ms = (perf_counter() - feed_started) * 1000.0
        if security is None:
            return PrecommitDecision(
                allowed=False,
                verdict=VERDICT_NO_LIVE_STATE,
                reasons=("no live security state: the feed is absent or did "
                         "not answer",),
                elapsed_ms=(perf_counter() - started) * 1000.0,
                state_available=False,
                build_ms=build_ms,
                feed_ms=feed_ms,
            )
        check_started = perf_counter()
        outcome = valid_at_dispatch(
            action,
            state,
            security,
            risk_limit=self._risk_limit,
            quarantine_threshold=self._quarantine_threshold,
        )
        check_ms = (perf_counter() - check_started) * 1000.0
        return PrecommitDecision(
            allowed=bool(outcome.allowed),
            verdict=str(outcome.verdict),
            reasons=tuple(outcome.reasons),
            elapsed_ms=(perf_counter() - started) * 1000.0,
            state_available=True,
            check_ms=check_ms,
            build_ms=build_ms,
            feed_ms=feed_ms,
        )


def audit_decision(
        registry,
        user,
        assignments: Mapping[str, str],
        *,
        gate: LivePrecommitGate | None = None) -> PrecommitDecision | None:
    """Run the gate in the mode the environment selects, for ``handleDecision``.

    Returns ``None`` only when the mode is ``off``. A check that cannot run is
    returned as :func:`not_checked` (``allowed=False``, ``checked=False``), so
    an ``enforce`` caller refuses it and an ``audit`` caller logs it as not
    checked instead of losing the failure.
    """
    if gate is None:
        try:
            mode = mode_from_env()
        except LivePrecommitError as exc:
            logger.error("precommit: %s; the commit-time check did not run",
                         exc)
            return not_checked(str(exc))
        if mode == MODE_OFF:
            return None
        gate = LivePrecommitGate(mode=mode)
    elif not gate.enabled:
        return None
    try:
        decision = gate.check(assignments, registry.registeredManager.actors)
    except Exception as exc:  # noqa: BLE001 - report, never dispatch as allow
        logger.error(
            "precommit[%s] checked=false: the live state could not be built "
            "(%s: %s)", gate.mode, type(exc).__name__, exc)
        return not_checked(
            "{}: {}".format(type(exc).__name__, exc))
    logger.info(
        "precommit[%s] verdict=%s allowed=%s checked=%s elapsed=%.3f ms "
        "build=%.3f ms feed=%.3f ms check=%.3f ms reasons=%s",
        gate.mode, decision.verdict, decision.allowed, decision.checked,
        decision.elapsed_ms, decision.build_ms, decision.feed_ms,
        decision.check_ms, list(decision.reasons))
    return decision

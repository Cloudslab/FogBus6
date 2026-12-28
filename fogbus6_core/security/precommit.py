"""Sub-2 ms pre-commit security check for a placement.

``ValidAtDispatch`` (blueprint Section 5.3, Gate 1.2) is the last gate between a
plan and a side effect. The twin may evaluate a candidate against a snapshot
taken tens of milliseconds earlier; in that window a live SIEM detection can
make a target host unsafe. The check therefore takes **both** views:

* the current ``ContinuumState`` (the node's own ``signature_valid`` and
  ``quarantined`` flags, which the runtime may have flipped), and
* the current ``SecurityState`` (quarantine, unsigned images and decayed
  per-host risk produced by ``security.risk_model``),

and, when a ``TwinSnapshot`` is supplied, compares them with the view the
placement was *planned* against, so the rejection can name the race explicitly
rather than looking like an arbitrary refusal.

Verdict precedence (first failing condition wins, so the verdict is stable and
auditable)::

    deny_no_actor      host is absent from the continuum state
    deny_signature     image signature invalid, or image listed as unsigned
    deny_quarantine    host quarantined (node flag, security plane, or risk at
                       the quarantine threshold)
    deny_risk          host risk exceeds epsilon_sec, below quarantine
    deny_residency     a task would run in a tier its specification forbids
    allow              none of the above

The residency check is the one the certificate performs over its feasible set
and the shield enforces per placement step, repeated here over the placement that
is actually about to be dispatched, against the state as it is *now*. It is
opt-in (``residency=``) because the check is also used as a bare host-safety
gate, but a runtime that carries a ``tier_mask`` should pass
``ResidencyRule.from_spec(spec, task_classes)``: a plan can reach the commit
stage with stage-one masking bypassed, ablated, or simply never applied, and the
constraint an operator wrote must not stop binding at the last gate.

Thresholds match the contracts and the blueprint: ``quarantine_threshold``
defaults to 0.75 (``SecurityState.with_event``'s single-event quarantine) and
``risk_limit`` to 0.25 (``ControlSpec.epsilon_sec`` / the W3 HIPAA budget).
Comparisons are exact: quarantine fires at ``risk >= 0.75``, a risk refusal at
``risk > 0.25``.

The function measures its own wall-clock time with ``time.perf_counter`` and
reports it in ``PrecommitOutcome.elapsed_ms``; it performs no I/O, no locking
and no allocation proportional to the continuum beyond iterating the placement
and the state's nodes, which is what keeps it well under the 2 ms budget
(Gate 1.2 measured it at microseconds; see the tests).
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import math
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from types import MappingProxyType
from typing import Any

from fogbus6_core.contracts import (
    TIERS,
    Action,
    ContinuumState,
    ControlSpec,
    Placement,
    SecurityState,
    SecurityVerdict,
    TwinSnapshot,
    resolve_tier_allow_list,
    tier_mask_key,
)

__all__ = [
    "DEFAULT_DISPATCH_TOKEN_SECRET",
    "DEFAULT_QUARANTINE_THRESHOLD",
    "DEFAULT_RETRY_ALERT_DELTA",
    "DEFAULT_RISK_LIMIT",
    "FailoverOutcome",
    "LiveSecurityRCU",
    "PrecommitError",
    "PrecommitOutcome",
    "ResidencyBreach",
    "ResidencyRule",
    "ValidAtDispatch",
    "admit_with_failover",
    "darpan_physical_session_validate",
    "issue_dispatch_token",
    "residency_breaches",
    "unsafe_hosts",
    "valid_at_dispatch",
    "verify_actor_launch_token",
    "wave_excluded_hosts",
]

#: Default HMAC key used for signed Master-to-Actor SIEM-epoch dispatch tokens.
DEFAULT_DISPATCH_TOKEN_SECRET: bytes = b"fb6-epoch-key"

#: Risk above which a placement is refused (``ControlSpec.epsilon_sec``).
DEFAULT_RISK_LIMIT: float = 0.25

#: Risk at or above which a host is quarantined (contract threshold).
DEFAULT_QUARANTINE_THRESHOLD: float = 0.75

#: Minimum post-snapshot SIEM alert risk increment ``delta_retry`` required to
#: exclude a peer host during ``ReAdmitOnce`` failover when noise guarding is
#: active, preventing sub-cutoff SIEM noise from triggering false DoS exclusions.
DEFAULT_RETRY_ALERT_DELTA: float = 0.05

_DENY_VERDICTS = frozenset(
    {
        SecurityVerdict.DENY_SIGNATURE,
        SecurityVerdict.DENY_QUARANTINE,
        SecurityVerdict.DENY_RISK,
        SecurityVerdict.DENY_NO_ACTOR,
        SecurityVerdict.DENY_RESIDENCY,
    }
)


class PrecommitError(ValueError):
    """A malformed pre-commit input (type, threshold, or placement)."""


def _threshold(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PrecommitError(
            f"{field_name} must be numeric, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise PrecommitError(f"{field_name} must lie in [0, 1], got {number!r}")
    return number


@dataclass(frozen=True, slots=True)
class PrecommitOutcome:
    """The verdict of one ``ValidAtDispatch`` check.

    Iterating the outcome yields ``(allowed, verdict)`` -- the tuple shape the
    blueprint's equation is written in -- while ``reasons``, ``elapsed_ms`` and
    the named attributes carry the audit trail. ``bool(outcome)`` is
    ``allowed``.
    """

    allowed: bool
    verdict: str
    reasons: tuple[str, ...] = ()
    elapsed_ms: float = 0.0

    def __post_init__(self) -> None:
        if (
            self.verdict != SecurityVerdict.ALLOW
            and self.verdict not in _DENY_VERDICTS
        ):
            raise PrecommitError(
                "verdict must be 'allow' or one of "
                f"{sorted(_DENY_VERDICTS)}, got {self.verdict!r}"
            )
        if self.allowed != (self.verdict == SecurityVerdict.ALLOW):
            raise PrecommitError(
                f"allowed={self.allowed} contradicts verdict={self.verdict!r}"
            )
        if not math.isfinite(self.elapsed_ms) or self.elapsed_ms < 0.0:
            raise PrecommitError(
                f"elapsed_ms must be finite and non-negative, got "
                f"{self.elapsed_ms!r}"
            )

    @property
    def denied(self) -> bool:
        """Whether the placement was refused."""
        return not self.allowed

    def __bool__(self) -> bool:
        return self.allowed

    def __iter__(self) -> Iterator[bool | str]:
        yield self.allowed
        yield self.verdict

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation for the transition log."""
        return {
            "allowed": self.allowed,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass(frozen=True, slots=True)
class ResidencyRule:
    """The tier mask a committed placement must still satisfy.

    A ``ControlSpec.tier_mask`` decides which tiers each task may run in; the
    certificate enforces it over the feasible set and the shield at every
    placement step. This is the same rule as a value, so the commit-time check
    can hold it too --- without also holding the reward weights, the load bound
    or the security thresholds, which it is not responsible for.

    The resolution order is :func:`fogbus6_core.contracts.
    resolve_tier_allow_list`, the one the certificate and the shield use, so
    three gates read one mask one way.
    """

    tier_mask: Mapping[str, tuple[str, ...]]
    task_classes: Mapping[str, str] = field(default_factory=dict)
    #: Per-task allow-lists resolved at construction; see ``__post_init__``.
    _resolved: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        mask = {
            str(key): tuple(str(tier) for tier in tiers)
            for key, tiers in self.tier_mask.items()
        }
        for key, tiers in mask.items():
            if not key:
                raise PrecommitError("tier_mask keys must be non-empty")
            unknown = tuple(sorted({tier for tier in tiers if tier not in TIERS}))
            if unknown:
                raise PrecommitError(
                    f"tier_mask[{key!r}] names unknown tier(s) {unknown}; the "
                    f"tiers are {list(TIERS)}"
                )
        object.__setattr__(self, "tier_mask", MappingProxyType(mask))
        object.__setattr__(
            self,
            "task_classes",
            MappingProxyType(
                {str(k): str(v) for k, v in self.task_classes.items()}
            ),
        )
        # Resolve every task the rule can name once, at construction: the check
        # runs on the commit path, where a per-task mask lookup that costs
        # microseconds is a budget item, not a detail. Tasks that are neither a
        # class key nor a task key fall to the wildcard (or to no constraint),
        # which the fallback in ``allowed_tiers`` still resolves correctly.
        resolved: dict[str, tuple[str, ...]] = {}
        for key, tiers in mask.items():
            if key != "*":
                resolved[key] = tiers
        for task, task_class in self.task_classes.items():
            if task in resolved:
                continue
            for candidate in (task_class, task, "*"):
                if candidate in mask:
                    resolved[task] = mask[candidate]
                    break
        if "*" in mask:
            resolved["*"] = mask["*"]
        object.__setattr__(self, "_resolved", MappingProxyType(resolved))

    @classmethod
    def from_spec(
        cls,
        spec: Any,
        task_classes: Mapping[str, str] | None = None,
    ) -> ResidencyRule:
        """The rule carried by a ``ControlSpec`` (duck-typed on ``tier_mask``)."""
        return cls(
            tier_mask=dict(spec.tier_mask),
            task_classes=dict(task_classes or {}),
        )

    def allowed_tiers(self, task: str) -> tuple[str, ...] | None:
        """The tiers ``task`` may run in, or ``None`` if the mask says nothing.

        The answer matches :func:`fogbus6_core.contracts.resolve_tier_allow_list`
        exactly; it is precomputed where it can be and falls back to the shared
        resolver where the task was not known at construction.
        """
        cached = self._resolved.get(task)
        if cached is not None:
            return cached
        return resolve_tier_allow_list(self.tier_mask, task, self.task_classes)

    def mask_key_for(self, task: str) -> str:
        """The mask key that decided ``task``'s tiers, for the audit trail."""
        key = tier_mask_key(self.tier_mask, task, self.task_classes)
        return "*" if key is None else key

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier_mask": {k: list(v) for k, v in self.tier_mask.items()},
            "task_classes": dict(self.task_classes),
        }


@dataclass(frozen=True, slots=True)
class ResidencyBreach:
    """One task placed in a tier its specification forbids."""

    task: str
    host: str
    tier: str
    allowed_tiers: tuple[str, ...]
    mask_key: str

    def reason(self) -> str:
        return (
            f"task {self.task!r}: {self.host!r} is a {self.tier!r} actor, "
            f"outside the residency allow-list {list(self.allowed_tiers)} "
            f"(tier_mask key {self.mask_key!r})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "host": self.host,
            "tier": self.tier,
            "allowed_tiers": list(self.allowed_tiers),
            "mask_key": self.mask_key,
        }


def residency_breaches(
    action: Action,
    state: ContinuumState,
    rule: ResidencyRule,
) -> tuple[ResidencyBreach, ...]:
    """Tasks of ``action`` whose host tier the rule forbids, in task order.

    Read against ``state``, which the caller passes as the *current* state: the
    committed placement is the one about to be dispatched, so the tier it is
    checked against is the tier the actor has now.
    """
    node_by_id = state._node_by_id
    breaches: list[ResidencyBreach] = []
    for task in sorted(action.placement.assignment):
        host = action.placement.assignment[task]
        allowed = rule.allowed_tiers(task)
        if allowed is None:
            continue
        node = node_by_id.get(host)
        if node is None:
            # denials for an unknown host belong to the host loop; skip here so
            # the reason a plan was refused is not reported twice, by two gates.
            continue
        tier = node.tier
        if tier in allowed:
            continue
        breaches.append(
            ResidencyBreach(
                task=task,
                host=host,
                tier=tier,
                allowed_tiers=tuple(allowed),
                mask_key=rule.mask_key_for(task),
            )
        )
    return tuple(breaches)


def _host_verdict(
    host_id: str,
    state: ContinuumState,
    security_state: SecurityState,
    *,
    risk_limit: float,
    quarantine_threshold: float,
) -> str:
    """Verdict for one host under one view, without race diagnostics."""
    node = state._node_by_id.get(host_id)
    if node is None:
        return SecurityVerdict.DENY_NO_ACTOR
    if not node.signature_valid or host_id in security_state.unsigned_images:
        return SecurityVerdict.DENY_SIGNATURE
    risk = security_state.risk_of(host_id)
    if (
        node.quarantined
        or host_id in security_state.quarantined
        or risk >= quarantine_threshold
    ):
        return SecurityVerdict.DENY_QUARANTINE
    if risk > risk_limit:
        return SecurityVerdict.DENY_RISK
    return SecurityVerdict.ALLOW


def unsafe_hosts(
    state: ContinuumState,
    security_state: SecurityState,
    *,
    risk_limit: float = DEFAULT_RISK_LIMIT,
    quarantine_threshold: float = DEFAULT_QUARANTINE_THRESHOLD,
) -> dict[str, str]:
    """Map every host in ``state`` to its current verdict.

    Used by the shield to build a hard action mask without re-deriving the
    precedence order. ``{host_id: "allow"}`` for safe hosts, otherwise the
    ``deny_*`` verdict.

    Raises:
        PrecommitError: an argument has the wrong type or a threshold is
            outside ``[0, 1]``.
    """
    if not isinstance(state, ContinuumState):
        raise PrecommitError(
            f"state must be a ContinuumState, got {type(state).__name__}"
        )
    if not isinstance(security_state, SecurityState):
        raise PrecommitError(
            f"security_state must be a SecurityState, got "
            f"{type(security_state).__name__}"
        )
    limit = _threshold(risk_limit, "risk_limit")
    quarantine = _threshold(quarantine_threshold, "quarantine_threshold")
    return {
        host_id: _host_verdict(
            host_id,
            state,
            security_state,
            risk_limit=limit,
            quarantine_threshold=quarantine,
        )
        for host_id in state.host_ids
    }


def valid_at_dispatch(
    action: Action,
    state: ContinuumState,
    security_state: SecurityState,
    *,
    snapshot: TwinSnapshot | None = None,
    residency: ResidencyRule | None = None,
    risk_limit: float = DEFAULT_RISK_LIMIT,
    quarantine_threshold: float = DEFAULT_QUARANTINE_THRESHOLD,
) -> PrecommitOutcome:
    """``ValidAtDispatch(action, state, security_state)``: may this run now?

    Args:
        action: the proposed action; its ``placement`` names every target host.
        state: the **current** continuum state (after snapshot time).
        security_state: the **current** security plane view.
        snapshot: optional snapshot the placement was planned against. When
            supplied, a host that was allowed at snapshot time and is refused
            now is reported as a snapshot-to-submit race in ``reasons``.
        residency: optional :class:`ResidencyRule` built from the specification
            that authorises the request (``ResidencyRule.from_spec(spec,
            task_classes)``). When supplied, every task is also checked against
            its tier allow-list and a breach is refused as
            ``deny_residency``. Host safety is reported first: a plan whose
            target is quarantined is refused for that reason, not for its tier.
        risk_limit: ``epsilon_sec``; a host with risk above it is refused.
        quarantine_threshold: risk at or above which a host is quarantined.

    Returns:
        ``PrecommitOutcome``; iterate it as ``(allowed, verdict)`` or use
        ``.allowed``/``.verdict``/``.reasons``/``.elapsed_ms``.

    Raises:
        PrecommitError: an argument has the wrong type, the placement is empty,
            or a threshold is outside ``[0, 1]``.
    """
    started = perf_counter()
    if not isinstance(action, Action):
        raise PrecommitError(
            f"action must be an Action, got {type(action).__name__}"
        )
    if not isinstance(state, ContinuumState):
        raise PrecommitError(
            f"state must be a ContinuumState, got {type(state).__name__}"
        )
    if not isinstance(security_state, SecurityState):
        raise PrecommitError(
            f"security_state must be a SecurityState, got "
            f"{type(security_state).__name__}"
        )
    if snapshot is not None and not isinstance(snapshot, TwinSnapshot):
        raise PrecommitError(
            f"snapshot must be a TwinSnapshot or None, got "
            f"{type(snapshot).__name__}"
        )
    if residency is not None and not isinstance(residency, ResidencyRule):
        raise PrecommitError(
            f"residency must be a ResidencyRule or None, got "
            f"{type(residency).__name__}"
        )
    limit = (
        DEFAULT_RISK_LIMIT
        if risk_limit is DEFAULT_RISK_LIMIT
        else _threshold(risk_limit, "risk_limit")
    )
    quarantine = (
        DEFAULT_QUARANTINE_THRESHOLD
        if quarantine_threshold is DEFAULT_QUARANTINE_THRESHOLD
        else _threshold(quarantine_threshold, "quarantine_threshold")
    )
    host_set = set(action.placement.assignment.values())
    if not host_set:
        raise PrecommitError("action.placement assigns no hosts")
    hosts = list(host_set) if len(host_set) == 1 else sorted(host_set)

    if action.security_verdict != SecurityVerdict.ALLOW:
        elapsed = _elapsed_ms(started)
        return PrecommitOutcome(
            allowed=False,
            verdict=action.security_verdict,
            reasons=(
                f"action already carries security_verdict "
                f"{action.security_verdict!r}; a pre-commit check never "
                "upgrades a denied action",
            ),
            elapsed_ms=elapsed,
        )

    reasons: list[str] = []
    verdict = SecurityVerdict.ALLOW
    for host_id in hosts:
        current = _host_verdict(
            host_id,
            state,
            security_state,
            risk_limit=limit,
            quarantine_threshold=quarantine,
        )
        if current == SecurityVerdict.ALLOW:
            continue
        if verdict == SecurityVerdict.ALLOW:
            verdict = current
        if current == SecurityVerdict.DENY_NO_ACTOR:
            reasons.append(
                f"host {host_id!r}: {current} (the current continuum state has "
                "no such node)"
            )
            if snapshot is not None:
                reasons.append(
                    _race_reason(
                        host_id,
                        snapshot,
                        state,
                        security_state,
                        current,
                        risk_limit=limit,
                        quarantine_threshold=quarantine,
                    )
                )
            continue
        risk = security_state.risk_of(host_id)
        reasons.append(
            f"host {host_id!r}: {current} "
            f"(risk={risk:.6g}, risk_limit={limit:g}, "
            f"quarantine_threshold={quarantine:g})"
        )
        if snapshot is not None:
            reasons.append(
                _race_reason(
                    host_id,
                    snapshot,
                    state,
                    security_state,
                    current,
                    risk_limit=limit,
                    quarantine_threshold=quarantine,
                )
            )

    if residency is not None:
        breaches = residency_breaches(action, state, residency)
        if breaches:
            reasons.extend(breach.reason() for breach in breaches)
            if verdict == SecurityVerdict.ALLOW:
                verdict = SecurityVerdict.DENY_RESIDENCY

    return PrecommitOutcome(
        allowed=verdict == SecurityVerdict.ALLOW,
        verdict=verdict,
        reasons=tuple(reasons),
        elapsed_ms=_elapsed_ms(started),
    )


def _race_reason(
    host_id: str,
    snapshot: TwinSnapshot,
    state: ContinuumState,
    security_state: SecurityState,
    current: str,
    *,
    risk_limit: float,
    quarantine_threshold: float,
) -> str:
    """Explain a snapshot-to-submit change of status for one host."""
    window = (
        f"snapshot {snapshot.snapshot_id!r} at "
        f"{snapshot.created_at_ms:g} ms -> submit at "
        f"{state.timestamp_ms:g} ms"
    )
    if not snapshot.state.has_host(host_id):
        return (
            f"host {host_id!r}: not present at {window}; the placement targets "
            "a host that joined after planning"
        )
    at_snapshot = _host_verdict(
        host_id,
        snapshot.state,
        snapshot.security,
        risk_limit=risk_limit,
        quarantine_threshold=quarantine_threshold,
    )
    if at_snapshot == SecurityVerdict.ALLOW:
        return (
            f"host {host_id!r}: allowed at {window}, now {current}; the "
            "placement was invalidated between snapshot and submit"
        )
    return f"host {host_id!r}: already {at_snapshot} at {window}, now {current}"


def _elapsed_ms(started: float) -> float:
    return max(0.0, (perf_counter() - started) * 1000.0)


#: The blueprint writes the check as ``ValidAtDispatch``; keep that spelling for
#: readers of Section 5.3 while the Python name stays snake_case.
ValidAtDispatch = valid_at_dispatch


@dataclass(frozen=True, slots=True)
class FailoverOutcome:
    """Outcome of dispatch-time revalidation with bounded live-state failover."""

    allowed: bool
    verdict: str
    committed: Action | None
    initial_outcome: PrecommitOutcome
    final_outcome: PrecommitOutcome
    rerouted: bool
    retries: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "verdict": self.verdict,
            "rerouted": self.rerouted,
            "retries": self.retries,
            "elapsed_ms": self.elapsed_ms,
            "initial": self.initial_outcome.to_dict(),
            "final": self.final_outcome.to_dict(),
        }


def wave_excluded_hosts(
    live_security: SecurityState,
    snapshot_timestamp_s: float,
    *,
    extra_alert_timestamps_s: Mapping[str, float] | None = None,
    min_alert_delta: float = 0.0,
    snapshot_security: SecurityState | None = None,
    risk_limit: float = DEFAULT_RISK_LIMIT,
) -> frozenset[str]:
    """Hosts excluded for the current failover wave (``t_last(j) > t(S)``).

    Returns every host ``j`` whose latest observed alert timestamp strictly
    exceeds ``snapshot_timestamp_s`` (in seconds), subject to the optional
    minimum alert increment guard ``min_alert_delta`` (``delta_retry``).
    When ``min_alert_delta == 0.0`` (default), any post-snapshot alert excludes
    the host even when its exponentially decayed risk satisfies
    ``r_j <= epsilon_sec``. When ``min_alert_delta > 0.0`` (for example
    ``DEFAULT_RETRY_ALERT_DELTA = 0.05``), post-snapshot alerts whose risk
    increment stays below ``min_alert_delta`` (and whose host remains
    unquarantined with ``risk <= risk_limit``) do not exclude peer hosts,
    preventing sub-cutoff SIEM-noise DoS while still excluding correlated
    compromise-wave alerts (``delta >= min_alert_delta``).

    Raises:
        PrecommitError: an argument has an invalid type or non-finite timestamp.
    """
    if not isinstance(live_security, SecurityState):
        raise PrecommitError(
            f"live_security must be a SecurityState, got "
            f"{type(live_security).__name__}"
        )
    if snapshot_security is not None and not isinstance(
        snapshot_security, SecurityState
    ):
        raise PrecommitError(
            f"snapshot_security must be a SecurityState or None, got "
            f"{type(snapshot_security).__name__}"
        )
    if isinstance(snapshot_timestamp_s, bool) or not isinstance(
        snapshot_timestamp_s, (int, float)
    ):
        raise PrecommitError(
            "snapshot_timestamp_s must be numeric, got "
            f"{type(snapshot_timestamp_s).__name__}"
        )
    snap_s = float(snapshot_timestamp_s)
    if not math.isfinite(snap_s):
        raise PrecommitError(
            f"snapshot_timestamp_s must be finite, got {snapshot_timestamp_s!r}"
        )
    delta_floor = _threshold(min_alert_delta, "min_alert_delta")
    limit = _threshold(risk_limit, "risk_limit")

    latest_s: dict[str, float] = {}
    post_event_delta_sum: dict[str, float] = {}
    post_event_delta_max: dict[str, float] = {}
    for event in live_security.events:
        ts_s = float(event.timestamp_ms) / 1000.0
        host = event.target_host
        prev = latest_s.get(host)
        if prev is None or ts_s > prev:
            latest_s[host] = ts_s
        if ts_s > snap_s:
            ev_delta = float(getattr(event, "risk_delta", event.severity))
            post_event_delta_sum[host] = (
                post_event_delta_sum.get(host, 0.0) + ev_delta
            )
            prev_max = post_event_delta_max.get(host, 0.0)
            if ev_delta > prev_max:
                post_event_delta_max[host] = ev_delta

    if extra_alert_timestamps_s is not None:
        if not isinstance(extra_alert_timestamps_s, Mapping):
            raise PrecommitError(
                "extra_alert_timestamps_s must be a Mapping[str, float] or "
                f"None, got {type(extra_alert_timestamps_s).__name__}"
            )
        for host, raw_ts in extra_alert_timestamps_s.items():
            if not isinstance(host, str) or not host:
                raise PrecommitError(
                    "extra_alert_timestamps_s keys must be non-empty strings, "
                    f"got {host!r}"
                )
            if isinstance(raw_ts, bool) or not isinstance(
                raw_ts, (int, float)
            ):
                raise PrecommitError(
                    f"extra_alert_timestamps_s[{host!r}] must be numeric, "
                    f"got {type(raw_ts).__name__}"
                )
            ts_s = float(raw_ts)
            if not math.isfinite(ts_s):
                raise PrecommitError(
                    f"extra_alert_timestamps_s[{host!r}] must be finite, "
                    f"got {raw_ts!r}"
                )
            prev = latest_s.get(host)
            if prev is None or ts_s > prev:
                latest_s[host] = ts_s

    excluded: set[str] = set()
    for host, ts_s in latest_s.items():
        if ts_s <= snap_s:
            continue
        if delta_floor <= 0.0:
            excluded.add(host)
            continue
        live_risk = live_security.risk_of(host)
        snap_risk = (
            snapshot_security.risk_of(host)
            if snapshot_security is not None
            else 0.0
        )
        risk_increment = max(0.0, live_risk - snap_risk)
        ev_sum = post_event_delta_sum.get(host, 0.0)
        ev_max = post_event_delta_max.get(host, 0.0)
        if (
            live_security.blocked(host)
            or live_risk > limit
            or ev_max >= delta_floor
            or ev_sum >= delta_floor
            or risk_increment >= delta_floor
        ):
            excluded.add(host)
    return frozenset(excluded)


def _accepts_third_positional(fn: Any) -> bool:
    """Return True if ``fn`` can accept a third positional argument."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    positional = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return positional >= 3


def admit_with_failover(
    action: Action,
    live_state: ContinuumState,
    live_security: SecurityState,
    *,
    reroute_fn: Any = None,
    snapshot: TwinSnapshot | None = None,
    residency: ResidencyRule | None = None,
    risk_limit: float = DEFAULT_RISK_LIMIT,
    quarantine_threshold: float = DEFAULT_QUARANTINE_THRESHOLD,
    max_retries: int = 1,
    recheck_state: ContinuumState | None = None,
    recheck_security: SecurityState | None = None,
    snapshot_timestamp_s: float | None = None,
    alert_timestamps_s: Mapping[str, float] | None = None,
    min_alert_delta: float = 0.0,
) -> FailoverOutcome:
    """Bounded live-state failover wrapper around :func:`valid_at_dispatch` (Algorithm 1).

    Checks ``action`` against ``(live_state, live_security)``. When the initial
    check is denied and ``reroute_fn`` is provided with ``max_retries >= 1``,
    invokes ``reroute_fn`` up to ``max_retries`` times to obtain a re-admitted
    ``Action`` on live state, then revalidates against
    ``(recheck_state or live_state, recheck_security or live_security)`` before
    committing. When ``snapshot_timestamp_s`` (or ``alert_timestamps_s`` with a
    ``snapshot``) is provided, computes ``excluded = wave_excluded_hosts(...)``
    to exclude hosts with post-snapshot alerts (``t_last(j) > t(S)``) even if
    their decayed risk ``r_j <= epsilon_sec``, forwards ``excluded`` to
    3-argument ``reroute_fn(live_state, live_security, excluded)`` callables,
    and rejects any candidate placing a task on ``excluded`` with
    ``SecurityVerdict.DENY_RISK``. Fails closed (``committed=None``) if no safe
    placement exists or post-reroute revalidation fails.
    """
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise PrecommitError(f"max_retries must be a non-negative int, got {max_retries!r}")
    eff_snapshot_ts_s: float | None = snapshot_timestamp_s
    if eff_snapshot_ts_s is None and alert_timestamps_s is not None:
        if snapshot is None:
            raise PrecommitError(
                "alert_timestamps_s requires snapshot_timestamp_s or snapshot"
            )
        eff_snapshot_ts_s = float(snapshot.created_at_ms) / 1000.0
    started = perf_counter()
    initial = valid_at_dispatch(
        action,
        live_state,
        live_security,
        snapshot=snapshot,
        residency=residency,
        risk_limit=risk_limit,
        quarantine_threshold=quarantine_threshold,
    )
    if initial.allowed:
        return FailoverOutcome(
            allowed=True,
            verdict=initial.verdict,
            committed=action,
            initial_outcome=initial,
            final_outcome=initial,
            rerouted=False,
            retries=0,
            elapsed_ms=_elapsed_ms(started),
        )
    if reroute_fn is None or max_retries == 0:
        return FailoverOutcome(
            allowed=False,
            verdict=initial.verdict,
            committed=None,
            initial_outcome=initial,
            final_outcome=initial,
            rerouted=False,
            retries=0,
            elapsed_ms=_elapsed_ms(started),
        )
    state_after = recheck_state if recheck_state is not None else live_state
    sec_after = recheck_security if recheck_security is not None else live_security
    if eff_snapshot_ts_s is not None:
        snap_sec = snapshot.security if snapshot is not None else None
        excluded = wave_excluded_hosts(
            live_security,
            eff_snapshot_ts_s,
            extra_alert_timestamps_s=alert_timestamps_s,
            min_alert_delta=min_alert_delta,
            snapshot_security=snap_sec,
            risk_limit=risk_limit,
        )
        excluded_after = (
            excluded
            if sec_after is live_security
            else (
                excluded
                | wave_excluded_hosts(
                    sec_after,
                    eff_snapshot_ts_s,
                    extra_alert_timestamps_s=alert_timestamps_s,
                    min_alert_delta=min_alert_delta,
                    snapshot_security=snap_sec,
                    risk_limit=risk_limit,
                )
            )
        )
    else:
        excluded = frozenset()
        excluded_after = frozenset()
    pass_excluded = (
        eff_snapshot_ts_s is not None and _accepts_third_positional(reroute_fn)
    )
    last = initial
    for attempt in range(1, max_retries + 1):
        if pass_excluded:
            candidate = reroute_fn(live_state, live_security, excluded)
        else:
            candidate = reroute_fn(live_state, live_security)
        if candidate is None:
            return FailoverOutcome(
                allowed=False,
                verdict=SecurityVerdict.DENY_NO_ACTOR,
                committed=None,
                initial_outcome=initial,
                final_outcome=last,
                rerouted=False,
                retries=attempt,
                elapsed_ms=_elapsed_ms(started),
            )
        last = valid_at_dispatch(
            candidate,
            state_after,
            sec_after,
            snapshot=snapshot,
            residency=residency,
            risk_limit=risk_limit,
            quarantine_threshold=quarantine_threshold,
        )
        if excluded_after:
            violating = sorted(
                set(candidate.placement.assignment.values()) & excluded_after
            )
            if violating:
                extra_reasons = tuple(
                    f"host {host_id!r}: {SecurityVerdict.DENY_RISK} "
                    "(excluded for current failover wave: alert timestamp "
                    f"exceeds snapshot_timestamp_s={eff_snapshot_ts_s:g})"
                    for host_id in violating
                )
                verdict_after = (
                    SecurityVerdict.DENY_RISK
                    if last.allowed
                    else last.verdict
                )
                last = PrecommitOutcome(
                    allowed=False,
                    verdict=verdict_after,
                    reasons=last.reasons + extra_reasons,
                    elapsed_ms=last.elapsed_ms,
                )
        if last.allowed:
            return FailoverOutcome(
                allowed=True,
                verdict=last.verdict,
                committed=candidate,
                initial_outcome=initial,
                final_outcome=last,
                rerouted=True,
                retries=attempt,
                elapsed_ms=_elapsed_ms(started),
            )
    return FailoverOutcome(
        allowed=False,
        verdict=last.verdict,
        committed=None,
        initial_outcome=initial,
        final_outcome=last,
        rerouted=False,
        retries=max_retries,
        elapsed_ms=_elapsed_ms(started),
    )


# ---------------------------------------------------------------------------
# Lock-free RCU live state, wire-transit token, and Darpan comparator
# ---------------------------------------------------------------------------


def _non_negative_finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PrecommitError(
            f"{field_name} must be numeric, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise PrecommitError(
            f"{field_name} must be finite and non-negative, got {number!r}"
        )
    return number


class LiveSecurityRCU:
    """Lock-free Read-Copy-Update holder for ``ReadLiveState()``.

    Stores a single immutable 5-tuple::

        (ContinuumState, SecurityState, ControlSpec | None, siem_epoch, updated_at_ms)

    Writers publish a replacement immutable tuple via a single atomic Python
    attribute assignment (``self._current = ...``). Readers perform one atomic
    attribute read with zero locks and optionally apply lazy on-read exponential
    risk decay ``r_j(t) = r_j(t_last) * exp(-gamma * max(0.0, t - t_last))``
    while keeping sticky SIEM quarantine unchanged.
    """

    __slots__ = ("_current", "_write_lock")

    def __init__(
        self,
        state: ContinuumState,
        security: SecurityState | None = None,
        spec: ControlSpec | None = None,
        *,
        siem_epoch: int = 0,
        updated_at_ms: float | None = None,
    ) -> None:
        if not isinstance(state, ContinuumState):
            raise PrecommitError(
                f"state must be a ContinuumState, got {type(state).__name__}"
            )
        sec = SecurityState() if security is None else security
        if not isinstance(sec, SecurityState):
            raise PrecommitError(
                f"security must be a SecurityState, got {type(sec).__name__}"
            )
        if spec is not None and not isinstance(spec, ControlSpec):
            raise PrecommitError(
                f"spec must be a ControlSpec or None, got {type(spec).__name__}"
            )
        if (
            isinstance(siem_epoch, bool)
            or not isinstance(siem_epoch, int)
            or siem_epoch < 0
        ):
            raise PrecommitError(
                f"siem_epoch must be a non-negative int, got {siem_epoch!r}"
            )
        ts = (
            float(state.timestamp_ms)
            if updated_at_ms is None
            else _non_negative_finite(updated_at_ms, "updated_at_ms")
        )
        self._current: tuple[
            ContinuumState, SecurityState, ControlSpec | None, int, float
        ] = (state, sec, spec, int(siem_epoch), ts)
        self._write_lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        state, sec, spec, epoch, ts = self._current
        return {
            "state": state.to_dict(),
            "security": sec.to_dict(),
            "spec": None if spec is None else spec.to_dict(),
            "siem_epoch": epoch,
            "updated_at_ms": ts,
        }

    def __setstate__(self, payload: Mapping[str, Any]) -> None:
        state = ContinuumState.from_dict(payload["state"])
        sec = SecurityState.from_dict(payload["security"])
        spec = (
            None
            if payload.get("spec") is None
            else ControlSpec.from_dict(payload["spec"])
        )
        self._current = (
            state,
            sec,
            spec,
            int(payload["siem_epoch"]),
            float(payload["updated_at_ms"]),
        )
        self._write_lock = threading.Lock()

    @property
    def current(
        self,
    ) -> tuple[ContinuumState, SecurityState, ControlSpec | None, int, float]:
        """Current immutable RCU tuple, obtained in one atomic attribute load."""
        return self._current

    @property
    def siem_epoch(self) -> int:
        """Current monotonic SIEM epoch counter."""
        return self._current[3]

    def update(
        self,
        *,
        state: ContinuumState | None = None,
        security: SecurityState | None = None,
        spec: ControlSpec | None = None,
        siem_epoch: int | None = None,
        updated_at_ms: float | None = None,
    ) -> tuple[ContinuumState, SecurityState, ControlSpec | None, int, float]:
        """Publish a new immutable state tuple via single atomic pointer swap."""
        with self._write_lock:
            cur_state, cur_sec, cur_spec, cur_epoch, _cur_ts = self._current
            next_state = cur_state if state is None else state
            next_sec = cur_sec if security is None else security
            next_spec = cur_spec if spec is None else spec
            if not isinstance(next_state, ContinuumState):
                raise PrecommitError(
                    f"state must be a ContinuumState, got {type(next_state).__name__}"
                )
            if not isinstance(next_sec, SecurityState):
                raise PrecommitError(
                    f"security must be a SecurityState, got {type(next_sec).__name__}"
                )
            if next_spec is not None and not isinstance(next_spec, ControlSpec):
                raise PrecommitError(
                    f"spec must be a ControlSpec or None, got {type(next_spec).__name__}"
                )
            if siem_epoch is None:
                next_epoch = cur_epoch + 1
            else:
                if (
                    isinstance(siem_epoch, bool)
                    or not isinstance(siem_epoch, int)
                    or siem_epoch < 0
                ):
                    raise PrecommitError(
                        f"siem_epoch must be a non-negative int, got {siem_epoch!r}"
                    )
                next_epoch = int(siem_epoch)
            next_ts = (
                float(next_state.timestamp_ms)
                if updated_at_ms is None
                else _non_negative_finite(updated_at_ms, "updated_at_ms")
            )
            record = (next_state, next_sec, next_spec, next_epoch, next_ts)
            self._current = record
            return record

    def read_live_state(
        self,
        now_ms: float | None = None,
        decay_rate_per_ms: float = 0.0,
    ) -> tuple[ContinuumState, SecurityState, ControlSpec | None, int, float]:
        """Lock-free read with optional lazy on-read exponential risk decay.

        Applies ``r_j(t) = r_j(t_last) * exp(-gamma * max(0.0, t - t_last))``
        without acquiring any lock and without mutating the published snapshot.
        """
        gamma = _non_negative_finite(decay_rate_per_ms, "decay_rate_per_ms")
        read_now = (
            None
            if now_ms is None
            else _non_negative_finite(now_ms, "now_ms")
        )
        state, security, spec, siem_epoch, updated_at_ms = self._current
        if read_now is None or gamma == 0.0 or not security.risk_by_host:
            return (state, security, spec, siem_epoch, updated_at_ms)
        dt = max(0.0, read_now - updated_at_ms)
        if dt <= 0.0:
            return (state, security, spec, siem_epoch, updated_at_ms)
        factor = math.exp(-gamma * dt)
        decayed_risks = {
            host: min(1.0, max(0.0, float(risk) * factor))
            for host, risk in security.risk_by_host.items()
        }
        decayed_security = SecurityState(
            risk_by_host=decayed_risks,
            quarantined=security.quarantined,
            unsigned_images=security.unsigned_images,
            events=security.events,
            detected_at_ms=security.detected_at_ms,
        )
        return (state, decayed_security, spec, siem_epoch, updated_at_ms)


_TOKEN_FIELDS: tuple[str, ...] = (
    "host_id",
    "actor_tier",
    "siem_epoch",
    "epsilon_sec",
    "allowed_tiers",
    "max_fused_rss_mb",
)


def _canonical_token_bytes(payload: Mapping[str, Any]) -> bytes:
    body = {key: payload.get(key) for key in _TOKEN_FIELDS}
    return json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def issue_dispatch_token(
    *,
    host_id: str,
    actor_tier: str,
    siem_epoch: int,
    epsilon_sec: float = DEFAULT_RISK_LIMIT,
    allowed_tiers: Sequence[str] | None = None,
    max_fused_rss_mb: float | None = None,
    secret: bytes = DEFAULT_DISPATCH_TOKEN_SECRET,
) -> dict[str, Any]:
    """Issue an HMAC-SHA256 signed Master-to-Actor dispatch security token.

    Carried on placement messages so the receiving Actor can close the
    Master-to-Actor wire-transit TOCTOU window (``Delta t_wire``) and enforce
    pre-fusion ``memory.max`` RSS budgets immediately before container launch.
    """
    if not isinstance(host_id, str) or not host_id:
        raise PrecommitError("host_id must be a non-empty string")
    if not isinstance(actor_tier, str) or actor_tier not in TIERS:
        raise PrecommitError(
            f"actor_tier must be one of {TIERS}, got {actor_tier!r}"
        )
    if (
        isinstance(siem_epoch, bool)
        or not isinstance(siem_epoch, int)
        or siem_epoch < 0
    ):
        raise PrecommitError(
            f"siem_epoch must be a non-negative int, got {siem_epoch!r}"
        )
    eps = _threshold(epsilon_sec, "epsilon_sec")
    tiers_list: list[str] | None = None
    if allowed_tiers is not None:
        tiers_list = [str(tier) for tier in allowed_tiers]
        unknown = sorted({tier for tier in tiers_list if tier not in TIERS})
        if unknown:
            raise PrecommitError(
                f"allowed_tiers contains unknown tier(s) {unknown}; "
                f"expected subset of {TIERS}"
            )
    rss_budget: float | None = None
    if max_fused_rss_mb is not None:
        rss_budget = _non_negative_finite(max_fused_rss_mb, "max_fused_rss_mb")
    if not isinstance(secret, (bytes, bytearray)) or not secret:
        raise PrecommitError("secret must be non-empty bytes")

    payload: dict[str, Any] = {
        "host_id": host_id,
        "actor_tier": actor_tier,
        "siem_epoch": int(siem_epoch),
        "epsilon_sec": eps,
        "allowed_tiers": tiers_list,
        "max_fused_rss_mb": rss_budget,
    }
    digest = hmac.new(
        bytes(secret), _canonical_token_bytes(payload), hashlib.sha256
    ).hexdigest()
    payload["hmac_sha256"] = digest
    return payload


def verify_actor_launch_token(
    token: Mapping[str, Any],
    *,
    local_host_id: str,
    local_tier: str,
    local_risk_score: float = 0.0,
    local_quarantined: bool = False,
    local_signature_valid: bool = True,
    local_memory_max_mb: float | None = None,
    min_siem_epoch: int | None = None,
    secret: bytes = DEFAULT_DISPATCH_TOKEN_SECRET,
) -> PrecommitOutcome:
    """Actor-side pre-launch gate closing ``Delta t_wire`` and RSS bounds.

    Verifies, in deterministic precedence order:
    1. Token schema, ``siem_epoch`` monotonicity, and HMAC-SHA256 integrity
       (``deny_signature``);
    2. Local container image signature validity (``deny_signature``);
    3. Target host identity match (``deny_no_actor``);
    4. Local quarantine flag and quarantine risk threshold (``deny_quarantine``);
    5. Local SIEM risk score ``<= epsilon_sec`` (``deny_risk``);
    6. Local tier residency against ``actor_tier`` and ``allowed_tiers``
       (``deny_residency``);
    7. Pre-fusion ``memory.max`` RSS feasibility when both ``max_fused_rss_mb``
       and a finite ``local_memory_max_mb`` are present (``deny_no_actor``).
    """
    started = perf_counter()
    if not isinstance(secret, (bytes, bytearray)) or not secret:
        raise PrecommitError("secret must be non-empty bytes")
    if min_siem_epoch is not None and (
        isinstance(min_siem_epoch, bool)
        or not isinstance(min_siem_epoch, int)
        or min_siem_epoch < 0
    ):
        raise PrecommitError(
            f"min_siem_epoch must be a non-negative int or None, got {min_siem_epoch!r}"
        )
    if not isinstance(token, Mapping):
        return PrecommitOutcome(
            allowed=False,
            verdict=SecurityVerdict.DENY_SIGNATURE,
            reasons=("malformed dispatch token: expected mapping",),
            elapsed_ms=_elapsed_ms(started),
        )
    provided_mac = token.get("hmac_sha256")
    required = ("host_id", "actor_tier", "siem_epoch", "epsilon_sec")
    missing = [key for key in required if key not in token]
    if missing or not isinstance(provided_mac, str) or not provided_mac:
        return PrecommitOutcome(
            allowed=False,
            verdict=SecurityVerdict.DENY_SIGNATURE,
            reasons=(
                f"malformed dispatch token: missing {missing or ['hmac_sha256']}",
            ),
            elapsed_ms=_elapsed_ms(started),
        )
    raw_epoch = token["siem_epoch"]
    if isinstance(raw_epoch, bool) or not isinstance(raw_epoch, int) or raw_epoch < 0:
        return PrecommitOutcome(
            allowed=False,
            verdict=SecurityVerdict.DENY_SIGNATURE,
            reasons=(
                f"malformed dispatch token: siem_epoch must be a non-negative int, "
                f"got {raw_epoch!r}",
            ),
            elapsed_ms=_elapsed_ms(started),
        )
    try:
        expected_mac = hmac.new(
            bytes(secret), _canonical_token_bytes(token), hashlib.sha256
        ).hexdigest()
    except (TypeError, ValueError) as exc:
        return PrecommitOutcome(
            allowed=False,
            verdict=SecurityVerdict.DENY_SIGNATURE,
            reasons=(f"unserializable dispatch token: {exc}",),
            elapsed_ms=_elapsed_ms(started),
        )
    if not hmac.compare_digest(provided_mac, expected_mac):
        return PrecommitOutcome(
            allowed=False,
            verdict=SecurityVerdict.DENY_SIGNATURE,
            reasons=(
                "dispatch token HMAC-SHA256 verification failed (tampered or wrong secret)",
            ),
            elapsed_ms=_elapsed_ms(started),
        )

    reasons: list[str] = []
    verdict = SecurityVerdict.ALLOW

    def _record(deny_verdict: str, reason: str) -> None:
        nonlocal verdict
        reasons.append(reason)
        if verdict == SecurityVerdict.ALLOW:
            verdict = deny_verdict

    if min_siem_epoch is not None and int(raw_epoch) < min_siem_epoch:
        _record(
            SecurityVerdict.DENY_SIGNATURE,
            f"host {local_host_id!r}: stale siem_epoch {int(raw_epoch)} < "
            f"min_siem_epoch {min_siem_epoch}",
        )

    if not bool(local_signature_valid):
        _record(
            SecurityVerdict.DENY_SIGNATURE,
            f"host {local_host_id!r}: local image signature invalid at launch",
        )

    token_host = str(token["host_id"])
    if str(local_host_id) != token_host:
        _record(
            SecurityVerdict.DENY_NO_ACTOR,
            f"dispatch token targets {token_host!r}, received on {local_host_id!r}",
        )

    if (
        isinstance(local_risk_score, bool)
        or not isinstance(local_risk_score, (int, float))
        or not math.isfinite(float(local_risk_score))
        or float(local_risk_score) < 0.0
    ):
        _record(
            SecurityVerdict.DENY_RISK,
            f"host {local_host_id!r}: invalid local_risk_score={local_risk_score!r}",
        )
        risk = 1.0
    else:
        risk = float(local_risk_score)

    eps = float(token["epsilon_sec"])
    if bool(local_quarantined) or risk >= DEFAULT_QUARANTINE_THRESHOLD:
        _record(
            SecurityVerdict.DENY_QUARANTINE,
            f"host {local_host_id!r}: quarantined at launch "
            f"(local_quarantined={bool(local_quarantined)}, risk={risk:.6g})",
        )
    elif risk > eps:
        _record(
            SecurityVerdict.DENY_RISK,
            f"host {local_host_id!r}: local risk {risk:.6g} exceeds "
            f"epsilon_sec={eps:g} at launch (wire TOCTOU)",
        )

    token_tier = str(token["actor_tier"])
    allowed_tiers = token.get("allowed_tiers")
    if str(local_tier) != token_tier:
        _record(
            SecurityVerdict.DENY_RESIDENCY,
            f"host {local_host_id!r}: local tier {local_tier!r} differs from "
            f"certified token tier {token_tier!r}",
        )
    elif allowed_tiers is not None and str(local_tier) not in set(allowed_tiers):
        _record(
            SecurityVerdict.DENY_RESIDENCY,
            f"host {local_host_id!r}: local tier {local_tier!r} outside "
            f"residency allow-list {list(allowed_tiers)}",
        )

    max_rss = token.get("max_fused_rss_mb")
    if max_rss is not None and local_memory_max_mb is not None:
        if (
            isinstance(local_memory_max_mb, bool)
            or not isinstance(local_memory_max_mb, (int, float))
        ):
            _record(
                SecurityVerdict.DENY_NO_ACTOR,
                f"host {local_host_id!r}: malformed local_memory_max_mb={local_memory_max_mb!r}",
            )
        else:
            mem_cap = float(local_memory_max_mb)
            if math.isnan(mem_cap) or mem_cap <= 0.0:
                _record(
                    SecurityVerdict.DENY_NO_ACTOR,
                    f"host {local_host_id!r}: non-positive memory.max={mem_cap!r} MB",
                )
            elif math.isfinite(mem_cap) and float(max_rss) > mem_cap:
                _record(
                    SecurityVerdict.DENY_NO_ACTOR,
                    f"host {local_host_id!r}: fused peak RSS {float(max_rss):.1f} MB "
                    f"exceeds actor memory.max {mem_cap:.1f} MB",
                )

    return PrecommitOutcome(
        allowed=verdict == SecurityVerdict.ALLOW,
        verdict=verdict,
        reasons=tuple(reasons),
        elapsed_ms=_elapsed_ms(started),
    )


def darpan_physical_session_validate(
    placement: Mapping[str, str],
    state: ContinuumState,
    *,
    simulated_session_overhead_ms: float = 0.0,
) -> dict[str, Any]:
    """Darpan native Physical Session validator baseline.

    Implements Darpan's native ``Valid(a, S_t')`` check scope:
      1. Host presence / liveness in ``state``;
      2. Capability / tier availability (``tier in TIERS``, ``cpu_cores > 0``,
         ``service_rate > 0``);
      3. Resource capacity check (``memory_utilization < 1.0`` and
         ``queue_backlog_ms <= capacity_ms`` when finite).

    Explicitly omits FogBus6's security-plane and residency checks: streaming
    SIEM risk score ``r_j <= epsilon_sec``, sticky SIEM quarantine, container
    image signature checks, and per-vertex PHI tier residency masks.
    """
    started = perf_counter()
    if isinstance(placement, Placement):
        assignment: Mapping[str, str] = placement.assignment
    elif isinstance(placement, Mapping):
        assignment = placement
    else:
        raise PrecommitError(
            f"placement must be a Mapping or Placement, got {type(placement).__name__}"
        )
    if not isinstance(state, ContinuumState):
        raise PrecommitError(
            f"state must be a ContinuumState, got {type(state).__name__}"
        )
    overhead = _non_negative_finite(
        simulated_session_overhead_ms, "simulated_session_overhead_ms"
    )
    host_set = set(assignment.values())
    if not host_set:
        raise PrecommitError("placement assigns no hosts")
    hosts = list(host_set) if len(host_set) == 1 else sorted(host_set)

    reasons: list[str] = []
    verdict = SecurityVerdict.ALLOW
    node_by_id = state._node_by_id
    for host_id in hosts:
        node = node_by_id.get(host_id)
        if node is None:
            if verdict == SecurityVerdict.ALLOW:
                verdict = SecurityVerdict.DENY_NO_ACTOR
            reasons.append(
                f"host {host_id!r}: absent from Darpan physical session state"
            )
            continue
        if node.tier not in TIERS or node.cpu_cores <= 0 or node.service_rate <= 0.0:
            if verdict == SecurityVerdict.ALLOW:
                verdict = "deny_capability"
            reasons.append(
                f"host {host_id!r}: unavailable capability/tier "
                f"(tier={node.tier!r}, cores={node.cpu_cores}, mu={node.service_rate})"
            )
            continue
        if (
            node.memory_utilization >= 1.0
            or (
                math.isfinite(node.capacity_ms)
                and node.queue_backlog_ms > node.capacity_ms
            )
        ):
            if verdict == SecurityVerdict.ALLOW:
                verdict = "deny_capacity"
            reasons.append(
                f"host {host_id!r}: resource capacity exhausted "
                f"(mem_util={node.memory_utilization:.3f}, "
                f"queue_ms={node.queue_backlog_ms:.3f}, "
                f"capacity_ms={node.capacity_ms:.3f})"
            )

    local_ms = _elapsed_ms(started)
    return {
        "allowed": verdict == SecurityVerdict.ALLOW,
        "verdict": verdict,
        "reasons": reasons,
        "local_check_ms": local_ms,
        "simulated_session_overhead_ms": overhead,
        "elapsed_ms": local_ms + overhead,
        "checked_hosts": hosts,
        "scope": ["host_presence", "capability_tier", "resource_capacity"],
        "omitted_checks": [
            "siem_risk_score",
            "siem_quarantine",
            "image_signature",
            "phi_tier_residency",
        ],
    }

"""The plug-and-verify intelligence contract.

FogBus6 treats *every* intelligent component as an untrusted proponent. A DRL
policy, an LLM advisor, a symbolic tuner and a human operator all connect
through the two protocols below, and none of them is permitted to affect
physical execution until `Pramana` and `Darpan` have certified what it proposes.

The split is deliberate and is the architectural claim of the paper:

``ActionPolicyPlugin``
    Fast loop. Chooses a placement for one DAG against a shielded action mask.
    Deterministic budget: single-digit milliseconds. **An LLM never runs here.**

``SpecAdvisorPlugin``
    Slow loop. Proposes a :class:`~fogbus6_core.contracts.ControlSpec` — reward
    weights, thresholds, tier masks — and repairs it when certification rejects
    it. Asynchronous, may take seconds, and its output is inert until certified.

Because the two protocols share nothing but the contract types, a component can
be replaced without touching the runtime. That is the "plug" half. The "verify"
half lives in :mod:`fogbus6_core.intelligence.verifier_loop`, and it is the same
loop for all of them: propose, certify, repair, or refuse.

Why protocols and not an abstract base class: a plugin author — including one
writing an LLM prompt — should not have to import the runtime to be compatible.
Anything with the right methods is a plugin, and the conformance check in
:func:`check_action_plugin` / :func:`check_spec_plugin` fails loudly with a
message that names the missing method.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ..contracts import (
    CertificateReport,
    ContinuumDigest,
    ControlSpec,
    TwinSnapshot,
)

__all__ = [
    "ActionPolicyPlugin",
    "SpecAdvisorPlugin",
    "PluginKind",
    "PluginMetadata",
    "check_action_plugin",
    "check_spec_plugin",
    "PluginContractError",
    "AdvisorCallError",
    "AdvisorTransportError",
    "AdvisorReplyError",
]


class PluginContractError(TypeError):
    """Raised when an object claims to be a plugin but does not satisfy it."""


class AdvisorCallError(RuntimeError):
    """An advisor call did not produce a specification and did not decline.

    The protocol has exactly three outcomes for a call, and they must not be
    conflated:

    * **a specification** — the advisor has an answer;
    * **a decline** (``None``) — the advisor has no answer *by decision*: the
      model refused, the symbolic tuner cannot repair a separability failure, a
      recorded transcript stops here. A decline is a model/advisor action and is
      replayed as one;
    * **a call failure** — this exception. The transport was lost (DNS, TLS,
      HTTP, timeout, a truncated reply) or the reply could not be read as a
      specification at all. Nothing was decided; the session did not happen.

    Before this type existed, the LLM advisor converted every transport
    exception into ``None``, so a campaign that never reached the model was
    indistinguishable from a model that refused, and the lost calls replayed as
    declines. ``failure_kind`` is the machine-readable discriminator the
    verifier loop, the E6 driver and the envelope record.
    """

    #: ``"transport_failure"`` or ``"reply_rejected"``.
    failure_kind = "call_failure"

    def __init__(
        self,
        message: str,
        *,
        context: str = "",
        phase: str = "",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.context = str(context)
        self.phase = str(phase)
        self.retryable = bool(retryable)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe record for an experiment envelope."""
        return {
            "kind": self.failure_kind,
            "error": type(self).__name__,
            "message": str(self),
            "context": self.context,
            "phase": self.phase,
            "retryable": self.retryable,
        }


class AdvisorTransportError(AdvisorCallError):
    """The transport raised: the call was lost before any reply existed."""

    failure_kind = "transport_failure"


class AdvisorReplyError(AdvisorCallError):
    """A reply arrived but could not be read as a specification.

    Raised only after the advisor has already spent its own diagnostic repair
    call on the malformed reply; a first-offence shape error is repaired
    in-place, not raised (see ``LLMSpecAdvisorPlugin``).
    """

    failure_kind = "reply_rejected"


@runtime_checkable
class ActionPolicyPlugin(Protocol):
    """Fast-loop placement proposer.

    Implementations must be *pure* with respect to the digest they are handed:
    they may keep internal state (a policy network, a counter) but must not read
    live runtime objects. That keeps a plugin testable offline and keeps the
    runtime's mutable registries out of third-party code.
    """

    def select_action(
        self,
        digest: ContinuumDigest,
        shielded_action_mask: Sequence[bool],
    ) -> int:
        """Return the index of the chosen actor.

        ``shielded_action_mask`` has one entry per host in ``digest.hosts``, in
        the same order; ``False`` means the shield has already ruled that host
        out and the plugin must not choose it. Returning a masked index is a
        contract violation the runtime is expected to reject, not to repair.
        """
        ...

    def observe_transition(
        self,
        transition: Any,
        is_virtual: bool,
    ) -> None:
        """Feed back one transition. ``is_virtual`` marks twin-generated data."""
        ...


@runtime_checkable
class SpecAdvisorPlugin(Protocol):
    """Slow-loop controller-specification proposer.

    ``propose_spec`` is called with an operator intent or a SIEM alert and a
    snapshot; it returns a candidate specification or ``None`` when it declines.
    ``repair_spec`` receives the failing certificate and the round number and
    must return a revised specification. It is always called with the *previous*
    failure attached, because a repairer that cannot see why it failed is just a
    random restarter.
    """

    def propose_spec(
        self,
        context: str,
        snapshot: TwinSnapshot,
    ) -> ControlSpec | None:
        ...

    def repair_spec(
        self,
        failed_spec: ControlSpec,
        certificate: CertificateReport,
        iteration: int,
    ) -> ControlSpec | None:
        ...


class PluginKind:
    """Labels recorded alongside a proposal, for the provenance trail."""

    DRL = "drl"
    HEURISTIC = "heuristic"
    LLM = "llm"
    CACHED_LLM = "cached_llm"
    SYMBOLIC = "symbolic"
    HUMAN = "human"
    FOUNDATION = "foundation"

    ALL = (DRL, HEURISTIC, LLM, CACHED_LLM, SYMBOLIC, HUMAN, FOUNDATION)


@dataclass(frozen=True, slots=True)
class PluginMetadata:
    """What a plugin advertises about itself.

    ``deterministic`` is load-bearing for reproducibility claims: an LLM advisor
    is not deterministic, so any experiment that includes one must also include
    its `CachedLLMTracePlugin` replay in order for an independent reader to reproduce the
    run without network access.
    """

    name: str
    kind: str
    deterministic: bool
    requires_network: bool = False
    reference: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("plugin name must be non-empty")
        if self.kind not in PluginKind.ALL:
            raise ValueError(
                f"unknown plugin kind {self.kind!r}; expected one of {list(PluginKind.ALL)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "deterministic": self.deterministic,
            "requires_network": self.requires_network,
            "reference": self.reference,
            "notes": self.notes,
        }


def _missing(obj: Any, names: Sequence[str]) -> list[str]:
    absent = []
    for name in names:
        member = getattr(obj, name, None)
        if member is None or not callable(member):
            absent.append(name)
    return list(absent)


def check_action_plugin(candidate: Any) -> Any:
    """Validate a fast-loop plugin, or raise naming what is missing."""
    absent = _missing(candidate, ("select_action", "observe_transition"))
    if absent:
        raise PluginContractError(
            f"{type(candidate).__name__} is not an ActionPolicyPlugin: missing "
            f"{absent}. It must implement select_action(digest, shielded_action_mask) "
            f"and observe_transition(transition, is_virtual)."
        )
    return candidate


def check_spec_plugin(candidate: Any) -> Any:
    """Validate a slow-loop plugin, or raise naming what is missing."""
    absent = _missing(candidate, ("propose_spec", "repair_spec"))
    if absent:
        raise PluginContractError(
            f"{type(candidate).__name__} is not a SpecAdvisorPlugin: missing "
            f"{absent}. It must implement propose_spec(context, snapshot) and "
            f"repair_spec(failed_spec, certificate, iteration)."
        )
    return candidate

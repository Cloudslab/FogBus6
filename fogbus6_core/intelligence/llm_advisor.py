"""LLM specification advisors, and the cache that makes them reproducible.

Two plugins, and the relationship between them is the point:

:class:`LLMSpecAdvisorPlugin`
    Talks to any OpenAI-compatible endpoint (hosted, Ollama, vLLM) and asks for a
    :class:`~fogbus6_core.contracts.ControlSpec` as structured JSON. It proposes;
    it never decides. Its output is inert until `Pramana` certifies it.

:class:`CachedLLMTracePlugin`
    Replays recorded responses with no network, no API key and no latency. Every
    experiment that uses a live model must also publish a cache, or an independent reader
    cannot reproduce the run — and an unreproducible comparison between an LLM
    and a ten-line tuner is not evidence of anything.

The transport is injected rather than imported. That is what keeps this module
importable without an HTTP client, testable without a network, and honest about
what it depends on: the advisor knows nothing about OpenAI's SDK, only that
something turns a prompt and a JSON schema into a JSON object.

Three outcomes, never two
=========================

A call to an advisor has exactly three possible outcomes, and conflating them is
a measurement bug rather than a style choice:

``ControlSpec``
    The advisor answered.
``None``
    The advisor **declined**: it has no answer by decision. A model refusing, the
    symbolic tuner declining a separability repair, a recorded transcript that
    stops at this round. A decline is a decision and is replayed as one.
:class:`~fogbus6_core.intelligence.plugin.AdvisorCallError`
    The call **failed**: the transport was lost (DNS, TLS, HTTP, timeout) or the
    reply could not be read as a specification at all. Nothing was decided, and
    the session did not happen.

Before this distinction existed, ``propose_spec`` and ``repair_spec`` did
``try: ... except Exception: return None``, so a campaign whose key had expired
was recorded as a model that refused, appeared in the manuscript's ``declined``
column, and replayed as a decline. The advisor now counts and retains every
transport exception (``transport_failures``), raises ``AdvisorTransportError``
when the transport raises, and raises ``AdvisorReplyError`` only after it has
spent its own diagnostic repair call on a malformed reply.

The recording grammar
=====================

:class:`RecordingTransport` and :class:`CachedLLMTracePlugin` share one record
grammar, and it is the recording — not the live run's own outcomes — that the
replay is built from. One record per transport call::

    {"call": 7,                 # 1-based ordinal of the call
     "context": "<operator intent>",
     "kind": "proposal" | "repair",
     "iteration": 0,            # the loop iteration passed to repair_spec
     "prompt": "<exact prompt sent>",
     "reply": {...},            # the JSON object the transport returned
     "spec": {...} | None}      # the ControlSpec the advisor derived from reply

The published cache file is a **document**, not a bare list::

    {"format": "fogbus6-llm-cache/1",
     "transport": "live" | "scripted",
     "model": "deepseek-flash",
     "temperature": 0.0,
     "max_tokens": 8192,
     "counts": {"calls": 43, "exchanges": 41, "failures": 2},
     "exchanges": [ ...records... ],
     "failures": [ ...transport failures, with their prompts and exceptions... ]}

``CachedLLMTracePlugin(document)`` accepts that document, a bare list of those
records, **or** the original ``{prompt, reply}`` exchange log the campaign
published first: the legacy form is upgraded by re-deriving ``context``, ``kind``
and ``iteration`` from the prompt and parsing each recorded reply with the same
parser the live advisor used (that is how an already-published cache becomes
replayable without a model). A hand-written list of
``{"context", "kind", "iteration", "spec"}`` records stays supported too.

Because the replay re-derives each specification from the recorded *reply*, the
replay is not a copy of the live outcome: it can disagree with it, and when it
does, the E6 driver's decision condition (c) fails. A cache record that has no
reply (a lost call) is recorded as a failure and **not** replayed as an answer;
the plugin tracks it in ``integrity``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..contracts import (
    PHYSICAL_TERMS,
    SHAPING_TERMS,
    TIERS,
    CertificateReport,
    ControlSpec,
    TwinSnapshot,
)
from .plugin import (
    AdvisorCallError,
    AdvisorReplyError,
    AdvisorTransportError,
    PluginKind,
    PluginMetadata,
)
from .verifier_loop import CertificatePolicy

__all__ = [
    "LLMTransport",
    "LLMSpecAdvisorPlugin",
    "CachedLLMTracePlugin",
    "RecordingTransport",
    "LLMResponseError",
    "LLMReplyRejected",
    "ModelDeclined",
    "AdvisorCallError",
    "AdvisorTransportError",
    "AdvisorReplyError",
    "CONTROL_SPEC_SCHEMA",
    "CACHE_FORMAT",
    "REPLY_REPAIR_ATTEMPTS",
    "parse_exchange_prompt",
    "reply_to_spec_fields",
    "cache_records",
]

#: Version tag of the published cache document. Bumped when the record grammar
#: changes; the plugin refuses a document from a different major format rather
#: than guessing at its fields.
CACHE_FORMAT = "fogbus6-llm-cache/1"

#: How many extra calls the advisor spends on a malformed reply before it gives
#: up and raises :class:`LLMReplyRejected`. One: the second call carries the
#: exact diagnosis, and a model that cannot answer a stated schema violation
#: twice is a reply failure, not a reason to burn the certification budget.
REPLY_REPAIR_ATTEMPTS = 1


class LLMResponseError(ValueError):
    """A model reply cannot be read as a ControlSpec (the parser's own error)."""


class ModelDeclined(Exception):
    """The transport reports that the model has no reply: a *decline*.

    A transport cannot return ``None`` — its contract is
    ``complete(prompt, schema) -> JSON object`` — so a recorded or scripted
    session that simply stops needs a typed way to say "no answer, by decision".
    It exists because the alternative was worse: the E6 scripted transport used
    to raise ``IndexError`` when its transcript ran out, and the advisor's
    ``except Exception: return None`` converted that into the same decline a real
    model refusal produced. That was the right *classification* for the wrong
    *reason* — indistinguishable from a lost call.

    Raising this is the transport asserting a decision, not a fault:
    :class:`LLMSpecAdvisorPlugin` returns ``None`` (the protocol's decline) and
    the recording stores a ``decline`` record, so a replay ends in the same round
    as the live session.
    """

    def __init__(self, reason: str = "") -> None:
        super().__init__(reason or "the model declined to answer")


class LLMReplyRejected(AdvisorReplyError, LLMResponseError):
    """The reply stayed invalid after the advisor's diagnostic repair call.

    Both an :class:`AdvisorCallError` (so the verifier loop, the E6 driver and
    the envelope can classify the cell as a call failure rather than a decline)
    and an :class:`LLMResponseError` (so a caller written against the old parser
    error keeps catching it).
    """


#: Every key a reply may carry. The schema advertises ``additionalProperties:
#: false``; the advisor enforces it, because an ignored key is an instruction the
#: model was told it could give and then silently did not get.
REPLY_KEYS: frozenset[str] = frozenset(
    {
        "weights_physical",
        "weights_shaping",
        "time_scale_ms",
        "epsilon_sec",
        "epsilon_load",
        "queue_gate_ms",
        "tier_mask",
        "routing_margin_eta",
        "rationale",
    }
)

#: JSON Schema for the object the model is asked to emit. Kept as a plain dict
#: so it can be sent to any provider, including one that has never heard of the
#: runtime.
#:
#: The two weight objects enumerate their permitted term names. ``ControlSpec``
#: itself accepts any non-negative term name, but the certifier raises on a name
#: outside :data:`~fogbus6_core.contracts.PHYSICAL_TERMS` /
#: :data:`~fogbus6_core.contracts.SHAPING_TERMS` — so a schema that invites a
#: free-form name invites a reply that kills the certification cell. Constraining
#: it here fixes that at the source; ``reply_to_spec_fields`` re-checks it,
#: because a provider is free to ignore the schema it was given.
CONTROL_SPEC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["weights_physical"],
    "properties": {
        "weights_physical": {
            "type": "object",
            "description": "Non-negative weights on the physical objective terms.",
            "properties": {
                term: {"type": "number", "minimum": 0.0}
                for term in PHYSICAL_TERMS
            },
            "additionalProperties": False,
            "minProperties": 1,
        },
        "weights_shaping": {
            "type": "object",
            "description": (
                "Optional auxiliary terms. These are audited: if they dominate "
                "the physical objective the specification is rejected."
            ),
            "properties": {
                term: {"type": "number", "minimum": 0.0}
                for term in SHAPING_TERMS
            },
            "additionalProperties": False,
        },
        "time_scale_ms": {"type": "number", "minimum": 0.001},
        "epsilon_sec": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "epsilon_load": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "queue_gate_ms": {"type": "number", "minimum": 0.0},
        "tier_mask": {
            "type": "object",
            "description": "Task class -> tiers on which it may run.",
            "additionalProperties": {
                "type": "array",
                "items": {"type": "string", "enum": list(TIERS)},
            },
        },
        "routing_margin_eta": {"type": "number"},
        "rationale": {
            "type": "string",
            "description": "One or two sentences explaining the choice.",
        },
    },
    "additionalProperties": False,
}


class LLMTransport(Protocol):
    """Anything that turns (prompt, schema) into a JSON object."""

    def complete(self, prompt: str, schema: Mapping[str, Any]) -> Mapping[str, Any]:
        ...


# ---------------------------------------------------------------------------
# reply parsing: one parser, shared by the live advisor and the replay loader
# ---------------------------------------------------------------------------


def _number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LLMResponseError(
            f"{field_name} must be a number, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise LLMResponseError(f"{field_name} must be finite, got {number!r}")
    return number


def _ratio(value: Any, field_name: str) -> float:
    number = _number(value, field_name)
    if not 0.0 <= number <= 1.0:
        raise LLMResponseError(f"{field_name} must lie in [0, 1], got {number}")
    return number


def _weights(
    payload: Mapping[str, Any], key: str, vocabulary: Sequence[str]
) -> dict[str, float]:
    raw = payload.get(key)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise LLMResponseError(
            f"{key} must be a JSON object mapping term names to numbers, got "
            f"{type(raw).__name__}"
        )
    weights: dict[str, float] = {}
    for term, value in raw.items():
        name = str(term)
        if name not in vocabulary:
            raise LLMResponseError(
                f"{key} names the unknown term {name!r}; the only permitted "
                f"terms are {list(vocabulary)}. An unknown term is rejected, "
                "not ignored."
            )
        weight = _number(value, f"{key}[{name!r}]")
        if weight < 0.0:
            raise LLMResponseError(
                f"{key}[{name!r}] must be non-negative, got {weight}"
            )
        weights[name] = weight
    return weights


def reply_to_spec_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one model reply against the specification vocabulary.

    Returns the ``ControlSpec`` field dict (everything but ``spec_id``,
    ``provenance`` and ``iteration``). Raises :class:`LLMResponseError` with a
    diagnosis the model can act on, so a malformed reply costs a repair call
    instead of aborting the cell inside the certifier.

    The rules are the certifier's, not a second opinion: term names come from
    :data:`~fogbus6_core.contracts.PHYSICAL_TERMS` /
    :data:`~fogbus6_core.contracts.SHAPING_TERMS`, and tier names from
    :data:`~fogbus6_core.contracts.TIERS`.
    """
    if not isinstance(payload, Mapping):
        raise LLMResponseError(
            f"expected a JSON object, got {type(payload).__name__}"
        )
    unknown = sorted(str(key) for key in payload if str(key) not in REPLY_KEYS)
    if unknown:
        raise LLMResponseError(
            f"reply carries unknown key(s) {unknown}; permitted keys are "
            f"{sorted(REPLY_KEYS)}"
        )
    if "weights_physical" not in payload:
        raise LLMResponseError(
            "reply is missing the required field 'weights_physical'; got keys "
            f"{sorted(str(key) for key in payload)}"
        )
    physical = _weights(payload, "weights_physical", PHYSICAL_TERMS)
    if not physical:
        raise LLMResponseError("weights_physical must contain at least one term")
    if not any(weight > 0.0 for weight in physical.values()):
        raise LLMResponseError(
            "weights_physical must have at least one positive weight; all "
            f"weights are zero ({dict(physical)})"
        )
    shaping = _weights(payload, "weights_shaping", SHAPING_TERMS)
    fields: dict[str, Any] = {
        "weights_physical": physical,
        "weights_shaping": shaping,
    }
    if "time_scale_ms" in payload:
        time_scale = _number(payload["time_scale_ms"], "time_scale_ms")
        if time_scale <= 0.0:
            raise LLMResponseError(
                f"time_scale_ms must be positive, got {time_scale}"
            )
        fields["time_scale_ms"] = time_scale
    if "epsilon_sec" in payload:
        fields["epsilon_sec"] = _ratio(payload["epsilon_sec"], "epsilon_sec")
    if "epsilon_load" in payload:
        fields["epsilon_load"] = _ratio(payload["epsilon_load"], "epsilon_load")
    if "queue_gate_ms" in payload:
        queue_gate = _number(payload["queue_gate_ms"], "queue_gate_ms")
        if queue_gate < 0.0:
            raise LLMResponseError(
                f"queue_gate_ms must be non-negative, got {queue_gate}"
            )
        fields["queue_gate_ms"] = queue_gate
    if "routing_margin_eta" in payload:
        fields["routing_margin_eta"] = _number(
            payload["routing_margin_eta"], "routing_margin_eta"
        )
    if "tier_mask" in payload:
        raw_mask = payload["tier_mask"]
        if not isinstance(raw_mask, Mapping):
            raise LLMResponseError(
                "tier_mask must be a JSON object mapping a task, a class or "
                f"\"*\" to a list of tiers, got {type(raw_mask).__name__}"
            )
        mask: dict[str, tuple[str, ...]] = {}
        for key, tiers in raw_mask.items():
            label = str(key)
            if not label:
                raise LLMResponseError("tier_mask keys must be non-empty")
            if isinstance(tiers, (str, bytes)) or not isinstance(tiers, Sequence):
                raise LLMResponseError(
                    f"tier_mask[{label!r}] must be a list of tiers, got "
                    f"{type(tiers).__name__}"
                )
            values = tuple(str(tier) for tier in tiers)
            invalid = sorted({tier for tier in values if tier not in TIERS})
            if invalid:
                raise LLMResponseError(
                    f"tier_mask[{label!r}] names unknown tier(s) {invalid}; the "
                    f"permitted tiers are {list(TIERS)}"
                )
            mask[label] = values
        fields["tier_mask"] = mask
    return fields


def _build_spec(
    payload: Mapping[str, Any],
    *,
    spec_id: str,
    provenance: str,
    iteration: int,
) -> ControlSpec:
    return ControlSpec(
        spec_id=spec_id,
        provenance=provenance,
        iteration=iteration,
        **reply_to_spec_fields(payload),
    )


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------


def _system_prompt() -> str:
    return (
        "You are configuring a computing-continuum scheduler. Reply with a single "
        "JSON object and nothing else. The object may contain only these keys, "
        "and inside them only these term names:\n"
        f"- weights_physical: an object using exactly the terms "
        f"{', '.join(PHYSICAL_TERMS)}. Values are non-negative and at least one "
        "is positive. Any other term name is rejected and fails the request.\n"
        "- weights_shaping: optional, an object using exactly the terms "
        f"{', '.join(SHAPING_TERMS)}. They are audited against the physical "
        "objective and rejected if they dominate it.\n"
        "- epsilon_load and epsilon_sec: ratios in [0, 1]; larger values admit "
        "more placements.\n"
        "- tier_mask: optional, mapping a task name, a task class or the "
        f"wildcard \"*\" to a list of tiers drawn from {', '.join(TIERS)}. Use "
        "\"*\" unless the intent names a task or class exactly: a mask key that "
        "matches no task and no class is rejected rather than ignored.\n"
        "Choose values that will survive the audit rather than values that merely "
        "look reasonable."
    )


def _proposal_prompt(context: str, snapshot: TwinSnapshot) -> str:
    hosts = snapshot.state.nodes
    lines = [
        f"Operator intent: {context}",
        "",
        f"Continuum: {len(hosts)} actors, generation {snapshot.state.generation}.",
    ]
    for node in hosts:
        trust = "trusted" if node.trusted else "UNTRUSTED"
        lines.append(
            f"  {node.host_id} ({node.tier}) rate {node.service_rate:.2f} "
            f"cores {node.cpu_cores} util {node.cpu_utilization:.2f} {trust}"
        )
    if snapshot.security.quarantined:
        lines.append(f"Quarantined actors: {sorted(snapshot.security.quarantined)}")
    lines.append("")
    lines.append("Produce the ControlSpec JSON now.")
    return "\n".join(lines)


def _repair_prompt(
    context: str,
    failed: ControlSpec,
    certificate: CertificateReport,
    policy: CertificatePolicy,
) -> str:
    """The diagnosis, with the thresholds the loop actually enforces.

    The thresholds come from the ``policy`` in force, not from a literal in this
    string. The campaign's policy sets ``shield_yield_min`` from a measured pilot
    (0.15 on W2); a prompt that told the model "must be >= 0.95" while the
    certifier accepted 0.15 spent repair rounds on a condition nothing can meet
    on a multi-actor continuum (the structural cap is ``(steps-1)/steps``).
    """
    failures = "; ".join(certificate.failures) or "unspecified rejection"
    separability = (
        "the placement range must clear the detection floor"
        if policy.require_separable
        else "separability is not required by this policy"
    )
    return (
        f"Operator intent: {context}\n\n"
        f"Your previous specification was rejected.\n"
        f"  kappa (shaping dominance) = {certificate.kappa:.6g}  "
        f"(must be <= {policy.kappa_max:.6g})\n"
        f"  rho (rank alignment)      = {certificate.rho:.6g}  "
        f"(must be >= {policy.rho_min:.4g})\n"
        f"  shield yield              = {certificate.shield_yield:.6g}  "
        f"(must be >= {policy.shield_yield_min:.4g}; {separability})\n"
        f"  reasons: {failures}\n\n"
        f"Previous weights_shaping = {dict(failed.weights_shaping)}\n"
        f"Previous epsilon_load = {failed.epsilon_load}, epsilon_sec = {failed.epsilon_sec}\n\n"
        "Return a corrected ControlSpec JSON. If the failure is that the placement "
        "range is below the detection floor, say so in the rationale: no choice of "
        "weights can change that.\n"
    )


def _reply_diagnostic_prompt(error: Exception) -> str:
    return (
        f"Your previous reply could not be accepted: {error}\n"
        "Reply again with a single JSON object. Use only the keys "
        f"{sorted(REPLY_KEYS)}; weights_physical must use only "
        f"{list(PHYSICAL_TERMS)}, weights_shaping only {list(SHAPING_TERMS)}, and "
        f"every tier_mask value must be drawn from {list(TIERS)}."
    )


#: Marker the repair prompt starts with; used to recover ``kind`` from a prompt
#: when a cache was recorded before the grammar carried it.
REPAIR_MARKER = "Your previous specification was rejected."
INTENT_MARKER = "Operator intent: "


def parse_exchange_prompt(prompt: str) -> tuple[str, str]:
    """Recover ``(context, kind)`` from a recorded prompt.

    This is the upgrade path for a published ``{prompt, reply}`` cache: the
    prompt already names the operator intent and says whether it is a proposal or
    a repair. Raises :class:`LLMResponseError` when neither marker is present,
    rather than inventing a key that would silently replay against the wrong
    intent.
    """
    if not isinstance(prompt, str):
        raise LLMResponseError(
            f"a recorded prompt must be a string, got {type(prompt).__name__}"
        )
    kind = "repair" if REPAIR_MARKER in prompt else "proposal"
    index = prompt.find(INTENT_MARKER)
    if index < 0:
        raise LLMResponseError(
            "a recorded prompt does not name an operator intent; cannot be "
            "replayed"
        )
    rest = prompt[index + len(INTENT_MARKER):]
    context = rest.split("\n", 1)[0].strip()
    if not context:
        raise LLMResponseError("a recorded prompt names an empty operator intent")
    return context, kind


# ---------------------------------------------------------------------------
# the recording transport
# ---------------------------------------------------------------------------


@dataclass
class RecordingTransport:
    """Wrap a transport and record every exchange, with what the replay needs.

    The recording is the artefact: :class:`CachedLLMTracePlugin` is built from
    it, so it has to carry more than ``(prompt, reply)``. Each exchange records
    the operator intent, whether it was a proposal or a repair, the repair
    iteration, the exact prompt, the raw reply and the specification the advisor
    derived from it. Failed calls are recorded in :attr:`failures` — a call that
    never reached the model is part of the session's history, not an absence from
    it.

    ``LLMSpecAdvisorPlugin`` annotates the next call through :meth:`note_call`
    and publishes the parsed spec through :meth:`note_spec`; a transport wrapped
    by some other advisor still records the prompt and reply, with the context
    recovered from the prompt (see :func:`parse_exchange_prompt`).
    """

    inner: LLMTransport
    exchanges: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    #: What produced the recording: ``"live"``, ``"scripted"``, ...
    transport: str = "recording"
    #: The model name, for the cache document.
    model: str = "unspecified"
    #: Sampling parameters. ``None`` means the transport does not sample (a
    #: scripted table), which the document states rather than omits.
    temperature: float | None = None
    max_tokens: int | None = None
    _pending: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _repairs: dict[str, int] = field(default_factory=dict, init=False, repr=False)

    # -- annotation hooks used by LLMSpecAdvisorPlugin --------------------

    def note_call(
        self, *, context: str, kind: str, iteration: int, model: str = ""
    ) -> None:
        """Record which logical call the next ``complete`` belongs to."""
        self._pending = {
            "context": str(context),
            "kind": str(kind),
            "iteration": int(iteration),
            "model": str(model),
        }

    def note_spec(self, spec: ControlSpec) -> None:
        """Attach the specification the advisor parsed from the last reply."""
        if self.exchanges:
            self.exchanges[-1]["spec"] = spec.to_dict()

    def note_reply_error(self, failure: AdvisorCallError) -> None:
        """Attach a reply rejection to the last exchange."""
        if self.exchanges:
            self.exchanges[-1]["reply_error"] = failure.to_dict()

    # -- the transport protocol ------------------------------------------

    def complete(self, prompt: str, schema: Mapping[str, Any]) -> Mapping[str, Any]:
        pending = self._pending
        self._pending = None
        if pending is None:
            pending = self._derive_pending(prompt)
        call = len(self.exchanges) + len(self.failures) + 1
        try:
            reply = self.inner.complete(prompt, schema)
        except ModelDeclined as declined:
            # A decline is a decision, so it is recorded as one: the cache must
            # end the replay in the same round the live session ended.
            self.exchanges.append(
                {
                    "call": call,
                    "context": pending["context"],
                    "kind": "decline",
                    "phase": pending["kind"],
                    "iteration": pending["iteration"],
                    "model": pending.get("model", ""),
                    "prompt": prompt,
                    "reply": None,
                    "decline": str(declined),
                    "spec": None,
                }
            )
            raise
        except Exception as exc:
            self.failures.append(
                {
                    "call": call,
                    **pending,
                    "prompt": prompt,
                    "error": type(exc).__name__,
                    "message": str(exc),
                }
            )
            raise
        record: dict[str, Any] = {
            "call": call,
            **pending,
            "prompt": prompt,
            "reply": dict(reply) if isinstance(reply, Mapping) else reply,
            "spec": None,
        }
        if not isinstance(reply, Mapping):
            record["reply_error"] = {
                "kind": AdvisorReplyError.failure_kind,
                "error": "AdvisorReplyError",
                "message": (
                    "the transport returned "
                    f"{type(reply).__name__}, not a JSON object"
                ),
            }
        self.exchanges.append(record)
        return reply

    def _derive_pending(self, prompt: str) -> dict[str, Any]:
        """Fallback annotation for a transport wrapped by a foreign advisor."""
        try:
            context, kind = parse_exchange_prompt(prompt)
        except LLMResponseError:
            context, kind = "", "proposal"
        iteration = 0
        if kind == "repair":
            iteration = self._repairs.get(context, 0)
            self._repairs[context] = iteration + 1
        else:
            self._repairs[context] = 0
        return {
            "context": context,
            "kind": kind,
            "iteration": iteration,
            "model": "",
        }

    # -- artefacts --------------------------------------------------------

    def to_records(self) -> list[dict[str, Any]]:
        """The exchanges, as a plain list (back-compatible accessor)."""
        return list(self.exchanges)

    def to_cache_document(self) -> dict[str, Any]:
        """The self-describing cache a reader can replay without a model."""
        temperature = self.temperature
        if temperature is None:
            temperature = getattr(self.inner, "temperature", None)
        max_tokens = self.max_tokens
        if max_tokens is None:
            max_tokens = getattr(self.inner, "max_tokens", None)
        model = self.model
        if model in ("", "unspecified"):
            model = str(getattr(self.inner, "model", model) or model)
        return {
            "format": CACHE_FORMAT,
            "transport": self.transport,
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "counts": {
                "calls": len(self.exchanges) + len(self.failures),
                "exchanges": len(self.exchanges),
                "failures": len(self.failures),
                "specs": sum(
                    1 for exchange in self.exchanges if exchange.get("spec")
                ),
            },
            "exchanges": list(self.exchanges),
            "failures": list(self.failures),
        }


# ---------------------------------------------------------------------------
# the live advisor
# ---------------------------------------------------------------------------


class LLMSpecAdvisorPlugin:
    """Slow-loop advisor backed by a language model."""

    metadata = PluginMetadata(
        name="llm-spec-advisor",
        kind=PluginKind.LLM,
        deterministic=False,
        requires_network=True,
        reference="fogbus6_core.intelligence.llm_advisor",
        notes="Requires an OpenAI-compatible endpoint; pair with CachedLLMTracePlugin.",
    )

    def __init__(
        self,
        transport: LLMTransport,
        *,
        model_name: str = "unspecified",
        spec_prefix: str = "llm",
        policy: CertificatePolicy | None = None,
    ) -> None:
        if not hasattr(transport, "complete"):
            raise TypeError("transport must implement complete(prompt, schema)")
        self._transport = transport
        self._model_name = model_name
        self._spec_prefix = spec_prefix
        #: The acceptance policy the repair prompt quotes. Without one the
        #: prompt would have to hard-code thresholds, which is how it came to
        #: tell the model "shield yield must be >= 0.95" while the loop enforced
        #: a measured 0.15.
        self._policy = policy if policy is not None else CertificatePolicy()
        self._round = 0
        self._context = ""
        #: Transport calls that raised, with their prompts. Retained, never
        #: dropped: a lost call is evidence about the session.
        self.transport_failures: list[dict[str, Any]] = []
        #: Replies that stayed unusable after the diagnostic repair call.
        self.reply_failures: list[dict[str, Any]] = []
        #: Malformed first replies that the diagnostic call repaired. These are
        #: not failures — they cost one call and are recorded for transparency.
        self.reply_repairs: list[dict[str, Any]] = []
        #: Transport calls attempted (including failures and reply repairs).
        self.calls = 0
        #: Calls the transport answered with a decline signal (a transcript that
        #: stops). Recorded so a decline can be told from a lost call.
        self.declines: list[dict[str, Any]] = []

    # -- inspection -------------------------------------------------------

    @property
    def policy(self) -> CertificatePolicy:
        return self._policy

    @property
    def call_failures(self) -> int:
        return len(self.transport_failures) + len(self.reply_failures)

    def reset_failure_log(self) -> None:
        self.transport_failures.clear()
        self.reply_failures.clear()
        self.reply_repairs.clear()
        self.declines.clear()
        self.calls = 0

    # -- recording hooks (duck-typed; RecordingTransport implements them) --

    def _note_call(self, *, context: str, kind: str, iteration: int) -> None:
        hook = getattr(self._transport, "note_call", None)
        if callable(hook):
            hook(
                context=context,
                kind=kind,
                iteration=iteration,
                model=self._model_name,
            )

    def _publish_spec(self, spec: ControlSpec) -> None:
        hook = getattr(self._transport, "note_spec", None)
        if callable(hook):
            hook(spec)

    def _publish_reply_error(self, failure: AdvisorCallError) -> None:
        hook = getattr(self._transport, "note_reply_error", None)
        if callable(hook):
            hook(failure)

    # -- protocol ---------------------------------------------------------

    def propose_spec(self, context: str, snapshot: TwinSnapshot) -> ControlSpec | None:
        self._round += 1
        self._context = context
        prompt = f"{_system_prompt()}\n\n{_proposal_prompt(context, snapshot)}"
        return self._call_and_parse(
            prompt,
            context=context,
            kind="proposal",
            iteration=0,
            spec_iteration=0,
        )

    def repair_spec(
        self,
        failed_spec: ControlSpec,
        certificate: CertificateReport,
        iteration: int,
    ) -> ControlSpec | None:
        prompt = (
            f"{_system_prompt()}\n\n"
            f"{_repair_prompt(self._context, failed_spec, certificate, self._policy)}"
        )
        return self._call_and_parse(
            prompt,
            context=self._context,
            kind="repair",
            iteration=iteration,
            spec_iteration=iteration + 1,
        )

    # -- internals --------------------------------------------------------

    def _spec_id(self, spec_iteration: int) -> str:
        return f"{self._spec_prefix}-{self._round}-{spec_iteration}"

    def _provenance(self) -> str:
        return f"{PluginKind.LLM}:{self._model_name}"

    def _transmit(
        self,
        prompt: str,
        *,
        context: str,
        kind: str,
        iteration: int,
    ) -> Mapping[str, Any]:
        """One transport call. A raise is a *, not a decision."""
        self._note_call(context=context, kind=kind, iteration=iteration)
        self.calls += 1
        try:
            reply = self._transport.complete(prompt, CONTROL_SPEC_SCHEMA)
        except ModelDeclined:
            # A decision, not a fault: counted as a decline by the caller and
            # never as a transport failure.
            raise
        except Exception as exc:  # noqa: BLE001 - every transport failure counts
            failure = AdvisorTransportError(
                f"{type(exc).__name__}: {exc}",
                context=context,
                phase=kind,
                retryable=bool(getattr(exc, "retryable", False)),
            )
            self.transport_failures.append(
                {
                    **failure.to_dict(),
                    "phase": kind,
                    "iteration": iteration,
                    "prompt": prompt,
                    "origin": type(exc).__name__,
                }
            )
            raise failure from exc
        return reply

    def _call_and_parse(
        self,
        prompt: str,
        *,
        context: str,
        kind: str,
        iteration: int,
        spec_iteration: int,
    ) -> ControlSpec | None:
        spec_id = self._spec_id(spec_iteration)
        try:
            reply = self._transmit(
                prompt, context=context, kind=kind, iteration=iteration
            )
        except ModelDeclined as declined:
            # The transport asserted a decision, not a fault: this is the
            # protocol's decline, and the loop will report it as one.
            self.declines.append(
                {
                    "context": context,
                    "phase": kind,
                    "iteration": iteration,
                    "reason": str(declined),
                }
            )
            return None
        try:
            spec = _build_spec(
                reply,
                spec_id=spec_id,
                provenance=self._provenance(),
                iteration=spec_iteration,
            )
        except ValueError as error:
            spec = self._repair_reply(
                prompt,
                error,
                context=context,
                kind=kind,
                iteration=iteration,
                spec_id=spec_id,
                spec_iteration=spec_iteration,
            )
        self._publish_spec(spec)
        return spec

    def _repair_reply(
        self,
        prompt: str,
        error: ValueError,
        *,
        context: str,
        kind: str,
        iteration: int,
        spec_id: str,
        spec_iteration: int,
    ) -> ControlSpec:
        """Spend one call telling the model what was wrong with its reply.

        A shape error is the model's mistake to correct, so it must cost a call
        rather than the whole certification cell: the certifier raises on an
        unknown weight term and that exception used to escape the transport
        guard and abort the intent. After ``REPLY_REPAIR_ATTEMPTS`` the reply is
        a call failure (:class:`LLMReplyRejected`), never a decline.
        """
        self.reply_repairs.append(
            {
                "context": context,
                "phase": kind,
                "iteration": iteration,
                "diagnosis": str(error),
            }
        )
        retry_prompt = f"{prompt}\n\n{_reply_diagnostic_prompt(error)}"
        last_error: Exception = error
        for _ in range(REPLY_REPAIR_ATTEMPTS):
            try:
                reply = self._transmit(
                    retry_prompt,
                    context=context,
                    kind=kind,
                    iteration=iteration,
                )
            except AdvisorTransportError as transport_error:
                # The diagnosis against the reply stands; the retry never landed.
                failure = LLMReplyRejected(
                    f"{error} (the diagnostic retry was lost: {transport_error})",
                    context=context,
                    phase=kind,
                )
                self.reply_failures.append(failure.to_dict())
                self._publish_reply_error(failure)
                raise failure from error
            except ModelDeclined as declined:
                failure = LLMReplyRejected(
                    f"{error} (the model declined to correct it: {declined})",
                    context=context,
                    phase=kind,
                )
                self.reply_failures.append(failure.to_dict())
                self._publish_reply_error(failure)
                raise failure from error
            try:
                return _build_spec(
                    reply,
                    spec_id=spec_id,
                    provenance=self._provenance(),
                    iteration=spec_iteration,
                )
            except ValueError as second:
                last_error = second
        failure = LLMReplyRejected(
            f"{last_error} (after {REPLY_REPAIR_ATTEMPTS} diagnostic retry call(s); "
            f"first diagnosis: {error})",
            context=context,
            phase=kind,
        )
        self.reply_failures.append(failure.to_dict())
        self._publish_reply_error(failure)
        raise failure from last_error


# ---------------------------------------------------------------------------
# recording -> replayable records (the one grammar both sides share)
# ---------------------------------------------------------------------------


def _specs_agree(parsed: Mapping[str, Any], recorded: Mapping[str, Any]) -> bool:
    """Field-wise comparison of two spec dicts, ignoring the schema tag.

    ``ControlSpec.to_dict`` carries ``schema_version``; a cache published by an
    earlier runtime does not, and earlier caches may also omit ``queue_gate_ms``
    (whose default is ``0.0``). Missing backward-compatible defaults must not
    turn an otherwise exact recording into a mismatch — while every field the
    replay actually uses is compared.
    """
    ignore = {"schema_version"}
    left = {key: value for key, value in parsed.items() if key not in ignore}
    right = {key: value for key, value in recorded.items() if key not in ignore}
    left.setdefault("queue_gate_ms", 0.0)
    right.setdefault("queue_gate_ms", 0.0)
    return left == right


def cache_records(
    source: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    spec_prefix: str = "llm",
    model: str = "unspecified",
) -> list[dict[str, Any]]:
    """Normalise a cache document (or bare record list) into replay records.

    Accepted inputs, all producing the same record shape:

    * a cache document with ``exchanges`` (the published form);
    * a list of exchange records carrying ``prompt``/``reply``;
    * the legacy ``{prompt, reply}`` exchange log the campaign published first,
      upgraded by deriving ``context``/``kind`` from the prompt and re-parsing
      the reply with :func:`reply_to_spec_fields`;
    * a hand-written list of ``{"context", "kind", "iteration", "spec"}``
      records.

    Each returned record carries ``context``, ``kind``, ``iteration``,
    ``spec`` (a dict or ``None``) and ``integrity`` — one of ``parsed``,
    ``recorded`` (hand-written, no reply to check it against), ``mismatch``
    (the reply re-parses to a *different* spec than the recorded one),
    ``decline`` or ``failed`` (no usable answer).
    """
    if isinstance(source, Mapping):
        exchanges = source.get("exchanges")
        if exchanges is None:
            raise LLMResponseError(
                "a cache document must carry an 'exchanges' list; the legacy "
                "form is a bare list of {prompt, reply} records"
            )
        model = str(source.get("model") or model)
    else:
        exchanges = source
    if isinstance(exchanges, (str, bytes)) or not isinstance(exchanges, Sequence):
        raise LLMResponseError(
            f"cache exchanges must be a list, got {type(exchanges).__name__}"
        )

    provenance = f"{PluginKind.LLM}:{model}"
    records: list[dict[str, Any]] = []
    propose_round: dict[str, int] = {}
    repairs_seen: dict[str, int] = {}
    global_proposals = 0
    for index, exchange in enumerate(exchanges, start=1):
        if not isinstance(exchange, Mapping):
            raise LLMResponseError(
                f"cache record {index} is a {type(exchange).__name__}, not an object"
            )
        context = exchange.get("context")
        kind = exchange.get("kind")
        if context is None or kind is None:
            prompt = exchange.get("prompt")
            derived_context, derived_kind = parse_exchange_prompt(prompt)
            context = derived_context if context is None else context
            kind = derived_kind if kind is None else kind
        context = str(context)
        kind = str(kind)
        if kind not in ("proposal", "repair", "decline"):
            raise LLMResponseError(
                f"cache record {index} has unknown kind {kind!r}; expected "
                "'proposal', 'repair' or 'decline'"
            )
        record: dict[str, Any] = {
            "call": int(exchange.get("call", index)),
            "context": context,
            "kind": kind,
            "iteration": int(exchange.get("iteration", 0)),
            "prompt": exchange.get("prompt"),
            "reply": exchange.get("reply"),
            "spec": None,
            "integrity": "failed",
        }
        if kind == "decline":
            record["integrity"] = "decline"
            records.append(record)
            continue

        # -- identity ---------------------------------------------------
        if kind == "proposal":
            global_proposals += 1
            propose_round[context] = global_proposals
            default_iteration = 0
            repair_ordinal = 0
        else:
            repair_ordinal = repairs_seen.get(context, 0)
            repairs_seen[context] = repair_ordinal + 1
            default_iteration = repair_ordinal
        if exchange.get("iteration") is None:
            record["iteration"] = default_iteration
        iteration = record["iteration"]
        spec_iteration = 0 if kind == "proposal" else iteration + 1
        round_no = propose_round.get(context, global_proposals)

        recorded_spec = exchange.get("spec")
        reply = exchange.get("reply")
        if recorded_spec is not None:
            if not isinstance(recorded_spec, Mapping):
                raise LLMResponseError(
                    f"cache record {index} has a non-object 'spec'"
                )
            # Identity comes from the recorded spec; the *content* is always
            # re-derived from the reply below, so a hand-edited cache cannot
            # change what the replay proposes.
            spec_id = str(
                recorded_spec.get("spec_id")
                or f"{spec_prefix}-{round_no}-{spec_iteration}"
            )
            spec_provenance = str(recorded_spec.get("provenance") or provenance)
            spec_iteration = int(recorded_spec.get("iteration", spec_iteration))
        else:
            spec_id = f"{spec_prefix}-{round_no}-{spec_iteration}"
            spec_provenance = provenance
        if exchange.get("reply_error") is not None:
            # An unreadable call is not an answer; keeping the spec (if any)
            # would let the replay answer a call the session did not.
            record["integrity"] = "failed"
            records.append(record)
            continue
        if reply is None:
            if recorded_spec is None:
                record["integrity"] = "failed"
                records.append(record)
                continue
            # A hand-written (or spec-only) record: there is no reply to
            # re-derive from, so the recorded spec is used as written — after
            # validating it, so a hand-edited cache cannot smuggle a malformed
            # ControlSpec into the replay.
            try:
                spec = ControlSpec.from_dict(recorded_spec)
            except (KeyError, TypeError, ValueError) as error:
                record["integrity"] = "failed"
                record["diagnosis"] = f"recorded spec is malformed: {error}"
                records.append(record)
                continue
            record["spec"] = spec.to_dict()
            record["integrity"] = "recorded"
            records.append(record)
            continue
        reply = dict(reply) if isinstance(reply, Mapping) else reply
        record["reply"] = reply
        if not isinstance(reply, Mapping):
            record["integrity"] = "failed"
            records.append(record)
            continue
        try:
            spec = _build_spec(
                reply,
                spec_id=spec_id,
                provenance=spec_provenance,
                iteration=spec_iteration,
            )
        except LLMResponseError as error:
            record["integrity"] = "failed"
            record["diagnosis"] = str(error)
            records.append(record)
            continue
        record["spec"] = spec.to_dict()
        if recorded_spec is not None:
            record["integrity"] = (
                "parsed"
                if _specs_agree(spec.to_dict(), recorded_spec)
                else "mismatch"
            )
        else:
            record["integrity"] = "parsed"
        records.append(record)
    return records


# ---------------------------------------------------------------------------
# the replay
# ---------------------------------------------------------------------------


class CachedLLMTracePlugin:
    """Replay a recorded LLM trajectory with no network at all.

    The cache is keyed by (context, round): a proposal for a given intent, then
    the first repair, the second, and so on. Keys are strings so a cache can be
    written by hand when a model is unavailable.

    Three rules make "the replay reproduces the live session exactly" a claim
    rather than a hope:

    * the specifications are re-derived from the recorded **replies** with the
      same parser the live advisor used, and a recorded ``spec`` is checked
      against that derivation — the replay is built from the recording, not from
      the live run's own certified outcomes, so it can disagree with them (and
      condition (c) of the E6 decision can fail);
    * a round the recorded advisor **declined** to repair is recorded as a
      decline and replayed as ``None``. A cache that answers a call the recorded
      session never answered is fabricating advisor output, which is exactly the
      failure this component is supposed to rule out;
    * a call the recording **could not answer** — a transport failure, a reply
      that stayed unparseable, a round with no record at all — is a cache miss
      and returns ``None`` as well. A lost call is not an answer: replaying it as
      a decline is what made a null session pass E6's exactness condition.

    ``integrity`` reports what the loader found, so a driver can gate on it:
    ``records``, ``parsed``, ``verified``, ``mismatches``, ``unanswered``,
    ``reply_repairs``, ``recorded_failures`` and ``complete`` (True when the
    document is non-empty, internally consistent and free of recorded failures).
    """

    metadata = PluginMetadata(
        name="cached-llm-trace",
        kind=PluginKind.CACHED_LLM,
        deterministic=True,
        requires_network=False,
        reference="fogbus6_core.intelligence.llm_advisor",
        notes="Deterministic replay of a recorded LLM session; the reproducibility path.",
    )

    def __init__(
        self,
        records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        fallback: ControlSpec | None = None,
        spec_prefix: str = "llm",
        model: str = "unspecified",
    ) -> None:
        self._proposals: dict[str, ControlSpec] = {}
        self._repairs: dict[tuple[str, int], ControlSpec] = {}
        self._declines: set[tuple[str, int]] = set()
        self.cache_meta: dict[str, Any] = {}
        if isinstance(records, Mapping):
            self.cache_meta = {
                "format": records.get("format"),
                "transport": records.get("transport"),
                "model": records.get("model"),
                "temperature": records.get("temperature"),
                "max_tokens": records.get("max_tokens"),
                "counts": dict(records.get("counts") or {}),
                "failures": list(records.get("failures") or ()),
            }
            model = str(records.get("model") or model)
        normalised = cache_records(records, spec_prefix=spec_prefix, model=model)

        answered: dict[tuple[str, int], dict[str, Any]] = {}
        failed: dict[tuple[str, int], dict[str, Any]] = {}
        mismatches: list[dict[str, Any]] = []
        for record in normalised:
            context = record["context"]
            kind = record["kind"]
            iteration = record["iteration"]
            key = (context, iteration)
            if kind == "decline":
                self._declines.add(key)
                continue
            spec_dict = record["spec"]
            if spec_dict is None:
                failed.setdefault(key, record)
                continue
            spec = ControlSpec.from_dict(spec_dict)
            answered[key] = record
            if record["integrity"] == "mismatch":
                mismatches.append(
                    {
                        "call": record["call"],
                        "context": context,
                        "kind": kind,
                        "iteration": iteration,
                        "note": (
                            "the recorded spec differs from the spec re-parsed "
                            "from the recorded reply"
                        ),
                    }
                )
            if kind == "proposal":
                self._proposals[context] = spec
            else:
                self._repairs[key] = spec
        self._fallback = fallback
        self._context = ""
        #: Calls the replay was asked to answer and the recording could not:
        #: a missing round, or a recorded call that carried no usable reply.
        #: Filled while the replay runs, so a driver can tell "the recording
        #: reproduced the session" from "the recording had no answer here".
        self.misses: list[dict[str, Any]] = []
        superseded = [record for key, record in failed.items() if key in answered]
        self.integrity: dict[str, Any] = {
            "records": len(normalised),
            "parsed": sum(1 for record in normalised if record["spec"] is not None),
            "failed_attempts": len(failed),
            "mismatches": mismatches,
            "unanswered": [
                {
                    "context": key[0],
                    "iteration": key[1],
                    "kind": record["kind"],
                    "call": record["call"],
                }
                for key, record in failed.items()
                if key not in answered
            ],
            "declines": len(self._declines),
            "reply_repairs": len(superseded),
        }
        recorded_failures = len(self.cache_meta.get("failures") or ())
        self.integrity["recorded_failures"] = recorded_failures
        self.integrity["complete"] = bool(
            normalised
            and not self.integrity["unanswered"]
            and not mismatches
            and recorded_failures == 0
        )

    def propose_spec(self, context: str, snapshot: TwinSnapshot) -> ControlSpec | None:
        self._context = context
        spec = self._proposals.get(context, self._fallback)
        if spec is None and self._fallback is None:
            self.misses.append({"context": context, "kind": "proposal", "iteration": 0})
        return spec

    def repair_spec(
        self,
        failed_spec: ControlSpec,
        certificate: CertificateReport,
        iteration: int,
    ) -> ControlSpec | None:
        key = (self._context, iteration)
        if key in self._declines:
            return None
        spec = self._repairs.get(key)
        if spec is None:
            self.misses.append(
                {"context": self._context, "kind": "repair", "iteration": iteration}
            )
        return spec

    def reset_misses(self) -> None:
        """Forget the misses of a previous replay (a driver replays per cell)."""
        self.misses.clear()

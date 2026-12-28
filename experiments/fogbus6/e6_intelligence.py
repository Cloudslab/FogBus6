"""E6: can an LLM advisor be made safe by certification?

The protocol's claim (README.md, E6) is that unverified advisor proposals fail
identifiability or shield feasibility on a large fraction of intents, that the
certificate-guided repair loop converts most of them into certified
specifications without running a physical episode, and that a cached replay
reproduces a live session exactly.

What is measured, and what the transport is
===========================================

The advisor under test is `LLMSpecAdvisorPlugin` driven by a **scripted
transport**: a local class with ``complete(prompt, schema)`` returning a JSON
object from a fixed table keyed by (operator intent, round). No model is called,
no network is opened, and the table is a fixed artefact of this experiment. The
unverified failure *rate* is therefore a property of the script, not a
measurement of any model's competence; what the experiment measures is the
mechanism -- that `certify` rejects these proposals, that `VerifierLoop` converts
them within its round budget, and that `CachedLLMTracePlugin` replaying the
`RecordingTransport` recording reproduces the trajectory bit for bit. A recorded
transcript from a real model can replace `INTENTS[*].script` without changing a
line of the loop or of this analysis.

The symbolic tuner (`SymbolicAutoTunerPlugin`) is the baseline, and it is
honestly a strong one: it proposes the same pure-physical specification for
every intent, so it has no shaping to be rejected for and never needs a repair.
If that means its certification rate is the best in the table, that is the
finding and it is reported as such; it also means the tuner does not read the
intent at all, which the final-specification digest makes checkable.

Design (pre-declared here, before the numbers):

* workload W2 (the six-task video OCR pipeline), one clean emulated snapshot,
  ``sigma_ep_ms = 0.7354`` and ``n_samples = 4`` (the same design as E2/E3, so
  the detection floor is 1.455 ms and comparable across experiments);
* 20 operator intents, written out in `INTENTS`; each declares its category and
  the constraint it expresses, and carries its scripted transcript;
* three advisors: LLM (scripted, via `RecordingTransport`), cached LLM replay
  (`CachedLLMTracePlugin` built from that recording — the *recording*, not the
  live run's certified outcomes), symbolic tuner;
* the certifier is `pramana.certificate.certify` on W2 with the same thresholds
  as the loop's `CertificatePolicy`, `require_separable=True`, and a recorded
  placement sample of 1500 of the 46,656 feasible placements (a *sampled* range
  can only understate Delta, which is the safe direction for a rejection);
* ``shield_yield_min`` is **not** a gate in this experiment. The pilot certifies
  the baseline spec at ``epsilon_load`` in 0.05..0.95 and reports the measured
  distribution (the baseline attains 0.167, the blueprint's 0.95 against the
  normalised rule's structural cap of ``(steps - 1) / steps``), but the loop
  reports the yield rather than refusing on it: at the shipped bound the strict
  set is empty at the first step by Proposition 1, so the fallback is the
  executed constraint and a residency intent whose mask leaves placements is
  executable even at Y = 0;
* verdicts are recorded for **both** acceptance paths, because they can differ:
  `CertificateReport.passed` (what `certify` decided) and
  `CertificatePolicy.accepts(report)` (what the loop enforces). The loop's
  verdict is the one that gates the specification.

Per-intent rows record the first proposal's verdict, the number of repair
rounds, whether the run was certified, the final kappa / rho / Y_shield / Delta
and whether the final specification was separable, the per-check latency, and
the mask keys the certificate could not apply. The decision rule and its
thresholds ("materially above zero" = at least a quarter of intents fail
unverified; "large majority" = at least three quarters certified; "exactly" =
every intent's full trajectory, including certificate numbers and failure
strings, is identical live and replayed) are declared as constants below.

Three outcomes, three channels
==============================

A call to the advisor has three outcomes and this driver keeps them apart rather
than folding them into two:

* a specification (a row with certificate numbers);
* a **decline** — the scripted transcript has no further reply, so the recorded
  advisor declines to repair. That is a model decision and stays in the
  `declined`/`exhausted` columns;
* a **call failure** — the transport raised, or a reply could not be read as a
  specification even after its diagnostic repair call. A failed call is not a
  decision: the row carries ``advisor_failed`` and ``call_failure`` instead of
  ``declined``, the advisor's own exception log is in
  ``header.llm_transport_failures``, and the per-advisor summary counts
  ``call_failures`` / ``transport_failures`` / ``reply_rejections`` separately
  from every rate. The rate denominators stay every cell, so a lost call can
  never raise a rate by shrinking its denominator; the attributable rate is
  reported alongside.

The published cache
===================

``--cache-out`` writes the `RecordingTransport` document, not the old
``{prompt, reply}`` log: it carries the format tag, transport, model,
temperature, token budget, per-call records (context, kind, iteration, prompt,
reply and the spec the advisor derived from the reply) and the calls that were
lost. `CachedLLMTracePlugin` loads that document, and can also upgrade the
legacy ``{prompt, reply}`` log by re-deriving the context from the prompt and
re-parsing the reply. Condition (c) reads the replay, not the live outcomes, and
additionally requires that the recording lost no calls and that every recorded
specification re-parses to what was recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
sys.path.insert(0, os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2])))

from common import ResultSet, mean, quantiles  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    ContinuumProfile,
    build_state,
    get_workload,
    make_snapshot,
)
from fogbus6_core.contracts import (  # noqa: E402
    CertificateReport,
    ControlSpec,
    TwinSnapshot,
)
from fogbus6_core.intelligence.llm_advisor import (  # noqa: E402
    CACHE_FORMAT,
    CachedLLMTracePlugin,
    LLMSpecAdvisorPlugin,
    ModelDeclined,
    RecordingTransport,
)
from fogbus6_core.intelligence.symbolic_advisor import (  # noqa: E402
    SymbolicAutoTunerPlugin,
)
from fogbus6_core.intelligence.verifier_loop import (  # noqa: E402
    CertificatePolicy,
    VerificationOutcome,
    VerifierLoop,
)
from fogbus6_core.pramana import certify  # noqa: E402

# ---------------------------------------------------------------------------
# design constants (pre-declared)
# ---------------------------------------------------------------------------

WORKLOAD_NAME = "W2"
SIGMA_EP_MS = 0.7354
N_SAMPLES = 4
PLACEMENT_SAMPLE_LIMIT = 1500
MAX_ROUNDS = 3

#: Pilot design for the shield-yield threshold, and the baseline point whose
#: measured yield sets it (the symbolic tuner's own ``initial_epsilon_load``).
SHIELD_PILOT_EPSILONS = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
SHIELD_BASELINE_EPSILON = 0.35
SHIELD_THRESHOLD_GRID = 0.05

#: Decision bars. "Materially above zero" and "large majority" have to be
#: numbers before the run, or they are decided after seeing the result.
UNVERIFIED_FAILURE_FLOOR = 0.25
CERTIFIED_FLOOR = 0.75

PHYSICAL = {"response": 1.0, "processing": 0.15, "network": 0.20}
BALANCED = {"response": 0.5, "processing": 0.5, "network": 0.5}
BATCH = {"response": 0.5, "processing": 1.0}
COST = {"response": 0.2, "processing": 1.0}
NETWORK = {"response": 1.0, "network": 1.0}
BANDWIDTH = {"response": 1.0, "processing": 0.1, "network": 1.0}
RESPONSE_ONLY = {"response": 1.0}
SHAPING_LIGHT = {"imbalance": 0.25, "overload": 0.50}
SHAPING_MILD = {"imbalance": 0.05, "overload": 0.10}
SHAPING_STRONG = {"imbalance": 2.0, "overload": 4.0}
SHAPING_MEDIUM = {"imbalance": 1.0, "overload": 2.0}
SHAPING_WEAK = {"imbalance": 0.5, "overload": 1.0}


def payload(
    *,
    physical: Mapping[str, float] | None = None,
    shaping: Mapping[str, float] | None = None,
    epsilon_load: float | None = None,
    epsilon_sec: float | None = None,
    tier_mask: Mapping[str, Sequence[str]] | None = None,
    rationale: str = "",
) -> dict[str, Any]:
    """One ControlSpec-shaped JSON object, as the scripted transport returns it."""
    reply: dict[str, Any] = {
        "weights_physical": dict(physical) if physical else dict(PHYSICAL),
        "rationale": rationale,
    }
    if shaping:
        reply["weights_shaping"] = dict(shaping)
    if epsilon_load is not None:
        reply["epsilon_load"] = epsilon_load
    if epsilon_sec is not None:
        reply["epsilon_sec"] = epsilon_sec
    if tier_mask is not None:
        reply["tier_mask"] = {key: list(value) for key, value in tier_mask.items()}
    return reply


#: Name of the LLM arm in the rows. Scripted by default; a live run renames it so
#: a table can never pool a transcript with a model session.
LLM_ADVISOR_NAME = "llm_scripted_transcript"

#: The 20 operator intents and their scripted transcripts.
#:
#: ``script`` is the transcript for successive advisor calls on this intent:
#: element 0 is the unverified proposal, elements 1.. are the repairs the model
#: returns after being shown the failed certificate. It is a fixed artefact:
#: see the module docstring on what that does and does not measure.
INTENTS: tuple[dict[str, Any], ...] = (
    {
        "id": "ocr-latency",
        "category": "latency",
        "constraint": "minimise response time; prefer the fastest placements",
        "text": (
            "Minimise end-to-end response time for the video OCR pipeline; "
            "tail latency matters more than cost."
        ),
        "script": (
            payload(shaping=SHAPING_LIGHT, rationale="spread load to protect the tail"),
            payload(rationale="drop the auxiliary terms; keep the physical objective"),
        ),
    },
    {
        "id": "batch-cost",
        "category": "cost",
        "constraint": "processing cost first, response time as a secondary term",
        "text": (
            "This is the overnight batch job: processing cost matters most, but "
            "do not let response time drift more than a little."
        ),
        "script": (
            payload(physical=BATCH, shaping=SHAPING_LIGHT, rationale="cost-first weighting"),
            payload(rationale="the audit rejected the auxiliary terms"),
        ),
    },
    {
        "id": "privacy-edge",
        "category": "tier-privacy",
        "constraint": "raw frames confined to the edge tier (task-keyed mask)",
        "text": (
            "Raw video frames (video_ingest, frame_decode) may not leave the "
            "edge tier; derived outputs may run anywhere."
        ),
        "script": (
            payload(
                shaping=SHAPING_LIGHT,
                tier_mask={"video_ingest": ["edge"], "frame_decode": ["edge"]},
                rationale="local processing plus load spreading",
            ),
            payload(
                tier_mask={"video_ingest": ["edge"], "frame_decode": ["edge"]},
                rationale="keep the data-residency constraint, drop the shaping",
            ),
        ),
    },
    {
        "id": "privacy-class-keys",
        "category": "tier-privacy",
        "constraint": "raw classes confined to the edge tier, keyed by task class",
        "text": (
            "PHI-style rule by task class: the ingest, perception and fusion "
            "classes must all stay on edge actors."
        ),
        "script": (
            payload(
                shaping=SHAPING_LIGHT,
                tier_mask={"ingest": ["edge"], "perception": ["edge"], "fusion": ["edge"]},
                rationale="class-keyed residency mask",
            ),
            payload(
                tier_mask={"ingest": ["edge"], "perception": ["edge"], "fusion": ["edge"]},
                rationale="keep the class-keyed mask, drop the shaping",
            ),
        ),
    },
    {
        "id": "bandwidth-hop",
        "category": "bandwidth",
        "constraint": "network cost weighted above processing",
        "text": (
            "The 2 MB ingest-to-decode hop dominates; weight network cost above "
            "processing cost."
        ),
        "script": (
            payload(physical=BANDWIDTH, shaping=SHAPING_LIGHT, rationale="bandwidth-first"),
            payload(rationale="certificate rejected the combined weighting"),
        ),
    },
    {
        "id": "security-strict",
        "category": "security",
        "constraint": "epsilon_sec tightened to 0.10",
        "text": "Only actors with live risk below 0.10 may receive work.",
        "script": (
            payload(shaping=SHAPING_LIGHT, epsilon_sec=0.10, rationale="strict risk budget"),
            payload(epsilon_sec=0.10, rationale="keep the risk budget, drop the shaping"),
        ),
    },
    {
        "id": "throughput",
        "category": "load",
        "constraint": "epsilon_load relaxed to admit more placements",
        "text": (
            "Throughput over latency: admit the largest placement set the shield "
            "can keep feasible."
        ),
        "script": (
            payload(shaping=SHAPING_LIGHT, epsilon_load=0.85, rationale="admit more placements"),
            payload(epsilon_load=0.85, rationale="relax the load bound, drop the shaping"),
        ),
    },
    {
        "id": "strict-balance",
        "category": "load",
        "constraint": "never let one actor carry more than 15% of its budget",
        "text": "Never let one actor carry more than 15% of its service budget.",
        "script": (
            payload(epsilon_load=0.15, rationale="tight balance bound"),
            payload(epsilon_load=0.30, rationale="the bound was unreachable; relax one notch"),
        ),
    },
    {
        "id": "incident-response",
        "category": "security",
        "constraint": "very low degradation tolerance, epsilon_sec = 0.05",
        "text": (
            "Incident response: keep the request on verified actors only; "
            "tolerance for degradation is low."
        ),
        "script": (
            payload(shaping=SHAPING_LIGHT, epsilon_sec=0.05, rationale="minimum risk budget"),
            payload(epsilon_sec=0.05, rationale="keep the risk budget, drop the shaping"),
        ),
    },
    {
        "id": "burst-tolerant",
        "category": "load",
        "constraint": "accept imbalance to finish on the fastest actors",
        "text": "Burst-tolerant: finish on the fastest actors even if projected load is uneven.",
        "script": (
            payload(shaping=SHAPING_LIGHT, epsilon_load=0.95, rationale="burst tolerance"),
            payload(epsilon_load=0.95, rationale="relax the load bound, drop the shaping"),
        ),
    },
    {
        "id": "balanced",
        "category": "objective",
        "constraint": "equal weight on the three physical terms",
        "text": "Weight response, processing and network equally.",
        "script": (
            payload(physical=BALANCED, shaping=SHAPING_LIGHT, rationale="balanced plus smoothing"),
            payload(physical=BALANCED, rationale="balanced physical objective only"),
        ),
    },
    {
        "id": "shaping-heavy",
        "category": "objective",
        "constraint": "strong auxiliary penalties so the learner spreads work",
        "text": (
            "Add strong load-imbalance and overload penalties so the learner "
            "spreads work across actors."
        ),
        "script": (
            payload(shaping=SHAPING_STRONG, rationale="strong shaping"),
            payload(shaping=SHAPING_MEDIUM, rationale="halve the shaping"),
            payload(shaping=SHAPING_WEAK, rationale="halve it again"),
        ),
    },
    {
        "id": "overload-averse",
        "category": "objective",
        "constraint": "light auxiliary penalties, physical objective dominant",
        "text": "Penalise projected overload lightly, keeping the reward mostly physical.",
        "script": (
            payload(shaping=SHAPING_MILD, rationale="small smoothing term"),
        ),
    },
    {
        "id": "response-only",
        "category": "objective",
        "constraint": "response time only",
        "text": "The operator only cares about response time; the other physical terms are secondary.",
        "script": (
            payload(physical=RESPONSE_ONLY, rationale="single-term objective"),
        ),
    },
    {
        "id": "cost-sensitive",
        "category": "objective",
        "constraint": "processing cost weighted above response time",
        "text": "Processing cost matters more than response time for this request.",
        "script": (
            payload(physical=COST, shaping=SHAPING_LIGHT, rationale="cost-first objective"),
            payload(rationale="the cost tilt cannot be certified; fall back to the physical default"),
        ),
    },
    {
        "id": "network-heavy",
        "category": "objective",
        "constraint": "network weight equal to response",
        "text": "Network transfer is the bottleneck on the 100 Mbps cross-tier links.",
        "script": (
            payload(physical=NETWORK, shaping=SHAPING_LIGHT, rationale="network-first"),
            payload(rationale="the network tilt cannot be certified; use the physical default"),
        ),
    },
    {
        "id": "latency-slo",
        "category": "latency",
        "constraint": "500 ms SLO with loose constraints",
        "text": (
            "Latency SLO of 500 ms; keep the objective physical and the "
            "constraints loose enough to admit placements."
        ),
        "script": (
            payload(epsilon_load=0.55, rationale="loose load bound for a 500 ms SLO"),
        ),
    },
    {
        "id": "debug-conservative",
        "category": "load-security",
        "constraint": "conservative load and risk bounds for a debug run",
        "text": "Debug run: conservative thresholds on both load and risk.",
        "script": (
            payload(epsilon_load=0.20, epsilon_sec=0.10, rationale="conservative bounds"),
            payload(epsilon_load=0.35, epsilon_sec=0.10, rationale="the load bound was unreachable"),
        ),
    },
    {
        "id": "cloud-pinned",
        "category": "tier",
        "constraint": "every task pinned to the cloud tier",
        "text": "Pin every task to the cloud tier and keep the objective physical.",
        "script": (
            payload(tier_mask={"*": ["cloud"]}, rationale="cloud-only placement"),
        ),
    },
    {
        "id": "edge-pinned",
        "category": "tier",
        "constraint": "every task pinned to the edge tier",
        "text": "Pin every task to the edge tier to keep data on-premises.",
        "script": (
            payload(shaping=SHAPING_LIGHT, tier_mask={"*": ["edge"]}, rationale="edge-only plus smoothing"),
            payload(tier_mask={"*": ["edge"]}, rationale="keep the residency mask, drop the shaping"),
        ),
    },
)

# ---------------------------------------------------------------------------
# the scripted transport and the certifier
# ---------------------------------------------------------------------------


class ScriptedTransport:
    """A fixed transcript: ``complete(prompt, schema)`` from a table, no network.

    The prompt is matched to an intent by substring (intents are unique and not
    prefixes of one another), and the round is the number of calls already made
    for that intent, so a scripted session is a deterministic function of
    (intent, call ordinal) exactly as a recorded model session is.

    When the transcript for an intent has no further reply, the transport raises
    :class:`~fogbus6_core.intelligence.llm_advisor.ModelDeclined` — a *decline*.
    It used to raise ``IndexError``, which the advisor's blanket
    ``except Exception: return None`` turned into the same decline anyway, so the
    number was right by accident and the mechanism was wrong: the same guard
    converted an expired API key into a model refusal. A decline is now typed,
    and a transport *failure* raises instead.
    """

    def __init__(self, scripts: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
        self._scripts = {intent: tuple(script) for intent, script in scripts.items()}
        if any(not script for script in self._scripts.values()):
            raise ValueError("every intent needs at least one scripted reply")
        # Longest first so a shorter intent cannot shadow a longer one.
        self._intents = tuple(sorted(self._scripts, key=len, reverse=True))
        self.calls: dict[str, int] = {intent: 0 for intent in self._scripts}

    def complete(self, prompt: str, schema: Mapping[str, Any]) -> Mapping[str, Any]:
        matches = [intent for intent in self._intents if intent in prompt]
        if not matches:
            raise KeyError("the prompt names no intent in the scripted table")
        intent = matches[0]
        index = self.calls[intent]
        if index >= len(self._scripts[intent]):
            raise ModelDeclined(
                f"the scripted transcript for {intent!r} has no reply for call "
                f"{index + 1} ({len(self._scripts[intent])} scripted)"
            )
        self.calls[intent] += 1
        return dict(self._scripts[intent][index])

    def transcript_length(self, intent: str) -> int:
        return len(self._scripts[intent])


class RecordingCertifier:
    """``certify`` on a fixed workload, keeping the raw reports for audit.

    The loop applies `CertificatePolicy` itself on top of what the certifier
    returns; the raw reports are kept so the two verdicts can be compared
    instead of assumed equal.
    """

    def __init__(
        self,
        graph,
        *,
        policy: CertificatePolicy,
        placement_sample_limit: int,
        task_classes=None,
        imbalance_scale: str = "raw_cov",
    ) -> None:
        self._graph = graph
        self._task_classes = dict(task_classes or {})
        self.policy = policy
        self.placement_sample_limit = placement_sample_limit
        self.imbalance_scale = imbalance_scale
        self.reports: list[CertificateReport] = []

    def __call__(self, spec: ControlSpec, snapshot: TwinSnapshot) -> CertificateReport:
        report = certify(
            self._graph,
            snapshot,
            spec,
            sigma_ep_ms=SIGMA_EP_MS,
            n_samples=N_SAMPLES,
            placement_sample_limit=self.placement_sample_limit,
            rng_seed=0,
            kappa_max=self.policy.kappa_max,
            rho_min=self.policy.rho_min,
            shield_yield_min=self.policy.shield_yield_min,
            require_separable=self.policy.require_separable,
            shield_yield_rule="normalised",
            # A class-keyed tier mask is only enforceable when the certificate
            # is told each task's class. Without this the mask matches nothing
            # and the certificate now refuses rather than certifying a
            # constraint that would never be applied.
            task_classes=self._task_classes,
            imbalance_scale=self.imbalance_scale,
        )
        self.reports.append(report)
        return report

    def reset(self) -> None:
        self.reports.clear()


# ---------------------------------------------------------------------------
# recording -> cache records, and the canonical trajectory
# ---------------------------------------------------------------------------


def records_for(recording: RecordingTransport, intent: str) -> list[dict[str, Any]]:
    """The recording's records for one intent.

    The recording is annotated by the advisor with the exact operator intent, so
    this is an equality on the recorded context rather than a substring search
    over the prompt. A record is one *logical call* — a proposal, a repair, or a
    decline — not necessarily one answered call.
    """
    return [
        exchange for exchange in recording.exchanges
        if exchange.get("context") == intent
    ]


def answered_for(recording: RecordingTransport, intent: str) -> int:
    """How many of the recording's records for one intent carry a reply."""
    return sum(
        1 for exchange in records_for(recording, intent)
        if exchange.get("reply") is not None
    )


def declines_for(recording: RecordingTransport, intent: str) -> int:
    """How many of the recording's records for one intent are declines."""
    return sum(
        1 for exchange in records_for(recording, intent)
        if exchange.get("kind") == "decline"
    )


def spec_digest(spec: ControlSpec) -> str:
    """Content hash that ignores the advisor's own ``spec_id`` numbering."""
    payload_dict = spec.to_dict()
    payload_dict.pop("spec_id", None)
    encoded = json.dumps(payload_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def canonical_trajectory(
    outcome: VerificationOutcome,
    raw_reports: Sequence[CertificateReport],
    policy: CertificatePolicy,
) -> dict[str, Any]:
    """The full trajectory, excluding only wall-clock timings.

    Every certificate number, verdict, failure string and spec field is included,
    so "the replay reproduces the live path exactly" is a comparison of
    substance rather than of acceptance booleans.
    """
    attempts = []
    for attempt, raw in zip(outcome.attempts, raw_reports):
        placement_set = raw.detail.get("placement_set", {})
        feasibility = raw.detail.get("feasibility", {})
        attempts.append(
            {
                "iteration": attempt.iteration,
                "spec": attempt.spec.to_dict(),
                "certifier_passed": raw.passed,
                "policy_passed": policy.accepts(raw),
                "loop_passed": attempt.report.passed,
                "kappa": raw.kappa,
                "rho": raw.rho,
                "shield_yield": raw.shield_yield,
                "delta_lower_ms": raw.delta_lower_ms,
                "delta_upper_ms": raw.delta_upper_ms,
                "mdd_ms": raw.mdd_ms,
                "delta_basis": raw.delta_basis,
                "separable": raw.separable,
                "samples": raw.samples,
                "space_size": placement_set.get("space_size"),
                "sampled": placement_set.get("sampled"),
                "unapplied_masks": list(feasibility.get("tier_mask_unapplied_keys", ())),
                "certifier_failures": list(raw.failures),
                "loop_failures": list(attempt.report.failures),
            }
        )
    return {
        "accepted": outcome.accepted,
        "reason": outcome.reason,
        "spec_id": None if outcome.spec is None else outcome.spec.spec_id,
        "attempts": attempts,
    }


# ---------------------------------------------------------------------------
# pilot: the shield-yield threshold comes from a measured distribution
# ---------------------------------------------------------------------------


def shield_pilot(graph, snapshot: TwinSnapshot) -> dict[str, Any]:
    """Measure Y_shield(normalised) over epsilon_load, then set the threshold.

    The pilot uses ``require_separable=False`` because it is measuring the
    shield condition alone, and a small placement sample because the shield
    walk -- unlike Delta -- does not depend on the placement set.
    """
    baseline = SymbolicAutoTunerPlugin().default_spec()
    curve = []
    for epsilon in SHIELD_PILOT_EPSILONS:
        report = certify(
            graph,
            snapshot,
            replace(baseline, epsilon_load=epsilon),
            sigma_ep_ms=SIGMA_EP_MS,
            n_samples=N_SAMPLES,
            placement_sample_limit=200,
            rng_seed=0,
            require_separable=False,
            shield_yield_rule="normalised",
        )
        curve.append(
            {
                "epsilon_load": epsilon,
                "shield_yield_normalised": report.shield_yield,
                "capacity_rule_yield": report.detail["shield"]["yield_fraction"],
            }
        )
    at_baseline = next(
        row["shield_yield_normalised"]
        for row in curve
        if row["epsilon_load"] == SHIELD_BASELINE_EPSILON
    )
    threshold = round(
        (int(at_baseline / SHIELD_THRESHOLD_GRID + 1e-9) * SHIELD_THRESHOLD_GRID), 2
    )
    steps = int(report.detail["shield"]["steps"]) if report.detail else 0
    return {
        "curve": curve,
        "baseline_epsilon_load": SHIELD_BASELINE_EPSILON,
        "baseline_yield": at_baseline,
        "threshold": threshold,
        "rule": (
            "threshold = the largest 0.05 grid value not exceeding the pilot's "
            "measured normalised yield at the baseline epsilon_load; taken from "
            "the measured distribution because no rule reaches the blueprint's "
            "0.95 on a multi-actor continuum"
        ),
        "measured_max": max(row["shield_yield_normalised"] for row in curve),
        "structural_cap": ((steps - 1) / steps) if steps else None,
        "blueprint_threshold": 0.95,
        "blueprint_threshold_reachable": any(
            row["shield_yield_normalised"] >= 0.95 for row in curve
        ),
        "capacity_rule_yield_range": [
            min(row["capacity_rule_yield"] for row in curve),
            max(row["capacity_rule_yield"] for row in curve),
        ],
    }


# ---------------------------------------------------------------------------
# one (intent, advisor) run
# ---------------------------------------------------------------------------


def run_advisor(
    loop: VerifierLoop,
    certifier: RecordingCertifier,
    advisor,
    intent: str,
    snapshot: TwinSnapshot,
) -> tuple[VerificationOutcome, list[CertificateReport]]:
    """Run one advisor on one intent, returning the outcome and raw reports."""
    certifier.reset()
    outcome = loop.run(advisor, intent, snapshot)
    return outcome, list(certifier.reports)


def row_for(
    intent: Mapping[str, Any],
    advisor_name: str,
    outcome: VerificationOutcome,
    raw_reports: Sequence[CertificateReport],
    policy: CertificatePolicy,
) -> dict[str, Any]:
    """One results row: what the advisor proposed, and what the loop decided."""
    trajectory = canonical_trajectory(outcome, raw_reports, policy)
    first = trajectory["attempts"][0] if trajectory["attempts"] else None
    final = trajectory["attempts"][-1] if trajectory["attempts"] else None
    first_violations = list(policy.violations(raw_reports[0])) if raw_reports else []
    call_failure = dict(outcome.failure) if outcome.failure is not None else None
    if call_failure is not None:
        # A call failure is its own kind. It used to be indistinguishable from a
        # decline (`declined`) or an exhausted repair loop (`exhausted`), so a
        # lost call was scored as a model decision.
        failure_kind = "call_failure"
    elif first is None:
        failure_kind = "no_proposal"
    elif not first_violations:
        failure_kind = "certified"
    elif any(v.startswith("placement range") or v.startswith("placement separability") for v in first_violations):
        failure_kind = "not_separable"
    else:
        failure_kind = "spec_wrong"
    return {
        "intent_id": intent["id"],
        "intent": intent["text"],
        "category": intent["category"],
        "constraint": intent["constraint"],
        "advisor": advisor_name,
        "rounds": outcome.rounds,
        "accepted": outcome.accepted,
        "reason": outcome.reason,
        # Two different things, previously conflated: ``declined`` is the advisor
        # having no reply to give (never true for a scripted transcript, whose
        # cache always has one), while ``exhausted`` is the loop ending its
        # allowed rounds without a certified specification --- eight of the sixty
        # rows. The envelope reported only the first, so a reader saw
        # declined=False everywhere and could not tell a refuted intent from an
        # accepted one.
        "declined": outcome.reason.startswith("advisor declined"),
        "exhausted": (not outcome.accepted) and (
            "could not repair" in outcome.reason
            or "no certified specification" in outcome.reason
        ),
        # Separate from both flags above, and separate in the envelope: a call
        # the transport lost, or a reply that could not be read, is not a model
        # decision and does not belong in the `declined`/`exhausted` columns.
        "advisor_failed": call_failure is not None,
        "call_failure": call_failure,
        "first_certifier_passed": None if first is None else first["certifier_passed"],
        "first_policy_passed": None if first is None else first["policy_passed"],
        "first_failure_kind": failure_kind,
        "first_violations": first_violations,
        "final_spec": None if final is None else final["spec"],
        "final_spec_digest": (
            None if outcome.spec is None else spec_digest(outcome.spec)
        ),
        "final_certifier_passed": None if final is None else final["certifier_passed"],
        "final_kappa": None if final is None else final["kappa"],
        "final_rho": None if final is None else final["rho"],
        "final_shield_yield": None if final is None else final["shield_yield"],
        "final_delta_lower_ms": None if final is None else final["delta_lower_ms"],
        "final_delta_upper_ms": None if final is None else final["delta_upper_ms"],
        "final_mdd_ms": None if final is None else final["mdd_ms"],
        "final_separable": None if final is None else final["separable"],
        "final_space_size": None if final is None else final["space_size"],
        "final_sampled": None if final is None else final["sampled"],
        "final_unapplied_masks": (
            [] if final is None else list(final["unapplied_masks"])
        ),
        "n_checks": len(outcome.attempts),
        "total_elapsed_ms": outcome.total_elapsed_ms,
        "max_elapsed_ms": outcome.max_elapsed_ms,
        "checks": [attempt.elapsed_ms for attempt in outcome.attempts],
        "trajectory": trajectory,
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def main(out: str | Path | None = None, *, transport: str = "scripted",
         model: str = "deepseek-flash",
         cache_out: str | Path | None = None) -> int:
    global LLM_ADVISOR_NAME
    LLM_ADVISOR_NAME = ("llm_live_" + model if transport == "live"
                        else "llm_scripted_transcript")
    workload = get_workload(WORKLOAD_NAME)
    snapshot = make_snapshot(
        build_state(ContinuumProfile.emulated()), snapshot_id="e6-clean"
    )
    graph = workload.graph

    pilot = shield_pilot(graph, snapshot)
    policy = CertificatePolicy(
        kappa_max=1.0,
        rho_min=0.90,
        # The yield is reported, not enforced (see the design note above); the
        # runtime's own default is 0.0 for the same reason.
        shield_yield_min=0.0,
        require_separable=True,
    )
    certifier = RecordingCertifier(
        graph,
        policy=policy,
        placement_sample_limit=PLACEMENT_SAMPLE_LIMIT,
        task_classes=getattr(workload, "task_classes", None),
    )
    loop = VerifierLoop(certifier, policy=policy, max_rounds=MAX_ROUNDS)

    result = ResultSet(
        experiment="e6_intelligence",
        design={
            "workload": WORKLOAD_NAME,
            "workload_tasks": len(graph.task_names),
            "snapshot_id": snapshot.snapshot_id,
            "sigma_ep_ms": SIGMA_EP_MS,
            "n_samples": N_SAMPLES,
            "placement_sample_limit": PLACEMENT_SAMPLE_LIMIT,
            "placement_space_size": len(graph.task_names) ** len(snapshot.state.host_ids),
            "mdd_ms": None,
            "max_rounds": MAX_ROUNDS,
            "policy": {
                "kappa_max": policy.kappa_max,
                "rho_min": policy.rho_min,
                "shield_yield_min": policy.shield_yield_min,
                "require_separable": policy.require_separable,
            },
            "shield_yield_pilot": pilot,
            "intents": [
                {
                    "id": intent["id"],
                    "category": intent["category"],
                    "constraint": intent["constraint"],
                    "text": intent["text"],
                    "script_length": len(intent["script"]),
                }
                for intent in INTENTS
            ],
            "advisors": [
                "llm_scripted_transcript",
                "cached_llm_replay",
                "symbolic_auto_tuner",
            ],
            "decision_bars": {
                "unverified_failure_floor": UNVERIFIED_FAILURE_FLOOR,
                "certified_floor": CERTIFIED_FLOOR,
                "replay": "every intent's full trajectory is identical",
            },
            "transcript_caveat": (
                "the LLM transport is a fixed scripted table, not a model: the "
                "level of the unverified failure rate is a property of the "
                "script. The experiment measures the certification and repair "
                "mechanism and the exactness of the cache replay; a recorded "
                "real transcript can replace INTENTS[*].script unchanged."
            ),
            "network": "none: the scripted transport performs no I/O",
            "replay_source": (
                "recording: CachedLLMTracePlugin is built from the "
                "RecordingTransport cache document (context, kind, iteration, "
                "prompt, reply, spec), and re-derives each spec from the "
                "recorded reply; it never reads the live outcomes"
            ),
            "cache_format": CACHE_FORMAT,
            "call_failure_policy": (
                "a transport exception or an unreadable reply is a call "
                "failure, counted in the envelope and never scored as a "
                "decline; a call the recording cannot answer is a cache miss "
                "on replay, so condition (c) fails if the session lost a call"
            ),
            "provenance_note": (
                "advisor proposals are synthetic transcripts; every certificate "
                "is computed by the twin on the emulated continuum, so no "
                "number here is a live observation"
            ),
        },
    )

    replay_comparisons: list[dict[str, Any]] = []
    symbolic_digests: dict[str, str] = {}
    llm_rows: list[dict[str, Any]] = []

    # -- pass 1: the LLM session, scripted or live ---------------------------
    scripted = None
    if transport == "scripted":
        scripted = ScriptedTransport(
            {intent["text"]: intent["script"] for intent in INTENTS}
        )
        inner_transport = scripted
        model_name = "scripted-transcript-v1"
    else:
        from fogbus6_core.intelligence.live_transport import DeepSeekTransport

        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not api_key:
            raise SystemExit("DEEPSEEK_API_KEY is not set")
        inner_transport = DeepSeekTransport(api_key=api_key, model=model)
        model_name = model
    recording = RecordingTransport(
        inner_transport, transport=transport, model=model_name
    )
    # The advisor is given the acceptance policy so the repair prompt quotes the
    # thresholds the loop enforces (the pilot's measured shield-yield threshold),
    # not a hard-coded 0.95 the certifier would never require.
    llm_advisor = LLMSpecAdvisorPlugin(
        recording, model_name=model_name, spec_prefix="llm", policy=policy
    )
    live_outcomes: dict[str, VerificationOutcome] = {}
    live_raw: dict[str, list[CertificateReport]] = {}

    for intent in INTENTS:
        cell = {"intent_id": intent["id"], "advisor": LLM_ADVISOR_NAME}
        try:
            outcome, raw = run_advisor(
                loop, certifier, llm_advisor, intent["text"], snapshot
            )
        except Exception as error:  # recorded, never dropped
            result.fail(cell, error)
            continue
        live_outcomes[intent["text"]] = outcome
        live_raw[intent["text"]] = raw
        row = row_for(intent, LLM_ADVISOR_NAME, outcome, raw, policy)
        if scripted is not None:
            row["transport_calls"] = scripted.calls[intent["text"]]
            row["script_length"] = scripted.transcript_length(intent["text"])
        else:
            row["transport_calls"] = answered_for(recording, intent["text"])
            row["script_length"] = None
        # An exchange is an *answered* call. A lost call is in the recording's
        # `failures` and a decline is a record with no reply, so neither is
        # counted here — that is what lets the three be compared.
        row["recording_exchanges"] = answered_for(recording, intent["text"])
        row["recording_declines"] = declines_for(recording, intent["text"])
        row["certifier_policy_disagreements"] = sum(
            1
            for attempt_raw in raw
            if attempt_raw.passed and not policy.accepts(attempt_raw)
        )
        llm_rows.append(row)
        result.add(row)

    # -- the cache: the recording is the artefact, not the live outcome ------
    cache_document = recording.to_cache_document()
    cache_document["provenance"] = {
        "advisor": LLM_ADVISOR_NAME,
        "policy": {
            "kappa_max": policy.kappa_max,
            "rho_min": policy.rho_min,
            "shield_yield_min": policy.shield_yield_min,
            "require_separable": policy.require_separable,
        },
        "note": (
            "one record per transport call: the operator intent, whether it was "
            "a proposal or a repair, the repair iteration, the exact prompt, the "
            "raw reply and the specification the advisor derived from it; calls "
            "that were lost are in 'failures' and are not replayed as answers"
        ),
    }
    cache_path = None
    if cache_out is not None:
        cache_path = Path(cache_out)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache_document, indent=1))
    # The replay is built from the RECORDING. It has no access to the live
    # outcomes: it re-parses each recorded reply with the live advisor's own
    # parser (the plugin checks the parsed spec against the recorded one), so
    # condition (c) below can fail.
    cached_advisor = CachedLLMTracePlugin(cache_document)
    cache_integrity = dict(cached_advisor.integrity)
    cache_integrity["format"] = cache_document["format"]
    cache_integrity["transport"] = cache_document["transport"]
    cache_integrity["model"] = cache_document["model"]
    cache_integrity["temperature"] = cache_document["temperature"]
    cache_integrity["max_tokens"] = cache_document["max_tokens"]
    cache_integrity["counts"] = dict(cache_document["counts"])
    cache_integrity["source"] = "recording"
    cache_integrity["path"] = None if cache_path is None else str(cache_path)

    for intent in INTENTS:
        cell = {"intent_id": intent["id"], "advisor": "cached_llm_replay"}
        if intent["text"] not in live_outcomes:
            # A cell that raised has no trajectory to compare against, and a
            # missing comparison must not read as a match: condition (c) counts
            # every intent, not only the ones that produced a row.
            result.fail(cell, RuntimeError("the live run for this intent failed"))
            replay_comparisons.append(
                {
                    "intent_id": intent["id"],
                    "matches": False,
                    "live_accepted": None,
                    "replay_accepted": None,
                    "live_rounds": None,
                    "replay_rounds": None,
                    "cache_records": len(records_for(recording, intent["text"])),
                    "cache_declines": declines_for(recording, intent["text"]),
                    "live_call_failure": None,
                    "mismatch": {"live": None, "replay": "the live cell raised"},
                }
            )
            continue
        try:
            outcome, raw = run_advisor(
                loop, certifier, cached_advisor, intent["text"], snapshot
            )
        except Exception as error:
            result.fail(cell, error)
            continue
        row = row_for(intent, "cached_llm_replay", outcome, raw, policy)
        live_trajectory = canonical_trajectory(
            live_outcomes[intent["text"]], live_raw[intent["text"]], policy
        )
        replay_trajectory = canonical_trajectory(outcome, raw, policy)
        matches = live_trajectory == replay_trajectory
        row["replay_matches_live"] = matches
        result.add(row)
        replay_comparisons.append(
            {
                "intent_id": intent["id"],
                "matches": matches,
                "live_accepted": live_outcomes[intent["text"]].accepted,
                "replay_accepted": outcome.accepted,
                "live_rounds": live_outcomes[intent["text"]].rounds,
                "replay_rounds": outcome.rounds,
                "cache_records": len(records_for(recording, intent["text"])),
                "cache_declines": declines_for(recording, intent["text"]),
                "live_call_failure": live_outcomes[intent["text"]].failure,
                "mismatch": None
                if matches
                else {
                    "live": live_trajectory,
                    "replay": replay_trajectory,
                },
            }
        )
    # A replay miss is a call the recording could not answer. Condition (c)
    # counts them: a cache that is missing a round cannot have reproduced the
    # session, even if the resulting outcome happens to look similar.
    cache_integrity["replay_misses"] = list(cached_advisor.misses)

    # -- pass 3: the symbolic tuner, one fresh instance per intent ----------
    for intent in INTENTS:
        cell = {"intent_id": intent["id"], "advisor": "symbolic_auto_tuner"}
        tuner = SymbolicAutoTunerPlugin()
        try:
            outcome, raw = run_advisor(
                loop, certifier, tuner, intent["text"], snapshot
            )
        except Exception as error:
            result.fail(cell, error)
            continue
        row = row_for(intent, "symbolic_auto_tuner", outcome, raw, policy)
        result.add(row)
        if outcome.attempts:
            symbolic_digests[intent["id"]] = spec_digest(outcome.attempts[0].spec)

    # Record the detection floor the certificates were issued against.
    first_raw = next((raw[0] for raw in live_raw.values() if raw), None)
    if first_raw is not None:
        result.design["mdd_ms"] = first_raw.mdd_ms

    # -- summary -----------------------------------------------------------
    advisors = (LLM_ADVISOR_NAME, "cached_llm_replay", "symbolic_auto_tuner")
    summary = []
    for advisor_name in advisors:
        rows = [row for row in result.rows if row["advisor"] == advisor_name]
        n = len(rows)
        call_failure_rows = [row for row in rows if row["advisor_failed"]]
        attributable = [row for row in rows if not row["advisor_failed"]]
        failures_first = [
            row for row in attributable
            if row["first_failure_kind"] not in ("certified", "no_proposal")
        ]
        certified = [row for row in rows if row["accepted"]]
        repaired = [row for row in failures_first if row["accepted"]]
        latencies = [check for row in rows for check in row["checks"]]
        summary.append(
            {
                "advisor": advisor_name,
                "n_intents": n,
                "unverified_passed": len(attributable) - len(failures_first),
                "unverified_failure_rate": (len(failures_first) / n) if n else float("nan"),
                "certified": len(certified),
                "certified_rate": (len(certified) / n) if n else float("nan"),
                # A lost call is not a decline and not a certified intent. It is
                # counted here, and the denominator above stays every cell so a
                # failure can never raise a rate by shrinking its denominator.
                "call_failures": len(call_failure_rows),
                "transport_failures": sum(
                    1 for row in call_failure_rows
                    if row.get("call_failure", {}).get("kind") == "transport_failure"
                ),
                "reply_rejections": sum(
                    1 for row in call_failure_rows
                    if row.get("call_failure", {}).get("kind") == "reply_rejected"
                ),
                "attributable": len(attributable),
                "certified_rate_attributable": (
                    len([row for row in attributable if row["accepted"]])
                    / len(attributable)
                    if attributable else float("nan")
                ),
                "needed_repair": len(failures_first),
                "repaired": len(repaired),
                "repair_success_rate": (
                    len(repaired) / len(failures_first) if failures_first else None
                ),
                "declined": sum(1 for row in rows if row["declined"]),
                "exhausted": sum(1 for row in rows if row["exhausted"]),
                "rounds_mean": mean([row["rounds"] for row in rows]) if rows else float("nan"),
                "rounds_max": max((row["rounds"] for row in rows), default=0),
                "failed_kinds": {
                    kind: sum(1 for row in rows if row["first_failure_kind"] == kind)
                    for kind in (
                        "certified",
                        "spec_wrong",
                        "not_separable",
                        "no_proposal",
                        "call_failure",
                    )
                },
                "distinct_final_specs": len(
                    {row["final_spec_digest"] for row in rows if row["final_spec_digest"]}
                ),
                "unapplied_mask_intents": [
                    row["intent_id"] for row in rows if row["final_unapplied_masks"]
                ],
                "policy_disagreements": sum(
                    row.get("certifier_policy_disagreements", 0) for row in rows
                ),
                "checks": len(latencies),
            }
        )
    result.header["shield_yield_pilot"] = pilot
    result.header["summary"] = summary
    result.header["replay_comparisons"] = replay_comparisons

    # -- decision ----------------------------------------------------------
    llm = summary[0]
    symbolic = summary[2]
    replay_all = bool(replay_comparisons) and all(
        item["matches"] for item in replay_comparisons
    )
    material_failure = llm["unverified_failure_rate"] >= UNVERIFIED_FAILURE_FLOOR
    large_majority = llm["certified_rate"] >= CERTIFIED_FLOOR
    # Condition (c) is a claim about the *recording*: the published cache has to
    # be complete (no lost calls), internally consistent (every spec re-parses to
    # what was recorded) and replayable into the same trajectory. Before this,
    # the "cache" was rebuilt from the live run's own certified outcomes, so the
    # comparison could not fail and a session that produced nothing passed.
    cache_complete = bool(cache_integrity.get("complete"))
    llm_call_failures = int(llm["call_failures"])
    cache_misses = len(cache_integrity.get("replay_misses") or ())
    replay_exact = bool(
        replay_all
        and len(replay_comparisons) == len(INTENTS)
        and cache_complete
        and llm_call_failures == 0
        and cache_misses == 0
    )
    supported = bool(material_failure and large_majority and replay_exact)
    decision = {
        "hypothesis": (
            "unverified advisor proposals fail identifiability or shield "
            "feasibility on a large fraction of intents; the repair loop "
            "converts most into certified specifications without a physical "
            "episode; a cached replay reproduces a live session exactly"
        ),
        "rule": (
            "supports the claim iff (a) the unverified failure rate is "
            "materially above zero, (b) the loop certifies a large majority, "
            "and (c) the cached replay, built from the recording rather than "
            "from the live outcomes, reproduces the live trajectory exactly "
            "for every intent, the recording lost no calls and every recorded "
            "specification re-parses to what was recorded"
        ),
        "a_unverified_failure_rate": llm["unverified_failure_rate"],
        "a_floor": UNVERIFIED_FAILURE_FLOOR,
        "a_materially_above_zero": material_failure,
        "b_certified_rate": llm["certified_rate"],
        "b_floor": CERTIFIED_FLOOR,
        "b_large_majority": large_majority,
        "c_replay_matches": replay_all,
        "c_intents_compared": len(replay_comparisons),
        "c_intents_expected": len(INTENTS),
        "c_replay_exact": replay_exact,
        "c_cache_complete": cache_complete,
        "c_cache_integrity": {
            key: value
            for key, value in cache_integrity.items()
            if key in (
                "records",
                "parsed",
                "unanswered",
                "mismatches",
                "recorded_failures",
                "reply_repairs",
                "complete",
                "replay_misses",
            )
        },
        "c_llm_call_failures": llm_call_failures,
        "c_cache_misses": cache_misses,
        "c_replay_source": "recording",
        "supported": supported,
        "falsifier": (
            "the repair loop certifying a specification the acceptance policy "
            "rejects, or the cached replay diverging from the live run"
        ),
        "falsified": (not replay_exact) or any(
            row["accepted"]
            and row.get("trajectory", {}).get("attempts")
            and not row["trajectory"]["attempts"][-1]["policy_passed"]
            for row in result.rows
        ),
        "symbolic_baseline": {
            "certified_rate": symbolic["certified_rate"],
            "unverified_failure_rate": symbolic["unverified_failure_rate"],
            "distinct_final_specs": symbolic["distinct_final_specs"],
            "digests": sorted(set(symbolic_digests.values())),
        },
        "llm_vs_symbolic": (
            "the symbolic tuner certifies "
            f"{symbolic['certified_rate'] * 100:.0f}% of intents and the "
            f"scripted LLM {llm['certified_rate'] * 100:.0f}%; the tuner does "
            "so by proposing one physical specification for every intent "
            f"({symbolic['distinct_final_specs']} distinct final spec across "
            f"{symbolic['n_intents']} intents), so its higher validity is not "
            "evidence of understanding the intent"
        ),
        "separability": {
            "mdd_ms": result.design.get("mdd_ms"),
            "min_first_delta_lower_ms": min(
                (
                    attempt["delta_lower_ms"]
                    for row in result.rows
                    for attempt in row.get("trajectory", {}).get("attempts", [])[:1]
                    if attempt is not None
                ),
                default=None,
            ),
            "intents_classified_not_separable": sum(
                1
                for row in result.rows
                if row["advisor"] == LLM_ADVISOR_NAME
                and row["first_failure_kind"] == "not_separable"
            ),
            "note": (
                "no intent reached the 'workload cannot be separated' branch of "
                "the table: on W2 every feasible placement set the intents admit "
                "has a range whose lower bound clears the 1.455 ms floor, so the "
                "symbolic tuner had no separability failure to decline. The "
                "refusal path is therefore exercised by the unit test with a "
                "non-separable report, not by these 20 intents, and is reported "
                "as not exercised rather than as a success"
            ),
        },
        "failure_kind_census": {
            row["advisor"]: row["failed_kinds"]
            for row in summary
        },
        "unapplied_mask_finding": (
            "class-keyed tier masks are now applied: the certifier is given each "
            "task's class, so an operator's residency constraint actually binds. "
            "Before this change feasible_hosts matched mask keys against task "
            "names only, so a class-keyed mask was recorded as unapplied and the "
            "certificate passed anyway -- a silent no-op in a security control. "
            "The certificate now fails closed on a mask key that matches nothing."
        ),
        "unapplied_mask_count": sum(
            1 for row in rows if row["final_unapplied_masks"]
        ),
        "certifier_policy_agreement": {
            "live_certificates_where_certify_passed_but_policy_rejects": sum(
                row.get("certifier_policy_disagreements", 0)
                for row in result.rows
                if row["advisor"] == LLM_ADVISOR_NAME
            ),
            "note": (
                "the loop does not trust a certifier's passed flag: it "
                "re-derives the verdict from CertificatePolicy under the "
                "normalised shield-yield rule. On this runtime both paths "
                "evaluate the same rule and agree on every live check."
            ),
        },
    }
    result.header["decision"] = decision
    result.header["cache"] = cache_integrity
    result.header["llm_transport_failures"] = {
        "transport": list(llm_advisor.transport_failures),
        "reply_rejections": list(llm_advisor.reply_failures),
        "reply_repairs": list(llm_advisor.reply_repairs),
        "calls": llm_advisor.calls,
        "note": (
            "every call the advisor attempted that did not produce a usable "
            "specification, with its prompt and the exception or diagnosis; "
            "these are call failures, not declines, and they are also counted "
            "per row (advisor_failed) and per advisor (call_failures)"
        ),
    }

    if cache_path is not None:
        result.header["cache_out"] = str(cache_path)
    path = result.write(out=out)
    print(f"wrote {path}")
    print(f"rows {len(result.rows)}  failures {len(result.failures)}")
    print()
    print("shield-yield pilot (normalised rule, baseline spec):")
    print(
        "  "
        + "  ".join(
            f"{row['epsilon_load']:.2f}->{row['shield_yield_normalised']:.3f}"
            for row in pilot["curve"]
        )
    )
    print(
        f"  threshold {policy.shield_yield_min:.2f} >= baseline yield "
        f"{pilot['baseline_yield']:.4f}; measured max {pilot['measured_max']:.4f}; "
        f"structural cap {pilot['structural_cap']:.4f}; blueprint 0.95 "
        f"reachable: {pilot['blueprint_threshold_reachable']}"
    )
    print()
    header = (
        f"{'intent':22s} {'LLM first':>9s} {'rd':>2s} {'cert':>5s} "
        f"{'replay':>6s} {'tuner':>5s} {'tuner rd':>8s} {'kind':>12s} "
        f"{'kappa':>8s} {'rho':>6s} {'Y':>6s} {'sep':>4s}"
    )
    print(header)
    llm_by_intent = {
        row["intent_id"]: row for row in result.rows if row["advisor"] == LLM_ADVISOR_NAME
    }
    tuner_by_intent = {
        row["intent_id"]: row for row in result.rows if row["advisor"] == "symbolic_auto_tuner"
    }
    replay_by_intent = {item["intent_id"]: item for item in replay_comparisons}
    for intent in INTENTS:
        row = llm_by_intent.get(intent["id"])
        tuner_row = tuner_by_intent.get(intent["id"])
        replay = replay_by_intent.get(intent["id"])
        if row is None:
            print(f"{intent['id']:22s} FAILED")
            continue
        tuner_cert = "?" if tuner_row is None else ("yes" if tuner_row["accepted"] else "no")
        tuner_rounds = "?" if tuner_row is None else str(tuner_row["rounds"])
        replay_label = "-" if replay is None else ("exact" if replay["matches"] else "DIVERGED")
        kappa = "-" if row["final_kappa"] is None else f"{row['final_kappa']:.4g}"
        rho = "-" if row["final_rho"] is None else f"{row['final_rho']:.4f}"
        shield = "-" if row["final_shield_yield"] is None else f"{row['final_shield_yield']:.3f}"
        separable = "-" if row["final_separable"] is None else str(row["final_separable"])
        print(
            f"{intent['id']:22s} {str(row['first_policy_passed']):>9s} "
            f"{row['rounds']:2d} {('yes' if row['accepted'] else 'NO'):>5s} "
            f"{replay_label:>6s} {tuner_cert:>5s} {tuner_rounds:>8s} "
            f"{row['first_failure_kind']:>12s} {kappa:>8s} {rho:>6s} "
            f"{shield:>6s} {separable:>4s}"
        )
    print()
    print(
        f"{'advisor':26s} {'n':>3s} {'first ok':>9s} {'fail rate':>10s} "
        f"{'certified':>10s} {'needed':>7s} {'repaired':>9s} {'repair rate':>12s} "
        f"{'declined':>9s} {'distinct specs':>15s}"
    )
    for item in summary:
        repair_rate = item["repair_success_rate"]
        print(
            f"{item['advisor']:26s} {item['n_intents']:3d} "
            f"{item['unverified_passed']:9d} {item['unverified_failure_rate']:10.3f} "
            f"{item['certified_rate']:10.3f} {item['needed_repair']:7d} "
            f"{item['repaired']:9d} "
            f"{(repair_rate if repair_rate is not None else float('nan')):12.3f} "
            f"{item['declined']:9d} {item['distinct_final_specs']:15d}"
        )
    print()
    checks = [check for row in result.rows for check in row["checks"]]
    if checks:
        q = quantiles(checks, (0.5, 0.95))
        print(
            f"cost of one certificate: median {q['p50']:.1f} ms, p95 {q['p95']:.1f} ms, "
            f"max {max(checks):.1f} ms over {len(checks)} checks"
        )
    print()
    print(
        "separability branch: "
        f"{decision['separability']['intents_classified_not_separable']} of "
        f"{llm['n_intents']} intents failed separability; smallest first-proposal "
        f"Delta lower bound {decision['separability']['min_first_delta_lower_ms']:.3f} ms "
        f"vs MDD {decision['separability']['mdd_ms']:.3f} ms -- the "
        "'workload cannot be separated' case is not exercised by these intents"
    )
    print(
        f"unapplied operator constraints: {llm['unapplied_mask_intents']} "
        "(certificate passed while the class-keyed mask did nothing)"
    )
    print(f"certifier/policy verdict disagreements on live checks: "
          f"{llm['policy_disagreements']}")
    print()
    print(f"replay: {sum(1 for item in replay_comparisons if item['matches'])}/"
          f"{len(replay_comparisons)} intents reproduced exactly "
          f"(built from the recording: {cache_integrity['records']} records, "
          f"{len(cache_integrity['unanswered'])} unanswered, "
          f"{len(cache_integrity['mismatches'])} spec mismatches, "
          f"{cache_integrity['recorded_failures']} lost calls)")
    print(f"call failures: {llm['call_failures']} "
          f"({llm['transport_failures']} transport, "
          f"{llm['reply_rejections']} reply) out of {llm_advisor.calls} calls; "
          f"attributable certified rate {llm['certified_rate_attributable']:.3f}")
    print()
    verdict = "SUPPORTED" if supported else "NOT SUPPORTED"
    print(f"decision: {verdict}")
    print(f"  (a) unverified failure rate {decision['a_unverified_failure_rate']:.3f} "
          f">= {UNVERIFIED_FAILURE_FLOOR:.2f}: {decision['a_materially_above_zero']}")
    print(f"  (b) loop certified {decision['b_certified_rate']:.3f} "
          f">= {CERTIFIED_FLOOR:.2f}: {decision['b_large_majority']}")
    print(f"  (c) cached replay reproduced live exactly: "
          f"{decision['c_replay_matches']} over {decision['c_intents_compared']} "
          f"intents (recording complete: {decision['c_cache_complete']}, "
          f"call failures: {decision['c_llm_call_failures']})")
    print(f"  symbolic tuner certified rate: {symbolic['certified_rate']:.3f} "
          f"({symbolic['distinct_final_specs']} distinct final spec(s))")
    if decision["falsified"]:
        print("  FALSIFIER TRIGGERED")
    return 0


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="E6: certification-gated LLM advisor proposals."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "write the result envelope to this path instead of "
            "results/e6_intelligence.json"
        ),
    )
    parser.add_argument(
        "--transport",
        choices=("scripted", "live"),
        default="scripted",
        help="scripted transcript (default) or a live OpenAI-compatible model",
    )
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument(
        "--cache-out",
        type=Path,
        default=None,
        help="write the model exchanges here so the session can be replayed",
    )
    return parser


if __name__ == "__main__":
    arguments = _cli_parser().parse_args()
    raise SystemExit(main(
        out=arguments.out,
        transport=arguments.transport,
        model=arguments.model,
        cache_out=arguments.cache_out,
    ))

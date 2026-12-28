#!/usr/bin/env python3
"""Campaign N5: multi-LLM specification repair trajectories and replay.

Extends the E6 certification-guided repair experiment across advisor families.
Every advisor sees the same twenty operator intents anchored to a configurable
continuum profile (default: the emulated profile; pass ``--profile`` for the
calibrated three-site profile) and returns a ``ControlSpec`` that is certified by
``Pramana`` before it is accepted.  For every advisor the driver records:

* round-by-round cumulative certification rates for rounds ``0..3``;
* distinct specification hashes at every round;
* Round-0 rejection causes split into ``kappa``, ``rho``, ``delta_mdd`` and
  ``residency``;
* for the scripted advisor, a recording cache and a bit-exact replay built from
  the recorded transcript.

Live OpenAI-compatible endpoints can be added with one or more
``--live-model <label>:<base_url>:<model_id>:<api_key_env>`` flags.  The API key
is read from the named environment variable and is never written to the output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2])))

import e6_intelligence as e6  # noqa: E402
from common import provenance  # noqa: E402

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
    CONTROL_SPEC_SCHEMA,
    CachedLLMTracePlugin,
    LLMSpecAdvisorPlugin,
    RecordingTransport,
    _system_prompt,
)
from fogbus6_core.intelligence.symbolic_advisor import (  # noqa: E402
    MaskAwareSymbolicAutoTunerPlugin,
    SymbolicAutoTunerPlugin,
)
from fogbus6_core.intelligence.verifier_loop import (  # noqa: E402
    CertificatePolicy,
    VerifierLoop,
)
from fogbus6_core.pramana import certify  # noqa: E402

SIGMA_EP_MS = 0.7354
N_SAMPLES = 4
PLACEMENT_SAMPLE_LIMIT = 1500
MAX_ROUNDS = 3
ROUNDS = (0, 1, 2, 3)
DEFAULT_WORKLOAD = "W2"


def _estimate_bpe_tokens(text: str) -> tuple[int, int]:
    """Return ``(utf8_bytes, bpe_estimated_tokens)`` for cached/scripted runs."""
    raw_bytes = len(text.encode("utf-8"))
    return raw_bytes, max(1, int(math.ceil(raw_bytes / 4.0))) if raw_bytes else 0


def _prompt_and_schema_disclosure(policy: CertificatePolicy) -> dict[str, Any]:
    """Export exact prompt templates, JSON schema, and diagnostic format."""
    return {
        "system_prompt_template": _system_prompt(),
        "live_system_message_template": (
            "You configure a computing-continuum scheduler. Reply with a single "
            "JSON object and nothing else, conforming to this schema: "
            "<CONTROL_SPEC_SCHEMA>. Physical weights must be non-negative and "
            "at least one positive; shaping weights are optional and are audited "
            "against the physical objective; epsilon_load and epsilon_sec are "
            "ratios in [0, 1]."
        ),
        "json_schema": CONTROL_SPEC_SCHEMA,
        "proposal_prompt_template": (
            "Operator intent: {context}\n\n"
            "Continuum: {n_actors} actors, generation {generation}.\n"
            "  {host_id} ({tier}) rate {service_rate:.2f} cores {cpu_cores} "
            "util {cpu_utilization:.2f} {trust}\n"
            "[Quarantined actors: {quarantined}]\n\n"
            "Produce the ControlSpec JSON now."
        ),
        "diagnostic_feedback_template": (
            "Operator intent: {context}\n\n"
            "Your previous specification was rejected.\n"
            "  kappa (shaping dominance) = {kappa:.6g}  "
            f"(must be <= {policy.kappa_max:.6g})\n"
            "  rho (rank alignment)      = {rho:.6g}  "
            f"(must be >= {policy.rho_min:.4g})\n"
            "  shield yield              = {shield_yield:.6g}  "
            f"(must be >= {policy.shield_yield_min:.4g}; "
            + (
                "the placement range must clear the detection floor"
                if policy.require_separable
                else "separability is not required by this policy"
            )
            + ")\n"
            "  reasons: {failures}\n\n"
            "Previous weights_shaping = {weights_shaping}\n"
            "Previous epsilon_load = {epsilon_load}, epsilon_sec = {epsilon_sec}\n\n"
            "Return a corrected ControlSpec JSON. If the failure is that the "
            "placement range is below the detection floor, say so in the "
            "rationale: no choice of weights can change that.\n"
        ),
        "temperature": 0.0,
        "max_tokens": 8192,
        "token_estimation_rule_for_cached_runs": (
            "ceil(utf8_bytes / 4.0) tagged token_count_basis='cached_estimate'; "
            "live endpoints record provider response.usage tagged "
            "token_count_basis='api_reported'"
        ),
    }


@dataclass
class _GeminiNativeTransport:
    """Native Google Gemini REST transport returning JSON + API token usage."""

    api_key: str
    model: str
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    timeout_s: float = 90.0
    max_retries: int = 3
    temperature: float = 0.0
    max_tokens: int = 8192
    calls: int = field(default=0, init=False)
    failed_calls: int = field(default=0, init=False)
    usage: list[dict[str, Any]] = field(default_factory=list, init=False)

    def complete(self, prompt: str, schema: Mapping[str, Any]) -> Mapping[str, Any]:
        from fogbus6_core.intelligence.live_transport import LiveTransportError

        root = self.base_url
        if root.startswith("gemini://"):
            root = "https://generativelanguage.googleapis.com/v1beta"
        url = (
            f"{root.rstrip('/')}/models/{self.model}:generateContent"
            f"?key={self.api_key}"
        )
        system_msg = (
            "You configure a computing-continuum scheduler. Reply with a single "
            "JSON object and nothing else, conforming to this schema: "
            + json.dumps(schema)
        )
        body = {
            "systemInstruction": {"parts": [{"text": system_msg}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
                "responseMimeType": "application/json",
            },
        }
        payload = json.dumps(body).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    doc = json.loads(resp.read())
                candidates = doc.get("candidates") or []
                if not candidates:
                    raise LiveTransportError("Gemini returned no candidates", retryable=True)
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = "".join(
                    str(p.get("text", "")) for p in parts if isinstance(p, dict)
                ).strip()
                reply = json.loads(text)
                if not isinstance(reply, dict):
                    raise LiveTransportError("Gemini reply is not a JSON object")
                self.calls += 1
                meta = doc.get("usageMetadata") or {}
                if isinstance(meta, dict):
                    prompt_tok = int(meta.get("promptTokenCount", 0) or 0)
                    comp_tok = int(meta.get("candidatesTokenCount", 0) or 0)
                    tot_tok = int(
                        meta.get("totalTokenCount", prompt_tok + comp_tok)
                        or (prompt_tok + comp_tok)
                    )
                    self.usage.append({
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": comp_tok,
                        "total_tokens": tot_tok,
                    })
                return reply
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_error = exc
                self.failed_calls += 1
                if attempt < self.max_retries:
                    time.sleep(1.0 + attempt)
                    continue
                raise LiveTransportError(f"Gemini call failed: {exc}") from exc
        raise LiveTransportError(f"Gemini call failed: {last_error}")


def _build_live_transport(live: Mapping[str, str], api_key: str):
    """Build OpenAI-compatible or native Gemini live transport."""
    from fogbus6_core.intelligence.live_transport import DeepSeekTransport

    base_url = str(live["base_url"])
    model_id = str(live["model_id"])
    if base_url.startswith("gemini://") or (
        "generativelanguage.googleapis.com" in base_url
        and "/openai" not in base_url
    ):
        return _GeminiNativeTransport(
            api_key=api_key, model=model_id, base_url=base_url
        )
    return DeepSeekTransport(
        api_key=api_key, model=model_id, base_url=base_url
    )


class InstrumentedTransport:
    """Wraps an LLMTransport to measure per-call wall latency and token usage."""

    def __init__(self, inner, *, is_live: bool) -> None:
        self.inner = inner
        self.is_live = bool(is_live)
        self.call_metrics: list[dict[str, Any]] = []
        self._cursor: int = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def complete(self, prompt: str, schema: Mapping[str, Any]) -> Mapping[str, Any]:
        usage_list = getattr(self.inner, "usage", None)
        usage_before = len(usage_list) if isinstance(usage_list, list) else 0
        started = time.perf_counter()
        reply = self.inner.complete(prompt, schema)
        llm_ms = (time.perf_counter() - started) * 1000.0

        prompt_bytes, est_prompt_tokens = _estimate_bpe_tokens(str(prompt))
        reply_text = json.dumps(reply, sort_keys=True) if isinstance(reply, Mapping) else str(reply)
        comp_bytes, est_comp_tokens = _estimate_bpe_tokens(reply_text)

        usage_after = len(usage_list) if isinstance(usage_list, list) else 0
        if self.is_live and isinstance(usage_list, list) and usage_after > usage_before:
            raw_usage = usage_list[-1]
            p_tok = int(raw_usage.get("prompt_tokens", est_prompt_tokens) or 0)
            c_tok = int(raw_usage.get("completion_tokens", est_comp_tokens) or 0)
            t_tok = int(raw_usage.get("total_tokens", p_tok + c_tok) or (p_tok + c_tok))
            basis = "api_reported"
        else:
            p_tok = est_prompt_tokens
            c_tok = est_comp_tokens
            t_tok = p_tok + c_tok
            basis = "cached_estimate"

        self.call_metrics.append({
            "llm_ms": round(llm_ms, 4),
            "prompt_tokens": int(p_tok),
            "completion_tokens": int(c_tok),
            "total_tokens": int(t_tok),
            "prompt_utf8_bytes": int(prompt_bytes),
            "completion_utf8_bytes": int(comp_bytes),
            "token_count_basis": basis,
        })
        return reply

    def consume_since(self, start_idx: int) -> list[dict[str, Any]]:
        return list(self.call_metrics[start_idx:])


def load_continuum_profile(path: str | Path | None):
    """Load a calibrated profile JSON or return the default emulated profile."""
    from fogbus6_core.continuum.tiers import TierProfile
    from fogbus6_core.contracts import LinkState

    if path is None:
        return ContinuumProfile.emulated()
    payload = json.loads(Path(path).read_text())
    data = payload.get("profile", payload)
    hosts = data.get("hosts")
    links = data.get("links")
    if not hosts or not links:
        raise SystemExit(f"profile {path} has no hosts/links")
    tiers = tuple(
        TierProfile(
            tier=row["tier"],
            service_rate=float(row.get("mu", row.get("service_rate"))),
            cpu_cores=int(row.get("cores_assumed", row.get("cpu_cores", 4))),
            host_ids=(row.get("host", row.get("host_id")),),
            capacity_ms=float(row["capacity_ms"])
            if row.get("capacity_ms") is not None
            else float(row.get("quota", 1.0)) * 1000.0,
        )
        for row in hosts
    )
    link_rows = tuple(
        LinkState(
            src=row["src"], dst=row["dst"],
            latency_ms=float(row["latency_ms"]),
            bandwidth_bytes_per_ms=float(row["bandwidth_bytes_per_ms"]),
        )
        for row in links
    )
    return ContinuumProfile(
        tiers=tiers,
        links=link_rows,
        name=str(data.get("name", "loaded-profile")),
        provenance=str(data.get("provenance", "synthetic")),
    )


def _spec_key(spec: ControlSpec, task_classes: Mapping[str, str] | None) -> str:
    payload = {
        "weights_physical": dict(spec.weights_physical),
        "weights_shaping": dict(spec.weights_shaping),
        "time_scale_ms": float(spec.time_scale_ms),
        "epsilon_sec": float(spec.epsilon_sec),
        "epsilon_load": float(spec.epsilon_load),
        "tier_mask": {k: list(v) for k, v in sorted(spec.tier_mask.items())},
        "routing_margin_eta": float(spec.routing_margin_eta),
        "task_classes": dict(sorted((task_classes or {}).items())),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class CachedCertifier:
    """``RecordingCertifier`` with a deterministic certificate cache.

    ``certify`` is a pure function of ``(graph, snapshot, spec, thresholds)``.
    The scripted live run and its replay necessarily certify the same specs
    against the same snapshot, and the symbolic tuner proposes the same spec for
    every intent; caching the reports keeps the driver fast without changing any
    number (the cached report is re-labelled with the requesting spec id).
    """

    def __init__(
        self,
        graph,
        *,
        policy: CertificatePolicy,
        snapshot_id: str,
        placement_sample_limit: int,
        task_classes=None,
        imbalance_scale: str = "raw_cov",
    ) -> None:
        self._graph = graph
        self._task_classes = dict(task_classes or {})
        self.policy = policy
        self.placement_sample_limit = placement_sample_limit
        self.snapshot_id = snapshot_id
        self.imbalance_scale = imbalance_scale
        self.reports: list[CertificateReport] = []
        self.report_timings_ms: list[dict[str, Any]] = []
        self._cache: dict[tuple[str, str], tuple[CertificateReport, float]] = {}

    def __call__(self, spec: ControlSpec, snapshot: TwinSnapshot) -> CertificateReport:
        key = (_spec_key(spec, self._task_classes), snapshot.snapshot_id)
        cached = self._cache.get(key)
        started = time.perf_counter()
        if cached is None:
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
                task_classes=self._task_classes,
                imbalance_scale=self.imbalance_scale,
            )
            uncached_ms = (time.perf_counter() - started) * 1000.0
            wall_ms = uncached_ms
            cache_hit = False
            self._cache[key] = (report, uncached_ms)
        else:
            report, uncached_ms = cached
            wall_ms = (time.perf_counter() - started) * 1000.0
            cache_hit = True
        if report.spec_id != spec.spec_id:
            report = replace(report, spec_id=spec.spec_id)
        self.reports.append(report)
        self.report_timings_ms.append({
            "certify_ms": round(uncached_ms, 4),
            "wall_certify_ms": round(wall_ms, 4),
            "cache_hit": cache_hit,
        })
        return report

    def reset(self) -> None:
        self.reports.clear()
        self.report_timings_ms.clear()


def _parse_live_models(values: Sequence[str] | None) -> list[dict[str, str]]:
    parsed = []
    pattern = re.compile(r"^([^:]+):(.+):([^:]+):([^:]+)$")
    expanded: list[str] = []
    for raw in values or []:
        for chunk in str(raw).split(","):
            chunk = chunk.strip()
            if chunk:
                expanded.append(chunk)
    for raw in expanded:
        match = pattern.match(raw)
        if not match:
            raise SystemExit(
                f"invalid --live-model {raw!r}; expected "
                "<label>:<base_url>:<model_id>:<api_key_env>"
            )
        label, base_url, model_id, env = match.groups()
        parsed.append({
            "label": label, "base_url": base_url,
            "model_id": model_id, "api_key_env": env,
        })
    return parsed


def _summarize_latency_and_tokens(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    llm_latencies: list[float] = []
    cert_latencies: list[float] = []
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    total_tokens: list[int] = []
    prompt_bytes: list[int] = []
    comp_bytes: list[int] = []
    bases: set[str] = set()
    for row in rows:
        for step in row.get("round_telemetry", []) or []:
            if step.get("llm_ms") is not None:
                llm_latencies.append(float(step["llm_ms"]))
            if step.get("certify_ms") is not None:
                cert_latencies.append(float(step["certify_ms"]))
            if step.get("prompt_tokens") is not None:
                prompt_tokens.append(int(step["prompt_tokens"]))
            if step.get("completion_tokens") is not None:
                completion_tokens.append(int(step["completion_tokens"]))
            if step.get("total_tokens") is not None:
                total_tokens.append(int(step["total_tokens"]))
            if step.get("prompt_utf8_bytes") is not None:
                prompt_bytes.append(int(step["prompt_utf8_bytes"]))
            if step.get("completion_utf8_bytes") is not None:
                comp_bytes.append(int(step["completion_utf8_bytes"]))
            if step.get("token_count_basis"):
                bases.add(str(step["token_count_basis"]))

    def _stats(vals: Sequence[float]) -> dict[str, Any]:
        if not vals:
            return {"n": 0, "median": None, "p95": None, "mean": None}
        ordered = sorted(float(v) for v in vals)
        p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
        return {
            "n": len(ordered),
            "median": round(statistics.median(ordered), 4),
            "p95": round(p95, 4),
            "mean": round(statistics.fmean(ordered), 4),
            "sum": round(sum(ordered), 4),
        }

    basis_label = (
        sorted(bases)[0]
        if len(bases) == 1
        else ("mixed" if bases else "none")
    )
    return {
        "latency_telemetry": {
            "llm_ms": _stats(llm_latencies),
            "certify_ms": _stats(cert_latencies),
        },
        "token_telemetry": {
            "token_count_basis": basis_label,
            "calls": len(prompt_tokens),
            "prompt_tokens_mean": (
                round(statistics.fmean(prompt_tokens), 2) if prompt_tokens else 0.0
            ),
            "completion_tokens_mean": (
                round(statistics.fmean(completion_tokens), 2) if completion_tokens else 0.0
            ),
            "total_tokens_sum": int(sum(total_tokens)),
            "prompt_tokens_sum": int(sum(prompt_tokens)),
            "completion_tokens_sum": int(sum(completion_tokens)),
            "prompt_utf8_bytes_mean": (
                round(statistics.fmean(prompt_bytes), 2) if prompt_bytes else 0.0
            ),
            "completion_utf8_bytes_mean": (
                round(statistics.fmean(comp_bytes), 2) if comp_bytes else 0.0
            ),
        },
    }


def _first_attempt_cause(report: CertificateReport, policy: CertificatePolicy) -> dict[str, Any]:
    """Classify the Round-0 rejection reasons from a certificate report."""
    failures = " ".join(str(f) for f in report.failures).lower()
    causes = {
        "kappa": bool(report.kappa > policy.kappa_max),
        "rho": bool(report.rho < policy.rho_min),
        "delta_mdd": bool(
            not report.separable
            or report.delta_lower_ms < report.mdd_ms
            or "placement range" in failures
            or "detection floor" in failures
            or "separable" in failures
        ),
        "residency": bool(
            "tier_mask" in failures
            or "residency" in failures
            or "mask" in failures
        ),
    }
    return causes


def _trajectory_summary(
    outcome,
    raw_reports: Sequence[CertificateReport],
    policy: CertificatePolicy,
) -> dict[str, Any]:
    causes = (
        _first_attempt_cause(raw_reports[0], policy) if raw_reports else
        {"kappa": False, "rho": False, "delta_mdd": False, "residency": False}
    )
    accepted_iteration = None
    if outcome.accepted and outcome.attempts:
        accepted_iteration = int(outcome.attempts[-1].iteration)
    round_passed = []
    for r in ROUNDS:
        passed = bool(
            outcome.accepted
            and accepted_iteration is not None
            and accepted_iteration <= r
        )
        round_passed.append(passed)
    # Final spec digest (ignore spec_id numbering, matching E6).
    final_digest = None
    final_spec = None
    if outcome.accepted and outcome.spec is not None:
        final_spec = outcome.spec
        final_digest = e6.spec_digest(outcome.spec)
    return {
        "accepted": bool(outcome.accepted),
        "accepted_iteration": accepted_iteration,
        "round_passed": round_passed,
        "first_attempt_causes": causes,
        "final_spec_digest": final_digest,
        "final_spec": None if final_spec is None else final_spec.to_dict(),
        "n_checks": len(outcome.attempts),
        "rounds": outcome.rounds,
        "reason": outcome.reason,
    }


def _run_advisor_over_intents(
    loop: VerifierLoop,
    certifier: CachedCertifier,
    advisor,
    advisor_label: str,
    snapshot: TwinSnapshot,
    policy: CertificatePolicy,
    intents: Sequence[Mapping[str, Any]],
    *,
    instrumented: InstrumentedTransport | None = None,
    cache_exchanges: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    cache_by_context: dict[str, list[Mapping[str, Any]]] = {}
    if cache_exchanges:
        for ex in cache_exchanges:
            if ex.get("reply") is not None:
                cache_by_context.setdefault(str(ex.get("context", "")), []).append(ex)

    for intent in intents:
        certifier.reset()
        cell = {"intent_id": intent["id"], "advisor": advisor_label}
        call_start = len(instrumented.call_metrics) if instrumented is not None else 0
        run_started = time.perf_counter()
        try:
            outcome = loop.run(advisor, intent["text"], snapshot)
            raw = list(certifier.reports)
            cert_timings = list(certifier.report_timings_ms)
        except Exception as error:  # noqa: BLE001 - recorded, never dropped
            failures.append({**cell, "error": type(error).__name__,
                             "message": str(error)[:300]})
            continue
        total_wall_ms = (time.perf_counter() - run_started) * 1000.0
        call_entries = (
            instrumented.consume_since(call_start)
            if instrumented is not None
            else []
        )

        # Build per-round telemetry (LLM call latency, certificate latency, tokens).
        round_telemetry: list[dict[str, Any]] = []
        cached_list = cache_by_context.get(str(intent["text"]), [])
        for idx, attempt in enumerate(outcome.attempts):
            c_info = cert_timings[idx] if idx < len(cert_timings) else {
                "certify_ms": round(float(attempt.elapsed_ms), 4),
                "wall_certify_ms": round(float(attempt.elapsed_ms), 4),
                "cache_hit": False,
            }
            if idx < len(call_entries):
                t_entry = dict(call_entries[idx])
            elif idx < len(cached_list):
                ex = cached_list[idx]
                rec_tel = ex.get("telemetry") if isinstance(ex.get("telemetry"), Mapping) else None
                if rec_tel is not None:
                    t_entry = {
                        "llm_ms": float(rec_tel.get("llm_ms", 0.0)),
                        "prompt_tokens": int(rec_tel["prompt_tokens"]),
                        "completion_tokens": int(rec_tel["completion_tokens"]),
                        "total_tokens": int(rec_tel["total_tokens"]),
                        "prompt_utf8_bytes": int(rec_tel["prompt_utf8_bytes"]),
                        "completion_utf8_bytes": int(rec_tel["completion_utf8_bytes"]),
                        "token_count_basis": str(rec_tel.get("token_count_basis", "cached_estimate")),
                    }
                else:
                    p_bytes, p_tok = _estimate_bpe_tokens(str(ex.get("prompt", "")))
                    r_text = json.dumps(ex.get("reply", {}), sort_keys=True)
                    c_bytes, c_tok = _estimate_bpe_tokens(r_text)
                    t_entry = {
                        "llm_ms": 0.0,
                        "prompt_tokens": int(p_tok),
                        "completion_tokens": int(c_tok),
                        "total_tokens": int(p_tok + c_tok),
                        "prompt_utf8_bytes": int(p_bytes),
                        "completion_utf8_bytes": int(c_bytes),
                        "token_count_basis": "cached_estimate",
                    }
            else:
                t_entry = {
                    "llm_ms": round(
                        max(0.0, (total_wall_ms / max(1, len(outcome.attempts))) - c_info["wall_certify_ms"]),
                        4,
                    ),
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "prompt_utf8_bytes": 0,
                    "completion_utf8_bytes": 0,
                    "token_count_basis": "not_applicable",
                }
            round_telemetry.append({
                "round": int(attempt.iteration),
                **t_entry,
                "certify_ms": float(c_info["certify_ms"]),
                "wall_certify_ms": float(c_info["wall_certify_ms"]),
                "certify_cache_hit": bool(c_info["cache_hit"]),
            })

        row = e6.row_for(intent, advisor_label, outcome, raw, policy)
        summary = _trajectory_summary(outcome, raw, policy)
        row.update({
            "round_passed": summary["round_passed"],
            "accepted_iteration": summary["accepted_iteration"],
            "first_attempt_causes": summary["first_attempt_causes"],
            "round0_causes": summary["first_attempt_causes"],
            "round_telemetry": round_telemetry,
            "intent_wall_ms": round(total_wall_ms, 4),
        })
        rows.append(row)
        trajectories.append({"intent_id": intent["id"], **summary})
        canonical = e6.canonical_trajectory(outcome, raw, policy)
        trajectories[-1]["canonical"] = canonical
    return {
        "rows": rows,
        "trajectories": trajectories,
        "failures": failures,
    }


def _round_metrics(
    trajectories: Sequence[Mapping[str, Any]],
    intents: Sequence[Mapping[str, Any]],
    policy: CertificatePolicy,
) -> dict[str, Any]:
    rounds: dict[str, dict[str, Any]] = {}
    by_intent = {item["intent_id"]: item for item in trajectories}
    cumulative = []
    certified_by_round = []
    for r in ROUNDS:
        certified = 0
        hashes: set[str] = set()
        for intent in intents:
            item = by_intent.get(intent["id"])
            if item is None:
                continue
            if item["round_passed"][r] if r < len(item["round_passed"]) else False:
                certified += 1
                if item.get("final_spec_digest"):
                    hashes.add(item["final_spec_digest"])
        rate = round(certified / max(1, len(intents)), 6)
        cumulative.append(rate)
        certified_by_round.append(certified)
        rounds[str(r)] = {
            "round": r,
            "certified": certified,
            "n": len(intents),
            "rate": rate,
            "distinct_spec_hashes": len(hashes),
            "spec_hashes": sorted(hashes),
        }
    causes = {"kappa": 0, "rho": 0, "delta_mdd": 0, "residency": 0}
    rejected_round0 = 0
    for item in trajectories:
        if not item["round_passed"][0]:
            rejected_round0 += 1
            for key, present in item["first_attempt_causes"].items():
                if present:
                    causes[key] += 1
    final_hashes = sorted({
        item["final_spec_digest"] for item in trajectories
        if item.get("final_spec_digest")
    })
    return {
        "rounds": rounds,
        "cumulative_certification_rate": cumulative,
        "cumulative_certified": certified_by_round,
        "round0_rejections": {
            **causes,
            "rejected": rejected_round0,
            "total": len(intents),
        },
        "distinct_spec_hashes": len(final_hashes),
        "distinct_spec_hash_list": final_hashes,
    }


def _parse_live_caches(values: Sequence[str] | None) -> list[dict[str, str]]:
    parsed: list[dict[str, str]] = []
    for raw in values or []:
        parts = str(raw).split(":", 2)
        if len(parts) != 3 or not all(p.strip() for p in parts):
            raise SystemExit(
                f"invalid --live-cache {raw!r}; expected <label>:<model_id>:<cache_path>"
            )
        parsed.append({
            "label": parts[0].strip(),
            "model_id": parts[1].strip(),
            "cache_path": parts[2].strip(),
        })
    return parsed


def run_campaign(
    *,
    profile_path: str | Path | None = None,
    workload_key: str = DEFAULT_WORKLOAD,
    shield_yield_min: float = 0.0,
    live_models: Sequence[Mapping[str, str]] | None = None,
    live_caches: Sequence[Mapping[str, str]] | None = None,
    cache_out_dir: Path | None = None,
    intents_limit: int | None = None,
    imbalance_scale: str = "raw_cov",
) -> dict[str, Any]:
    profile = load_continuum_profile(profile_path)
    workload = get_workload(workload_key)
    graph = workload.graph
    state = build_state(profile)
    snapshot = make_snapshot(state, snapshot_id=f"e24-{profile.name}")
    policy = CertificatePolicy(
        kappa_max=1.0,
        rho_min=0.90,
        shield_yield_min=float(shield_yield_min),
        require_separable=True,
    )
    task_classes = getattr(workload, "task_classes", None)
    certifier = CachedCertifier(
        graph,
        policy=policy,
        snapshot_id=snapshot.snapshot_id,
        placement_sample_limit=PLACEMENT_SAMPLE_LIMIT,
        task_classes=task_classes,
        imbalance_scale=imbalance_scale,
    )
    loop = VerifierLoop(certifier, policy=policy, max_rounds=MAX_ROUNDS)
    intents = list(e6.INTENTS)
    if intents_limit is not None:
        intents = intents[: max(0, int(intents_limit))]

    advisors: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    all_failures: list[dict[str, Any]] = []
    replay_comparisons: list[dict[str, Any]] = []

    # -- scripted advisor, recording the transcript --------------------------
    scripted_transport = e6.ScriptedTransport(
        {intent["text"]: intent["script"] for intent in intents}
    )
    scripted_instrumented = InstrumentedTransport(
        scripted_transport, is_live=False
    )
    recording = RecordingTransport(
        scripted_instrumented, transport="scripted", model="scripted-transcript-v1"
    )
    scripted_advisor = LLMSpecAdvisorPlugin(
        recording, model_name="scripted-transcript-v1",
        spec_prefix="scripted", policy=policy,
    )
    scripted_result = _run_advisor_over_intents(
        loop, certifier, scripted_advisor, "scripted",
        snapshot, policy, intents,
        instrumented=scripted_instrumented,
    )
    scripted_rows = scripted_result["rows"]
    scripted_traj = {
        item["intent_id"]: item for item in scripted_result["trajectories"]
    }
    rounded = _round_metrics(scripted_result["trajectories"], intents, policy)
    cache_document = recording.to_cache_document()
    cache_integrity = {}
    if cache_out_dir is not None:
        cache_out_dir = Path(cache_out_dir)
        cache_out_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_out_dir / "e24_scripted_transcript.json"
        cache_path.write_text(json.dumps(cache_document, indent=1))
        cache_integrity["path"] = str(cache_path)
    advisors["scripted"] = {
        "advisor": "scripted",
        "kind": "llm-scripted-transcript",
        "provenance": "scripted_deterministic_replay",
        **rounded,
        **_summarize_latency_and_tokens(scripted_rows),
        "n_intents": len(intents),
        "certified": rounded["cumulative_certified"][-1],
        "certified_rate": rounded["cumulative_certification_rate"][-1],
        "call_failures": sum(
            1 for row in scripted_rows if row.get("advisor_failed")
        ),
        "declined": sum(1 for row in scripted_rows if row.get("declined")),
        "exhausted": sum(1 for row in scripted_rows if row.get("exhausted")),
        "rows": len(scripted_rows),
        "cache": cache_integrity,
    }
    all_rows.extend(scripted_rows)
    all_failures.extend(scripted_result["failures"])

    # -- cached replay built from the recording ------------------------------
    cached_advisor = CachedLLMTracePlugin(cache_document)
    replay_result = _run_advisor_over_intents(
        loop, certifier, cached_advisor, "cached_replay",
        snapshot, policy, intents,
        cache_exchanges=cache_document.get("exchanges", []),
    )
    replay_rounded = _round_metrics(replay_result["trajectories"], intents, policy)
    replay_traj = {
        item["intent_id"]: item for item in replay_result["trajectories"]
    }
    all_replay_match = True
    for intent in intents:
        live_item = scripted_traj.get(intent["id"])
        replay_item = replay_traj.get(intent["id"])
        matches = bool(
            live_item is not None
            and replay_item is not None
            and live_item.get("canonical") == replay_item.get("canonical")
        )
        if not matches:
            all_replay_match = False
        replay_comparisons.append({
            "intent_id": intent["id"],
            "matches": matches,
            "live_accepted": None if live_item is None else live_item["accepted"],
            "replay_accepted": None if replay_item is None else replay_item["accepted"],
            "live_rounds": None if live_item is None else live_item["rounds"],
            "replay_rounds": None if replay_item is None else replay_item["rounds"],
            "mismatch": None if matches else {
                "live": None if live_item is None else live_item.get("canonical"),
                "replay": None if replay_item is None else replay_item.get("canonical"),
            },
        })
    bit_exact = bool(
        all_replay_match
        and len(replay_comparisons) == len(intents)
        and bool(cache_document.get("exchanges"))
        and not cache_document.get("failures")
        and not cached_advisor.misses
    )
    advisors["cached_replay"] = {
        "advisor": "cached_replay",
        "kind": "llm-replay-from-recording",
        "provenance": "scripted_deterministic_replay",
        **replay_rounded,
        **_summarize_latency_and_tokens(replay_result["rows"]),
        "n_intents": len(intents),
        "certified": replay_rounded["cumulative_certified"][-1],
        "certified_rate": replay_rounded["cumulative_certification_rate"][-1],
        "replay_matches_live": all_replay_match,
        "bit_exact_replay": bit_exact,
        "exact_replay": bit_exact,
        "replay_comparisons": replay_comparisons,
        "cache_integrity": {
            "format": cache_document.get("format"),
            "transport": cache_document.get("transport"),
            "model": cache_document.get("model"),
            "exchanges": len(cache_document.get("exchanges", [])),
            "failures": len(cache_document.get("failures", [])),
            "misses": list(cached_advisor.misses),
        },
        "rows": len(replay_result["rows"]),
    }
    all_rows.extend(replay_result["rows"])
    all_failures.extend(replay_result["failures"])

    # -- symbolic tuner baselines (legacy static control + mask-aware) -------
    for sym_label, sym_factory in (
        ("symbolic_tuner", lambda: SymbolicAutoTunerPlugin()),
        (
            "mask_aware_symbolic_tuner",
            lambda: MaskAwareSymbolicAutoTunerPlugin(
                known_tasks=graph.task_names,
                known_classes=task_classes,
            ),
        ),
    ):
        sym_trajectories = []
        sym_rows = []
        for intent in intents:
            certifier.reset()
            tuner = sym_factory()
            cell = {"intent_id": intent["id"], "advisor": sym_label}
            started = time.perf_counter()
            try:
                outcome = loop.run(tuner, intent["text"], snapshot)
                raw = list(certifier.reports)
                cert_timings = list(certifier.report_timings_ms)
            except Exception as error:  # noqa: BLE001
                all_failures.append({**cell, "error": type(error).__name__,
                                     "message": str(error)[:300]})
                continue
            wall_ms = (time.perf_counter() - started) * 1000.0
            round_tel = []
            for idx, attempt in enumerate(outcome.attempts):
                c_info = cert_timings[idx] if idx < len(cert_timings) else {
                    "certify_ms": round(float(attempt.elapsed_ms), 4),
                    "wall_certify_ms": round(float(attempt.elapsed_ms), 4),
                    "cache_hit": False,
                }
                search_ms = max(
                    0.0,
                    (wall_ms / max(1, len(outcome.attempts))) - float(c_info["wall_certify_ms"]),
                )
                round_tel.append({
                    "round": int(attempt.iteration),
                    "llm_ms": round(search_ms, 4),
                    "certify_ms": float(c_info["certify_ms"]),
                    "wall_certify_ms": float(c_info["wall_certify_ms"]),
                    "certify_cache_hit": bool(c_info["cache_hit"]),
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "prompt_utf8_bytes": 0,
                    "completion_utf8_bytes": 0,
                    "token_count_basis": "not_applicable",
                })
            row = e6.row_for(intent, sym_label, outcome, raw, policy)
            summary_i = _trajectory_summary(outcome, raw, policy)
            row.update({
                "round_passed": summary_i["round_passed"],
                "accepted_iteration": summary_i["accepted_iteration"],
                "first_attempt_causes": summary_i["first_attempt_causes"],
                "round0_causes": summary_i["first_attempt_causes"],
                "round_telemetry": round_tel,
                "intent_wall_ms": round(wall_ms, 4),
            })
            if hasattr(tuner, "last_search_info"):
                row["symbolic_search_info"] = dict(tuner.last_search_info)
            sym_rows.append(row)
            sym_trajectories.append({
                "intent_id": intent["id"],
                **summary_i,
                "canonical": e6.canonical_trajectory(outcome, raw, policy),
            })
        sym_rounded = _round_metrics(sym_trajectories, intents, policy)
        advisors[sym_label] = {
            "advisor": sym_label,
            "kind": (
                "symbolic-mask-aware-multi-objective"
                if sym_label == "mask_aware_symbolic_tuner"
                else "symbolic-deterministic"
            ),
            "provenance": "deterministic_symbolic",
            **sym_rounded,
            **_summarize_latency_and_tokens(sym_rows),
            "n_intents": len(intents),
            "certified": sym_rounded["cumulative_certified"][-1],
            "certified_rate": sym_rounded["cumulative_certification_rate"][-1],
            "rows": len(sym_rows),
        }
        all_rows.extend(sym_rows)

    # -- configurable live OpenAI-compatible & Gemini endpoints --------------
    live_llm_by_label: dict[str, Any] = {}
    for live in live_models or []:
        label = live["label"]
        env_name = live["api_key_env"]
        api_key = os.environ.get(env_name, "")
        if not api_key:
            entry_err = {
                "advisor": label,
                "kind": "live-llm",
                "provenance": "live_api_only",
                "error": f"{env_name} is not set",
                "model_id": live["model_id"],
                "base_url": live["base_url"],
            }
            advisors[label] = entry_err
            live_llm_by_label[label] = entry_err
            continue
        inner = _build_live_transport(live, api_key)
        live_instrumented = InstrumentedTransport(inner, is_live=True)
        live_recording = RecordingTransport(
            live_instrumented, transport="live", model=live["model_id"]
        )
        live_advisor = LLMSpecAdvisorPlugin(
            live_recording, model_name=live["model_id"],
            spec_prefix=label, policy=policy,
        )
        live_result = _run_advisor_over_intents(
            loop, certifier, live_advisor, label, snapshot, policy, intents,
            instrumented=live_instrumented,
        )
        live_rounded = _round_metrics(live_result["trajectories"], intents, policy)
        live_entry: dict[str, Any] = {
            "advisor": label,
            "kind": "live-llm",
            "provenance": "live_api_only",
            "model_id": live["model_id"],
            "base_url": live["base_url"],
            **live_rounded,
            **_summarize_latency_and_tokens(live_result["rows"]),
            "n_intents": len(intents),
            "certified": live_rounded["cumulative_certified"][-1],
            "certified_rate": live_rounded["cumulative_certification_rate"][-1],
            "call_failures": sum(
                1 for row in live_result["rows"]
                if row.get("advisor_failed")
            ),
            "rows": len(live_result["rows"]),
        }
        if cache_out_dir is not None:
            cache_out_dir = Path(cache_out_dir)
            cache_out_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_out_dir / f"e24_{label}_cache.json"
            cache_path.write_text(json.dumps(
                live_recording.to_cache_document(), indent=1
            ))
            live_entry["cache_path"] = str(cache_path)
        advisors[label] = live_entry
        live_llm_by_label[label] = live_entry
        all_rows.extend(live_result["rows"])
        all_failures.extend(live_result["failures"])

    # -- recorded live LLM caches (fogbus6-llm-cache/1, bit-exact audit) -----
    for lc in live_caches or []:
        label = lc["label"]
        cpath = Path(lc["cache_path"])
        cdoc = json.loads(cpath.read_text())
        lc_plugin = CachedLLMTracePlugin(cdoc)
        lc_result = _run_advisor_over_intents(
            loop, certifier, lc_plugin, label, snapshot, policy, intents,
            cache_exchanges=cdoc.get("exchanges", []),
        )
        lc_rounded = _round_metrics(lc_result["trajectories"], intents, policy)
        lc_entry: dict[str, Any] = {
            "advisor": label,
            "kind": "live-llm",
            "provenance": "live_api_only",
            "transport_harness": str(
                cdoc.get("transport_harness", "direct_http_rest_api")
            ),
            "provider_family": str(
                cdoc.get("provider_family", "open_weight_deepseek")
            ),
            "model_id": lc["model_id"],
            "cache_path": str(cpath),
            "cache_misses": list(lc_plugin.misses),
            **lc_rounded,
            **_summarize_latency_and_tokens(lc_result["rows"]),
            "n_intents": len(intents),
            "certified": lc_rounded["cumulative_certified"][-1],
            "certified_rate": lc_rounded["cumulative_certification_rate"][-1],
            "call_failures": sum(
                1 for row in lc_result["rows"]
                if row.get("advisor_failed")
            ),
            "rows": len(lc_result["rows"]),
        }
        advisors[label] = lc_entry
        live_llm_by_label[label] = lc_entry
        all_rows.extend(lc_result["rows"])
        all_failures.extend(lc_result["failures"])

    for entry in advisors.values():
        if isinstance(entry, dict) and "round0_rejections" in entry:
            entry.setdefault("round0_causes", entry["round0_rejections"])
            entry.setdefault(
                "round_certification_rates",
                entry.get("cumulative_certification_rate", []),
            )
            entry.setdefault(
                "spec_hashes", entry.get("distinct_spec_hash_list", [])
            )
    summary = [advisors[name] for name in sorted(advisors)]

    # Strictly segregated live vs scripted vs symbolic summaries.
    live_llm_summary = {
        "provenance": "live_api_only",
        "note": (
            "Strictly live provider API executions only; scripted/cached "
            "deterministic replay is segregated in scripted_replay_summary."
        ),
        "count": len(live_llm_by_label),
        "models": [live_llm_by_label[k] for k in sorted(live_llm_by_label)],
        "by_label": dict(live_llm_by_label),
    }
    scripted_replay_summary = {
        "provenance": "scripted_deterministic_replay",
        "note": (
            "Deterministic scripted transcript and RecordingTransport bit-exact "
            "replay; never pooled with live LLM API rates."
        ),
        "scripted": advisors["scripted"],
        "cached_replay": advisors["cached_replay"],
        "bit_exact_replay": bit_exact,
    }
    symbolic_summary = {
        "provenance": "deterministic_symbolic",
        "mask_aware_symbolic_tuner": advisors["mask_aware_symbolic_tuner"],
        "legacy_static_symbolic_tuner": advisors["symbolic_tuner"],
    }
    return {
        "experiment": "e24_multi_llm_repair",
        "design": {
            "question": (
                "how do multiple live LLM advisors, scripted deterministic "
                "replays, and a mask-aware multi-objective symbolic tuner "
                "converge under certificate-guided repair?"
            ),
            "workload": workload.name,
            "workload_key": workload_key,
            "profile": profile.name,
            "profile_provenance": profile.provenance,
            "n_intents": len(intents),
            "max_rounds": MAX_ROUNDS,
            "placement_sample_limit": PLACEMENT_SAMPLE_LIMIT,
            "sigma_ep_ms": SIGMA_EP_MS,
            "n_samples": N_SAMPLES,
            "imbalance_scale": imbalance_scale,
            "policy": {
                "kappa_max": policy.kappa_max,
                "rho_min": policy.rho_min,
                "shield_yield_min": policy.shield_yield_min,
                "require_separable": policy.require_separable,
            },
            "advisors": sorted(advisors),
            "live_models_configured": sorted(live_llm_by_label),
            "replay_source": (
                "cache document built from the scripted RecordingTransport, "
                "not from live outcomes"
            ),
            "rounds_definition": (
                "round 0 is the first proposal check; rounds 1..3 are cumulative "
                "after successive repair iterations; iteration 3 repeats the final "
                "certified state when max_rounds is exhausted"
            ),
        },
        "provenance": provenance({"profile": profile.name}),
        "prompt_and_schema_disclosure": _prompt_and_schema_disclosure(policy),
        "live_llm_summary": live_llm_summary,
        "scripted_replay_summary": scripted_replay_summary,
        "symbolic_summary": symbolic_summary,
        "advisors": advisors,
        "summary": summary,
        "rows": all_rows,
        "failures": all_failures,
        "replay_comparisons": replay_comparisons,
        "replay_exact": bit_exact,
    }


def _cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--workload", default=DEFAULT_WORKLOAD)
    parser.add_argument("--shield-yield-min", type=float, default=0.0)
    parser.add_argument(
        "--live-model", "--live-models", dest="live_model",
        action="append", default=[],
        help="<label>:<base_url>:<model_id>:<api_key_env> (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--live-cache", dest="live_cache",
        action="append", default=[],
        help="<label>:<model_id>:<cache_path> for recorded fogbus6-llm-cache/1 live sessions",
    )
    parser.add_argument("--cache-out-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None,
                        help="optional intent limit for smoke tests")
    parser.add_argument(
        "--imbalance-scale",
        choices=("normalized", "raw_cov"),
        default="raw_cov",
        help="offline certificate imbalance scale (default raw_cov to match cached Round-1 prompts)",
    )
    parser.add_argument(
        "--out", type=Path,
        default=HERE / "results" / "e24_multi_llm_repair.json",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _cli().parse_args(argv)
    live_models = _parse_live_models(args.live_model)
    live_caches = _parse_live_caches(args.live_cache)
    payload = run_campaign(
        profile_path=args.profile,
        workload_key=args.workload,
        shield_yield_min=args.shield_yield_min,
        live_models=live_models,
        live_caches=live_caches,
        cache_out_dir=args.cache_out_dir,
        intents_limit=args.limit,
        imbalance_scale=args.imbalance_scale,
    )
    payload["provenance"]["timestamp"] = datetime.now(UTC).isoformat(
        timespec="seconds"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"wrote {args.out}")
    for item in payload["summary"]:
        if "rounds" in item:
            rates = item["cumulative_certification_rate"]
            print(
                f"  {item['advisor']:16s} rounds "
                + "/".join(f"{rate:.2f}" for rate in rates)
                + f" distinct={item['distinct_spec_hashes']}"
            )
    if "cached_replay" in payload["advisors"]:
        print(f"  cached replay bit-exact: "
              f"{payload['advisors']['cached_replay']['bit_exact_replay']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Pluggable intelligence: the two protocols, their implementations, the loop."""

from __future__ import annotations

from .live_transport import DeepSeekTransport, LiveTransportError
from .llm_advisor import (
    CACHE_FORMAT,
    CONTROL_SPEC_SCHEMA,
    CachedLLMTracePlugin,
    LLMReplyRejected,
    LLMResponseError,
    LLMSpecAdvisorPlugin,
    RecordingTransport,
    cache_records,
)
from .plugin import (
    ActionPolicyPlugin,
    AdvisorCallError,
    AdvisorReplyError,
    AdvisorTransportError,
    PluginContractError,
    PluginKind,
    PluginMetadata,
    SpecAdvisorPlugin,
    check_action_plugin,
    check_spec_plugin,
)
from .symbolic_advisor import (
    MaskAwareSymbolicAutoTunerPlugin,
    SymbolicAutoTunerPlugin,
    TunerSettings,
)
from .verifier_loop import (
    CertificatePolicy,
    RepairAttempt,
    VerificationOutcome,
    VerifierLoop,
)

__all__ = [
    "ActionPolicyPlugin",
    "AdvisorCallError",
    "AdvisorReplyError",
    "AdvisorTransportError",
    "CACHE_FORMAT",
    "CachedLLMTracePlugin",
    "CONTROL_SPEC_SCHEMA",
    "LLMReplyRejected",
    "cache_records",
    "CertificatePolicy",
    "DeepSeekTransport",
    "LLMSpecAdvisorPlugin",
    "LLMResponseError",
    "LiveTransportError",
    "MaskAwareSymbolicAutoTunerPlugin",
    "PluginContractError",
    "PluginKind",
    "PluginMetadata",
    "RecordingTransport",
    "RepairAttempt",
    "SpecAdvisorPlugin",
    "SymbolicAutoTunerPlugin",
    "TunerSettings",
    "VerificationOutcome",
    "VerifierLoop",
    "check_action_plugin",
    "check_spec_plugin",
]

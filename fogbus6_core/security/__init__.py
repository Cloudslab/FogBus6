"""SecConEC security bridge for FogBus6.

The security plane is split into four modules, mirroring the two SecConEC
planes and the two consumers:

``siem_static``
    SSA: SecConEC image-signature verification (wrapping the vendored
    ``signature/base.py`` canonicalisation and RSA-PSS verifier, extended with
    Ed25519 and in-memory keys) and the vendored static-configuration policies.
``siem_dynamic``
    SDA: MITRE ATT&CK for Containers detections (T1496 resource hijacking,
    T1498 network DoS, T1204.003 unsigned image) as ``SecurityEvent`` records,
    plus the two functions that fold a detection into the physical model:
    ``hijack_loss_by_host`` (capacity loss for the twin's service time) and
    ``apply_dos_event`` (link degradation for the twin's transfer time).
``risk_model``
    STRIDE-weighted per-host risk accumulation with exponential decay and the
    quarantine decision; produces ``contracts.SecurityState``.
``precommit``
    ``valid_at_dispatch`` / ``ValidAtDispatch``: the sub-2 ms check that refuses a
    placement onto a host that became unsafe between snapshot and submit.

Typical wiring for a session::

    from fogbus6_core.security import (
        ImageSignatureVerifier, image_signature_events,
        SecurityRiskModel, valid_at_dispatch,
    )

    check = verifier.verify(manifest)
    events = image_signature_events(host, image, check, timestamp_ms=now)
    risk = SecurityRiskModel()
    security = risk.observe_all(events)
    outcome = valid_at_dispatch(action, state, security, snapshot=snapshot)

Nothing here executes a container, opens a socket or sends an email: the
bridge transforms already-collected SIEM observations into contracts.

Units and thresholds are documented in each module. The static/dynamic
thresholds are reproduced from the vendored SecConEC policies and pinned by
``tests/test_fogbus6_security.py``.
"""

from __future__ import annotations

from fogbus6_core.security.precommit import (
    DEFAULT_QUARANTINE_THRESHOLD,
    DEFAULT_RETRY_ALERT_DELTA,
    DEFAULT_RISK_LIMIT,
    FailoverOutcome,
    PrecommitError,
    PrecommitOutcome,
    ResidencyBreach,
    ResidencyRule,
    ValidAtDispatch,
    admit_with_failover,
    residency_breaches,
    unsafe_hosts,
    valid_at_dispatch,
    wave_excluded_hosts,
)
from fogbus6_core.security.risk_model import (
    DEFAULT_STRIDE_WEIGHTS,
    QUARANTINE_THRESHOLD,
    RISK_LIMIT,
    STRIDE_CATEGORIES,
    THREAT_STRIDE_PROFILES,
    RiskConfig,
    RiskModelError,
    SecurityRiskModel,
    accumulate,
    stride_factor,
    validate_stride_policy,
)
from fogbus6_core.security.siem_dynamic import (
    CPU_THRESHOLD,
    DEFAULT_MAX_DOS_LOSS,
    DEFAULT_NETWORK_SEVERITY_FLOOR,
    DEFAULT_SEVERITY_FLOOR,
    DEFAULT_UNSIGNED_IMAGE_SEVERITY,
    MAX_DOS_DEGRADATION,
    MEMORY_THRESHOLD,
    RX_THRESHOLD_BYTES,
    TX_THRESHOLD_BYTES,
    ComputationSample,
    NetworkSample,
    SiemDynamicError,
    apply_dos_event,
    detect_computation,
    detect_network,
    dos_loss,
    exceedance_severity,
    hijack_loss_by_host,
    image_signature_events,
    unsigned_image_event,
)
from fogbus6_core.security.siem_static import (
    DEFAULT_ALLOWED_USERS,
    SIGNATURE_ALGORITHMS,
    ConfigFinding,
    HostConfigInput,
    ImageSignatureCheck,
    ImageSignatureVerifier,
    SecconecBridgeError,
    SiemPolicyUnavailable,
    SignatureManifestError,
    SignatureVerifierError,
    StaticConfigReport,
    canonical_signed_bytes,
    check_image_allowlist,
    scan_static_config,
)

__all__ = [
    # siem_static
    "DEFAULT_ALLOWED_USERS",
    "SIGNATURE_ALGORITHMS",
    "ConfigFinding",
    "HostConfigInput",
    "ImageSignatureCheck",
    "ImageSignatureVerifier",
    "SecconecBridgeError",
    "SiemPolicyUnavailable",
    "SignatureManifestError",
    "SignatureVerifierError",
    "StaticConfigReport",
    "canonical_signed_bytes",
    "check_image_allowlist",
    "scan_static_config",
    # siem_dynamic
    "CPU_THRESHOLD",
    "DEFAULT_MAX_DOS_LOSS",
    "DEFAULT_NETWORK_SEVERITY_FLOOR",
    "DEFAULT_SEVERITY_FLOOR",
    "DEFAULT_UNSIGNED_IMAGE_SEVERITY",
    "MAX_DOS_DEGRADATION",
    "MEMORY_THRESHOLD",
    "RX_THRESHOLD_BYTES",
    "TX_THRESHOLD_BYTES",
    "ComputationSample",
    "NetworkSample",
    "SiemDynamicError",
    "apply_dos_event",
    "detect_computation",
    "detect_network",
    "dos_loss",
    "exceedance_severity",
    "hijack_loss_by_host",
    "image_signature_events",
    "unsigned_image_event",
    # risk model
    "DEFAULT_STRIDE_WEIGHTS",
    "QUARANTINE_THRESHOLD",
    "RISK_LIMIT",
    "STRIDE_CATEGORIES",
    "THREAT_STRIDE_PROFILES",
    "RiskConfig",
    "RiskModelError",
    "SecurityRiskModel",
    "accumulate",
    "stride_factor",
    "validate_stride_policy",
    # pre-commit
    "DEFAULT_QUARANTINE_THRESHOLD",
    "DEFAULT_RETRY_ALERT_DELTA",
    "DEFAULT_RISK_LIMIT",
    "FailoverOutcome",
    "PrecommitError",
    "PrecommitOutcome",
    "ResidencyBreach",
    "ResidencyRule",
    "admit_with_failover",
    "residency_breaches",
    "ValidAtDispatch",
    "unsafe_hosts",
    "valid_at_dispatch",
    "wave_excluded_hosts",
]

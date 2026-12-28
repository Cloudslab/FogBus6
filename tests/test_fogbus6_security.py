"""Tests for the SecConEC security bridge.

The suite covers the four bridge modules and, most importantly, the two
properties the runtime depends on:

1. **Live SIEM signals change the physical model.** A T1498 event degrades the
   affected links, which increases the twin's predicted transfer time by exactly
   the degraded denominator; a T1496 event becomes the fractional capacity loss
   that slows the twin's service time.
2. **The snapshot-to-submit race is rejected.** A placement that was allowed
   against a snapshot is refused by the pre-commit check once a live detection
   quarantines its target, and the refusal names the race.

Signature tests exercise the vendored SecConEC ``Singer``/``Verifier`` directly
for RSA-PSS/X.509 and ``cryptography`` for Ed25519, so the adapter cannot drift
from the byte layout the real signer produces.
"""

from __future__ import annotations

import itertools
import statistics
from datetime import UTC, datetime

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, rsa
from cryptography.x509.oid import NameOID

from fogbus6_core.contracts import (
    Action,
    ContinuumState,
    ControlSpec,
    LinkState,
    NodeState,
    Placement,
    RoutingMode,
    SecurityEvent,
    SecurityState,
    SecurityVerdict,
    TwinSnapshot,
)
from fogbus6_core.security import (
    CPU_THRESHOLD,
    DEFAULT_STRIDE_WEIGHTS,
    DEFAULT_UNSIGNED_IMAGE_SEVERITY,
    MEMORY_THRESHOLD,
    RX_THRESHOLD_BYTES,
    STRIDE_CATEGORIES,
    THREAT_STRIDE_PROFILES,
    TX_THRESHOLD_BYTES,
    ComputationSample,
    HostConfigInput,
    ImageSignatureVerifier,
    NetworkSample,
    ResidencyRule,
    RiskConfig,
    SecurityRiskModel,
    SiemDynamicError,
    SignatureManifestError,
    SignatureVerifierError,
    StaticConfigReport,
    accumulate,
    apply_dos_event,
    canonical_signed_bytes,
    check_image_allowlist,
    detect_computation,
    detect_network,
    dos_loss,
    exceedance_severity,
    hijack_loss_by_host,
    image_signature_events,
    residency_breaches,
    scan_static_config,
    stride_factor,
    unsafe_hosts,
    valid_at_dispatch,
    validate_stride_policy,
)
from fogbus6_core.security.siem_static import (
    _load_vendored,
    _vendored_signature_module,
)
from fogbus6_core.twin import (
    CNO_OVERHEAD,
    DISPATCH_MS,
    TaskGraph,
    service_time_ms,
    transfer_time_ms,
)

NOW_MS = 1000.0
TASK = "t0"
_EVENT_COUNTER = itertools.count(1)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def bridge_state() -> ContinuumState:
    """Two actors; ``fog0`` is the host the attacks target."""
    return ContinuumState(
        generation=1,
        timestamp_ms=NOW_MS,
        nodes=(
            NodeState(
                host_id="edge0", tier="edge", cpu_cores=4, service_rate=1.0
            ),
            NodeState(
                host_id="fog0", tier="fog", cpu_cores=4, service_rate=2.5
            ),
        ),
        links=(
            LinkState(
                "edge0", "fog0", latency_ms=8.0, bandwidth_bytes_per_ms=31_250.0
            ),
            LinkState(
                "fog0", "edge0", latency_ms=8.0, bandwidth_bytes_per_ms=31_250.0
            ),
        ),
    )


def fog_placement_action(host: str = "fog0") -> Action:
    return Action(
        mode=RoutingMode.TWIN_SHIELDED_DRL,
        placement=Placement({TASK: host}),
    )


def t1496(severity: float, timestamp_ms: float = NOW_MS) -> SecurityEvent:
    return SecurityEvent(
        event_id=f"e-t1496-{severity}-{timestamp_ms}-{next(_EVENT_COUNTER)}",
        timestamp_ms=timestamp_ms,
        technique="T1496",
        target_host="fog0",
        severity=severity,
    )


def t1498(severity: float, timestamp_ms: float = NOW_MS) -> SecurityEvent:
    return SecurityEvent(
        event_id=f"e-t1498-{severity}-{timestamp_ms}-{next(_EVENT_COUNTER)}",
        timestamp_ms=timestamp_ms,
        technique="T1498",
        target_host="fog0",
        severity=severity,
    )


def signed_manifest() -> dict:
    return {
        "taskName": "t0-run7",
        "image": "fogbus/actor:1.0",
        "signedAttributes": ["taskName", "image"],
    }


@pytest.fixture(scope="module")
def rsa_material(tmp_path_factory):
    """A self-signed RSA certificate plus private key, written to disk.

    The vendored ``Verifier`` only loads X.509 certificates from a path, so the
    wrap is exercised exactly as a deployment would use it.
    """
    directory = tmp_path_factory.mktemp("secconec-rsa")
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "fogbus6-test")]
    )
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime(2024, 1, 1, tzinfo=UTC))
        .not_valid_after(datetime(2034, 1, 1, tzinfo=UTC))
        .sign(key, hashes.SHA256())
    )
    key_path = directory / "server.key"
    cert_path = directory / "server.crt"
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_pem = certificate.public_bytes(serialization.Encoding.PEM)
    cert_path.write_bytes(cert_pem)
    return {"key_path": key_path, "cert_path": cert_path, "cert_pem": cert_pem}


# ---------------------------------------------------------------------------
# static plane: canonicalisation and signatures
# ---------------------------------------------------------------------------


def test_canonical_signed_bytes_matches_the_vendored_layout():
    """The signed bytes are the vendored ``helper`` layout, including the
    ``taskName`` truncation at the first dash."""
    manifest = signed_manifest()
    expected = str(
        {
            "taskName": "t0",
            "image": "fogbus/actor:1.0",
            "signedAttributes": ["taskName", "image"],
        }
    ).encode()
    assert canonical_signed_bytes(manifest) == expected
    assert canonical_signed_bytes(
        manifest
    ) == _vendored_signature_module().helper(dict(manifest))


def test_ed25519_signature_verifies_and_tampering_is_detected():
    private_key = ed25519.Ed25519PrivateKey.generate()
    public_pem = private_key.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    manifest = signed_manifest()
    manifest["signature"] = private_key.sign(
        canonical_signed_bytes(manifest)
    ).decode("iso-8859-1")

    verifier = ImageSignatureVerifier.from_public_key_pem(public_pem)
    check = verifier.verify(manifest)
    assert check.valid
    assert check.algorithm == "ed25519"
    assert (
        check.payload_sha256
        == __import__("hashlib")
        .sha256(canonical_signed_bytes(manifest))
        .hexdigest()
    )

    tampered = dict(manifest)
    tampered["image"] = "attacker/evil:latest"
    assert not verifier.verify(tampered).valid

    other_key = ed25519.Ed25519PrivateKey.generate()
    other_pem = other_key.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    assert (
        not ImageSignatureVerifier.from_public_key_pem(other_pem)
        .verify(manifest)
        .valid
    )


def test_ed25519_accepts_a_raw_bytes_signature():
    private_key = ed25519.Ed25519PrivateKey.generate()
    public_pem = private_key.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    manifest = signed_manifest()
    manifest["signature"] = private_key.sign(canonical_signed_bytes(manifest))
    assert (
        ImageSignatureVerifier.from_public_key_pem(public_pem)
        .verify(manifest)
        .valid
    )


def test_vendored_rsa_singer_signature_verifies_through_the_adapter(
    rsa_material,
):
    """A manifest signed by the real vendored ``Singer`` must verify here."""
    singer = _vendored_signature_module().Singer(str(rsa_material["key_path"]))
    signed = singer.sign_dictionary(signed_manifest())
    assert isinstance(signed["signature"], str)

    from_file = ImageSignatureVerifier.from_certificate_file(
        rsa_material["cert_path"]
    )
    assert from_file.algorithm == "rsa-pss-sha256"
    assert from_file.verify(signed).valid

    from_pem = ImageSignatureVerifier.from_certificate_pem(
        rsa_material["cert_pem"]
    )
    assert from_pem.verify(signed).valid

    tampered = dict(signed)
    tampered["image"] = "attacker/evil:latest"
    assert not from_file.verify(tampered).valid
    assert not from_pem.verify(tampered).valid


def test_signature_manifest_errors_name_the_field():
    verifier = ImageSignatureVerifier.from_public_key_pem(
        ed25519.Ed25519PrivateKey.generate()
        .public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    manifest = signed_manifest()
    with pytest.raises(SignatureManifestError, match="signature"):
        verifier.verify(manifest)
    manifest["signature"] = "not-a-real-signature"
    with pytest.raises(SignatureManifestError, match="signedAttributes"):
        canonical_signed_bytes({"signature": "x"})
    manifest = signed_manifest()
    manifest["signature"] = "x"
    manifest["signedAttributes"] = ["taskName", "missingAttribute"]
    with pytest.raises(SignatureManifestError, match="missingAttribute"):
        canonical_signed_bytes(manifest)


def test_verifier_requires_exactly_one_key_source_and_matching_algorithm():
    with pytest.raises(SignatureVerifierError, match="exactly one"):
        ImageSignatureVerifier()
    with pytest.raises(SignatureVerifierError, match="public_key_pem"):
        ImageSignatureVerifier.from_public_key_pem(b"not a key")
    with pytest.raises(SignatureVerifierError, match="algorithm"):
        ImageSignatureVerifier.from_public_key_pem(
            ed25519.Ed25519PrivateKey.generate()
            .public_key()
            .public_bytes(
                serialization.Encoding.PEM,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            ),
            algorithm="rsa-pss-sha256",
        )


# ---------------------------------------------------------------------------
# static plane: configuration and allowlists
# ---------------------------------------------------------------------------


def test_static_scan_reports_vendored_violations():
    report = scan_static_config(
        HostConfigInput(
            host_id="edge0",
            logged_in_users=("root", "debian"),
            iptables_rules="ACCEPT tcp dpt:80",
            disk_usage={"overlay": 91.0},
        )
    )
    assert isinstance(report, StaticConfigReport)
    assert not report.ok
    assert {finding.check for finding in report.violations} == {
        "host_config",
        "network",
        "storage",
    }
    assert "Suspicious Users" in report.violations[0].detail


def test_static_scan_passes_a_clean_host_and_flags_uncollected_channels():
    clean = scan_static_config(
        HostConfigInput(
            host_id="edge0",
            logged_in_users=("debian",),
            iptables_rules="DROP tcp dpt:80",
            disk_usage={"overlay": 10.0},
        )
    )
    assert clean.ok
    assert clean.complete
    assert clean.missing_checks == ()
    assert clean.to_dict()["ok"] is True
    assert len(clean.findings) == 3

    # A host whose agent collected nothing is *not* compliant. This assertion
    # used to be `assert nothing_collected.ok`, which pinned the fail-open: a
    # JSON consumer reading `"ok": true` certified a host that was never
    # checked, contradicting the module's own rule for a single channel
    # ("a policy that was not run must not be reported as satisfied").
    nothing_collected = scan_static_config(HostConfigInput(host_id="edge0"))
    assert nothing_collected.findings == ()
    assert not nothing_collected.ok
    assert not nothing_collected.complete
    assert nothing_collected.missing_checks == ("host_config", "network", "storage")
    assert nothing_collected.to_dict()["ok"] is False
    assert nothing_collected.to_dict()["complete"] is False

    partial = scan_static_config(
        HostConfigInput(host_id="edge0", logged_in_users=("debian",))
    )
    assert partial.collected_checks == ("host_config",)
    assert partial.missing_checks == ("network", "storage")
    assert not partial.ok
    assert not partial.violations


def test_image_allowlist_uses_the_vendored_policy():
    violated = check_image_allowlist(
        ["fogbus/actor:1.0", "unknown:1"], ["fogbus/actor:1.0"]
    )
    assert violated.violated
    assert violated.check == "images"
    allowed = check_image_allowlist(["fogbus/actor:1.0"], ["fogbus/actor:1.0"])
    assert not allowed.violated


def test_bridge_thresholds_match_the_vendored_policies():
    """The SDA constants are pinned to the vendored policy attributes."""
    computation = _load_vendored(
        "dynamic/policies/computation.py"
    ).ComputationPolicy()
    network = _load_vendored(
        "dynamic/policies/network_container.py"
    ).NetworkContainerPolicy()
    assert CPU_THRESHOLD == computation.cpu_threshold / 100.0
    assert MEMORY_THRESHOLD == computation.memory_threshold / 100.0
    assert RX_THRESHOLD_BYTES == network.threshold_rx_bytes
    assert TX_THRESHOLD_BYTES == network.threshold_tx_bytes


# ---------------------------------------------------------------------------
# dynamic plane: detectors
# ---------------------------------------------------------------------------


def test_computation_detector_uses_the_vendored_strict_threshold():
    # Exactly 80% is not suspicious: the vendored comparison is "> 80".
    assert (
        detect_computation(ComputationSample("fog0", "c1", 0.80, 0.80, NOW_MS))
        == ()
    )
    below = detect_computation(
        ComputationSample("fog0", "c1", 0.5, 0.5, NOW_MS)
    )
    assert below == ()

    events = detect_computation(
        ComputationSample("fog0", "c1", 0.95, 0.1, NOW_MS)
    )
    assert len(events) == 1
    event = events[0]
    assert event.technique == "T1496"
    assert event.target_host == "fog0"
    assert 0.0 < event.severity <= 1.0
    assert "cpu_fraction=0.95" in event.detail

    memory_events = detect_computation(
        ComputationSample("fog0", "c1", 0.1, 0.95, NOW_MS)
    )
    assert memory_events[0].technique == "T1496"


def test_network_detector_uses_the_vendored_strict_threshold():
    assert (
        detect_network(NetworkSample("fog0", "c1", 1_000_000, 0, NOW_MS)) == ()
    )
    assert (
        detect_network(NetworkSample("fog0", "c1", 0, 1_000_000, NOW_MS)) == ()
    )
    events = detect_network(NetworkSample("fog0", "c1", 2_000_000, 0, NOW_MS))
    assert len(events) == 1
    assert events[0].technique == "T1498"
    assert events[0].severity == pytest.approx(1.0)


def test_severity_ramp_is_monotone_and_zero_below_threshold():
    assert exceedance_severity(0.80, 0.80, ceiling=1.0) == 0.0
    low = exceedance_severity(0.85, 0.80, ceiling=1.0)
    high = exceedance_severity(0.95, 0.80, ceiling=1.0)
    assert 0.0 < low < high <= 1.0
    assert exceedance_severity(2.0, 0.80, ceiling=1.0) == 1.0
    with pytest.raises(SiemDynamicError, match="ceiling"):
        exceedance_severity(0.9, 0.8, ceiling=0.8)


# ---------------------------------------------------------------------------
# folding detections into the physical model
# ---------------------------------------------------------------------------


def test_t1498_event_reduces_bandwidth_and_increases_transfer_time():
    state = bridge_state()
    payload = 1_000_000.0
    before = transfer_time_ms("edge0", "fog0", payload, state)

    detection = detect_network(
        NetworkSample("fog0", "c1", 2_000_000, 0, NOW_MS)
    )[0]
    loss = dos_loss(detection)
    assert loss == pytest.approx(0.95)  # cap * severity 1.0
    degraded = apply_dos_event(state, detection)

    link = degraded.link("edge0", "fog0")
    assert link.dos_degradation == pytest.approx(loss)
    after = transfer_time_ms("edge0", "fog0", payload, degraded)
    expected = (1.0 + CNO_OVERHEAD) * (
        8.0 + payload / (31_250.0 * (1.0 - loss))
    )
    assert after == pytest.approx(expected, rel=1e-12)
    assert after > before

    # The source state is untouched (frozen record semantics).
    assert state.link("edge0", "fog0").dos_degradation == 0.0


def test_dos_loss_refuses_a_non_t1498_event():
    with pytest.raises(SiemDynamicError, match="T1498"):
        dos_loss(t1496(0.5))
    # A T1498 event on a host with no incident links is a documented no-op.
    isolated = ContinuumState(
        1,
        NOW_MS,
        (NodeState("lonely", "edge", 1, 1.0), NodeState("fog0", "fog", 1, 1.0)),
    )
    assert apply_dos_event(isolated, t1498(0.5)) is isolated


def test_t1496_events_become_capacity_loss_and_slow_service_time():
    security = (
        SecurityState()
        .with_event(t1496(0.3))
        .with_event(SecurityEvent("e-two", NOW_MS, "T1496", "fog0", 0.3))
    )
    loss = hijack_loss_by_host(security)
    # Independent compounding: 1 - (1-0.3)*(1-0.3) = 0.51.
    assert loss == {"fog0": pytest.approx(0.51)}

    graph = TaskGraph.independent([TASK], 5.0)
    state = bridge_state()
    packed = {TASK: "fog0"}
    baseline = service_time_ms(TASK, "fog0", packed, graph, state)
    degraded = service_time_ms(
        TASK, "fog0", packed, graph, state, hijack_loss=loss
    )
    assert degraded > baseline
    expected = DISPATCH_MS + 5.0 / (2.5 * (1.0 - 0.51))
    assert degraded == pytest.approx(expected, rel=1e-12)


def test_unsigned_image_event_is_high_severity_and_quarantines():
    private_key = ed25519.Ed25519PrivateKey.generate()
    public_pem = private_key.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    manifest = signed_manifest()  # no signature at all
    verifier = ImageSignatureVerifier.from_public_key_pem(public_pem)
    with pytest.raises(SignatureManifestError):
        verifier.verify(manifest)
    # An invalid signature is a check result, not an exception.
    manifest["signature"] = "garbage"
    check = verifier.verify(manifest)
    assert not check.valid
    events = image_signature_events(
        "fog0", "fogbus/actor:1.0", check, timestamp_ms=NOW_MS
    )
    assert len(events) == 1
    assert events[0].technique == "T1204.003"
    assert events[0].severity == pytest.approx(DEFAULT_UNSIGNED_IMAGE_SEVERITY)
    security = SecurityState().with_event(events[0])
    assert security.blocked("fog0")


# ---------------------------------------------------------------------------
# risk model
# ---------------------------------------------------------------------------


def test_risk_accumulates_additively_at_the_same_instant():
    model = SecurityRiskModel()
    state = model.observe(t1496(0.3))
    assert state.risk_of("fog0") == pytest.approx(0.3)
    state = model.observe(t1496(0.3))
    assert state.risk_of("fog0") == pytest.approx(0.6)
    assert state.risk_of("edge0") == 0.0


def test_risk_decays_with_the_configured_half_life():
    model = SecurityRiskModel(RiskConfig(decay_half_life_ms=60_000.0))
    model.observe(t1496(0.4, timestamp_ms=0.0))
    assert model.risk_of("fog0", timestamp_ms=0.0) == pytest.approx(0.4)
    assert model.risk_of("fog0", timestamp_ms=60_000.0) == pytest.approx(0.2)
    assert model.risk_of("fog0", timestamp_ms=120_000.0) == pytest.approx(0.1)


def test_quarantine_fires_at_the_documented_threshold():
    model = SecurityRiskModel()
    state = model.observe(t1496(0.5))
    assert state.quarantined == frozenset()
    state = model.observe(t1496(0.3))
    assert state.risk_of("fog0") == pytest.approx(0.8)
    assert "fog0" in state.quarantined
    assert state.blocked("fog0")

    # A single event at the threshold quarantines through the contract rule.
    single = SecurityState().with_event(t1496(0.75))
    assert "fog0" in single.quarantined


def test_quarantine_is_sticky_until_released_explicitly():
    model = SecurityRiskModel(RiskConfig(decay_half_life_ms=1_000.0))
    model.observe(t1496(0.8, timestamp_ms=0.0))
    later = model.state(timestamp_ms=1_000_000.0)
    assert later.risk_of("fog0") < 0.01
    assert "fog0" in later.quarantined  # decay does not lift quarantine
    model.release("fog0")
    assert model.state(timestamp_ms=1_000_000.0).quarantined == frozenset()
    with pytest.raises(ValueError, match="not quarantined"):
        model.release("fog0")


def test_unsigned_image_host_is_blocked_by_the_risk_state():
    state = SecurityRiskModel().observe(
        SecurityEvent("e-image", NOW_MS, "T1204.003", "edge0", 0.5)
    )
    assert "edge0" in state.unsigned_images
    assert state.blocked("edge0")


def test_replayed_event_id_does_not_double_count_risk():
    model = SecurityRiskModel()
    event = t1496(0.3)
    first = model.observe(event)
    replay = model.observe(event)  # same event_id, as a window replay would
    assert replay.risk_of("fog0") == first.risk_of("fog0") == pytest.approx(0.3)
    assert model.event_count == 1


def test_risk_state_round_trips_and_stride_weights_are_documented():
    state = SecurityRiskModel().observe(t1496(0.3))
    assert SecurityState.from_dict(state.to_dict()) == state
    assert stride_factor("T1496") == pytest.approx(1.0)
    assert stride_factor("T1204.003") == pytest.approx(0.85)
    for technique in ("T1204.003", "T1498", "T1610", "T1609"):
        assert 0.0 < stride_factor(technique) <= 1.0


def test_risk_config_rejects_inverted_thresholds():
    with pytest.raises(ValueError, match="risk_limit"):
        RiskConfig(risk_limit=0.9, quarantine_threshold=0.5)
    with pytest.raises(ValueError, match="decay_half_life_ms"):
        RiskConfig(decay_half_life_ms=0.0)


# ---------------------------------------------------------------------------
# pre-commit check: the snapshot-to-submit race
# ---------------------------------------------------------------------------


def test_placement_allowed_at_snapshot_time():
    state = bridge_state()
    snapshot = TwinSnapshot(
        snapshot_id="snap-clean",
        created_at_ms=NOW_MS,
        state=state,
        security=SecurityState(),
    )
    outcome = valid_at_dispatch(
        fog_placement_action(), state, snapshot.security, snapshot=snapshot
    )
    assert outcome.allowed
    assert outcome.verdict == SecurityVerdict.ALLOW
    assert bool(outcome)
    allowed, verdict = outcome  # the blueprint's tuple shape
    assert allowed is True and verdict == SecurityVerdict.ALLOW
    assert outcome.reasons == ()
    assert outcome.elapsed_ms >= 0.0


def test_host_quarantined_after_the_snapshot_is_rejected():
    state = bridge_state()
    snapshot = TwinSnapshot(
        snapshot_id="snap-clean",
        created_at_ms=NOW_MS,
        state=state,
        security=SecurityState(),
    )
    # The placement was legal against the snapshot's security view...
    assert valid_at_dispatch(
        fog_placement_action(),
        snapshot.state,
        snapshot.security,
        snapshot=snapshot,
    ).allowed

    # ...then a live T1496 hijack quarantines the target while the candidate is
    # still being evaluated.
    live_security = SecurityRiskModel().observe(
        SecurityEvent("e-hijack", NOW_MS + 50.0, "T1496", "fog0", 0.8)
    )
    outcome = valid_at_dispatch(
        fog_placement_action(), state, live_security, snapshot=snapshot
    )
    assert not outcome.allowed
    assert outcome.verdict == SecurityVerdict.DENY_QUARANTINE
    assert any(
        "invalidated between snapshot and submit" in reason
        for reason in outcome.reasons
    ), outcome.reasons
    assert outcome.to_dict()["verdict"] == SecurityVerdict.DENY_QUARANTINE


def test_risk_above_epsilon_sec_is_rejected_without_quarantine():
    state = bridge_state()
    security = SecurityState().with_event(t1496(0.3))
    assert not security.quarantined
    outcome = valid_at_dispatch(fog_placement_action(), state, security)
    assert outcome.verdict == SecurityVerdict.DENY_RISK
    assert "risk=0.3" in outcome.reasons[0]


def test_unsigned_image_is_a_signature_denial():
    state = bridge_state()
    security = SecurityState(unsigned_images=frozenset({"fog0"}))
    outcome = valid_at_dispatch(fog_placement_action(), state, security)
    assert outcome.verdict == SecurityVerdict.DENY_SIGNATURE


def test_node_signature_flag_is_a_signature_denial():
    state = bridge_state().with_node(
        NodeState(
            host_id="fog0",
            tier="fog",
            cpu_cores=4,
            service_rate=2.5,
            signature_valid=False,
        )
    )
    outcome = valid_at_dispatch(fog_placement_action(), state, SecurityState())
    assert outcome.verdict == SecurityVerdict.DENY_SIGNATURE


def test_unknown_host_is_a_no_actor_denial():
    state = bridge_state()
    outcome = valid_at_dispatch(
        fog_placement_action("cloud9"), state, SecurityState()
    )
    assert outcome.verdict == SecurityVerdict.DENY_NO_ACTOR
    assert "cloud9" in outcome.reasons[0]


def test_an_already_denied_action_is_never_upgraded():
    denied = Action(
        mode=RoutingMode.TWIN_SHIELDED_DRL,
        placement=Placement({TASK: "fog0"}),
        security_verdict=SecurityVerdict.DENY_RISK,
    )
    outcome = valid_at_dispatch(denied, bridge_state(), SecurityState())
    assert not outcome.allowed
    assert outcome.verdict == SecurityVerdict.DENY_RISK


def test_precommit_stays_under_two_milliseconds():
    state = bridge_state()
    security = SecurityState(risk_by_host={"fog0": 0.1})
    action = fog_placement_action()
    timings = []
    for _ in range(300):
        outcome = valid_at_dispatch(action, state, security)
        assert outcome.allowed
        timings.append(outcome.elapsed_ms)
    median_ms = statistics.median(timings)
    assert median_ms < 2.0, f"median pre-commit cost {median_ms:.4f} ms"


def test_unsafe_hosts_masks_the_continuum():
    state = bridge_state()
    security = SecurityState(quarantined=frozenset({"fog0"}))
    masks = unsafe_hosts(state, security)
    assert masks == {
        "edge0": SecurityVerdict.ALLOW,
        "fog0": SecurityVerdict.DENY_QUARANTINE,
    }


def masked_placement_action(assignment: dict[str, str]) -> Action:
    return Action(
        mode=RoutingMode.TWIN_SHIELDED_DRL,
        placement=Placement(assignment),
    )


def phi_rule() -> ResidencyRule:
    """A residency rule keyed by task class, as an operator would write it."""
    return ResidencyRule(
        tier_mask={"phi": ("edge", "fog"), "public": ("edge", "fog", "cloud")},
        task_classes={"read_phi": "phi", "publish": "public"},
    )


def test_a_plan_that_breaks_the_tier_mask_is_refused_as_residency():
    """``Valid`` holds the specification's residency rule, not just host safety.

    The certificate enforces the mask over the feasible set and the shield at
    every placement step; this is the last gate, and a plan can reach it with
    stage-one masking bypassed, ablated or never applied.
    """
    state = bridge_state()
    outcome = valid_at_dispatch(
        masked_placement_action({"read_phi": "fog0", "publish": "edge0"}),
        state,
        SecurityState(),
        residency=phi_rule(),
    )
    assert outcome.allowed
    assert outcome.verdict == SecurityVerdict.ALLOW

    # ``fog0`` is a fog actor, so a rule that confines PHI to the edge refuses it.
    edge_only = ResidencyRule(
        tier_mask={"phi": ("edge",)},
        task_classes={"read_phi": "phi"},
    )
    outcome = valid_at_dispatch(
        masked_placement_action({"read_phi": "fog0"}),
        state,
        SecurityState(),
        residency=edge_only,
    )
    assert not outcome.allowed
    assert outcome.verdict == SecurityVerdict.DENY_RESIDENCY
    assert outcome.to_dict()["verdict"] == SecurityVerdict.DENY_RESIDENCY
    assert "outside the residency allow-list" in outcome.reasons[0]
    assert outcome.reasons[0].startswith("task 'read_phi'")
    assert "tier_mask key 'phi'" in outcome.reasons[0]


def test_residency_breaches_name_every_offending_task():
    state = bridge_state()
    action = masked_placement_action(
        {"read_phi": "fog0", "publish": "edge0"}
    )
    edge_only = ResidencyRule(
        tier_mask={"phi": ("edge",)},
        task_classes={"read_phi": "phi", "publish": "public"},
    )
    breaches = residency_breaches(action, state, edge_only)
    assert [breach.task for breach in breaches] == ["read_phi"]
    assert breaches[0].to_dict() == {
        "task": "read_phi",
        "host": "fog0",
        "tier": "fog",
        "allowed_tiers": ["edge"],
        "mask_key": "phi",
    }
    # ``publish`` is public, so the same plan is legal for it.
    assert edge_only.allowed_tiers("publish") is None


def test_host_safety_is_reported_before_residency():
    """A compromised target is refused for being compromised, not for its tier."""
    state = bridge_state()
    security = SecurityState(quarantined=frozenset({"fog0"}))
    outcome = valid_at_dispatch(
        masked_placement_action({"read_phi": "fog0"}),
        state,
        security,
        residency=ResidencyRule(
            tier_mask={"phi": ("edge",)}, task_classes={"read_phi": "phi"}
        ),
    )
    assert outcome.verdict == SecurityVerdict.DENY_QUARANTINE
    # The tier refusal is still on the record: one verdict, every reason.
    assert any("residency allow-list" in reason for reason in outcome.reasons)


def test_an_empty_allow_list_refuses_every_actor():
    state = bridge_state()
    rule = ResidencyRule(
        tier_mask={"phi": ()}, task_classes={"read_phi": "phi"}
    )
    outcome = valid_at_dispatch(
        masked_placement_action({"read_phi": "fog0"}),
        state,
        SecurityState(),
        residency=rule,
    )
    assert outcome.verdict == SecurityVerdict.DENY_RESIDENCY
    assert rule.allowed_tiers("read_phi") == ()


def test_a_residency_rule_rejects_unknown_tiers():
    with pytest.raises(ValueError, match="unknown tier"):
        ResidencyRule(tier_mask={"phi": ("datacentre",)})
    with pytest.raises(ValueError, match="residency"):
        valid_at_dispatch(
            fog_placement_action(),
            bridge_state(),
            SecurityState(),
            residency={"phi": ("edge",)},
        )


def test_a_residency_rule_is_built_from_a_control_spec():
    spec = ControlSpec(
        spec_id="test-residency",
        weights_physical={"latency": 1.0},
        tier_mask={"phi": ("edge", "fog")},
    )
    rule = ResidencyRule.from_spec(spec, {"read_phi": "phi"})
    assert rule.allowed_tiers("read_phi") == ("edge", "fog")
    assert rule.to_dict()["task_classes"] == {"read_phi": "phi"}


def test_precommit_rejects_malformed_inputs():
    state = bridge_state()
    security = SecurityState()
    with pytest.raises(ValueError, match="action"):
        valid_at_dispatch("not an action", state, security)
    with pytest.raises(ValueError, match="risk_limit"):
        valid_at_dispatch(fog_placement_action(), state, security, risk_limit=2.0)


# ---------------------------------------------------------------------------
# Detection identity is exact at epoch-millisecond resolution
# ---------------------------------------------------------------------------


def test_event_ids_are_unique_at_epoch_millisecond_resolution():
    """``:g`` kept six significant digits: every id within ~2.8 h collided."""
    epoch_ms = 1_763_123_456_789.123
    first = detect_computation(
        ComputationSample("fog0", "c1", 0.95, 0.1, epoch_ms)
    )[0]
    second = detect_computation(
        ComputationSample("fog0", "c1", 0.95, 0.1, epoch_ms + 1.0)
    )[0]
    assert first.event_id != second.event_id
    assert repr(epoch_ms) in first.event_id
    # Different containers on the same host and millisecond stay distinct.
    other = detect_computation(
        ComputationSample("fog0", "c2", 0.95, 0.1, epoch_ms)
    )[0]
    assert other.event_id != first.event_id


def test_sustained_detections_accumulate_risk_instead_of_being_dropped():
    """The consequence of the collision: risk never crossed the thresholds."""
    epoch_ms = 1_763_123_456_789.0
    events = [
        detect_computation(
            ComputationSample("fog0", "c1", 0.95, 0.1, epoch_ms + offset)
        )[0]
        for offset in range(4)
    ]
    state = accumulate(events)
    assert len(state.events) == len(events)
    # Each event is a T1496 (stride factor 1.0); four exceed the quarantine
    # threshold, which one collided id could never do.
    assert state.risk_of("fog0") == pytest.approx(
        min(1.0, sum(event.severity for event in events))
    )
    assert "fog0" in state.quarantined


# ---------------------------------------------------------------------------
# The newest-first window replays in timestamp order
# ---------------------------------------------------------------------------


def test_accumulate_replays_the_newest_first_window_in_order():
    config = RiskConfig(decay_half_life_ms=60_000.0)
    model = SecurityRiskModel(config)
    model.observe(t1496(0.4, timestamp_ms=0.0))
    live = model.observe(t1496(0.4, timestamp_ms=60_000.0))

    # The contract stores the window newest-first; folding it as given charged
    # the older event at the newer instant and re-derived 0.8, crossing the
    # quarantine threshold that the live model never reached.
    assert [event.timestamp_ms for event in live.events] == [60_000.0, 0.0]
    replayed = accumulate(live.events, config=config)
    assert replayed.risk_of("fog0") == pytest.approx(live.risk_of("fog0"))
    assert replayed.risk_of("fog0") == pytest.approx(0.6)
    assert replayed.quarantined == live.quarantined == frozenset()


def test_accumulate_is_order_correct_for_an_in_order_trace():
    config = RiskConfig(decay_half_life_ms=1_000.0)
    trace = [
        t1496(0.2, timestamp_ms=0.0),
        t1496(0.3, timestamp_ms=500.0),
        t1496(0.1, timestamp_ms=2_000.0),
    ]
    model = SecurityRiskModel(config)
    live = model.observe_all(trace)
    assert accumulate(trace, config=config).risk_of("fog0") == pytest.approx(
        live.risk_of("fog0")
    )
    assert accumulate(reversed(trace), config=config).risk_of(
        "fog0"
    ) == pytest.approx(live.risk_of("fog0"))


def test_accumulate_rejects_a_non_event():
    with pytest.raises(ValueError, match="SecurityEvent"):
        accumulate([{"timestamp_ms": 0.0}])


# ---------------------------------------------------------------------------
# The STRIDE policy is validated for ranges and coverage, not just sums
# ---------------------------------------------------------------------------


def test_stride_profile_fractions_outside_the_unit_interval_are_rejected(
    monkeypatch,
):
    # Sums to 1.0 and passes a sum-only check, while giving a negative factor:
    # an attack that *lowers* the host's risk.
    bad = {"Repudiation": 1.43, "Denial of service": -0.43}
    monkeypatch.setitem(THREAT_STRIDE_PROFILES, "T1496", bad)
    with pytest.raises(ValueError, match="fraction in \\[0, 1\\]"):
        validate_stride_policy()
    # A model built after the edit must refuse it too, not accumulate silently.
    with pytest.raises(ValueError, match="fraction in \\[0, 1\\]"):
        SecurityRiskModel()


def test_stride_policy_requires_a_weight_for_every_category(monkeypatch):
    monkeypatch.delitem(DEFAULT_STRIDE_WEIGHTS, "Repudiation")
    with pytest.raises(ValueError, match="exactly the STRIDE categories"):
        validate_stride_policy()
    with pytest.raises(ValueError, match="exactly the STRIDE categories"):
        SecurityRiskModel()


def test_stride_weights_must_be_in_the_unit_interval(monkeypatch):
    monkeypatch.setitem(DEFAULT_STRIDE_WEIGHTS, "Spoofing", 1.5)
    with pytest.raises(ValueError, match="must lie in \\[0, 1\\]"):
        validate_stride_policy()


def test_the_shipped_stride_policy_validates():
    validate_stride_policy()
    assert set(DEFAULT_STRIDE_WEIGHTS) == set(STRIDE_CATEGORIES)
    assert 0.0 <= stride_factor("T1496") <= 1.0


# ---------------------------------------------------------------------------
# LiveSecurityRCU, dispatch launch tokens, Darpan validator, Actor gate
# ---------------------------------------------------------------------------


def test_live_security_rcu_lock_free_decay_and_atomic_swap():
    from fogbus6_core.security.precommit import LiveSecurityRCU

    state = bridge_state()
    spec = ControlSpec(
        spec_id="rcu-test",
        weights_physical={"response": 1.0},
        epsilon_sec=0.25,
    )
    sec = SecurityState(
        risk_by_host={"fog0": 0.6, "edge0": 0.1},
        quarantined=frozenset({"fog0"}),
        detected_at_ms=1_000.0,
    )
    rcu = LiveSecurityRCU(
        state, sec, spec, siem_epoch=1, updated_at_ms=1_000.0
    )
    assert rcu.siem_epoch == 1

    # Zero-decay and backwards-time reads return the published tuple unmodified.
    s0, sec0, sp0, ep0, ts0 = rcu.read_live_state(now_ms=500.0, decay_rate_per_ms=0.01)
    assert s0 is state and sec0 is sec and sp0 is spec and ep0 == 1 and ts0 == 1_000.0

    # Lazy exponential risk decay: half-life 60_000 ms -> gamma = ln(2) / 60_000.
    import math as _math

    gamma = _math.log(2.0) / 60_000.0
    _, decayed, _, ep1, _ = rcu.read_live_state(
        now_ms=61_000.0, decay_rate_per_ms=gamma
    )
    assert ep1 == 1
    assert decayed.risk_of("fog0") == pytest.approx(0.3, rel=1e-9)
    assert decayed.risk_of("edge0") == pytest.approx(0.05, rel=1e-9)
    # Quarantine remains sticky despite risk decay, and stored state is untouched.
    assert "fog0" in decayed.quarantined
    assert rcu.read_live_state()[1].risk_of("fog0") == pytest.approx(0.6)

    # Atomic swap bumps epoch and publishes updated security state.
    next_sec = SecurityState(risk_by_host={"fog0": 0.0, "edge0": 0.0})
    rcu.update(security=next_sec, updated_at_ms=2_000.0)
    assert rcu.siem_epoch == 2
    _, latest_sec, _, ep2, ts2 = rcu.read_live_state()
    assert ep2 == 2 and ts2 == 2_000.0
    assert latest_sec.risk_of("fog0") == 0.0


def test_actor_launch_token_allows_clean_and_blocks_all_violations():
    from fogbus6_core.security.precommit import (
        issue_dispatch_token,
        verify_actor_launch_token,
    )

    token = issue_dispatch_token(
        host_id="fog0",
        actor_tier="fog",
        siem_epoch=7,
        epsilon_sec=0.25,
        allowed_tiers=("edge", "fog"),
        max_fused_rss_mb=215.0,
    )
    assert "hmac_sha256" in token

    # 1. Valid clean launch -> allow.
    ok = verify_actor_launch_token(
        token,
        local_host_id="fog0",
        local_tier="fog",
        local_risk_score=0.10,
        local_quarantined=False,
        local_signature_valid=True,
        local_memory_max_mb=512.0,
    )
    assert ok.allowed
    assert ok.verdict == SecurityVerdict.ALLOW

    # 2. Tampered HMAC -> deny_signature.
    tampered = dict(token)
    tampered["epsilon_sec"] = 0.99
    bad_mac = verify_actor_launch_token(
        tampered, local_host_id="fog0", local_tier="fog"
    )
    assert not bad_mac.allowed
    assert bad_mac.verdict == SecurityVerdict.DENY_SIGNATURE

    # 3. Wrong secret -> deny_signature.
    wrong_secret = verify_actor_launch_token(
        token, local_host_id="fog0", local_tier="fog", secret=b"other-key"
    )
    assert not wrong_secret.allowed
    assert wrong_secret.verdict == SecurityVerdict.DENY_SIGNATURE

    # 4. Local risk > epsilon_sec (wire TOCTOU) -> deny_risk.
    risky = verify_actor_launch_token(
        token,
        local_host_id="fog0",
        local_tier="fog",
        local_risk_score=0.40,
    )
    assert not risky.allowed
    assert risky.verdict == SecurityVerdict.DENY_RISK

    # 5. Local quarantine -> deny_quarantine.
    quarantined = verify_actor_launch_token(
        token,
        local_host_id="fog0",
        local_tier="fog",
        local_quarantined=True,
    )
    assert not quarantined.allowed
    assert quarantined.verdict == SecurityVerdict.DENY_QUARANTINE

    # 6. Residency breach (tier outside allowed_tiers) -> deny_residency.
    cloud_token = issue_dispatch_token(
        host_id="cloud1",
        actor_tier="cloud",
        siem_epoch=7,
        allowed_tiers=("edge", "fog"),
    )
    residency_deny = verify_actor_launch_token(
        cloud_token, local_host_id="cloud1", local_tier="cloud"
    )
    assert not residency_deny.allowed
    assert residency_deny.verdict == SecurityVerdict.DENY_RESIDENCY

    # 7. Fused RSS > local memory.max -> deny_no_actor with RSS reason.
    oom_deny = verify_actor_launch_token(
        token,
        local_host_id="fog0",
        local_tier="fog",
        local_memory_max_mb=180.0,
    )
    assert not oom_deny.allowed
    assert oom_deny.verdict == SecurityVerdict.DENY_NO_ACTOR
    assert any("memory.max" in r for r in oom_deny.reasons)


def test_darpan_physical_session_validate_scope_and_omissions():
    from fogbus6_core.security.precommit import darpan_physical_session_validate

    state = bridge_state()
    clean = darpan_physical_session_validate(
        {TASK: "fog0"}, state, simulated_session_overhead_ms=2.0
    )
    assert clean["allowed"] is True
    assert clean["verdict"] == SecurityVerdict.ALLOW
    assert clean["elapsed_ms"] >= 2.0

    # Darpan checks physical presence & capacity, NOT SIEM quarantine/signatures.
    compromised = state.with_node(
        NodeState(
            host_id="fog0",
            tier="fog",
            cpu_cores=4,
            service_rate=2.5,
            signature_valid=False,
            quarantined=True,
            risk_score=0.95,
        )
    )
    darpan_on_attack = darpan_physical_session_validate({TASK: "fog0"}, compromised)
    assert darpan_on_attack["allowed"] is True
    assert "siem_risk_score" in darpan_on_attack["omitted_checks"]
    assert "phi_tier_residency" in darpan_on_attack["omitted_checks"]

    # Absent host -> denied by Darpan.
    absent = darpan_physical_session_validate({TASK: "cloud9"}, state)
    assert absent["allowed"] is False
    assert absent["verdict"] == SecurityVerdict.DENY_NO_ACTOR

    # Capacity exhaustion -> denied by Darpan.
    exhausted = state.with_node(
        NodeState(
            host_id="fog0",
            tier="fog",
            cpu_cores=4,
            service_rate=2.5,
            capacity_ms=100.0,
            queue_backlog_ms=150.0,
        )
    )
    cap_deny = darpan_physical_session_validate({TASK: "fog0"}, exhausted)
    assert cap_deny["allowed"] is False
    assert cap_deny["verdict"] == "deny_capacity"


def test_actor_handler_launch_gate_rejects_wire_toctou_and_fused_oom(
    fake_env, utils_importer, tmp_path, monkeypatch
):
    import json as _json
    from threading import Lock
    from unittest.mock import MagicMock

    utils_importer("actor")
    from utils.actor.messageHandler.handler import ActorMessageHandler
    from utils.connection.message.received import MessageReceived
    from utils.types import Component

    def _make_handler():
        h = ActorMessageHandler.__new__(ActorMessageHandler)
        h.basicComponent = MagicMock()
        h.basicComponent.hostID = "fog0"
        h.profiler = MagicMock()
        h.profiler.resources.cpu.utilization = 0.1
        h.profiler.resources.memory.utilization = 0.1
        h.containerManager = MagicMock()
        h.containerManager.enableOverlay = False
        h.initiator = MagicMock()
        h.resourcesDiscovery = MagicMock()
        h._runningIperfClient = Lock()
        h._runningIperfServer = Lock()
        return h

    def _msg(data):
        return MessageReceived(
            messageType=None,
            messageSubType=None,
            messageSubSubType=None,
            data=data,
            source=Component(addr=("10.0.0.1", 5000)),
        )

    base_data = {
        "userID": "u1",
        "userName": "user1",
        "taskName": "FusedSurveillanceCascade9-u1",
        "taskToken": "tok1",
        "childrenTaskTokens": [],
        "signedAttributes": [],
        "signature": "sig",
    }

    # Case 1: ACTOR_LOCAL_SECURITY_JSON reports local risk > epsilon_sec.
    sec_file = tmp_path / "local_sec.json"
    sec_file.write_text(
        _json.dumps(
            {
                "quarantined": False,
                "risk_score": 0.45,
                "signature_valid": True,
                "memory_max_mb": 1024.0,
            }
        )
    )
    monkeypatch.setenv("ACTOR_LOCAL_SECURITY_JSON", str(sec_file))
    h1 = _make_handler()
    h1.handleInitTaskExecutor(_msg(dict(base_data)))
    h1.initiator.initTaskExecutor.assert_not_called()
    assert (
        h1.basicComponent.sendMessage.call_args.kwargs["data"]["reason"]
        == "wire_toctou_security_denied"
    )

    # Case 2: Clean security, but ACTOR_MEMORY_MAX_MB < fused peak RSS budget.
    monkeypatch.delenv("ACTOR_LOCAL_SECURITY_JSON", raising=False)
    monkeypatch.setenv("ACTOR_MEMORY_MAX_MB", "180")
    h2 = _make_handler()
    h2.handleInitTaskExecutor(_msg(dict(base_data)))
    h2.initiator.initTaskExecutor.assert_not_called()
    assert (
        h2.basicComponent.sendMessage.call_args.kwargs["data"]["reason"]
        == "fused_rss_exceeds_memory_max"
    )

    # Case 3: Clean security and sufficient memory.max -> launches normally.
    monkeypatch.setenv("ACTOR_MEMORY_MAX_MB", "512")
    h3 = _make_handler()
    h3.handleInitTaskExecutor(_msg(dict(base_data)))
    h3.initiator.initTaskExecutor.assert_called_once()


def test_wave_excluded_hosts_and_failover_sub_cutoff_exclusion():
    """Sub-cutoff post-snapshot alert exclusion (t_last(j) > t(S)) in failover."""
    from fogbus6_core.security import (
        PrecommitError,
        admit_with_failover,
        wave_excluded_hosts,
    )

    state = ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=(
            NodeState("cloud0", "cloud", cpu_cores=8, service_rate=6.0),
            NodeState("fog0", "fog", cpu_cores=4, service_rate=2.5),
            NodeState("fog1", "fog", cpu_cores=4, service_rate=2.5),
            NodeState("edge0", "edge", cpu_cores=2, service_rate=1.0),
        ),
        links=(),
    )

    # fog0 gets a sub-cutoff alert AFTER snapshot (1050 ms = 1.05 s > 1.0 s),
    # with severity 0.08 <= epsilon_sec (0.25), while edge0's alert is AT
    # snapshot time (1000 ms = 1.0 s, not strictly greater) and fog1's is before.
    evt_before = SecurityEvent("ev-before", 900.0, "T1496", "fog1", 0.05)
    evt_equal = SecurityEvent("ev-equal", 1_000.0, "T1496", "edge0", 0.05)
    evt_after_sub = SecurityEvent("ev-after", 1_050.0, "T1496", "fog0", 0.08)
    live_sec = SecurityState(
        risk_by_host={"fog1": 0.05, "edge0": 0.05, "fog0": 0.08},
        quarantined=frozenset({"cloud0"}),
        events=(evt_after_sub, evt_equal, evt_before),
        detected_at_ms=1_050.0,
    )

    # Plain valid_at_dispatch allows fog0 because its decayed risk 0.08 <= 0.25.
    assert valid_at_dispatch(fog_placement_action("fog0"), state, live_sec).allowed

    # wave_excluded_hosts catches fog0 via events AND extra_alert_timestamps_s.
    assert wave_excluded_hosts(live_sec, 1.0) == frozenset({"fog0"})
    assert wave_excluded_hosts(
        live_sec, 1.0, extra_alert_timestamps_s={"edge0": 1.02}
    ) == frozenset({"fog0", "edge0"})
    assert wave_excluded_hosts(live_sec, 1.05) == frozenset()

    with pytest.raises(PrecommitError):
        wave_excluded_hosts("bad", 1.0)  # type: ignore[arg-type]
    with pytest.raises(PrecommitError):
        wave_excluded_hosts(live_sec, float("nan"))

    initial_action = fog_placement_action("cloud0")  # quarantined -> triggers failover

    # Case A: 3-arg reroute_fn receives excluded={"fog0"} and picks safe fog1.
    seen_excluded: list[frozenset[str]] = []

    def reroute_3arg(st, sec, excluded):
        seen_excluded.append(excluded)
        assert "fog0" in excluded
        return fog_placement_action("fog1")

    ok = admit_with_failover(
        initial_action,
        state,
        live_sec,
        reroute_fn=reroute_3arg,
        snapshot_timestamp_s=1.0,
    )
    assert seen_excluded == [frozenset({"fog0"})]
    assert ok.allowed is True
    assert ok.rerouted is True
    assert ok.committed is not None
    assert ok.committed.placement.hosts_used() == ("fog1",)

    # Case B: 2-arg reroute_fn unaware of wave exclusion proposes sub-cutoff fog0
    # -> rejected with DENY_RISK even though risk_of("fog0") = 0.08 <= 0.25.
    denied_2arg = admit_with_failover(
        initial_action,
        state,
        live_sec,
        reroute_fn=lambda st, sec: fog_placement_action("fog0"),
        snapshot_timestamp_s=1.0,
    )
    assert denied_2arg.allowed is False
    assert denied_2arg.verdict == SecurityVerdict.DENY_RISK
    assert denied_2arg.committed is None
    assert any("failover wave" in r for r in denied_2arg.final_outcome.reasons)

    # Case C: alert_timestamps_s alone (with no events in live_sec) excludes fog0.
    eventless_sec = SecurityState(
        risk_by_host={"fog0": 0.05},
        quarantined=frozenset({"cloud0"}),
    )
    denied_extra = admit_with_failover(
        initial_action,
        state,
        eventless_sec,
        reroute_fn=lambda st, sec: fog_placement_action("fog0"),
        snapshot_timestamp_s=1.0,
        alert_timestamps_s={"fog0": 1.05},
    )
    assert denied_extra.allowed is False
    assert denied_extra.verdict == SecurityVerdict.DENY_RISK
    assert denied_extra.committed is None


def test_wave_excluded_hosts_min_alert_delta_prevents_siem_noise_dos():
    """delta_retry guard prevents benign sub-cutoff SIEM noise DoS while blocking waves."""
    from fogbus6_core.security import (
        DEFAULT_RETRY_ALERT_DELTA,
        admit_with_failover,
        wave_excluded_hosts,
    )

    assert DEFAULT_RETRY_ALERT_DELTA == pytest.approx(0.05)

    state = ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=(
            NodeState("cloud0", "cloud", cpu_cores=8, service_rate=6.0),
            NodeState("fog0", "fog", cpu_cores=4, service_rate=2.5),
            NodeState("fog1", "fog", cpu_cores=4, service_rate=2.5),
            NodeState("edge0", "edge", cpu_cores=2, service_rate=1.0),
        ),
        links=(),
    )
    # fog0 gets a tiny post-snapshot SIEM noise tick (0.01 < 0.05, unquarantined, risk <= 0.25);
    # fog1 gets a correlated compromise-wave alert (0.08 >= 0.05, risk <= 0.25).
    evt_noise = SecurityEvent("ev-noise", 1_050.0, "T1496", "fog0", 0.01)
    evt_wave = SecurityEvent("ev-wave", 1_060.0, "T1496", "fog1", 0.08)
    live_sec = SecurityState(
        risk_by_host={"fog0": 0.01, "fog1": 0.08},
        quarantined=frozenset({"cloud0"}),
        events=(evt_noise, evt_wave),
        detected_at_ms=1_060.0,
    )

    # Without delta guard (min_alert_delta=0.0): both fog0 and fog1 excluded.
    assert wave_excluded_hosts(live_sec, 1.0, min_alert_delta=0.0) == frozenset(
        {"fog0", "fog1"}
    )
    # With delta_retry=0.05: benign noise on fog0 does NOT exclude fog0, while
    # correlated wave alert (0.08 >= 0.05) on fog1 STILL excludes fog1.
    assert wave_excluded_hosts(
        live_sec, 1.0, min_alert_delta=DEFAULT_RETRY_ALERT_DELTA
    ) == frozenset({"fog1"})

    # ReAdmitOnce can safely reroute from quarantined cloud0 to noise-only peer fog0...
    initial_action = fog_placement_action("cloud0")
    ok_noise = admit_with_failover(
        initial_action,
        state,
        live_sec,
        reroute_fn=lambda st, sec, excl: fog_placement_action("fog0"),
        snapshot_timestamp_s=1.0,
        min_alert_delta=DEFAULT_RETRY_ALERT_DELTA,
    )
    assert ok_noise.allowed is True
    assert ok_noise.rerouted is True
    assert ok_noise.committed is not None
    assert ok_noise.committed.placement.hosts_used() == ("fog0",)

    # ...while still blocking a failover reroute onto wave-alerted peer fog1.
    denied_wave = admit_with_failover(
        initial_action,
        state,
        live_sec,
        reroute_fn=lambda st, sec: fog_placement_action("fog1"),
        snapshot_timestamp_s=1.0,
        min_alert_delta=DEFAULT_RETRY_ALERT_DELTA,
    )
    assert denied_wave.allowed is False
    assert denied_wave.verdict == SecurityVerdict.DENY_RISK
    assert denied_wave.committed is None


def test_rcu_write_lock_and_pickle_roundtrip():
    """LiveSecurityRCU serialises concurrent writers and survives unpickling."""
    import pickle
    import threading

    from fogbus6_core.security.precommit import LiveSecurityRCU

    rcu = LiveSecurityRCU(bridge_state(), SecurityState(), siem_epoch=0)
    errors: list[BaseException] = []

    def writer() -> None:
        try:
            for _ in range(50):
                rcu.update(security=SecurityState(risk_by_host={"fog0": 0.1}))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert rcu.siem_epoch == 200

    restored = pickle.loads(pickle.dumps(rcu))
    assert restored.siem_epoch == 200
    restored.update(security=SecurityState(risk_by_host={"fog0": 0.2}))
    assert restored.siem_epoch == 201


def test_verify_actor_launch_token_enforces_min_siem_epoch():
    """verify_actor_launch_token rejects malformed or stale siem_epoch."""
    import hashlib
    import hmac
    import json

    from fogbus6_core.security.precommit import (
        DEFAULT_DISPATCH_TOKEN_SECRET,
        PrecommitError,
        _canonical_token_bytes,
        issue_dispatch_token,
        verify_actor_launch_token,
    )

    token = issue_dispatch_token(
        host_id="fog0", actor_tier="fog", siem_epoch=5, epsilon_sec=0.25
    )
    ok = verify_actor_launch_token(
        token, local_host_id="fog0", local_tier="fog", min_siem_epoch=5
    )
    assert ok.allowed

    stale = verify_actor_launch_token(
        token, local_host_id="fog0", local_tier="fog", min_siem_epoch=6
    )
    assert not stale.allowed
    assert stale.verdict == SecurityVerdict.DENY_SIGNATURE
    assert any("siem_epoch" in reason for reason in stale.reasons)

    for bad_min in (-1, True, "5"):
        with pytest.raises(PrecommitError, match="min_siem_epoch"):
            verify_actor_launch_token(
                token,
                local_host_id="fog0",
                local_tier="fog",
                min_siem_epoch=bad_min,  # type: ignore[arg-type]
            )

    for bad_epoch in (-1, True, "5"):
        crafted = dict(token)
        crafted["siem_epoch"] = bad_epoch
        crafted["hmac_sha256"] = hmac.new(
            DEFAULT_DISPATCH_TOKEN_SECRET,
            _canonical_token_bytes(crafted),
            hashlib.sha256,
        ).hexdigest()
        res = verify_actor_launch_token(
            crafted, local_host_id="fog0", local_tier="fog"
        )
        assert not res.allowed
        assert res.verdict == SecurityVerdict.DENY_SIGNATURE
    assert json.dumps(token)  # sanity check serializable


def test_actor_handler_epoch_replay_meta_tightening_and_require_token(
    fake_env, utils_importer, tmp_path, monkeypatch
):
    """Handler enforces monotonic siem_epoch, unsigned meta tightening, and fail-closed token mode."""
    import json as _json
    from threading import Lock
    from unittest.mock import MagicMock

    from fogbus6_core.security.precommit import issue_dispatch_token

    utils_importer("actor")
    from utils.actor.messageHandler.handler import ActorMessageHandler
    from utils.connection.message.received import MessageReceived
    from utils.types import Component

    def _make_handler(host_id="fog0"):
        h = ActorMessageHandler.__new__(ActorMessageHandler)
        h.basicComponent = MagicMock()
        h.basicComponent.hostID = host_id
        h.profiler = MagicMock()
        h.profiler.resources.cpu.utilization = 0.1
        h.profiler.resources.memory.utilization = 0.1
        h.containerManager = MagicMock()
        h.containerManager.enableOverlay = False
        h.initiator = MagicMock()
        h.resourcesDiscovery = MagicMock()
        h._runningIperfClient = Lock()
        h._runningIperfServer = Lock()
        h._min_siem_epoch = 0
        return h

    def _msg(data):
        return MessageReceived(
            messageType=None,
            messageSubType=None,
            messageSubSubType=None,
            data=data,
            source=Component(addr=("10.0.0.1", 5000)),
        )

    base_data = {
        "userID": "u1",
        "userName": "user1",
        "taskName": "NaiveFormula0-u1",
        "taskToken": "tok1",
        "childrenTaskTokens": [],
        "signedAttributes": [],
        "signature": "sig",
    }

    # 1. Unsigned dispatchSecurityMeta CANNOT raise epsilon_sec above local_sec,
    #    but CAN tighten it (accepting both snake_case and camelCase).
    sec_file = tmp_path / "local_sec.json"
    sec_file.write_text(
        _json.dumps(
            {
                "quarantined": False,
                "risk_score": 0.30,
                "signature_valid": True,
                "epsilon_sec": 0.25,
                "tier": "fog",
                "siem_epoch": 3,
            }
        )
    )
    monkeypatch.setenv("ACTOR_LOCAL_SECURITY_JSON", str(sec_file))
    monkeypatch.delenv("ACTOR_DISPATCH_TOKEN_SECRET", raising=False)
    monkeypatch.delenv("ACTOR_REQUIRE_DISPATCH_TOKEN", raising=False)
    monkeypatch.delenv("ACTOR_TIER", raising=False)

    h_raise = _make_handler()
    data_raise = dict(
        base_data, dispatchSecurityMeta={"epsilon_sec": 0.90, "epsilonSec": 0.90}
    )
    h_raise.handleInitTaskExecutor(_msg(data_raise))
    h_raise.initiator.initTaskExecutor.assert_not_called()
    assert (
        h_raise.basicComponent.sendMessage.call_args.kwargs["data"]["reason"]
        == "wire_toctou_security_denied"
    )

    sec_file.write_text(
        _json.dumps(
            {
                "quarantined": False,
                "risk_score": 0.15,
                "signature_valid": True,
                "epsilon_sec": 0.25,
                "tier": "fog",
                "siem_epoch": 3,
            }
        )
    )
    h_tighten = _make_handler()
    data_tighten = dict(base_data, dispatchSecurityMeta={"epsilonSec": 0.10})
    h_tighten.handleInitTaskExecutor(_msg(data_tighten))
    h_tighten.initiator.initTaskExecutor.assert_not_called()

    # 2. Cross-epoch replay rejection (both vs local_sec.siem_epoch and handler _min_siem_epoch).
    secret = b"prod-secret-xyz"
    monkeypatch.setenv("ACTOR_DISPATCH_TOKEN_SECRET", "prod-secret-xyz")
    monkeypatch.setenv("ACTOR_TIER", "fog")
    h_epoch = _make_handler()

    # Epoch 2 < local_sec.siem_epoch (3) -> denied.
    tok_old_local = issue_dispatch_token(
        host_id="fog0", actor_tier="fog", siem_epoch=2, epsilon_sec=0.25, secret=secret
    )
    h_epoch.handleInitTaskExecutor(
        _msg(dict(base_data, dispatchSecurityToken=tok_old_local))
    )
    h_epoch.initiator.initTaskExecutor.assert_not_called()

    # Epoch 5 passes and advances h_epoch._min_siem_epoch to 5.
    tok_ep5 = issue_dispatch_token(
        host_id="fog0", actor_tier="fog", siem_epoch=5, epsilon_sec=0.25, secret=secret
    )
    h_epoch.handleInitTaskExecutor(_msg(dict(base_data, dispatchSecurityToken=tok_ep5)))
    assert h_epoch.initiator.initTaskExecutor.call_count == 1
    assert h_epoch._min_siem_epoch == 5

    # Replay of epoch 4 (< 5) -> rejected even though 4 >= local_sec.siem_epoch (3).
    tok_ep4 = issue_dispatch_token(
        host_id="fog0", actor_tier="fog", siem_epoch=4, epsilon_sec=0.25, secret=secret
    )
    h_epoch.handleInitTaskExecutor(_msg(dict(base_data, dispatchSecurityToken=tok_ep4)))
    assert h_epoch.initiator.initTaskExecutor.call_count == 1
    assert (
        h_epoch.basicComponent.sendMessage.call_args.kwargs["data"]["reason"]
        == "wire_toctou_security_denied"
    )

    # 3. ACTOR_REQUIRE_DISPATCH_TOKEN=1 fails closed when secret, token, hostID, or tier is missing.
    monkeypatch.delenv("ACTOR_LOCAL_SECURITY_JSON", raising=False)
    monkeypatch.setenv("ACTOR_REQUIRE_DISPATCH_TOKEN", "1")
    monkeypatch.delenv("ACTOR_DISPATCH_TOKEN_SECRET", raising=False)
    h_no_secret = _make_handler()
    h_no_secret.handleInitTaskExecutor(
        _msg(dict(base_data, dispatchSecurityToken=tok_ep5))
    )
    h_no_secret.initiator.initTaskExecutor.assert_not_called()

    monkeypatch.setenv("ACTOR_DISPATCH_TOKEN_SECRET", "prod-secret-xyz")
    h_no_token = _make_handler()
    h_no_token.handleInitTaskExecutor(_msg(dict(base_data)))
    h_no_token.initiator.initTaskExecutor.assert_not_called()

    h_no_host = _make_handler(host_id="")
    h_no_host.handleInitTaskExecutor(
        _msg(dict(base_data, dispatchSecurityToken=tok_ep5))
    )
    h_no_host.initiator.initTaskExecutor.assert_not_called()

    monkeypatch.delenv("ACTOR_TIER", raising=False)
    h_no_tier = _make_handler(host_id="fog0")
    h_no_tier.handleInitTaskExecutor(
        _msg(dict(base_data, dispatchSecurityToken=tok_ep5))
    )
    h_no_tier.initiator.initTaskExecutor.assert_not_called()

    # With secret + token + hostID + tier all present -> launches.
    monkeypatch.setenv("ACTOR_TIER", "fog")
    h_ok = _make_handler(host_id="fog0")
    h_ok.handleInitTaskExecutor(_msg(dict(base_data, dispatchSecurityToken=tok_ep5)))
    h_ok.initiator.initTaskExecutor.assert_called_once()

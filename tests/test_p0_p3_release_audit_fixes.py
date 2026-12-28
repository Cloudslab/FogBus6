"""Regression tests for the v1.0.0 P0-P3 clean-room & 10-subagent audit fixes."""

from __future__ import annotations

import http.client
import subprocess
import sys
import threading
from pathlib import Path

from fogbus6_core.continuum import get_workload
from fogbus6_core.contracts import (
    CertificateReport,
    ContinuumState,
    ControlSpec,
    LinkState,
    NodeState,
    SecurityState,
    TwinSnapshot,
)
from fogbus6_core.intelligence import (
    CertificatePolicy,
    DeepSeekTransport,
    LiveTransportError,
    MaskAwareSymbolicAutoTunerPlugin,
)
from fogbus6_core.pramana.online_gate import PramanaGate
from fogbus6_core.scheduler import ConformalDynaGate
from fogbus6_core.twin import TwinCalibrator

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_p0_1_certificate_policy_rejects_failed_regret_report() -> None:
    """CertificatePolicy.accepts() must reject passed=False (e.g. Regret_1 >= MDD)."""
    policy = CertificatePolicy()
    failed_regret = CertificateReport(
        spec_id="phi-shaped",
        snapshot_id="snap-6host",
        passed=False,
        kappa=0.58,
        rho=0.91,
        shield_yield=0.50,
        delta_lower_ms=40.0,
        delta_upper_ms=45.0,
        mdd_ms=25.21,
        delta_basis="measured",
        mdd_statistic="both",
        failures=("top-1 makespan regret: 32.00 ms >= MDD 25.21 ms",),
    )
    violations = policy.violations(failed_regret)
    assert any("top-1 makespan regret" in item for item in violations)
    assert policy.accepts(failed_regret) is False


def test_p1_4_intelligence_exports_and_fenced_json_parsing() -> None:
    """Top-level intelligence package exports headline tuner & strips JSON fences."""
    assert MaskAwareSymbolicAutoTunerPlugin is not None
    assert LiveTransportError is not None
    transport = DeepSeekTransport(
        api_key="test-key", base_url="https://api.example.com/v1"
    )
    fenced_doc = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": '```json\n{"weights_physical": {"response": 1.0}}\n```'
                },
            }
        ]
    }
    parsed = transport._validate_reply(fenced_doc)
    assert parsed == {"weights_physical": {"response": 1.0}}
    assert transport.calls == 1


def test_p1_5_pramana_gate_supports_over_30_all_task_actors() -> None:
    """Default maximum_evaluations=256 supports >30 all-task hosts without crashing."""
    gate = PramanaGate()
    assert gate.maximum_evaluations == 256
    nodes = tuple(
        NodeState(f"actor-{idx:02d}", "fog", cpu_cores=4, service_rate=1.5)
        for idx in range(40)
    )
    links = tuple(
        LinkState(
            a.host_id, b.host_id, latency_ms=1.0, bandwidth_bytes_per_ms=1e5
        )
        for a in nodes
        for b in nodes
        if a.host_id != b.host_id
    )
    state = ContinuumState(
        generation=1, timestamp_ms=100.0, nodes=nodes, links=links
    )
    snap = TwinSnapshot(
        snapshot_id="snap-40",
        created_at_ms=100.0,
        state=state,
        security=SecurityState(),
        model_version="twin-1",
    )
    graph = get_workload("W2").graph
    spec = ControlSpec(spec_id="s40", weights_physical={"response": 1.0})
    action = gate.decide(graph, snap, spec=spec, mdd_online_ms=2.0)
    assert action.placement


def test_p3_2_conformal_dyna_gate_refuses_non_positive_delta() -> None:
    """Non-positive delta_hat_ms must be refused cleanly even when quantile is 0.0."""
    cal = TwinCalibrator(scope="test").conformal
    for _ in range(25):
        cal.observe(50.0, 50.0)
    gate = ConformalDynaGate(cal, alpha=0.1, margin_ratio=0.25)
    for non_pos in (0.0, -2.5):
        dec = gate.decide(delta_hat_ms=non_pos)
        assert dec.admitted is False
        assert "non-positive" in dec.reason
        assert dec.delta_hat_ms == non_pos


def test_p2_1_security_publisher_bounds_content_length() -> None:
    """security_state_publisher rejects negative, oversized, and non-object bodies."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import security_state_publisher as pub

    store = pub.StateStore()
    server = pub.serve(store, "127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST", "/event", body=b"{}", headers={"Content-Length": "-1"}
        )
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST", "/event", body=b"{}", headers={"Content-Length": "100000"}
        )
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 413

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/event",
            body=b"[1, 2, 3]",
            headers={"Content-Length": "9"},
        )
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400
    finally:
        server.shutdown()
        server.server_close()


def test_p3_1_reproducibility_rss_table_and_citation_cff() -> None:
    """REPRODUCIBILITY.md RSS table matches handler.py and CITATION.cff is valid."""
    repro = (REPO_ROOT / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    assert "\u2014" not in repro
    for expected_row in (
        "| `W2` | `VideoOcrPipeline6` | `diamond` | 5 / 2 | 580.00 | `6 All` | `edge/fog/cloud` | 184.0 | 211.60 |",
        "| `W3` | `MedicalStreamAnalytics8` | `fork_join` | 4 / 3 | 300.00 | `7 E/F, 1 All` | `edge/fog` | 186.0 | 213.90 |",
        "| `S19` | `BlobAudit5` | `serial` | 5 / 1 | 15.74 | `5 All` | `edge/fog/cloud` | 168.0 | 193.20 |",
        "| `S36` | `FedAvgRound8` | `fork_join` | 3 / 6 | 44.49 | `6 E/F, 2 All` | `edge/fog` | 182.0 | 209.30 |",
        "| `S33` | `ParallelWide8` | `fan_out` | 1 / 8 | 700.00 | `8 All` | `edge/fog/cloud` | 188.0 | 216.20 |",
    ):
        assert expected_row in repro, f"Missing row: {expected_row}"

    cff_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "cff-version: 1.2.0" in cff_text
    assert 'version: "1.0.0"' in cff_text
    assert "license: Apache-2.0" in cff_text
    assert 'family-names: "Deng"' in cff_text
    assert 'family-names: "Wang"' in cff_text
    assert 'family-names: "Buyya"' in cff_text

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "@software{deng2026fogbus6," in readme_text
    citation_section = readme_text.split("## Citation", 1)[1].split(
        "## License", 1
    )[0]
    assert "note" not in citation_section.lower()
    assert "cite this software using the metadata below." in cff_text


def test_p1_7_my_first_scheduler_runs_standalone() -> None:
    """examples/my_first_scheduler.py runs standalone without docker/mysql."""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "my_first_scheduler.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Scheduled tasks -> hosts:" in proc.stdout

"""Tests for the published-state server that feeds the commit-time check.

The server is the observation point for the campaign: a GET returns the current
risk view with the model's own detection stamp, and a POST folds one MITRE
observation into the risk model. These tests pin both routes, the error path,
the detection-time provenance, the lock that serialises the shared risk
model, and the quarantine threshold behaviour that M3 depends on.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from fogbus6_core.contracts import SecurityEvent, SecurityState


def _store_module():
    from scripts import security_state_publisher as publisher

    return publisher


def _post(url, payload):
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method="POST")
    return urllib.request.urlopen(request, timeout=2)


def _get(url):
    return urllib.request.urlopen(url, timeout=2).read()


def _event(severity=0.9, host="edge-a", event_id="e1", timestamp_ms=1_000_000.0):
    return SecurityEvent(
        event_id=event_id, timestamp_ms=timestamp_ms, technique="T1496",
        target_host=host, severity=severity)


def test_no_detection_is_published_before_the_first_event():
    """A clean publisher must not claim it observed something just now.

    ``detected_at_ms`` is the model's provenance, not the read time. Before the
    first event there is no detection, so the field is ``None`` and the master's
    freshness check refuses the document instead of accepting an unobserved
    clean state.
    """
    publisher = _store_module()
    ticks = iter([10.0, 11.0])
    store = publisher.StateStore(clock=lambda: next(ticks))

    first = store.state_now()
    second = store.state_now()
    assert first.detected_at_ms is None
    assert second.detected_at_ms is None


def test_published_detection_time_is_the_events_own_time():
    """The read time decays risk; it does not restamp the detection."""
    publisher = _store_module()
    # The clock is far ahead of the observation: a read-time stamp would be
    # 20_000 ms while the event says 1_000_000 ms.
    store = publisher.StateStore(clock=lambda: 20.0)
    state = store.observe(_event(timestamp_ms=1_000_000.0))
    assert state.detected_at_ms == pytest.approx(1_000_000.0)
    # A later read with a different clock keeps the same provenance.
    assert store.state_now().detected_at_ms == pytest.approx(1_000_000.0)


def test_observation_raises_risk_and_quarantines():
    publisher = _store_module()
    store = publisher.StateStore(clock=lambda: 20.0)
    state = store.observe(_event(severity=0.9))
    assert state.risk_of("edge-a") > 0.0
    assert "edge-a" in state.quarantined


def test_concurrent_observations_are_serialised():
    """Every detection is folded once under the store lock, with no lost update or raise.

    The model is documented as not thread-safe and the server is threaded, so
    without the store's lock this run either raises in the model's duplicate
    scan or interleaves the decay stamps. With the lock the final score is the
    analytic sum of the severities.
    """
    publisher = _store_module()
    store = publisher.StateStore(clock=lambda: 0.0)  # no decay between folds
    hosts = [f"edge-{index}" for index in range(4)]
    per_host = 40
    severity = 0.01
    errors: list[BaseException] = []
    barrier = threading.Barrier(len(hosts) * 2)

    def worker(host: str, offset: int) -> None:
        try:
            barrier.wait(timeout=5)
            for index in range(per_host):
                if (index + offset) % 2:
                    continue
                store.observe(
                    _event(
                        severity=severity,
                        host=host,
                        event_id=f"{host}-{offset}-{index}",
                        # One stamp, so the analytic sum below carries no
                        # inter-event decay and the expected value is exact.
                        timestamp_ms=1_000_000.0,
                    )
                )
        except BaseException as exc:  # pragma: no cover - the failure mode
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(host, offset))
        for host in hosts
        for offset in (0, 1)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, f"concurrent observes raised: {errors!r}"

    state = store.state_now()
    for host in hosts:
        # Each worker folds half of the events; two workers per host.
        expected = per_host * severity
        assert state.risk_of(host) == pytest.approx(expected, abs=1e-9)
    # The model's window is bounded, but no event was dropped *by a race*:
    # every retained record has a distinct id.
    assert state.events
    assert len({event.event_id for event in state.events}) == len(state.events)


def test_http_routes():
    publisher = _store_module()
    store = publisher.StateStore(clock=lambda: 30.0)
    server = publisher.serve(store, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}/"
    try:
        # No event yet: the published state carries no detection stamp.
        payload = json.loads(_get(base + "state"))
        state = SecurityState.from_dict(payload)
        assert state.detected_at_ms is None

        response = _post(base + "event", _event(severity=0.9).to_dict())
        body = json.loads(response.read())
        assert "edge-a" in body["quarantined"]
        # The response's stamp is the event's own detection time.
        assert body["detected_at_ms"] == pytest.approx(1_000_000.0)

        fresh = SecurityState.from_dict(json.loads(_get(base + "state")))
        assert "edge-a" in fresh.quarantined
        assert fresh.detected_at_ms == pytest.approx(1_000_000.0)
    finally:
        server.shutdown()
        server.server_close()


def test_http_errors():
    publisher = _store_module()
    store = publisher.StateStore(clock=lambda: 40.0)
    server = publisher.serve(store, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}/"
    try:
        with pytest.raises(urllib.error.HTTPError) as missing:
            _get(base + "nope")
        assert missing.value.code == 404

        with pytest.raises(urllib.error.HTTPError) as bad:
            _post(base + "event", {"event_id": ""})
        assert bad.value.code == 400

        with pytest.raises(urllib.error.HTTPError) as unknown_technique:
            _post(base + "event", {
                "event_id": "x", "timestamp_ms": 1.0,
                "technique": "T9999", "target_host": "edge-a",
                "severity": 0.5})
        assert unknown_technique.value.code == 400
    finally:
        server.shutdown()
        server.server_close()

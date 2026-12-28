"""End-to-end test of the feed path: publisher -> HTTP -> gate -> verdict.

The unit tests cover the publisher and the gate separately, and one test covers the
gate reading a file feed. This one closes the loop the campaign actually uses: a live
HTTP publisher on an ephemeral port, the gate's ``HttpJsonFeed`` pointed at it, a
MITRE observation injected through ``POST /event``, and the verdict that follows.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request

from fogbus6_core.contracts import SCHEMA_VERSION


class MockCPU:
    total = 4


class MockResources:
    cpu = MockCPU()


class MockActor:
    def __init__(self, hostID, tier):
        self.hostID = hostID
        self.tier = tier
        self.actorResources = MockResources()


def _post_event(url, event):
    request = urllib.request.Request(
        url, data=json.dumps(event).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=2) as response:
        return json.loads(response.read())


def test_injected_event_reaches_the_gate_over_http(master_utils):
    from utils.master.security import feeds, live_precommit

    from scripts import security_state_publisher as publisher

    store = publisher.StateStore()
    server = publisher.serve(store, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}/"
    actors = [MockActor("edge-a", "edge"), MockActor("fog-a", "fog")]
    try:
        gate = live_precommit.LivePrecommitGate(
            feed=feeds.HttpJsonFeed(base + "state", timeout_s=1.0),
            mode=live_precommit.MODE_AUDIT)

        # The publisher reports detections, not reads: a document with no
        # event has no ``detected_at_ms`` and the master's freshness check
        # refuses it (fail closed). Establish a live observation first, stamped
        # with the publisher's own detection time.
        _post_event(base + "event", {
            "schema_version": SCHEMA_VERSION,
            "event_id": "benign-edge-a",
            "timestamp_ms": time.time() * 1000.0,
            "technique": "T1496",
            "target_host": "edge-a",
            "severity": 0.0,
        })

        clean = gate.check({"t1": "edge-a"}, actors)
        assert clean.allowed is True
        assert clean.state_available is True

        _post_event(base + "event", {
            "schema_version": SCHEMA_VERSION,
            "event_id": "T1496-edge-a",
            # A real detection time, so the feed is fresh for this check and
            # the verdict is about the quarantine rather than about staleness.
            "timestamp_ms": time.time() * 1000.0,
            "technique": "T1496",
            "target_host": "edge-a",
            "severity": 0.9,
        })

        after = gate.check({"t1": "edge-a"}, actors)
        assert after.allowed is False
        assert after.verdict == "deny_quarantine"
        assert after.elapsed_ms >= 0.0

        # A placement that avoids the quarantined host is still allowed.
        elsewhere = gate.check({"t1": "fog-a"}, actors)
        assert elsewhere.allowed is True
    finally:
        server.shutdown()
        server.server_close()

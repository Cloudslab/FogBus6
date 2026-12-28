"""Tests for the published security-state feed that the gate reads.

The feed is a trust boundary: a malformed, missing, stale or unreachable
document must read as "no state", never as "clean". These tests pin each of
those paths, plus URI parsing.
"""

from __future__ import annotations

import json
import time

import pytest

from fogbus6_core.contracts import SCHEMA_VERSION, SecurityState


def _module(master_utils):
    from utils.master.security import feeds

    return feeds


def _write(path, payload):
    path.write_text(json.dumps(payload))
    return path


def _fresh_payload(**overrides):
    payload = {
        "schema_version": SCHEMA_VERSION,
        "risk_by_host": {"edge-a": 0.05},
        "quarantined": [],
        "unsigned_images": [],
        "events": [],
        "detected_at_ms": time.time() * 1000.0,
    }
    payload.update(overrides)
    return payload


def test_fresh_file_feed_returns_a_state(master_utils, tmp_path):
    feeds = _module(master_utils)
    path = _write(tmp_path / "state.json", _fresh_payload())
    state = feeds.JsonFileFeed(str(path))()
    assert isinstance(state, SecurityState)
    assert state.risk_of("edge-a") == pytest.approx(0.05)


def test_stale_file_feed_returns_none(master_utils, tmp_path):
    feeds = _module(master_utils)
    old = time.time() * 1000.0 - 5000.0
    path = _write(tmp_path / "state.json", _fresh_payload(detected_at_ms=old))
    assert feeds.JsonFileFeed(str(path), max_age_ms=1000.0)() is None


def test_malformed_file_returns_none(master_utils, tmp_path):
    feeds = _module(master_utils)
    path = tmp_path / "state.json"
    path.write_text("{not json")
    assert feeds.JsonFileFeed(str(path))() is None


def test_missing_file_returns_none(master_utils, tmp_path):
    feeds = _module(master_utils)
    assert feeds.JsonFileFeed(str(tmp_path / "absent.json"))() is None


def test_state_without_timestamp_is_refused(master_utils, tmp_path):
    feeds = _module(master_utils)
    payload = _fresh_payload()
    payload.pop("detected_at_ms")
    path = _write(tmp_path / "state.json", payload)
    assert feeds.JsonFileFeed(str(path))() is None


def test_unreachable_http_feed_returns_none(master_utils):
    feeds = _module(master_utils)
    feed = feeds.HttpJsonFeed("http://127.0.0.1:9/state", timeout_s=0.2)
    assert feed() is None


def test_feed_uri_parsing(master_utils, monkeypatch, tmp_path):
    feeds = _module(master_utils)
    monkeypatch.delenv(feeds.FEED_URI_ENV, raising=False)
    assert feeds.feed_from_env() is None

    monkeypatch.setenv(feeds.FEED_URI_ENV, "file://" + str(tmp_path / "s.json"))
    assert isinstance(feeds.feed_from_env(), feeds.JsonFileFeed)

    monkeypatch.setenv(feeds.FEED_URI_ENV, "http://127.0.0.1:8000/state")
    assert isinstance(feeds.feed_from_env(), feeds.HttpJsonFeed)

    monkeypatch.setenv(feeds.FEED_URI_ENV, "ftp://example/state")
    with pytest.raises(feeds.FeedError):
        feeds.feed_from_env()


def test_gate_uses_the_configured_feed(master_utils, monkeypatch, tmp_path):
    from utils.master.security import feeds
    from utils.master.security import live_precommit as lp

    path = _write(tmp_path / "state.json", _fresh_payload(
        quarantined=["edge-a"]))
    monkeypatch.setenv(feeds.FEED_URI_ENV, "file://" + str(path))
    gate = lp.LivePrecommitGate(mode=lp.MODE_AUDIT)

    class CPU:
        total = 4

    class Resources:
        cpu = CPU()

    class Actor:
        hostID = "edge-a"
        tier = "edge"
        actorResources = Resources()

    decision = gate.check({"t1": "edge-a"}, [Actor()])
    assert decision.state_available is True
    assert decision.allowed is False
    assert decision.verdict == "deny_quarantine"

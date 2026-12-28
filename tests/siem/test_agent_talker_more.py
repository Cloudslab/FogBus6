"""Additional SIEM utils tests: AgentTalker HTTP boundary, audit logger, email.

``AgentTalker`` talks to the running agent process over HTTP, so
``requests.get``/``requests.post`` are mocked (no socket opened). The
``FileAuditLogger`` it constructs would write to ``logs/`` on disk, so the
instance logger is swapped for a mock. The email notifier's ``SMTP_SSL``
connection is mocked the same way.
"""

from __future__ import annotations

import sys
from unittest import mock

import pytest
import requests


@pytest.fixture
def siem_utils(siem_path, fake_env):
    """Load SIEM's utils package fresh so ``import utils.*`` hits it."""
    for name in list(sys.modules):
        if name == "utils" or name.startswith("utils."):
            del sys.modules[name]
    yield
    for name in list(sys.modules):
        if name == "utils" or name.startswith("utils."):
            del sys.modules[name]


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _make_talker(monkeypatch, *, get_result=None, post_result=None, fail=False):
    """Build an AgentTalker with requests.get/post replaced and audit off."""
    calls = {"get": [], "post": []}

    def fake_get(url, **kwargs):
        calls["get"].append((url, kwargs))
        if fail:
            raise requests.RequestException("get failed")
        return _FakeResponse(get_result)

    def fake_post(url, **kwargs):
        calls["post"].append((url, kwargs))
        if fail:
            raise requests.RequestException("post failed")
        return _FakeResponse(post_result)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)

    from utils.agent_talker import AgentTalker

    talker = AgentTalker("192.168.1.10", 8080, "siem", "secret")
    talker.audit_logger.log = mock.Mock()
    return talker, calls


def test_init_sets_connection_attributes(siem_utils, monkeypatch):
    talker, _ = _make_talker(monkeypatch)
    assert talker.ip == "192.168.1.10"
    assert talker.port == 8080
    assert talker.base_url == "http://192.168.1.10:8080"
    assert talker.auth.username == "siem"
    assert talker.auth.password == "secret"


def test_static_getters_hit_expected_paths(siem_utils, monkeypatch):
    talker, calls = _make_talker(monkeypatch, get_result={"stale": 1})

    assert talker.get_static_storage() == {"stale": 1}
    assert talker.get_static_network_config() == {"stale": 1}
    assert talker.get_static_host_config() == {"stale": 1}
    assert talker.get_static_images() == {"stale": 1}

    urls = [url for url, _ in calls["get"]]
    assert urls == [
        "http://192.168.1.10:8080/static/storage",
        "http://192.168.1.10:8080/static/network-config",
        "http://192.168.1.10:8080/static/host-config",
        "http://192.168.1.10:8080/static/images",
    ]
    # every response is audited under its own endpoint path
    audited = [
        c.kwargs["file_path"] for c in talker.audit_logger.log.call_args_list
    ]
    assert audited == [
        "static/storage",
        "static/network-config",
        "static/host-config",
        "static/images",
    ]


def test_dynamic_getters_hit_expected_paths(siem_utils, monkeypatch):
    talker, calls = _make_talker(monkeypatch, get_result=[{"id": "c1"}])

    assert talker.get_dynamic_network_containers() == [{"id": "c1"}]
    assert talker.get_dynamic_network_host() == [{"id": "c1"}]
    assert talker.get_dynamic_storage() == [{"id": "c1"}]
    assert talker.get_dynamic_computation() == [{"id": "c1"}]
    assert talker.get_dynamic_containers() == [{"id": "c1"}]

    urls = [url for url, _ in calls["get"]]
    assert urls == [
        "http://192.168.1.10:8080/dynamic/network-container",
        "http://192.168.1.10:8080/dynamic/network-host",
        "http://192.168.1.10:8080/dynamic/storage",
        "http://192.168.1.10:8080/dynamic/computation",
        "http://192.168.1.10:8080/dynamic/containers",
    ]


def test_post_dynamic_stop_container_builds_payload(siem_utils, monkeypatch):
    talker, calls = _make_talker(monkeypatch, post_result={"result": "stopped"})

    assert talker.post_dynamic_stop_container("89d79f69ae") == {
        "result": "stopped"
    }
    url, kwargs = calls["post"][0]
    assert url == "http://192.168.1.10:8080/dynamic/containers"
    assert kwargs["json"] == {"action": "stop", "container_id": "89d79f69ae"}
    last_call = talker.audit_logger.log.call_args_list[-1][1]
    assert last_call["file_path"] == "dynamic/containers"


def test_get_returns_none_on_request_failure(siem_utils, monkeypatch, capsys):
    talker, _ = _make_talker(monkeypatch, fail=True)

    assert talker._get("static/storage") is None
    assert "An error occurred" in capsys.readouterr().out


def test_post_returns_none_on_request_failure(siem_utils, monkeypatch, capsys):
    talker, _ = _make_talker(monkeypatch, fail=True)

    assert talker._post("dynamic/containers", {"action": "stop"}) is None
    assert "An error occurred" in capsys.readouterr().out


def test_get_handles_http_error_status(siem_utils, monkeypatch, capsys):
    class _HttpErrorResponse:
        def raise_for_status(self):
            raise requests.HTTPError("500 Internal Server Error")

        def json(self):
            return {}

    monkeypatch.setattr(requests, "get", lambda url, **kw: _HttpErrorResponse())

    from utils.agent_talker import AgentTalker

    talker = AgentTalker("1.2.3.4", 80, "u", "p")
    talker.audit_logger.log = mock.Mock()
    assert talker.get_static_storage() is None
    assert "An error occurred" in capsys.readouterr().out


def test_audit_logger_base_log_is_noop(siem_utils):
    from utils.audit_logger import AuditLogger

    # characterization: AuditLogger is only *nominally* abstract (no ABC
    # metaclass), so it instantiates and its base log() is a no-op.
    logger = AuditLogger()
    assert logger.log("anything", file_path="x") is None


def test_file_audit_logger_appends_timestamped_entries(siem_utils, tmp_path):
    from utils.audit_logger import FileAuditLogger

    logger = FileAuditLogger(str(tmp_path / "audits"))
    logger.log("first message", file_path="storage")
    logger.log("second message", file_path="storage")

    log_file = tmp_path / "audits" / "storage.log"
    assert log_file.exists()
    lines = log_file.read_text().strip().splitlines()
    assert len(lines) == 2
    assert lines[0].endswith("first message")
    assert lines[1].endswith("second message")


def test_email_covert_builds_mime(siem_utils):
    from utils.notifier import Email

    email = Email("a@example.com", "Alert", "body text", "b@example.com")
    text = email.covert()
    assert "From: a@example.com" in text
    assert "To: b@example.com" in text
    assert "Subject: Alert" in text
    assert "body text" in text


def test_email_server_logs_in(siem_utils, monkeypatch):
    import smtplib

    from utils.notifier import EmailServer

    login_calls = []

    class FakeConn:
        def login(self, user, pw):
            login_calls.append((user, pw))

    monkeypatch.setattr(smtplib, "SMTP_SSL", lambda host, port: FakeConn())
    _ = EmailServer("u@example.com", "secret")
    assert login_calls == [("u@example.com", "secret")]


def test_email_notifier_sends(siem_utils, monkeypatch, capsys):
    import smtplib

    from utils.notifier import EmailNotifier

    sent = []

    class FakeConn:
        def login(self, user, pw):
            pass

        def sendmail(self, sender, to, msg):
            sent.append((sender, to, msg))

    monkeypatch.setattr(smtplib, "SMTP_SSL", lambda host, port: FakeConn())
    notifier = EmailNotifier("alerts@example.com", "pw")
    notifier.send_email("High CPU", "container c1 is hot")

    assert len(sent) == 1
    sender, to, msg = sent[0]
    assert sender == "alerts@example.com"
    assert to == "alerts@example.com"
    assert "Subject: High CPU" in msg
    assert "container c1 is hot" in msg
    assert "Sent email High CPU" in capsys.readouterr().out

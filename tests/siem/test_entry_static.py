"""Entry-point tests for the SIEM static/dynamic runners.

``run_dynamic.py`` / ``run_static.py`` are top-level SIEM entry points (not
under ``utils/``) that run module-level setup on import: ``hosts.list``
parsing, a Gmail ``EmailNotifier`` (real SMTP), per-host ``AgentTalker``
objects (real HTTP), and policy construction (reads ``valid_images.list`` and
``master.crt``). They then define async scan tasks that are scheduled by a
``TaskManager`` loop inside ``if __name__ == "__main__"``.

External boundaries are mocked the same way as the other SIEM tests:
``dotenv.dotenv_values`` (fake_env), ``smtplib.SMTP_SSL`` (no real SMTP
connection), and ``requests.get``/``requests.post`` (no real agent HTTP).
``hosts.list``, ``valid_images.list`` and ``master.crt`` are materialised in a
tmp cwd so the imports succeed. When driving an async task, the module-level
``email_notifier`` is swapped for a mock and ``agent_talkers`` for a real
``AgentTalker`` whose HTTP boundary is mocked.

The ``if __name__ == "__main__"`` blocks are exercised by re-executing the
module source with ``__name__`` set to ``"__main__"`` and the blocking
``TaskManager.run`` loop replaced by a spy (the real loop never terminates).
The ``AgentTalker`` demo ``__main__`` block is exercised the same way with the
``requests`` boundary mocked.
"""

from __future__ import annotations

import asyncio
import datetime
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import requests
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

SIEM_SOURCES = (
    Path(__file__).resolve().parent.parent.parent
    / "containers"
    / "SIEM"
    / "sources"
)


def _purge_siem_modules() -> None:
    """Drop cached SIEM entry points + utils so imports are always fresh."""
    for name in list(sys.modules):
        if (
            name in ("run_dynamic", "run_static")
            or name == "utils"
            or name.startswith("utils.")
        ):
            del sys.modules[name]


def _make_cert_pem() -> bytes:
    """Build a self-signed certificate PEM for the signature policy."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "secconec-test")]
    )
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM)


_CERT_PEM = _make_cert_pem()


@pytest.fixture
def siem_entry_env(siem_path, fake_env, monkeypatch, tmp_path):
    """cwd files + SMTP/HTTP mocks required to import SIEM entry points."""
    _purge_siem_modules()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hosts.list").write_text("10.0.0.1:8080\n10.0.0.2:9090\n")
    (tmp_path / "valid_images.list").write_text("img-good-1\nimg-good-2\n")
    (tmp_path / "master.crt").write_bytes(_CERT_PEM)
    monkeypatch.setenv("GMAIL_USER", "alerts@example.com")
    monkeypatch.setenv("GMAIL_APP_PASS", "secret")
    monkeypatch.setenv("AGENT_BASIC_HTTP_USER", "siem")
    monkeypatch.setenv("AGENT_BASIC_HTTP_PASS", "secret")

    import smtplib

    class _FakeConn:
        def login(self, user, pw):
            pass

        def sendmail(self, sender, to, msg):
            pass

    monkeypatch.setattr(smtplib, "SMTP_SSL", lambda host, port: _FakeConn())
    yield tmp_path
    _purge_siem_modules()


def _import_entry(module_name):
    """Import a top-level SIEM entry module fresh (SIEM's utils copy)."""
    for name in list(sys.modules):
        if name == module_name or name == "utils" or name.startswith("utils."):
            del sys.modules[name]
    return importlib.import_module(module_name)


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _make_talker(monkeypatch, payload):
    """A real AgentTalker whose requests boundary returns ``payload``."""
    monkeypatch.setattr(
        requests, "get", lambda url, **kw: _FakeResponse(payload)
    )
    monkeypatch.setattr(
        requests, "post", lambda url, **kw: _FakeResponse(payload)
    )
    from utils.agent_talker import AgentTalker

    talker = AgentTalker("10.0.0.1", 8080, "siem", "secret")
    talker.audit_logger.log = mock.Mock()
    # spy on the stop-container call without opening an HTTP connection
    talker.post_dynamic_stop_container = mock.Mock(
        return_value={"result": "stopped"}
    )
    return talker


def _run_task(monkeypatch, module, task_fn, payload):
    """Run one async scan task over a single mocked talker."""
    talker = _make_talker(monkeypatch, payload)
    module.agent_talkers = [talker]
    module.email_notifier = mock.Mock()
    asyncio.run(task_fn())
    return module.email_notifier, talker


# --- ImagesPolicy (static policy) ------------------------------------------


def test_images_policy_flags_unrecognized_images(
    siem_path, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "valid_images.list").write_text("img-good-1\nimg-good-2\n")

    from static.policies.images import ImagesPolicy

    policy = ImagesPolicy()
    assert policy.valid_images == {"img-good-1", "img-good-2"}
    subject, body = policy.apply({"data": ["img-good-1", "img-evil"]})
    assert subject == "[WARNING] Unrecognized image"
    assert "img-evil" in body
    assert "img-good-1" not in body


def test_images_policy_ok_when_all_images_valid(
    siem_path, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "valid_images.list").write_text("img-good-1\n")

    from static.policies.images import ImagesPolicy

    policy = ImagesPolicy()
    subject, body = policy.apply({"data": ["img-good-1"]})
    assert subject is None
    assert body is None


def test_images_policy_get_valid_images_reads_list(
    siem_path, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "valid_images.list").write_text("img-a\nimg-b\n")

    from static.policies.images import ImagesPolicy

    assert ImagesPolicy.get_valid_images() == ["img-a", "img-b"]


# --- run_dynamic.py helpers + module setup ---------------------------------


def test_run_dynamic_load_hosts_parses_hostlist(siem_entry_env):
    module = _import_entry("run_dynamic")
    assert module.load_hosts() == ["10.0.0.1:8080", "10.0.0.2:9090"]


def test_run_dynamic_format_body_prefixes_talker_info(siem_entry_env):
    module = _import_entry("run_dynamic")
    talker = SimpleNamespace(
        ip="10.0.0.1", port=8080, base_url="http://10.0.0.1:8080"
    )
    assert module.format_body(talker, "ALERT BODY") == (
        "IP: 10.0.0.1\r\n"
        "Port: 8080\r\n"
        "API: http://10.0.0.1:8080\r\n"
        "\r\nALERT BODY"
    )


def test_run_dynamic_module_setup_builds_talkers_and_policies(siem_entry_env):
    module = _import_entry("run_dynamic")
    assert [t.base_url for t in module.agent_talkers] == [
        "http://10.0.0.1:8080",
        "http://10.0.0.2:9090",
    ]
    assert all(t.auth.username == "siem" for t in module.agent_talkers)
    assert module.email_notifier.server.username == "alerts@example.com"
    # policies are constructed from the tmp cwd files at import time
    assert "img-good-1" in module.container_image_policy.valid_images
    assert module.container_signature_policy.verifier is not None


# --- run_dynamic.py async tasks --------------------------------------------


DYNAMIC_ALERT_PAYLOADS = {
    "task_dynamic_computation": {
        "data": [
            {
                "cpu_percent": 0.9,
                "memory_utilization": {"percent": 0.5},
                "id": "c1",
            }
        ]
    },
    "task_dynamic_network_host": {"data": [{"local_address": "0.0.0.0:8080"}]},
    "task_dynamic_network_container": {
        "data": [
            {
                "id": "c1",
                "network_usage": [{"rx_bytes": 2_000_000, "tx_bytes": 10}],
            }
        ]
    },
    "task_dynamic_storage": {
        "data": [{"id": "c1", "read_bytes": 1, "write_bytes": 0}]
    },
    "task_dynamic_container_image": {
        "data": [{"image_id": "img-evil", "container_id": "c2"}]
    },
    "task_dynamic_container_signature": {
        "signature_data": [
            {
                "labels": {
                    "signature": "AAAA",
                    "signedAttributes": '["taskName"]',
                },
                "args": ["--taskName", "ObjectDetectionYolov7-x"],
                "container_id": "c-bad",
            }
        ]
    },
}

DYNAMIC_OK_PAYLOADS = {
    "task_dynamic_computation": {
        "data": [
            {
                "cpu_percent": 0.1,
                "memory_utilization": {"percent": 0.2},
                "id": "c1",
            }
        ]
    },
    "task_dynamic_network_host": {"data": [{"local_address": "10.0.0.5:80"}]},
    "task_dynamic_network_container": {
        "data": [
            {"id": "c1", "network_usage": [{"rx_bytes": 10, "tx_bytes": 10}]}
        ]
    },
    "task_dynamic_storage": {
        "data": [{"id": "c1", "read_bytes": 0, "write_bytes": 0}]
    },
    "task_dynamic_container_image": {
        "data": [{"image_id": "img-good-1", "id": "c1"}]
    },
    "task_dynamic_container_signature": {
        "signature_data": [{"labels": None, "id": "c1"}]
    },
}

DYNAMIC_EXPECTED_STOP = {
    "task_dynamic_container_image": "c2",
    "task_dynamic_container_signature": "c-bad",
}


@pytest.mark.parametrize("task_name", sorted(DYNAMIC_ALERT_PAYLOADS))
def test_dynamic_task_alert_sends_email_and_stops(
    siem_entry_env, monkeypatch, task_name
):
    module = _import_entry("run_dynamic")
    notifier, talker = _run_task(
        monkeypatch,
        module,
        getattr(module, task_name),
        DYNAMIC_ALERT_PAYLOADS[task_name],
    )
    notifier.send_email.assert_called_once()
    subject, body = notifier.send_email.call_args[0]
    assert subject.startswith("[WARNING]")
    assert "IP: 10.0.0.1" in body
    if task_name in DYNAMIC_EXPECTED_STOP:
        talker.post_dynamic_stop_container.assert_called_once_with(
            DYNAMIC_EXPECTED_STOP[task_name]
        )
    else:
        talker.post_dynamic_stop_container.assert_not_called()


@pytest.mark.parametrize("task_name", sorted(DYNAMIC_OK_PAYLOADS))
def test_dynamic_task_ok_sends_no_email(siem_entry_env, monkeypatch, task_name):
    module = _import_entry("run_dynamic")
    notifier, talker = _run_task(
        monkeypatch,
        module,
        getattr(module, task_name),
        DYNAMIC_OK_PAYLOADS[task_name],
    )
    notifier.send_email.assert_not_called()
    talker.post_dynamic_stop_container.assert_not_called()


# --- run_dynamic.py main block ---------------------------------------------


def test_run_dynamic_main_block_schedules_signature_task(
    siem_entry_env, monkeypatch
):
    module = _import_entry("run_dynamic")
    from utils.task_manager import TaskManager

    created = []

    def fake_run(self):
        created.append(self)

    monkeypatch.setattr(TaskManager, "run", fake_run)
    ns = dict(module.__dict__)
    ns["__name__"] = "__main__"
    exec(
        compile(
            Path(module.__file__).read_text(), str(module.__file__), "exec"
        ),
        ns,
    )
    assert len(created) == 1
    manager = created[0]
    assert manager.name == "SIME Dynamic"
    assert [t.name for t in manager.tasks] == [
        "Monitor Dynamic Container Signature"
    ]


# --- run_static.py helpers + module setup ----------------------------------


def test_run_static_load_hosts_parses_hostlist(siem_entry_env):
    module = _import_entry("run_static")
    assert module.load_hosts() == ["10.0.0.1:8080", "10.0.0.2:9090"]


def test_run_static_format_body_prefixes_talker_info(siem_entry_env):
    module = _import_entry("run_static")
    talker = SimpleNamespace(
        ip="10.0.0.2", port=9090, base_url="http://10.0.0.2:9090"
    )
    assert module.format_body(talker, "BODY") == (
        "IP: 10.0.0.2\r\nPort: 9090\r\nAPI: http://10.0.0.2:9090\r\n\r\nBODY"
    )


def test_run_static_module_setup_builds_talkers_and_policies(siem_entry_env):
    module = _import_entry("run_static")
    assert [t.base_url for t in module.agent_talkers] == [
        "http://10.0.0.1:8080",
        "http://10.0.0.2:9090",
    ]
    assert module.email_notifier.server.username == "alerts@example.com"
    assert module.images_policy.valid_images == {"img-good-1", "img-good-2"}


# --- run_static.py async tasks ---------------------------------------------


STATIC_ALERT_PAYLOADS = {
    "task_static_images": {"data": ["img-evil"]},
    "task_static_storage": {"data": {"disk_usage": {"sda1": {"percent": 80}}}},
    "task_static_network": {"data": {"iptables_rules": "-A INPUT -j ACCEPT"}},
    "task_static_host_config": {"data": {"logged_in_users": ["root"]}},
}

STATIC_OK_PAYLOADS = {
    "task_static_images": {"data": ["img-good-1"]},
    "task_static_storage": {"data": {"disk_usage": {"sda1": {"percent": 10}}}},
    "task_static_network": {
        "data": {"iptables_rules": "-A INPUT -j DROP dpt:80"}
    },
    "task_static_host_config": {
        "data": {"logged_in_users": ["debian", "ubuntu"]}
    },
}


@pytest.mark.parametrize("task_name", sorted(STATIC_ALERT_PAYLOADS))
def test_static_task_alert_sends_email(siem_entry_env, monkeypatch, task_name):
    module = _import_entry("run_static")
    notifier, talker = _run_task(
        monkeypatch,
        module,
        getattr(module, task_name),
        STATIC_ALERT_PAYLOADS[task_name],
    )
    notifier.send_email.assert_called_once()
    subject, body = notifier.send_email.call_args[0]
    assert subject.startswith("[WARNING]")
    assert "IP: 10.0.0.1" in body
    talker.post_dynamic_stop_container.assert_not_called()


@pytest.mark.parametrize("task_name", sorted(STATIC_OK_PAYLOADS))
def test_static_task_ok_sends_no_email(siem_entry_env, monkeypatch, task_name):
    module = _import_entry("run_static")
    notifier, _ = _run_task(
        monkeypatch,
        module,
        getattr(module, task_name),
        STATIC_OK_PAYLOADS[task_name],
    )
    notifier.send_email.assert_not_called()


# --- run_static.py main block ----------------------------------------------


def test_run_static_main_block_schedules_scan_tasks(
    siem_entry_env, monkeypatch
):
    module = _import_entry("run_static")
    from utils.task_manager import TaskManager

    created = []

    def fake_run(self):
        created.append(self)

    monkeypatch.setattr(TaskManager, "run", fake_run)
    ns = dict(module.__dict__)
    ns["__name__"] = "__main__"
    exec(
        compile(
            Path(module.__file__).read_text(), str(module.__file__), "exec"
        ),
        ns,
    )
    assert len(created) == 1
    manager = created[0]
    assert manager.name == "SIME Static"
    assert [t.name for t in manager.tasks] == [
        "Scan Images",
        "Scan Storage",
        "Scan Host Network Config",
        "Scan Host Config",
    ]


# --- AgentTalker demo __main__ block ---------------------------------------


def test_agent_talker_main_block_demos_all_endpoints(
    siem_entry_env, monkeypatch, capsys
):
    """Run AgentTalker's ``__main__`` demo block with HTTP mocked."""
    _purge_siem_modules()
    import utils.agent_talker as at

    monkeypatch.setenv("AGENT_HOSTNAME", "10.0.0.1")
    monkeypatch.setenv("AGENT_PORT", "8080")
    payload = {"ok": True}
    monkeypatch.setattr(
        requests, "get", lambda url, **kw: _FakeResponse(payload)
    )
    monkeypatch.setattr(
        requests, "post", lambda url, **kw: _FakeResponse(payload)
    )

    ns = dict(at.__dict__)
    ns["__name__"] = "__main__"
    exec(compile(Path(at.__file__).read_text(), str(at.__file__), "exec"), ns)
    out = capsys.readouterr().out
    # 9 getters + 1 stop-container POST all print the fetched payload
    assert out.count("{'ok': True}") == 10

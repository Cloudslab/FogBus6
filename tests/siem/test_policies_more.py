"""Additional SIEM dynamic policy + async task-scheduling tests.

Covers the container image allowlist policy, the signature verification
policy (with a real generated cert/key), the network and storage utilization
policies, and the asyncio Task / TaskManager scheduling helpers.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import sys

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID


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


def _make_key_and_cert(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    key_path = tmp_path / "key.pem"
    key_path.write_bytes(key_pem)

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
    cert_path = tmp_path / "cert.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return key_path, cert_path


def _signed_container(singer, *, task_name, task_args, tampered_args=None):
    payload = {
        "taskName": task_name,
        "taskArgs": task_args,
        "signedAttributes": ["taskName", "taskArgs"],
    }
    signed = singer.sign_dictionary(payload)
    args = tampered_args or ["--taskName", task_name, "--taskArgs", task_args]
    return {
        "labels": {
            "signature": signed["signature"],
            "signedAttributes": json.dumps(["taskName", "taskArgs"]),
        },
        "args": args,
    }


def test_format_args_children_task_tokens(siem_utils):
    from dynamic.policies.container import format_args

    assert format_args(["--childrenTaskTokens", "None", "--taskName", "x"]) == {
        "childrenTaskTokens": [],
        "taskName": "x",
    }
    assert format_args(["--childrenTaskTokens", "a,b,c"]) == {
        "childrenTaskTokens": ["a", "b", "c"]
    }


# --- ContainerSuspiciousImagePolicy ---------------------------------------


def test_image_policy_flags_unrecognized_images(
    siem_utils, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "valid_images.list").write_text("img-valid-1\nimg-valid-2\n")

    from dynamic.policies.container import ContainerSuspiciousImagePolicy

    policy = ContainerSuspiciousImagePolicy()
    subject, body, suspicious = policy.apply(
        {
            "data": [
                {"image_id": "img-valid-1", "id": "c1"},
                {"image_id": "img-evil", "id": "c2"},
            ]
        }
    )
    assert subject == "[WARNING] Suspicious Container with Unrecognized Image"
    assert "c2" in body
    assert len(suspicious) == 1


def test_image_policy_ok_when_all_images_valid(
    siem_utils, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "valid_images.list").write_text("img-valid-1\n")

    from dynamic.policies.container import ContainerSuspiciousImagePolicy

    policy = ContainerSuspiciousImagePolicy()
    subject, body, suspicious = policy.apply(
        {"data": [{"image_id": "img-valid-1"}]}
    )
    assert subject is None
    assert body is None
    assert suspicious is None


# --- ContainerSuspiciousSignaturePolicy -----------------------------------


def test_signature_policy_ok_with_valid_signature(siem_utils, tmp_path):
    from dynamic.policies.container import ContainerSuspiciousSignaturePolicy
    from dynamic.policies.signature.base import Singer

    key_path, cert_path = _make_key_and_cert(tmp_path)
    container = _signed_container(
        Singer(str(key_path)),
        task_name="ObjectDetectionYolov7-x",
        task_args="coco",
    )

    policy = ContainerSuspiciousSignaturePolicy(str(cert_path))
    subject, body, suspicious = policy.apply({"signature_data": [container]})
    assert subject is None
    assert body is None
    assert suspicious is None


def test_signature_policy_flags_tampered_args(siem_utils, tmp_path):
    from dynamic.policies.container import ContainerSuspiciousSignaturePolicy
    from dynamic.policies.signature.base import Singer

    key_path, cert_path = _make_key_and_cert(tmp_path)
    singer = Singer(str(key_path))
    container = _signed_container(
        singer,
        task_name="ObjectDetectionYolov7-x",
        task_args="coco",
        tampered_args=[
            "--taskName",
            "ObjectDetectionYolov7-x",
            "--taskArgs",
            "notcoco",
        ],
    )
    container["id"] = "c-bad"

    policy = ContainerSuspiciousSignaturePolicy(str(cert_path))
    subject, body, suspicious = policy.apply({"signature_data": [container]})
    assert subject == "[WARNING] Suspicious Container with Invalid Signature"
    assert "c-bad" in body
    assert suspicious == [container]


def test_signature_policy_skips_containers_without_signature(
    siem_utils, tmp_path
):
    from dynamic.policies.container import ContainerSuspiciousSignaturePolicy

    _, cert_path = _make_key_and_cert(tmp_path)
    policy = ContainerSuspiciousSignaturePolicy(str(cert_path))
    subject, body, suspicious = policy.apply(
        {
            "signature_data": [
                {"labels": None, "id": "c-unlabelled"},
                {"labels": {"task": "x"}, "id": "c-no-signature"},
            ]
        }
    )
    assert subject is None
    assert body is None
    assert suspicious is None


# --- NetworkContainerPolicy / StoragePolicy -------------------------------


def test_network_policy_flags_high_rx_bytes(siem_utils):
    from dynamic.policies.network_container import NetworkContainerPolicy

    policy = NetworkContainerPolicy()
    subject, body = policy.apply(
        {
            "data": [
                {
                    "id": "c1",
                    "network_usage": [{"rx_bytes": 2_000_000, "tx_bytes": 10}],
                }
            ]
        }
    )
    assert subject == "[WARNING] Found Suspicious Container Network Utilization"
    assert "c1" in body


def test_network_policy_flags_high_tx_bytes(siem_utils):
    from dynamic.policies.network_container import NetworkContainerPolicy

    policy = NetworkContainerPolicy()
    subject, body = policy.apply(
        {
            "data": [
                {
                    "id": "c1",
                    "network_usage": [{"rx_bytes": 10, "tx_bytes": 2_000_000}],
                }
            ]
        }
    )
    assert subject is not None
    assert "c1" in body


def test_network_policy_ok_within_thresholds(siem_utils):
    from dynamic.policies.network_container import NetworkContainerPolicy

    policy = NetworkContainerPolicy()
    subject, body = policy.apply(
        {
            "data": [
                {
                    "id": "c1",
                    "network_usage": [{"rx_bytes": 10, "tx_bytes": 20}],
                }
            ]
        }
    )
    assert subject is None
    assert body is None


def test_network_policy_breaks_on_first_offending_interface(siem_utils):
    from dynamic.policies.network_container import NetworkContainerPolicy

    policy = NetworkContainerPolicy()
    subject, body = policy.apply(
        {
            "data": [
                {
                    "id": "c1",
                    "network_usage": [
                        {"rx_bytes": 10, "tx_bytes": 10},
                        {"rx_bytes": 5_000_000, "tx_bytes": 5},
                    ],
                }
            ]
        }
    )
    assert subject is not None
    assert "c1" in body


def test_storage_policy_flags_read_bytes(siem_utils):
    from dynamic.policies.storage import StoragePolicy

    policy = StoragePolicy()
    subject, body = policy.apply(
        {"data": [{"id": "c1", "read_bytes": 1, "write_bytes": 0}]}
    )
    assert subject == "[WARNING] Found Suspicious Container Storage Utilization"
    assert "c1" in body


def test_storage_policy_flags_write_bytes(siem_utils):
    from dynamic.policies.storage import StoragePolicy

    policy = StoragePolicy()
    subject, body = policy.apply(
        {"data": [{"id": "c1", "read_bytes": 0, "write_bytes": 1}]}
    )
    assert subject is not None
    assert "c1" in body


def test_storage_policy_ok_at_zero_io(siem_utils):
    from dynamic.policies.storage import StoragePolicy

    policy = StoragePolicy()
    subject, body = policy.apply(
        {"data": [{"id": "c1", "read_bytes": 0, "write_bytes": 0}]}
    )
    assert subject is None
    assert body is None


# --- Task / TaskManager ----------------------------------------------------


async def _noop_action():
    return None


def test_task_run_executes_action_until_stopped(siem_utils):
    from utils.task import Task

    runs = []

    async def action():
        runs.append(1)

    task = Task("poll", 0.001, action)
    assert task.name == "poll"
    assert task.interval == 0.001
    assert task.action is action
    assert task._task is None

    async def scenario():
        task.start()
        assert task._task is not None
        await asyncio.sleep(0.05)
        task.stop()
        with pytest.raises(asyncio.CancelledError):
            await task._task

    asyncio.run(scenario())
    assert len(runs) > 0


def test_task_stop_without_start_is_noop(siem_utils):
    from utils.task import Task

    task = Task("poll", 1, _noop_action)
    task.stop()  # _task is None -> no cancellation raised


def test_task_manager_add_and_start(siem_utils):
    from utils.task_manager import TaskManager

    started = []

    class FakeTask:
        def start(self):
            started.append(self)

    mgr = TaskManager("mgr")
    assert mgr.name == "mgr"
    assert mgr.tasks == []
    t1, t2 = FakeTask(), FakeTask()
    mgr.add_task(t1)
    mgr.add_task(t2)
    assert mgr.tasks == [t1, t2]

    async def scenario():
        runner = asyncio.ensure_future(mgr.start())
        await asyncio.sleep(0.05)
        runner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await runner

    asyncio.run(scenario())
    assert started == [t1, t2]


def test_task_manager_run_stops_tasks_on_interrupt(siem_utils, monkeypatch):
    from utils.task_manager import TaskManager

    class FakeLoop:
        def __init__(self):
            self.raised = False
            self.closed = False
            self.shutdown_called = False

        def run_until_complete(self, coro):
            if not self.raised:
                self.raised = True
                coro.close()  # never awaited: close to avoid RuntimeWarning
                raise KeyboardInterrupt
            return None

        def shutdown_asyncgens(self):
            self.shutdown_called = True

        def close(self):
            self.closed = True

    loop = FakeLoop()
    monkeypatch.setattr(asyncio, "get_event_loop", lambda: loop)

    stopped = []

    class FakeTask:
        def stop(self):
            stopped.append(self)

    mgr = TaskManager("mgr")
    t1, t2 = FakeTask(), FakeTask()
    mgr.add_task(t1)
    mgr.add_task(t2)
    mgr.run()

    assert loop.shutdown_called
    assert loop.closed
    assert stopped == [t1, t2]

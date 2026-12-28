"""SIEM signature policy: RSA sign/verify round-trip + helper()."""

from __future__ import annotations

import datetime

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID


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
    now = datetime.datetime.now(datetime.UTC)  # utcnow() is deprecated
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


def test_sign_verify_roundtrip(siem_path, tmp_path):
    from dynamic.policies.signature.base import Singer, Verifier

    key_path, cert_path = _make_key_and_cert(tmp_path)
    singer = Singer(str(key_path))
    verifier = Verifier(str(cert_path))

    payload = {
        "signedAttributes": ["taskName"],
        "taskName": "ObjectDetectionYolov7-x",
        "a": 1,
    }
    signed = singer.sign_dictionary(payload)
    assert verifier.verify_dictionary(signed) is True


def test_tampered_dictionary_fails_verification(siem_path, tmp_path):
    from dynamic.policies.signature.base import Singer, Verifier

    key_path, cert_path = _make_key_and_cert(tmp_path)
    singer = Singer(str(key_path))
    verifier = Verifier(str(cert_path))

    payload = {
        "signedAttributes": ["taskName", "a"],
        "taskName": "ObjectDetectionYolov7-x",
        "a": 1,
    }
    signed = singer.sign_dictionary(payload)
    signed["a"] = 2
    assert verifier.verify_dictionary(signed) is False


def test_helper_strips_task_suffix(siem_path):
    from dynamic.policies.signature.base import helper

    data = helper(
        {
            "signedAttributes": ["taskName"],
            "taskName": "ObjectDetectionYolov7-x",
            "a": 1,
        }
    )
    assert b"ObjectDetectionYolov7" in data
    assert b"ObjectDetectionYolov7-x" not in data

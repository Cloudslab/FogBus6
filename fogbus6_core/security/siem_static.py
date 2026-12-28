"""SSA bridge: image-signature verification and static configuration scanning.

SecConEC's Security Static Analysis (SSA) plane ships as four independent
policies under ``containers/SIEM/sources/static/policies`` and a cryptography
signature module under ``containers/SIEM/sources/dynamic/policies/signature``.
This module is the bridge between those scripts and FogBus6's contracts: it
turns their verdicts into typed, reusable results and (in
``siem_dynamic.py``) into ``SecurityEvent`` records.

Why this is an *adapter* and not a port
---------------------------------------

The vendored module is kept authoritative wherever it can be reused:

* ``canonical_signed_bytes`` calls the vendored ``helper()``. The signed byte
  layout (dict insertion order taken from ``signedAttributes``, the
  ``taskName`` truncation at the first ``-``, ``str(dict).encode()``) is the
  inter-version wire contract; re-implementing it would silently break every
  image signed by a real SecConEC deployment.
* ``ImageSignatureVerifier.from_certificate_file`` verifies through the
  vendored ``Verifier`` class itself.
* ``scan_static_config`` instantiates the vendored ``HostConfigPolicy``,
  ``NetworkPolicy`` and ``StoragePolicy`` and reads their verdicts.

Two things the vendored module cannot do, and why this module therefore
contains adapter code:

1. The vendored ``Verifier`` only loads an **X.509 certificate** and only
   supports **RSA-PSS/SHA-256**. FogBus6 specifies Ed25519
   container/task signatures as well, and a certificate file is not always what
   a deployment has. For an in-memory PEM certificate or a raw public key, the
   adapter parses the key with ``cryptography`` and applies exactly the
   vendored module's parameters (``PSS(MGF1(SHA256), salt_length=MAX_LENGTH)``
   with SHA-256); for Ed25519 it calls ``Ed25519PublicKey.verify``. The
   canonicalisation is still the vendored one, so a manifest signed by the
   vendored ``Singer`` verifies here bit-for-bit (covered by
   ``tests/test_fogbus6_security.py``).
2. ``ImagesPolicy.__init__`` opens ``valid_images.list`` relative to the
   current working directory at construction time, which makes it unusable as a
   library. The adapter instantiates it with ``__new__``, injects the allowlist
   and calls its real ``apply`` so the allowlist comparison itself is still the
   vendored one.

Every static check returns an explicit result; nothing is repaired, defaulted
or ignored. A malformed manifest raises ``SignatureManifestError`` naming the
missing field, because a signature verdict over the wrong bytes is worse than a
crash.

Units: none of these checks involve time; they operate on PEM/Bytes and on
percentage-thresholded static configuration.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa
from cryptography.x509 import load_pem_x509_certificate

__all__ = [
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
    "STATIC_CHECKS",
]

#: Repository root, used only to locate the vendored SecConEC sources.
_VENDOR_ROOT = (
    Path(__file__).resolve().parents[2] / "containers" / "SIEM" / "sources"
)

#: Signature algorithms the bridge can verify.
SIGNATURE_ALGORITHMS: tuple[str, ...] = ("rsa-pss-sha256", "ed25519")

#: Vendored host-configuration allowlist. Kept here for documentation only; the
#: check itself is performed by the vendored ``HostConfigPolicy``.
DEFAULT_ALLOWED_USERS: tuple[str, ...] = ("debian", "ubuntu")


class SecconecBridgeError(ValueError):
    """Base class for inputs the SecConEC bridge cannot interpret."""


class SignatureManifestError(SecconecBridgeError):
    """A signed manifest is malformed: a named field is missing."""


class SignatureVerifierError(SecconecBridgeError):
    """A verifier cannot be constructed from the supplied key material."""


class SiemPolicyUnavailable(RuntimeError):
    """A vendored SecConEC policy module is missing or cannot be imported."""


# ---------------------------------------------------------------------------
# vendored module loading
# ---------------------------------------------------------------------------


@cache
def _load_vendored(relative_path: str) -> ModuleType:
    """Import a vendored SecConEC module by path, once.

    Raises:
        SiemPolicyUnavailable: the file is missing or its import raises.
    """
    path = _VENDOR_ROOT / relative_path
    if not path.is_file():
        raise SiemPolicyUnavailable(
            f"vendored SecConEC module not found: {path}"
        )
    module_name = "fogbus6_vendored_" + relative_path.removesuffix(
        ".py"
    ).replace("/", "_")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise SiemPolicyUnavailable(f"cannot build an import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - re-raised with the path named
        sys.modules.pop(module_name, None)
        raise SiemPolicyUnavailable(
            f"cannot import vendored SecConEC module {path}: {exc}"
        ) from exc
    return module


def _vendored_signature_module() -> ModuleType:
    return _load_vendored("dynamic/policies/signature/base.py")


# ---------------------------------------------------------------------------
# signed-manifest canonicalisation
# ---------------------------------------------------------------------------


def canonical_signed_bytes(manifest: Mapping[str, Any]) -> bytes:
    """The exact bytes a SecConEC manifest signature covers.

    Delegates to the vendored ``helper()`` so the layout cannot drift: the
    signed attribute names are read from ``manifest["signedAttributes"]``, their
    values are taken from the manifest in that order, a ``taskName`` value is
    truncated at its first ``-`` (the vendored convention for stripping a run
    id), and the result is ``str(dict).encode()``.

    Raises:
        SignatureManifestError: ``manifest`` is not a mapping, has no
            ``signedAttributes`` list, or a listed attribute is absent.
    """
    if not isinstance(manifest, Mapping):
        raise SignatureManifestError(
            f"manifest must be a mapping, got {type(manifest).__name__}"
        )
    attributes = manifest.get("signedAttributes")
    if not isinstance(attributes, (list, tuple)) or not attributes:
        raise SignatureManifestError(
            "manifest['signedAttributes'] must be a non-empty list of "
            "attribute names"
        )
    for attribute in attributes:
        if not isinstance(attribute, str) or not attribute:
            raise SignatureManifestError(
                "manifest['signedAttributes'] entries must be non-empty "
                f"strings, got {attribute!r}"
            )
        if attribute not in manifest:
            raise SignatureManifestError(
                f"manifest['signedAttributes'] lists {attribute!r} but the "
                f"manifest has no {attribute!r} field"
            )
    try:
        return _vendored_signature_module().helper(dict(manifest))
    except SiemPolicyUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - canonicalisation input error
        raise SignatureManifestError(
            f"vendored SecConEC canonicalisation rejected the manifest: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# image signatures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImageSignatureCheck:
    """Outcome of verifying one image manifest's SecConEC signature.

    ``payload_sha256`` is the hex digest of the exact bytes that were verified,
    so an audit record can prove *which* byte sequence the verdict covers.
    ``valid == False`` is a security finding, not a bridge error: the caller
    turns it into a T1204.003 event.
    """

    valid: bool
    algorithm: str
    signer: str
    reason: str
    payload_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation for audit records."""
        return {
            "valid": self.valid,
            "algorithm": self.algorithm,
            "signer": self.signer,
            "reason": self.reason,
            "payload_sha256": self.payload_sha256,
        }


class ImageSignatureVerifier:
    """Verify SecConEC image/task signatures over the vendored canonical bytes.

    Exactly one source of key material is required:

    * ``from_certificate_file`` -- an X.509 certificate on disk, verified by the
      **vendored** ``Verifier`` (RSA-PSS/SHA-256).
    * ``from_certificate_pem`` -- an X.509 certificate as PEM bytes, parsed with
      ``cryptography`` and verified with the vendored module's PSS parameters.
    * ``from_public_key_pem`` -- a raw PEM public key, RSA (PSS/SHA-256) or
      Ed25519. The algorithm is inferred from the key type and may be
      constrained explicitly.

    The verifier is stateless after construction and safe to reuse.
    """

    def __init__(
        self,
        *,
        certificate_path: str | Path | None = None,
        certificate_pem: bytes | None = None,
        public_key_pem: bytes | None = None,
        algorithm: str | None = None,
    ) -> None:
        sources = [
            certificate_path is not None,
            certificate_pem is not None,
            public_key_pem is not None,
        ]
        if sum(sources) != 1:
            raise SignatureVerifierError(
                "supply exactly one of certificate_path, certificate_pem or "
                f"public_key_pem (got {sum(sources)} sources)"
            )
        if algorithm is not None and algorithm not in SIGNATURE_ALGORITHMS:
            raise SignatureVerifierError(
                f"algorithm must be one of {SIGNATURE_ALGORITHMS}, got "
                f"{algorithm!r}"
            )
        self._vendored: Any | None = None
        self._public_key: Any | None = None
        self._algorithm = algorithm or "rsa-pss-sha256"
        self._signer = ""

        if certificate_path is not None:
            path = Path(certificate_path)
            if not path.is_file():
                raise SignatureVerifierError(
                    f"certificate_path does not exist: {path}"
                )
            try:
                self._vendored = _vendored_signature_module().Verifier(
                    cert_path=str(path)
                )
            except SiemPolicyUnavailable:
                raise
            except Exception as exc:  # noqa: BLE001 - key material error
                raise SignatureVerifierError(
                    f"cannot load certificate {path}: {exc}"
                ) from exc
            certificate = load_pem_x509_certificate(path.read_bytes())
            self._algorithm = "rsa-pss-sha256"
            if algorithm is not None and algorithm != self._algorithm:
                raise SignatureVerifierError(
                    f"algorithm {algorithm!r} does not match the X.509 "
                    "certificate backend (rsa-pss-sha256)"
                )
            self._signer = f"x509:{certificate.subject.rfc4514_string()}"
            return

        if certificate_pem is not None:
            try:
                certificate = load_pem_x509_certificate(bytes(certificate_pem))
            except Exception as exc:  # noqa: BLE001 - key material error
                raise SignatureVerifierError(
                    f"cannot parse certificate_pem as X.509: {exc}"
                ) from exc
            if not isinstance(certificate.public_key(), rsa.RSAPublicKey):
                raise SignatureVerifierError(
                    "certificate_pem must carry an RSA public key; use "
                    "from_public_key_pem for Ed25519"
                )
            if algorithm is not None and algorithm != "rsa-pss-sha256":
                raise SignatureVerifierError(
                    f"algorithm {algorithm!r} does not match an X.509 "
                    "certificate (rsa-pss-sha256)"
                )
            self._algorithm = "rsa-pss-sha256"
            self._public_key = certificate.public_key()
            self._signer = f"x509:{certificate.subject.rfc4514_string()}"
            return

        try:
            key = serialization.load_pem_public_key(bytes(public_key_pem))
        except Exception as exc:  # noqa: BLE001 - key material error
            raise SignatureVerifierError(
                f"cannot parse public_key_pem: {exc}"
            ) from exc
        if isinstance(key, ed25519.Ed25519PublicKey):
            inferred = "ed25519"
        elif isinstance(key, rsa.RSAPublicKey):
            inferred = "rsa-pss-sha256"
        else:
            raise SignatureVerifierError(
                "public_key_pem must be an Ed25519 or RSA public key, got "
                f"{type(key).__name__}"
            )
        if algorithm is not None and algorithm != inferred:
            raise SignatureVerifierError(
                f"algorithm {algorithm!r} does not match the key type "
                f"({inferred})"
            )
        self._algorithm = inferred
        self._public_key = key
        fingerprint = hashlib.sha256(
            key.public_bytes(
                serialization.Encoding.DER,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        ).hexdigest()
        self._signer = f"{inferred}:{fingerprint[:16]}"

    @classmethod
    def from_certificate_file(cls, path: str | Path) -> ImageSignatureVerifier:
        """Verify with the vendored ``Verifier`` and an X.509 certificate."""
        return cls(certificate_path=path)

    @classmethod
    def from_certificate_pem(cls, pem: bytes) -> ImageSignatureVerifier:
        """Verify with an in-memory X.509 certificate PEM (RSA-PSS/SHA-256)."""
        return cls(certificate_pem=pem)

    @classmethod
    def from_public_key_pem(
        cls, pem: bytes, *, algorithm: str | None = None
    ) -> ImageSignatureVerifier:
        """Verify with a raw PEM public key (Ed25519 or RSA-PSS/SHA-256)."""
        return cls(public_key_pem=pem, algorithm=algorithm)

    @property
    def algorithm(self) -> str:
        """Signature algorithm used by this verifier."""
        return self._algorithm

    @property
    def signer(self) -> str:
        """Stable label of the signing identity (subject or key digest)."""
        return self._signer

    def verify(self, manifest: Mapping[str, Any]) -> ImageSignatureCheck:
        """Verify ``manifest["signature"]`` over the canonical bytes.

        The signature is transported as a latin-1 decoded string, matching the
        vendored ``Singer.create_signature``'s ``decode("iso-8859-1")``; bytes
        are accepted as-is.

        Raises:
            SignatureManifestError: ``signature`` is missing, is not a string
                or bytes, or is not latin-1 encodable.
        """
        if not isinstance(manifest, Mapping):
            raise SignatureManifestError(
                f"manifest must be a mapping, got {type(manifest).__name__}"
            )
        if "signature" not in manifest:
            raise SignatureManifestError(
                "manifest['signature'] is missing; a manifest without a "
                "signature cannot be verified"
            )
        signature_value = manifest["signature"]
        if isinstance(signature_value, str):
            try:
                signature = signature_value.encode("iso-8859-1")
            except UnicodeEncodeError as exc:
                raise SignatureManifestError(
                    "manifest['signature'] is not latin-1 encodable; SecConEC "
                    "transports signatures as iso-8859-1 strings"
                ) from exc
        elif isinstance(signature_value, (bytes, bytearray)):
            signature = bytes(signature_value)
        else:
            raise SignatureManifestError(
                "manifest['signature'] must be a latin-1 string or bytes, got "
                f"{type(signature_value).__name__}"
            )
        payload = canonical_signed_bytes(manifest)
        digest = hashlib.sha256(payload).hexdigest()
        if self._vendored is not None:
            # The vendored verifier takes the latin-1 string form and does the
            # ``encode('iso-8859-1')`` itself; pass it exactly what it expects.
            signature_text = (
                signature_value
                if isinstance(signature_value, str)
                else signature.decode("iso-8859-1")
            )
            try:
                valid = bool(
                    self._vendored.verify_signature(signature_text, payload)
                )
            except Exception:  # noqa: BLE001 - verification failure is a result
                valid = False
        else:
            valid = self._verify_with_cryptography(signature, payload)
        reason = (
            "signature verifies over the canonical signed bytes"
            if valid
            else "signature does not verify over the canonical signed bytes"
        )
        return ImageSignatureCheck(
            valid=valid,
            algorithm=self._algorithm,
            signer=self._signer,
            reason=reason,
            payload_sha256=digest,
        )

    def _verify_with_cryptography(
        self, signature: bytes, payload: bytes
    ) -> bool:
        key = self._public_key
        try:
            if self._algorithm == "ed25519":
                key.verify(signature, payload)  # type: ignore[union-attr]
            else:
                key.verify(  # type: ignore[union-attr]
                    signature,
                    payload,
                    padding.PSS(
                        mgf=padding.MGF1(hashes.SHA256()),
                        salt_length=padding.PSS.MAX_LENGTH,
                    ),
                    hashes.SHA256(),
                )
        except InvalidSignature:
            return False
        except Exception:  # noqa: BLE001 - malformed signature is invalid
            return False
        return True


# ---------------------------------------------------------------------------
# static configuration scan
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HostConfigInput:
    """Static configuration collected from one actor by the SecConEC agent.

    ``None`` means "this channel was not collected"; an empty value means
    "collected and empty". The distinction is deliberate: a policy that was not
    run must not be reported as satisfied.

    ``iptables_rules`` is the raw ``iptables -L`` text; ``disk_usage`` maps a
    device name to its used percentage in ``[0, 100]``; ``logged_in_users`` is
    the set of user names currently logged in.
    """

    host_id: str
    logged_in_users: tuple[str, ...] | None = None
    iptables_rules: str | None = None
    disk_usage: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if not self.host_id:
            raise SecconecBridgeError("host_id must be non-empty")
        if self.logged_in_users is not None:
            for user in self.logged_in_users:
                if not isinstance(user, str) or not user:
                    raise SecconecBridgeError(
                        "logged_in_users entries must be non-empty "
                        f"strings, got {user!r}"
                    )
        if self.iptables_rules is not None and not isinstance(
            self.iptables_rules, str
        ):
            raise SecconecBridgeError(
                "iptables_rules must be a string or None, got "
                f"{type(self.iptables_rules).__name__}"
            )
        if self.disk_usage is not None:
            for device, percent in self.disk_usage.items():
                if not isinstance(device, str) or not device:
                    raise SecconecBridgeError(
                        "disk_usage keys must be non-empty device names, "
                        f"got {device!r}"
                    )
                if isinstance(percent, bool) or not isinstance(
                    percent, (int, float)
                ):
                    raise SecconecBridgeError(
                        f"disk_usage[{device!r}] must be numeric, got "
                        f"{type(percent).__name__}"
                    )
                if not 0.0 <= float(percent) <= 100.0:
                    raise SecconecBridgeError(
                        f"disk_usage[{device!r}] must be a percentage in "
                        f"[0, 100], got {percent}"
                    )


@dataclass(frozen=True, slots=True)
class ConfigFinding:
    """One static check's verdict for one host."""

    host_id: str
    check: str
    violated: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation for audit records."""
        return {
            "host_id": self.host_id,
            "check": self.check,
            "violated": self.violated,
            "detail": self.detail,
        }


#: The static-security channels this module knows how to check. A report is
#: complete when every one of them was collected and run.
STATIC_CHECKS: tuple[str, ...] = ("host_config", "network", "storage")


@dataclass(frozen=True, slots=True)
class StaticConfigReport:
    """The SSA verdict for one host: one finding per collected channel.

    ``ok`` is deliberately *not* "no violations". ``HostConfigInput`` states the
    rule this report has to keep: ``None`` means a channel was not collected, and
    "a policy that was not run must not be reported as satisfied". A report with
    no findings at all — an agent whose ``iptables -L`` was denied, whose scrape
    timed out, whose tool was missing — used to answer ``ok is True``, so the
    natural field a posture consumer reads certified a host that was never
    checked. ``ok`` now requires completeness as well as compliance, and
    ``complete`` / ``collected_checks`` / ``missing_checks`` are carried into the
    JSON so "no evidence" cannot be read as "clean".
    """

    host_id: str
    findings: tuple[ConfigFinding, ...] = field(default_factory=tuple)

    @property
    def violations(self) -> tuple[ConfigFinding, ...]:
        """Findings whose check failed."""
        return tuple(finding for finding in self.findings if finding.violated)

    @property
    def collected_checks(self) -> tuple[str, ...]:
        """The channels that were collected and run, in report order."""
        return tuple(finding.check for finding in self.findings)

    @property
    def missing_checks(self) -> tuple[str, ...]:
        """The known channels for which no policy was run."""
        collected = set(self.collected_checks)
        return tuple(check for check in STATIC_CHECKS if check not in collected)

    @property
    def complete(self) -> bool:
        """True when every known channel was collected and checked."""
        return not self.missing_checks

    @property
    def ok(self) -> bool:
        """True only when every check was *collected* and passed.

        A host with zero collected checks is not ok: no evidence is not
        evidence of compliance.
        """
        return self.complete and not self.violations

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation for audit records."""
        return {
            "host_id": self.host_id,
            "ok": self.ok,
            "complete": self.complete,
            "collected_checks": list(self.collected_checks),
            "missing_checks": list(self.missing_checks),
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _finding_from_policy(
    host_id: str, check: str, verdict: Any
) -> ConfigFinding:
    """Convert a vendored ``(subject, body)`` verdict to a finding."""
    if not isinstance(verdict, tuple) or len(verdict) != 2:
        raise SiemPolicyUnavailable(
            f"vendored {check} policy returned {verdict!r}, expected "
            "(subject, body)"
        )
    subject, body = verdict
    return ConfigFinding(
        host_id=host_id,
        check=check,
        violated=subject is not None,
        detail="" if subject is None else str(subject),
    )


def scan_static_config(spec: HostConfigInput) -> StaticConfigReport:
    """Run the collected vendored SSA policies against one host's config.

    Each channel present in ``spec`` is checked by the corresponding vendored
    policy:

    * ``logged_in_users`` -> ``HostConfigPolicy`` (only ``debian`` and
      ``ubuntu`` are allowed to be logged in);
    * ``iptables_rules`` -> ``NetworkPolicy`` (a ``DROP`` rule for ``dpt:80``
      must exist);
    * ``disk_usage`` -> ``StoragePolicy`` (no device above 50% used).

    The threshold constants and comparison operators are the vendored ones; the
    bridge only converts their notification-shaped output into a typed finding.

    Raises:
        SecconecBridgeError: ``spec`` is not a ``HostConfigInput``.
        SiemPolicyUnavailable: a vendored policy module cannot be imported.
    """
    if not isinstance(spec, HostConfigInput):
        raise SecconecBridgeError(
            f"spec must be a HostConfigInput, got {type(spec).__name__}"
        )
    findings: list[ConfigFinding] = []
    if spec.logged_in_users is not None:
        module = _load_vendored("static/policies/host_config.py")
        policy = module.HostConfigPolicy()
        verdict = policy.apply(
            {"data": {"logged_in_users": list(spec.logged_in_users)}}
        )
        findings.append(
            _finding_from_policy(spec.host_id, "host_config", verdict)
        )
    if spec.iptables_rules is not None:
        module = _load_vendored("static/policies/network.py")
        policy = module.NetworkPolicy()
        verdict = policy.apply(
            {"data": {"iptables_rules": spec.iptables_rules}}
        )
        findings.append(_finding_from_policy(spec.host_id, "network", verdict))
    if spec.disk_usage is not None:
        module = _load_vendored("static/policies/storage.py")
        policy = module.StoragePolicy()
        usage = {
            device: {"percent": float(percent)}
            for device, percent in spec.disk_usage.items()
        }
        verdict = policy.apply({"data": {"disk_usage": usage}})
        findings.append(_finding_from_policy(spec.host_id, "storage", verdict))
    return StaticConfigReport(host_id=spec.host_id, findings=tuple(findings))


def check_image_allowlist(
    images: Sequence[str],
    valid_images: Sequence[str],
    *,
    host_id: str = "",
) -> ConfigFinding:
    """Check container images against an allowlist using the vendored policy.

    ``ImagesPolicy`` normally reads ``valid_images.list`` from the working
    directory in its constructor; the adapter constructs it without running
    ``__init__``, injects the supplied allowlist and calls its real ``apply``.

    Raises:
        SecconecBridgeError: ``images`` or ``valid_images`` is not a sequence
            of non-empty image references.
        SiemPolicyUnavailable: the vendored images policy cannot be imported.
    """
    for label, values in (("images", images), ("valid_images", valid_images)):
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise SecconecBridgeError(
                f"{label} must be a sequence of image references, got "
                f"{type(values).__name__}"
            )
        for value in values:
            if not isinstance(value, str) or not value:
                raise SecconecBridgeError(
                    f"{label} entries must be non-empty strings, got {value!r}"
                )
    module = _load_vendored("static/policies/images.py")
    policy = module.ImagesPolicy.__new__(module.ImagesPolicy)
    policy.valid_images = set(valid_images)
    verdict = policy.apply({"data": list(images)})
    finding = _finding_from_policy(host_id, "images", verdict)
    return finding

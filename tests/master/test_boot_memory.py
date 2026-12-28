"""Boot test: master.py starts with --databaseType Memory and no MariaDB.

dotenv.dotenv_values() walks up from the calling file's directory
(utils/config/), so the fake .env must live at the framework's real config
location, containers/master/sources/.env. A yield fixture saves the file's
original bytes and restores them in teardown -- including when the test fails or
the boot times out -- so the rewrite cannot outlive the test.

That rewrite is a hazard for anything else using the tree. The boot takes about
eight seconds, and for all of it the master's `.env` advertises port range
1000-2000, so a deployment started in that window dies with "Port 5001 is out of
config [1000, 2000)" -- a failure with no visible connection to a test. Two guards
therefore run in both directions: this test skips when a deployment is already
live, and it drops a marker file that `experiments/run_deployment.sh` refuses to
start past. The marker is the only state shared between the two repositories, and
it exists because a race between them has already cost one experiment.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
MASTER_DIR = ROOT / "containers" / "master" / "sources"
MASTER = MASTER_DIR / "master.py"
ENV_PATH = MASTER_DIR / ".env"

#: Written while ``ENV_PATH`` is temporarily rewritten. ``run_deployment.sh``
#: checks for it and refuses to start, which is what stops a deployment from
#: beginning inside the boot window.
BOOT_MARKER = MASTER_DIR / ".env.boot-test"


def _deployment_is_live() -> str | None:
    """Return a description of a live deployment, or None.

    Two cheap checks: the master's port and the process table. Either one is
    enough to know that rewriting ``.env`` now would break somebody's run.
    """
    import socket
    from pathlib import Path as _Path

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.2)
        if probe.connect_ex(("127.0.0.1", 5001)) == 0:
            return "the master port 5001 is accepting connections"
    for entry in _Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().decode(errors="replace")
        except (OSError, PermissionError):
            continue
        # Match the deployment invocation, not any process whose path happens to
        # contain the file name: the master is always started with --advertiseIP
        # and an actor with --bindIP. Without this the check would skip the test
        # for unrelated pytest invocations and hide a real regression.
        if ("master.py" in command and "--advertiseIP" in command) or (
            "actor.py" in command and "--bindIP" in command
        ):
            return "a deployment process is running"
    return None

ENV_KEYS = {
    "ACTOR_PORT_RANGE": "1000-2000",
    "MASTER_PORT_RANGE": "1000-2000",
    "REMOTE_LOGGER_PORT_RANGE": "1000-2000",
    "TASK_EXECUTOR_PORT_RANGE": "1000-2000",
    "USER_PORT_RANGE": "1000-2000",
    "MASTER_SCHEDULER_NAME": "",
    "USER": "demo",
    "HOST": "127.0.0.1",
    "PORT": "3306",
    "PASSWORD": "demo",
}


@pytest.fixture
def preserved_master_env():
    """Restore ``containers/master/sources/.env`` byte-for-byte after the test.

    The boot test replaces the live deployment's port ranges for about eight
    seconds. Teardown runs even when the test body raises (a boot crash, a
    failed assertion, a timeout), so the file cannot be left advertising
    1000-2000 -- which would silently break the next deployment.
    """
    original = ENV_PATH.read_bytes() if ENV_PATH.exists() else None
    try:
        yield
    finally:
        if original is None:
            ENV_PATH.unlink(missing_ok=True)
        else:
            ENV_PATH.write_bytes(original)


def _make_key_and_cert(tmp_path):
    import datetime

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    key_path = tmp_path / "key.pem"
    key_path.write_bytes(key_pem)

    subject = issuer = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "secconec-boot-test")]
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


def test_master_boots_with_memory_db(tmp_path, preserved_master_env):
    live = _deployment_is_live()
    if live is not None:
        # Skipped rather than failed: the deployment is doing what it should, and
        # this test's .env rewrite would kill it. Run the suite when nothing is
        # deployed, or accept the skip.
        pytest.skip(f"deployment is live ({live}); rewriting .env would break it")

    key_path, cert_path = _make_key_and_cert(tmp_path)
    env = {
        **os.environ,
        "PYTHONPATH": str(MASTER_DIR) + os.pathsep + str(ROOT / "tests/stubs"),
    }
    try:
        BOOT_MARKER.write_text("rewriting .env for the boot test\n")
        ENV_PATH.write_text("\n".join(f"{k}={v}" for k, v in ENV_KEYS.items()))
        proc = subprocess.Popen(
            [
                sys.executable,
                str(MASTER),
                "--advertiseIP",
                "127.0.0.1",
                "--bindPort",
                "0",
                "--remoteLoggerIP",
                "127.0.0.1",
                "--remoteLoggerPort",
                "5000",
                "--databaseType",
                "Memory",
                "--schedulerName",
                "Random",
                "--minimumActors",
                "1",
                "--certFile",
                str(cert_path),
                "--keyFile",
                str(key_path),
                "--profileDataRatePeriod",
                "0",
                "--verbose",
                "10",
            ],
            cwd=str(MASTER_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        lines = []

        def drain():
            for line in proc.stdout:
                lines.append(line)

        threading.Thread(target=drain, daemon=True).start()
        time.sleep(8)
        alive = proc.poll() is None
        proc.terminate()
        proc.wait(timeout=5)

        output = "".join(lines)
        assert alive, "master crashed during boot:\n" + output[-2000:]
        assert "Traceback" not in output, output[-2000:]
        assert "DatabaseType not supported" not in output, output[-2000:]
    finally:
        BOOT_MARKER.unlink(missing_ok=True)

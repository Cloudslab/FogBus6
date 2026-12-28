"""SIEM policy base contract + the notifier's ``__main__`` demo block.

``utils.policy.Policy`` is a plain-``@abstractmethod`` base (no ABCMeta
metaclass), so a direct instance exercises the ``apply`` pass-body contract.
The notifier module's ``if __name__ == '__main__'`` block only runs when the
file is executed as a script; we run it with ``runpy.run_path`` while the
SMTP connection, dotenv loading and env lookups are stubbed, mirroring the
existing writeDatabase.py entry-point test.
"""

from __future__ import annotations

import os
import runpy
import smtplib
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent.parent
NOTIFIER_PATH = (
    ROOT / "containers" / "SIEM" / "sources" / "utils" / "notifier.py"
)


def test_policy_abstract_contract(fake_env, utils_importer):
    """Policy stores the notifier and apply() is an abstract pass-body."""
    utils_importer("SIEM")
    from utils.policy import Policy

    notifier = MagicMock()
    policy = Policy(email_notifier=notifier)
    assert policy.email_notifier is notifier
    # plain @abstractmethod without ABCMeta: a direct instance can call it
    assert policy.apply({"level": "WARNING", "message": "high cpu"}) is None


def test_notifier_main_block_runs_with_stubbed_smtp(
    fake_env, utils_importer, monkeypatch, capsys
):
    """Executing notifier.py as __main__ sends a test email over stubbed
    SMTP."""
    utils_importer("SIEM")
    import dotenv

    conn = MagicMock()
    monkeypatch.setattr(smtplib, "SMTP_SSL", lambda *a, **k: conn)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(
        os, "getenv", lambda name, *a, **k: "alerts@example.com"
    )

    assert NOTIFIER_PATH.exists()
    runpy.run_path(str(NOTIFIER_PATH), run_name="__main__")

    conn.login.assert_called_once_with(
        "alerts@example.com", "alerts@example.com"
    )
    conn.sendmail.assert_called_once()
    out = capsys.readouterr().out
    assert "Sent email Test Subject to alerts@example.com" in out

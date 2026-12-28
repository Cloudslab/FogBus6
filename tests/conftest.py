"""Shared pytest fixtures for the SecConEC refactor verification harness.

The framework reads configuration via ``dotenv.dotenv_values()`` at import
time (e.g. ``configMaster.py`` does ``environment['MASTER_PORT_RANGE']``).
The ``fake_env`` fixture patches ``dotenv.dotenv_values`` so that importing
any module's ``utils`` package succeeds without a real ``.env`` file.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

SHARED_MODULES = ["actor", "master", "remoteLogger", "taskExecutor", "user"]

PORT_RANGE_KEYS = [
    "ACTOR_PORT_RANGE",
    "MASTER_PORT_RANGE",
    "REMOTE_LOGGER_PORT_RANGE",
    "TASK_EXECUTOR_PORT_RANGE",
    "USER_PORT_RANGE",
]
RUNTIME_KEYS = [
    "MYSQL_DATABASE",
    "MYSQL_DIR",
    "MYSQL_HOST",
    "MYSQL_PASSWORD",
    "MYSQL_ROOT_PASSWORD",
    "MYSQL_USER",
    "WG_NET",
    "WG_PORT",
]

FAKE_ENV = {k: "1000-2000" for k in PORT_RANGE_KEYS}
FAKE_ENV.update({k: "dummy" for k in RUNTIME_KEYS})
FAKE_ENV["MASTER_SCHEDULER_NAME"] = ""
FAKE_ENV["MASTER_POPULATION_SIZE"] = "200"
FAKE_ENV["MASTER_GENERATION_NUM"] = "100"
# mysqlEnvironment.py reads these bare keys at import time
FAKE_ENV.update(
    {"USER": "dummy", "HOST": "dummy", "PORT": "3306", "PASSWORD": "dummy"}
)


@pytest.fixture
def fake_env(monkeypatch):
    """Provide the dotenv keys the framework reads at import time."""
    monkeypatch.setattr("dotenv.dotenv_values", lambda *a, **k: dict(FAKE_ENV))
    return FAKE_ENV


@pytest.fixture
def utils_importer():
    """Import the given module's `utils` package fresh from its sources dir."""
    return import_utils


@pytest.fixture
def master_utils(fake_env, utils_importer):
    """Load master's `utils` copy fresh, so `sys.modules['utils']` is master's.

    The five shared modules all import as the same top-level `utils` package;
    the smoke tests purge and reload per-module copies, so tests that need
    master code must first ensure master's copy is the active one.
    """
    return utils_importer("master")


def import_utils(module: str):
    """Import `<module>/sources/utils` as a fresh top-level `utils` package.

    Each of the shared modules carries its own copy of the `utils` package at
    the same import name, so ``sys.modules`` must be purged of any prior
    `utils` import before loading the next module's copy.
    """
    sources = ROOT / "containers" / module / "sources"
    sys.path.insert(0, str(sources))
    for name in list(sys.modules):
        if name == "utils" or name.startswith("utils."):
            del sys.modules[name]
    try:
        return importlib.import_module("utils")
    finally:
        sys.path.remove(str(sources))

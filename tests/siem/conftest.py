"""SIEM tests import top-level modules (dynamic/, static/) from its
sources dir."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SIEM_SOURCES = (
    Path(__file__).resolve().parent.parent.parent
    / "containers"
    / "SIEM"
    / "sources"
)


@pytest.fixture
def siem_path():
    if str(SIEM_SOURCES) not in sys.path:
        sys.path.insert(0, str(SIEM_SOURCES))
    yield
    if str(SIEM_SOURCES) in sys.path:
        sys.path.remove(str(SIEM_SOURCES))

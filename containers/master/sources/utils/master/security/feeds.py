"""Where the commit-time gate reads the live security view from.

The SIEM component in this repository polls agents and sends email
notifications; it does not expose a machine-readable state endpoint, so the
gate cannot simply "ask the SIEM". What it can do is accept the state through a
document the campaign's security pipeline publishes, in one of two forms:

``file:///path/to/state.json``
    A JSON ``SecurityState`` that the SIEM-side collector rewrites atomically.
``http(s)://host:port/path``
    The same document served over HTTP, using the standard library so the
    master image needs no new dependency.

Both forms are validated twice: the document must parse as a
:class:`SecurityState`, and it must be fresh. A state whose ``detected_at_ms``
is older than ``PRECOMMIT_FEED_MAX_AGE_MS`` is treated as no state at all,
because certifying against a stale view is the failure the commit-time check
exists to prevent. Any read, parse or freshness error also yields ``None``,
which the gate turns into the fail-closed verdict.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from fogbus6_core.contracts import SecurityState

logger = logging.getLogger(__name__)

#: Environment variable naming the published state document.
FEED_URI_ENV = "PRECOMMIT_FEED_URI"

#: Environment variable giving the maximum accepted age of that document.
FEED_MAX_AGE_ENV = "PRECOMMIT_FEED_MAX_AGE_MS"
DEFAULT_MAX_AGE_MS = 1000.0

#: Environment variables for HTTP basic auth, when the endpoint needs it.
FEED_USER_ENV = "PRECOMMIT_FEED_USER"
FEED_PASS_ENV = "PRECOMMIT_FEED_PASSWORD"


class FeedError(RuntimeError):
    """The feed is misconfigured (not: the feed is down, which is ``None``)."""


def _state_from_payload(payload, max_age_ms: float) -> SecurityState | None:
    """Parse and freshness-check one published document."""
    try:
        state = SecurityState.from_dict(payload)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        logger.warning("precommit feed: unparseable state (%s)", exc)
        return None
    detected = state.detected_at_ms
    if detected is None:
        logger.warning("precommit feed: state carries no detected_at_ms")
        return None
    age = time.time() * 1000.0 - float(detected)
    if age > max_age_ms:
        logger.warning(
            "precommit feed: state is %.0f ms old, limit is %.0f ms",
            age, max_age_ms)
        return None
    return state


class JsonFileFeed:
    """Read the published state from a file the collector rewrites."""

    def __init__(self, path: str, max_age_ms: float = DEFAULT_MAX_AGE_MS) -> None:
        self.path = Path(path)
        self.max_age_ms = float(max_age_ms)

    def __call__(self) -> SecurityState | None:
        try:
            payload = json.loads(self.path.read_text())
        except (OSError, ValueError) as exc:
            logger.warning("precommit feed: cannot read %s (%s)", self.path, exc)
            return None
        return _state_from_payload(payload, self.max_age_ms)


class HttpJsonFeed:
    """Fetch the published state from an HTTP endpoint."""

    def __init__(
            self,
            url: str,
            max_age_ms: float = DEFAULT_MAX_AGE_MS,
            timeout_s: float = 0.5,
            auth: tuple[str, str] | None = None) -> None:
        self.url = url
        self.max_age_ms = float(max_age_ms)
        self.timeout_s = float(timeout_s)
        self.auth = auth

    def __call__(self) -> SecurityState | None:
        request = urllib.request.Request(self.url, method="GET")
        if self.auth is not None:
            import base64

            token = base64.b64encode(
                "{}:{}".format(*self.auth).encode()).decode()
            request.add_header("Authorization", "Basic " + token)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read())
        except Exception as exc:  # noqa: BLE001 - any failure means "no state"
            logger.warning("precommit feed: %s failed (%s)", self.url, exc)
            return None
        return _state_from_payload(payload, self.max_age_ms)


def feed_from_env() -> Callable[[], SecurityState | None] | None:
    """Build the feed ``PRECOMMIT_FEED_URI`` names, or ``None`` when unset.

    An unrecognised scheme raises: a campaign that believes it has a security
    feed must not silently run against the fail-closed ``None``.
    """
    uri = os.environ.get(FEED_URI_ENV, "").strip()
    if not uri:
        return None
    max_age = float(os.environ.get(FEED_MAX_AGE_ENV, DEFAULT_MAX_AGE_MS))
    if uri.startswith("file://"):
        return JsonFileFeed(uri[len("file://"):], max_age_ms=max_age)
    if uri.startswith("http://") or uri.startswith("https://"):
        user = os.environ.get(FEED_USER_ENV)
        password = os.environ.get(FEED_PASS_ENV)
        auth = (user, password or "") if user else None
        return HttpJsonFeed(uri, max_age_ms=max_age, auth=auth)
    raise FeedError(
        "{} must be a file:// or http(s):// URI, got {!r}".format(
            FEED_URI_ENV, uri))

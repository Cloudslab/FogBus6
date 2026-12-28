"""Publish the live security view that the master's commit-time check reads.

The SIEM in this repository polls agents and sends email notifications; it has
no machine-readable state endpoint, so the gate reads a published
``SecurityState`` document instead (see
``containers/master/sources/utils/master/security/feeds.py``). This script is
the publisher for that contract:

* it owns a :class:`~fogbus6_core.security.risk_model.SecurityRiskModel`, so
  risk accumulates from injected ``SecurityEvent`` observations and decays with
  time exactly as the model specifies;
* ``GET /state`` returns the current view as JSON. ``detected_at_ms`` is the
  model's own provenance -- the latest event time, or ``None`` before the first
  event -- and **not** the read time. The master's freshness check compares
  that field with its own clock, so stamping the read time would make every
  response permanently fresh and disable the check it exists for: a restarted,
  idle or disconnected publisher would serve a clean "fresh" document forever.
  A live *liveness* signal is a different quantity and is not part of the
  security contract;
* ``POST /event`` folds one observation in and returns the resulting state.

The store is serialised with a lock: ``SecurityRiskModel`` documents itself as
mutable and not thread-safe, and the HTTP server that serves it is threaded.
Without the lock, concurrent POSTs either raise out of the handler (a dropped
detection) or interleave inside the model's event window, and a GET racing a
POST can raise in ``state()``, which the master reads as "no live state".

A campaign injects a detection with::

    curl -s -X POST localhost:8099/event -H 'Content-Type: application/json' -d \
      '{"schema_version":1,"event_id":"t1496-1","timestamp_ms":...,
        "technique":"T1496","target_host":"edge-a","severity":0.9}'

The event payload is a versioned wire record: a body without
``schema_version`` is refused with 400 rather than parsed with defaults. Point
the master at ``PRECOMMIT_FEED_URI=http://<host>:8099/state``.

The endpoint has no authentication because it is meant for a lab network and
carries no secrets, only synthetic state. Do not expose it beyond the rig.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fogbus6_core.contracts import SecurityEvent, SecurityState
from fogbus6_core.security.risk_model import SecurityRiskModel


class StateStore:
    """The risk model plus the clock a read decays risk against.

    Every access to the model goes through ``_lock``. ``observe`` folds an
    event and returns the state that follows it under the *same* lock, so a
    response can never interleave a later read with an earlier fold.
    """

    def __init__(self, model: SecurityRiskModel | None = None, clock=time.time) -> None:
        self.model = model if model is not None else SecurityRiskModel()
        self._clock = clock
        self._lock = threading.Lock()

    def observe(self, event: SecurityEvent) -> SecurityState:
        """Fold one observation in and return the view that follows it."""
        with self._lock:
            self.model.observe(event)
            return self._state_now_locked()

    def state_now(self) -> SecurityState:
        """The current view, decaying risk to the read time."""
        with self._lock:
            return self._state_now_locked()

    def _state_now_locked(self) -> SecurityState:
        now_ms = self._clock() * 1000.0
        # ``detected_at_ms`` stays the model's last-event stamp: the read time
        # is a decay instant, not evidence that anything was detected now.
        return self.model.state(timestamp_ms=now_ms)

    def to_json(self) -> bytes:
        with self._lock:
            state = self._state_now_locked()
        return json.dumps(state.to_dict()).encode()


def make_handler(store: StateStore):
    """Build the request handler bound to ``store`` (factory for tests)."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
            if self.path.rstrip("/") != "/state":
                self._send(404, b'{"error":"not found"}', "application/json")
                return
            self._send(200, store.to_json(), "application/json")

        def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
            if self.path.rstrip("/") != "/event":
                self._send(404, b'{"error":"not found"}', "application/json")
                return
            max_post_bytes = 65536
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0:
                    raise ValueError("Content-Length must be non-negative")
                if length > max_post_bytes:
                    self._send(
                        413,
                        b'{"error":"payload exceeds 65536-byte limit"}',
                        "application/json",
                    )
                    return
                payload = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(payload, dict):
                    raise TypeError("event payload must be a JSON object")
                event = SecurityEvent.from_dict(payload)
                state = store.observe(event)
            except (ValueError, TypeError, KeyError) as exc:
                body = json.dumps({"error": str(exc)}).encode()
                self._send(400, body, "application/json")
                return
            self._send(200, json.dumps(state.to_dict()).encode(),
                       "application/json")

        def log_message(self, fmt, *args):  # keep stdout quiet under pytest
            return

    return Handler


def serve(store: StateStore, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(store))
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args(argv)
    store = StateStore()
    server = serve(store, args.host, args.port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"serving security state on http://{args.host}:{args.port}/state")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Publish a fresh, clean SecurityState document for the commit-time gate.

The fleet has no SIEM feed, so an ``enforce`` master fails closed with
``deny_no_live_state``.  For the resource campaign we need the check to actually
run, so this publisher rewrites a JSON document every 200 ms with the current
hosts at zero risk.  It is a **test fixture**, not a security claim: the paper's
E5 campaign injects events into the same document to measure what the gate
catches.

Run on the master host:

    PYTHONPATH=/opt/fogbus6 python3 security_feed.py \
        --out /opt/fogbus6/logs/security-state.json \
        --hosts 198.51.100.32,198.51.100.33,...

The master is started with

    PRECOMMIT_MODE=enforce
    PRECOMMIT_FEED_URI=file:///opt/fogbus6/logs/security-state.json
    PRECOMMIT_FEED_MAX_AGE_MS=1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from fogbus6_core.contracts import SecurityState  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--hosts", required=True,
                        help="comma-separated host ids to publish at zero risk")
    parser.add_argument("--interval", type=float, default=0.2)
    args = parser.parse_args(argv)
    hosts = [host.strip() for host in args.hosts.split(",") if host.strip()]
    if not hosts:
        raise SystemExit("--hosts must name at least one host")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    interval = max(0.05, float(args.interval))
    while True:
        state = SecurityState(
            risk_by_host={host: 0.0 for host in hosts},
            quarantined=frozenset(),
            unsigned_images=frozenset(),
            events=(),
            detected_at_ms=time.time() * 1000.0,
        )
        temporary = out.with_suffix(out.suffix + ".tmp")
        temporary.write_text(json.dumps(state.to_dict()))
        os.replace(temporary, out)
        time.sleep(interval)


if __name__ == "__main__":
    raise SystemExit(main())

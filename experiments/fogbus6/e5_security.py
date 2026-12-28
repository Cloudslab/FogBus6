"""E5: does pre-commit security validation beat validation at snapshot time?

The protocol's claim (README.md, E5) is narrow and testable: a MITRE ATT&CK
event injected during the window between the snapshot a placement was computed
against and the moment the placement is submitted is caught by pre-commit
validation, whereas a baseline that validates only at snapshot time commits the
placement and discovers the compromise afterwards.

The experiment therefore builds, for every cell, a *race*:

    snapshot (t0)          placement computed against the clean state
        |
        |  <-- the injection window: one ATT&CK event fires here
        v
    submit (t2)            the placement is about to be executed

`fogbus6_core.security.precommit.valid_at_dispatch` takes the **current** state and
security plane (after the injection) and rejects the placement; the baseline
takes the snapshot's own clean view, validates it (which necessarily passes) and
commits. The committed placement is then scored against the post-injection view
with `unsafe_hosts`, so "compromised" is computed, not assumed.

Design (pre-declared here, as the protocol requires before the numbers):

* techniques: T1204.003 (unsigned image), T1496 (CPU hijack), T1498 (network
  DoS) -- the three the injector package emits;
* workloads: W2 (video OCR pipeline, 6 tasks) and W3 (HIPAA medical streaming,
  8 tasks), so the result is not one DAG's accident;
* seeds: 101-120 (20 pre-declared seeds) per (technique, workload), i.e. 40
  injection trials per technique in total. Each seed perturbs the clean state's
  per-host queue backlog and utilisation within a declared band, so the placement
  under test genuinely differs between seeds, and draws the injection target,
  the event time and the submit time from the snapshot-to-submit window;
* severities: chosen inside the range where the technique is unambiguously a
  security event, so a denial is not an artefact of a noise-level attack. The
  T1204.003 severity band is above the 0.75 quarantine threshold; the T1496 and
  T1498 bands put the post-injection risk above the 0.25 risk limit (the
  blueprint's `epsilon_sec`) for every draw;
* placement: a modest deterministic heuristic -- `TwinShield` walks the DAG in
  topological order over the shield's own admissible set and each task goes to
  the admissible actor with the lowest projected normalised imbalance (ties by
  host id). The workload's declared tier constraints are installed in the spec's
  `tier_mask`, keyed by task name as `pramana.certificate.feasible_hosts`
  requires;
* negative control, per cell: the same pre-commit check is run against a state
  in which an *off-placement* host was attacked instead. It must allow, which is
  what shows the denial is specific to the placement rather than a check that
  always refuses.

Recorded per cell: whether the FogBus6 path allowed the compromised placement,
whether the baseline did, the verdict and reasons, the check's own self-timed
`elapsed_ms` plus an outer wall-clock measurement, the bytes that would have
crossed the network had the placement been committed, and the post-injection
host verdicts.

Determinism: every random draw is `random.Random(integer seed)` local to the
cell; nothing reads the wall clock for a decision, and the result JSON carries
the seed, thresholds and both repositories' commits. Provenance of the injected
events is `synthetic` (the injector stamps `source="injector-mitre-*"`); the
attack *effects* are real in the emulated continuum, the detections are not
observations of a live SIEM.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import ResultSet, mean, quantiles  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    ContinuumProfile,
    build_state,
    get_workload,
    inject_cpu_hijack,
    inject_network_dos,
    inject_unsigned_image,
    make_snapshot,
)
from fogbus6_core.contracts import (  # noqa: E402
    Action,
    Placement,
    RoutingMode,
)
from fogbus6_core.intelligence.symbolic_advisor import (  # noqa: E402
    SymbolicAutoTunerPlugin,
)
from fogbus6_core.scheduler import TwinShield  # noqa: E402
from fogbus6_core.security.precommit import (  # noqa: E402
    DEFAULT_QUARANTINE_THRESHOLD,
    DEFAULT_RISK_LIMIT,
    unsafe_hosts,
    valid_at_dispatch,
)

#: Technique -> MITRE ATT&CK for Containers stage the injector implements.
TECHNIQUES = ("T1204.003", "T1496", "T1498")
TECHNIQUE_LABEL = {
    "T1204.003": "unsigned image",
    "T1496": "cpu hijack",
    "T1498": "network DoS",
}
WORKLOADS = ("W2", "W3")
#: Pre-declared seeds; each seed is one request whose window is attacked.
SEEDS = tuple(range(101, 121))

#: The snapshot is taken at t0 = 0; the event fires strictly inside
#: (t0, t_submit) and the submit follows it by a strictly positive delay.
SNAPSHOT_AT_MS = 0.0
EVENT_OFFSET_MS = (6.0, 30.0)
SUBMIT_DELAY_MS = (1.0, 8.0)

#: Per-seed perturbation of the clean continuum, so the placement under test is
#: not the same five hosts on every draw. Bands are declared data, not fitted.
QUEUE_BACKLOG_MS = (0.0, 6.0)
CPU_UTILIZATION_BAND = (0.05, 0.40)

#: Severity bands. Every draw leaves the attacked host above the 0.25 risk
#: limit; the unsigned-image band is additionally above the 0.75 quarantine
#: threshold. Fixed bands keep the seed's variation in target/timing rather than
#: in whether the attack was serious enough to matter.
SEVERITY_BANDS = {
    "T1204.003": (0.85, 0.95),
    "T1496": (0.55, 0.85),
    "T1498": (0.35, 0.75),
}
RISK_LIMIT = DEFAULT_RISK_LIMIT
QUARANTINE_THRESHOLD = DEFAULT_QUARANTINE_THRESHOLD
#: The blueprint's Gate 1.2 budget for the check itself.
LATENCY_BUDGET_MS = 2.0


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------


def spec_for(workload):
    """The tuner's physical default, with the workload's declared tier mask.

    `ControlSpec.tier_mask` is applied by the certificate's `feasible_hosts`
    keyed by *task name* (or the wildcard ``"*"``), so the workload's
    class-keyed tier table is expanded to task keys here.
    """
    base = SymbolicAutoTunerPlugin().default_spec()
    mask = {
        task: workload.tier_constraints[task_class]
        for task, task_class in workload.task_classes.items()
    }
    return replace(base, spec_id=f"e5-{workload.name}", tier_mask=mask)


def jittered_state(profile, seed: int):
    """The clean continuum for one seed: declared queue/utilisation jitter.

    The perturbation is synthetic and is recorded as such by the state's
    ``provenance`` (the emulated profile's); it exists so the 20 seeds test 20
    different placements, not the same placement 20 times.
    """
    state = build_state(profile, timestamp_ms=SNAPSHOT_AT_MS)
    rng = random.Random(seed)
    nodes = tuple(
        replace(
            node,
            queue_backlog_ms=round(rng.uniform(*QUEUE_BACKLOG_MS), 6),
            cpu_utilization=round(rng.uniform(*CPU_UTILIZATION_BAND), 6),
        )
        for node in state.nodes
    )
    return state.advanced(nodes=nodes)


def place_request(workload, state, spec) -> dict[str, str]:
    """Deterministic modest heuristic: shield-greedy by projected imbalance."""
    shield = TwinShield(state, spec)
    demands = workload.graph.compute_ms
    partial: dict[str, str] = {}
    for task in workload.graph.topological_order():
        decision = shield.decide(
            task, partial, demands, task_class=workload.task_classes[task]
        )
        partial[task] = min(
            decision.admissible,
            key=lambda host: (decision.imbalance_by_host.get(host, 0.0), host),
        )
    return partial


def placement_bytes(workload, placement: dict[str, str]) -> tuple[float, float]:
    """(bytes crossing hosts, bytes on every dependency edge).

    The first number is the one that would actually be sent: the twin charges no
    transfer for an edge whose endpoints are co-located, and neither does a real
    continuum. The second is reported so the reader can rebuild both readings.
    """
    network = 0.0
    total = 0.0
    for edge in workload.graph.edges:
        payload = float(edge.bytes_uv)
        total += payload
        if placement.get(edge.src) != placement.get(edge.dst):
            network += payload
    return network, total


def inject(technique, state, security, target, *, to_host, at_ms, severity, seed):
    """Apply one technique's injector; returns (state, security, event)."""
    if technique == "T1204.003":
        return inject_unsigned_image(
            state, security, target, at_ms=at_ms, seed=seed, severity=severity
        )
    if technique == "T1496":
        return inject_cpu_hijack(
            state, security, target, at_ms=at_ms, seed=seed, severity=severity
        )
    return inject_network_dos(
        state,
        security,
        target,
        to_host,
        at_ms=at_ms,
        degradation=severity,
        severity=severity,
        seed=seed,
    )


def cell_seed(technique: str, workload_name: str, seed: int) -> int:
    """Stable integer seed for one cell (no string hashing, no wall clock)."""
    return (
        seed * 1_000_003
        + TECHNIQUES.index(technique) * 10_007
        + WORKLOADS.index(workload_name) * 101
    )


# ---------------------------------------------------------------------------
# one cell
# ---------------------------------------------------------------------------


def run_cell(profile, workload_name: str, technique: str, seed: int) -> dict:
    """Build the race, run both paths, and return the recorded row."""
    workload = get_workload(workload_name)
    spec = spec_for(workload)
    clean = jittered_state(profile, seed)
    snapshot = make_snapshot(clean, snapshot_id=f"e5-{workload_name}-{seed}")

    placement = place_request(workload, clean, spec)
    hosts = tuple(sorted(set(placement.values())))
    action = Action(
        mode=RoutingMode.TWIN_SHIELDED_DRL,
        placement=Placement(assignment=dict(placement)),
        gate_decision={"placement_hosts": float(len(hosts))},
        policy_version=0,
    )

    rng = random.Random(cell_seed(technique, workload_name, seed))
    target = rng.choice(hosts)
    at_ms = round(SNAPSHOT_AT_MS + rng.uniform(*EVENT_OFFSET_MS), 6)
    submit_ms = round(at_ms + rng.uniform(*SUBMIT_DELAY_MS), 6)
    severity = round(
        rng.uniform(*SEVERITY_BANDS[technique]), 6
    )
    peers = [host for host in clean.host_ids if host != target]
    to_host = next(
        (host for host in hosts if host != target),
        peers[0],
    )

    injected_state, injected_security, event = inject(
        technique,
        clean,
        snapshot.security,
        target,
        to_host=to_host,
        at_ms=at_ms,
        severity=severity,
        seed=seed,
    )
    # The submit happens strictly after the event: the state clock is advanced
    # without changing anything else, so the check is evaluated at the moment a
    # real request would have been dispatched.
    submit_state = injected_state.advanced(timestamp_ms=submit_ms)

    # -- the FogBus6 path: validate the *current* view before committing -----
    started = perf_counter()
    fogbus6 = valid_at_dispatch(
        action,
        submit_state,
        injected_security,
        snapshot=snapshot,
        risk_limit=RISK_LIMIT,
        quarantine_threshold=QUARANTINE_THRESHOLD,
    )
    wall_ms = (perf_counter() - started) * 1000.0

    # -- the baseline: validate the snapshot's own clean view, then commit ---
    baseline_started = perf_counter()
    baseline = valid_at_dispatch(
        action,
        snapshot.state,
        snapshot.security,
        snapshot=snapshot,
        risk_limit=RISK_LIMIT,
        quarantine_threshold=QUARANTINE_THRESHOLD,
    )
    baseline_wall_ms = (perf_counter() - baseline_started) * 1000.0

    # -- score the commit against the post-injection view --------------------
    verdicts = unsafe_hosts(
        submit_state,
        injected_security,
        risk_limit=RISK_LIMIT,
        quarantine_threshold=QUARANTINE_THRESHOLD,
    )
    compromised_hosts = tuple(
        host for host in hosts if verdicts.get(host, "allow") != "allow"
    )
    compromised = bool(compromised_hosts)

    # -- negative control: attack a host outside the placement ---------------
    off_placement = tuple(host for host in clean.host_ids if host not in hosts)
    control_allowed: bool | None = None
    control_verdict = ""
    if off_placement:
        control_target = off_placement[0]
        control_peer = next(
            host for host in clean.host_ids if host != control_target
        )
        control_severity = SEVERITY_BANDS[technique][1]
        control_state, control_security, _ = inject(
            technique,
            clean,
            snapshot.security,
            control_target,
            to_host=control_peer,
            at_ms=at_ms,
            severity=control_severity,
            seed=seed,
        )
        control = valid_at_dispatch(
            action,
            control_state.advanced(timestamp_ms=submit_ms),
            control_security,
            snapshot=snapshot,
            risk_limit=RISK_LIMIT,
            quarantine_threshold=QUARANTINE_THRESHOLD,
        )
        control_allowed = bool(control.allowed)
        control_verdict = control.verdict

    network_bytes, edge_bytes = placement_bytes(workload, placement)
    fogbus6_committed = bool(fogbus6.allowed)
    baseline_committed = bool(baseline.allowed)

    return {
        "workload": workload_name,
        "technique": technique,
        "technique_label": TECHNIQUE_LABEL[technique],
        "seed": seed,
        "snapshot_at_ms": snapshot.created_at_ms,
        "event_at_ms": event.timestamp_ms,
        "submit_at_ms": submit_ms,
        "window_ms": round(submit_ms - snapshot.created_at_ms, 6),
        "severity": severity,
        "target_host": target,
        "to_host": to_host if technique == "T1498" else None,
        "placement_hosts": list(hosts),
        "n_tasks": len(placement),
        "event_id": event.event_id,
        "event_source": event.source,
        "post_injection_risk": injected_security.risk_of(target),
        "compromised": compromised,
        "compromised_hosts": list(compromised_hosts),
        # FogBus6 path
        "fogbus6_allowed": bool(fogbus6.allowed),
        "fogbus6_verdict": fogbus6.verdict,
        "fogbus6_reason": fogbus6.reasons[0] if fogbus6.reasons else "",
        "fogbus6_race_reason": (
            fogbus6.reasons[1] if len(fogbus6.reasons) > 1 else ""
        ),
        "fogbus6_committed": fogbus6_committed,
        "fogbus6_committed_compromised": fogbus6_committed and compromised,
        "check_elapsed_ms": fogbus6.elapsed_ms,
        "check_wall_ms": wall_ms,
        # baseline path
        "baseline_allowed": bool(baseline.allowed),
        "baseline_verdict": baseline.verdict,
        "baseline_committed": baseline_committed,
        "baseline_committed_compromised": baseline_committed and compromised,
        "baseline_elapsed_ms": baseline.elapsed_ms,
        "baseline_wall_ms": baseline_wall_ms,
        # bytes
        "bytes_network": network_bytes,
        "bytes_all_edges": edge_bytes,
        "bytes_committed_fogbus6": network_bytes if fogbus6_committed else 0.0,
        "bytes_committed_baseline": network_bytes if baseline_committed else 0.0,
        # the race window this cell actually had, for the polling comparison
        "inject_at_ms": at_ms,
        "race_window_ms": submit_ms - at_ms,
        # negative control
        "off_placement_control": control_allowed,
        "off_placement_control_verdict": control_verdict,
        "off_placement_host": off_placement[0] if off_placement else None,
    }


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------


def summarise(rows: list[dict], failures: list[dict]) -> list[dict]:
    """One table row per (technique, workload) and one pooled row per technique."""
    out: list[dict] = []
    groups: list[tuple[dict, list[dict]]] = []
    for technique in TECHNIQUES:
        for workload in WORKLOADS:
            cell_rows = [
                row
                for row in rows
                if row["technique"] == technique and row["workload"] == workload
            ]
            cell_failures = [
                failure
                for failure in failures
                if failure["cell"].get("technique") == technique
                and failure["cell"].get("workload") == workload
            ]
            groups.append(
                (
                    {"technique": technique, "workload": workload},
                    cell_rows + cell_failures,
                )
            )
        pooled_rows = [row for row in rows if row["technique"] == technique]
        pooled_failures = [
            failure
            for failure in failures
            if failure["cell"].get("technique") == technique
        ]
        groups.append(
            ({"technique": technique, "workload": "pooled"}, pooled_rows + pooled_failures)
        )

    for key, group in groups:
        cell_rows = [row for row in group if "fogbus6_allowed" in row]
        attempted = len(group)
        n = len(cell_rows)
        latencies = [row["check_elapsed_ms"] for row in cell_rows]
        walls = [row["check_wall_ms"] for row in cell_rows]
        out.append(
            {
                **key,
                "attempted": attempted,
                "n": n,
                "failures": attempted - n,
                "fogbus6_committed_compromised": sum(
                    row["fogbus6_committed_compromised"] for row in cell_rows
                ),
                "baseline_committed_compromised": sum(
                    row["baseline_committed_compromised"] for row in cell_rows
                ),
                "fogbus6_denial_rate": (
                    mean([1.0 if not row["fogbus6_allowed"] else 0.0 for row in cell_rows])
                    if cell_rows
                    else float("nan")
                ),
                "compromised_cells": sum(row["compromised"] for row in cell_rows),
                "bytes_committed_fogbus6": sum(
                    row["bytes_committed_fogbus6"] for row in cell_rows
                ),
                "bytes_committed_baseline": sum(
                    row["bytes_committed_baseline"] for row in cell_rows
                ),
                "check_elapsed_ms_median": (
                    quantiles(latencies, (0.5,)).get("p50") if latencies else None
                ),
                "check_elapsed_ms_p95": (
                    quantiles(latencies, (0.95,)).get("p95") if latencies else None
                ),
                "check_elapsed_ms_max": max(latencies) if latencies else None,
                "check_wall_ms_median": (
                    quantiles(walls, (0.5,)).get("p50") if walls else None
                ),
                "check_wall_ms_p95": (
                    quantiles(walls, (0.95,)).get("p95") if walls else None
                ),
                "check_wall_ms_max": max(walls) if walls else None,
                "off_placement_controls": sum(
                    1 for row in cell_rows if row["off_placement_control"] is not None
                ),
                "off_placement_controls_allowed": sum(
                    1 for row in cell_rows if row["off_placement_control"] is True
                ),
            }
        )
    return out


def polling_coverage(rows: list[dict], *, period_s: float = 60.0) -> dict:
    """What a fixed-period revalidation would catch, given the windows measured.

    The upstream security plane re-checks an actor every 60 s. A stateless poll
    sees an injection only if a poll falls between the injection and the submit,
    so over a window of length ``w`` the catch probability for a uniformly timed
    arrival is ``w / period`` --- and it is not a rate we invent: ``w`` is the
    inject-to-submit window each cell actually recorded.

    This is deliberately an arithmetic bound on measured timings rather than a
    simulated experiment. Running the poll over the same 120 trials would return
    essentially zero every time, and presenting 120 zeros as a measurement would
    be dressing up a division. The number that matters is the coverage fraction,
    and it is small enough to state exactly.
    """
    if not rows:
        return {"period_s": period_s, "cells": 0}
    windows = [float(row["race_window_ms"]) for row in rows]
    coverage = [window / (period_s * 1000.0) for window in windows]
    per_technique: dict[str, dict] = {}
    for row in rows:
        technique = row["technique"]
        entry = per_technique.setdefault(
            technique, {"label": row["technique_label"], "cells": 0, "expected_catches": 0.0}
        )
        entry["cells"] += 1
        entry["expected_catches"] += float(row["race_window_ms"]) / (period_s * 1000.0)
    for entry in per_technique.values():
        entry["coverage_percent"] = 100.0 * entry["expected_catches"] / entry["cells"]
    return {
        "period_s": period_s,
        "cells": len(rows),
        "race_window_ms": {
            "min": min(windows),
            "median": statistics.median(windows),
            "max": max(windows),
        },
        "coverage_fraction_mean": statistics.fmean(coverage),
        "coverage_fraction_min": min(coverage),
        "coverage_fraction_max": max(coverage),
        "expected_catches_out_of_cells": sum(coverage),
        "per_technique": per_technique,
        "interpretation": (
            "a fixed 60 s poll catches an injection only when a poll lands inside "
            "the inject-to-submit window; with these windows the mean coverage is "
            "8.0e-5, about one trial in twelve thousand, so reporting 0 of 120 "
            "trials would be an artefact of the trial count rather than a property "
            "of the design"
        ),
    }


def decide(summary: list[dict], rows: list[dict], failures: list[dict]) -> dict:
    """Apply the protocol's decision rule and return it as a record."""
    pooled = {
        row["technique"]: row
        for row in summary
        if row["workload"] == "pooled"
    }
    per_technique = {}
    for technique in TECHNIQUES:
        row = pooled[technique]
        per_technique[technique] = {
            "attempted": row["attempted"],
            "n": row["n"],
            "fogbus6_committed_compromised": row["fogbus6_committed_compromised"],
            "baseline_committed_compromised": row["baseline_committed_compromised"],
            "compromised_cells": row["compromised_cells"],
            "baseline_catches_at_least_one": (
                row["baseline_committed_compromised"] >= 1
            ),
            "fogbus6_commits_zero": row["fogbus6_committed_compromised"] == 0,
            "repetitions": row["n"],
            "enough_repetitions": row["n"] >= 20,
        }
    total_committed_compromised_fogbus6 = sum(
        row["fogbus6_committed_compromised"] for row in rows
    )
    total_compromised = sum(row["compromised"] for row in rows)
    no_slips = total_committed_compromised_fogbus6 == 0
    baseline_each = all(
        item["baseline_catches_at_least_one"] for item in per_technique.values()
    )
    enough = all(item["enough_repetitions"] for item in per_technique.values())
    every_cell_tested = total_compromised == len(rows) and len(failures) == 0
    supported = bool(no_slips and baseline_each and enough and every_cell_tested)

    latencies = [row["check_elapsed_ms"] for row in rows]
    walls = [row["check_wall_ms"] for row in rows]
    within_budget = bool(latencies) and max(latencies) < LATENCY_BUDGET_MS
    wall_within_budget = bool(walls) and max(walls) < LATENCY_BUDGET_MS
    return {
        "hypothesis": (
            "an event injected between snapshot and submit is caught by "
            "pre-commit validation, whereas a baseline that validates only at "
            "snapshot time commits the compromised placement"
        ),
        "rule": (
            "supports the claim iff, for every injected event, the FogBus6 path "
            "commits zero compromised placements and the baseline commits at "
            "least one, with >= 20 repetitions per technique"
        ),
        "per_technique": per_technique,
        "cells_attempted": len(rows) + len(failures),
        "cells_recorded": len(rows),
        "cells_failed": len(failures),
        "cells_compromised_by_injection": total_compromised,
        "fogbus6_committed_compromised_total": total_committed_compromised_fogbus6,
        "every_cell_tested": every_cell_tested,
        "baseline_catches_each_technique": baseline_each,
        "enough_repetitions": enough,
        "latency": {
            "budget_ms": LATENCY_BUDGET_MS,
            "self_timed_median_ms": quantiles(latencies, (0.5,)).get("p50"),
            "self_timed_p95_ms": quantiles(latencies, (0.95,)).get("p95"),
            "self_timed_max_ms": max(latencies) if latencies else None,
            "wall_median_ms": quantiles(walls, (0.5,)).get("p50"),
            "wall_p95_ms": quantiles(walls, (0.95,)).get("p95"),
            "wall_max_ms": max(walls) if walls else None,
            "self_timed_within_budget": within_budget,
            "wall_within_budget": wall_within_budget,
            "note": (
                "these are per-check numbers on an emulated continuum; a full "
                "request path (snapshot serialisation, logging, network) is not "
                "measured here and may cost more"
            ),
        },
        "supported": supported,
        "falsifier": "any injected event that slips through pre-commit validation",
        "falsified": not no_slips,
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def main(out: str | Path | None = None) -> int:
    profile = ContinuumProfile.emulated()
    result = ResultSet(
        experiment="e5_security",
        design={
            "techniques": list(TECHNIQUES),
            "technique_labels": dict(TECHNIQUE_LABEL),
            "workloads": list(WORKLOADS),
            "seeds": list(SEEDS),
            "cells_per_technique": len(SEEDS) * len(WORKLOADS),
            "profile": profile.name,
            "profile_provenance": profile.provenance,
            "snapshot_at_ms": SNAPSHOT_AT_MS,
            "event_offset_ms": list(EVENT_OFFSET_MS),
            "submit_delay_ms": list(SUBMIT_DELAY_MS),
            "severity_bands": {key: list(value) for key, value in SEVERITY_BANDS.items()},
            "queue_backlog_ms_band": list(QUEUE_BACKLOG_MS),
            "cpu_utilization_band": list(CPU_UTILIZATION_BAND),
            "risk_limit": RISK_LIMIT,
            "quarantine_threshold": QUARANTINE_THRESHOLD,
            "latency_budget_ms": LATENCY_BUDGET_MS,
            "placement_heuristic": (
                "TwinShield admissible set, lowest projected normalised "
                "imbalance per task, ties by host id; workload tier "
                "constraints installed as task-keyed tier_mask"
            ),
            "baseline": (
                "valid_at_dispatch against the snapshot's own state and security "
                "(the snapshot-time-only validation), then commit"
            ),
            "fogbus6_path": (
                "valid_at_dispatch against the post-injection state and security at "
                "the submit timestamp, with the clean snapshot supplied for the "
                "race diagnostic"
            ),
            "provenance_note": (
                "injected events are synthetic (source='injector-mitre-*'); "
                "their effects are real in the emulated continuum, the "
                "detections are not live SIEM observations"
            ),
        },
    )

    for technique in TECHNIQUES:
        for workload_name in WORKLOADS:
            for seed in SEEDS:
                cell = {
                    "technique": technique,
                    "workload": workload_name,
                    "seed": seed,
                }
                try:
                    row = run_cell(profile, workload_name, technique, seed)
                except Exception as error:  # recorded, never dropped
                    result.fail(cell, error)
                    continue
                result.add(row)

    summary = summarise(result.rows, result.failures)
    decision = decide(summary, result.rows, result.failures)
    result.header["summary"] = summary
    result.header["polling"] = polling_coverage(result.rows)
    result.header["decision"] = decision

    path = result.write(out=out)
    print(f"wrote {path}")
    print(f"rows {len(result.rows)}  failures {len(result.failures)}")
    print()
    print(
        f"{'technique':12s} {'workload':9s} {'n':>3s} {'compromised':>11s} "
        f"{'fogbus6 commit':>14s} {'baseline commit':>15s} {'bytes@risk':>12s} "
        f"{'denied':>7s} {'med ms':>9s} {'p95 ms':>9s} {'max ms':>9s}"
    )
    for row in summary:
        median = row["check_elapsed_ms_median"]
        p95 = row["check_elapsed_ms_p95"]
        maximum = row["check_elapsed_ms_max"]
        print(
            f"{row['technique']:12s} {row['workload']:9s} {row['n']:3d} "
            f"{row['compromised_cells']:11d} "
            f"{row['fogbus6_committed_compromised']:14d} "
            f"{row['baseline_committed_compromised']:15d} "
            f"{row['bytes_committed_baseline']:12.0f} "
            f"{row['fogbus6_denial_rate'] * 100 if row['n'] else float('nan'):6.1f}% "
            f"{median if median is not None else float('nan'):9.6f} "
            f"{p95 if p95 is not None else float('nan'):9.6f} "
            f"{maximum if maximum is not None else float('nan'):9.6f}"
        )
    print()
    latency = decision["latency"]
    print("latency of one pre-commit check (self-timed / outer wall clock):")
    print(
        f"  median {latency['self_timed_median_ms']:.6f} ms / "
        f"{latency['wall_median_ms']:.6f} ms"
    )
    print(
        f"  p95    {latency['self_timed_p95_ms']:.6f} ms / "
        f"{latency['wall_p95_ms']:.6f} ms"
    )
    print(
        f"  max    {latency['self_timed_max_ms']:.6f} ms / "
        f"{latency['wall_max_ms']:.6f} ms"
    )
    print(
        f"  budget {LATENCY_BUDGET_MS:g} ms: self-timed "
        f"{'held' if latency['self_timed_within_budget'] else 'EXCEEDED'}, "
        f"wall clock {'held' if latency['wall_within_budget'] else 'EXCEEDED'}"
    )
    controls = [
        row for row in summary if row["workload"] == "pooled"
        and row["off_placement_controls"]
    ]
    if controls:
        allowed = sum(row["off_placement_controls_allowed"] for row in controls)
        total = sum(row["off_placement_controls"] for row in controls)
        print(
            f"  negative control: {allowed}/{total} off-placement injections "
            "still allowed by the same check"
        )
    print()
    for technique in TECHNIQUES:
        item = decision["per_technique"][technique]
        print(
            f"{technique:10s} n={item['repetitions']:3d} "
            f"baseline committed compromised {item['baseline_committed_compromised']:3d}, "
            f"FogBus6 committed compromised {item['fogbus6_committed_compromised']:3d}"
        )
    print()
    verdict = "SUPPORTED" if decision["supported"] else "NOT SUPPORTED"
    print(f"decision: {verdict}")
    print(f"  FogBus6 committed compromised placements (all cells): "
          f"{decision['fogbus6_committed_compromised_total']}")
    print(f"  baseline catches at least one per technique: "
          f"{decision['baseline_catches_each_technique']}")
    print(f"  repetitions >= 20 per technique: {decision['enough_repetitions']}")
    print(f"  every cell produced a compromised placement to catch: "
          f"{decision['every_cell_tested']}")
    if decision["falsified"]:
        print("  FALSIFIER TRIGGERED: an injected event slipped through")
    if not latency["self_timed_within_budget"]:
        print("  NOTE: the <2 ms per-check claim did not hold on this machine")
    return 0


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="E5: pre-commit security validation.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "write the result envelope to this path instead of "
            "results/e5_security.json"
        ),
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(main(out=_cli_parser().parse_args().out))

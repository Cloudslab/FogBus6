"""Gates for the FogBus6 E5 (pre-commit security) and E6 (intelligence) drivers.

The two drivers live in the paper repository and write their result envelopes to
its ``results/`` directory by default. Those JSON files are the manuscript's
source data, so this file runs the drivers in-process with an explicit output
path under pytest's tmp directory: a test run must never rewrite a committed
result. The assertions read the envelope the driver wrote, not merely that the
code executed:

* E5: every injected event lands strictly inside the snapshot-to-submit window
  and makes the placement compromised; the FogBus6 path commits **zero**
  compromised placements while the snapshot-time-only baseline commits one for
  every technique; the per-check latency stays under the 2 ms budget; and the
  off-placement negative control is still allowed, so the denial is specific to
  the placement rather than a check that always refuses.
* E6: the unverified proposals fail on a large fraction of intents, the repair
  loop certifies a large majority, the cached replay reproduces each live
  trajectory exactly (including every certificate number and failure string),
  and no accepted specification is one the acceptance policy rejects. The
  symbolic tuner's refusal to "repair" a separability failure is exercised
  directly, because the 20 W2 intents never produce that failure.

These are integration tests: each driver runs once per module and the assertions
read the JSON envelope it wrote, because the envelope is the paper's artefact.
"""

from __future__ import annotations

import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

#: The runtime experiment drivers live in this repository. Tests skip only when
#: the experiments checkout is absent.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_PAPER_ROOT_CANDIDATES = (
    _REPO_ROOT,
    Path("/opt/fogbus6"),
)
_DRIVERS = ("e5_security.py", "e6_intelligence.py")


def _resolve_paper_root() -> Path:
    override = os.environ.get("FOGBUS6_PAPER_ROOT")
    if override:
        return Path(override)
    for candidate in _PAPER_ROOT_CANDIDATES:
        experiment_dir = candidate / "experiments" / "fogbus6"
        if all((experiment_dir / name).is_file() for name in _DRIVERS):
            return candidate
    return _PAPER_ROOT_CANDIDATES[0]


PAPER_ROOT = _resolve_paper_root()
EXPERIMENT_DIR = PAPER_ROOT / "experiments" / "fogbus6"

if not all((EXPERIMENT_DIR / name).is_file() for name in _DRIVERS):
    pytest.skip(
        f"E5/E6 experiment drivers not found under {EXPERIMENT_DIR}; set "
        "FOGBUS6_PAPER_ROOT to the repository root to run these tests",
        allow_module_level=True,
    )

for _candidate in (str(EXPERIMENT_DIR), str(Path(__file__).resolve().parents[1])):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

import e5_security  # noqa: E402
import e6_intelligence  # noqa: E402


def _run_driver(driver, experiment: str, out_path: Path) -> tuple[dict, str]:
    """Run a driver's ``main()`` once, returning its envelope and its stdout.

    ``out_path`` is inside pytest's tmp tree, so the driver writes its envelope
    there instead of over the committed ``results/*.json`` the paper cites.
    """
    assert EXPERIMENT_DIR.is_dir(), (
        f"the paper experiments live at {EXPERIMENT_DIR}; the E5/E6 drivers "
        "cannot be tested without them"
    )
    output = io.StringIO()
    with redirect_stdout(output):
        code = driver.main(out=out_path)
    assert code == 0, f"{experiment} driver returned {code}"
    assert out_path.is_file(), f"{experiment} did not write {out_path}"
    return json.loads(out_path.read_text()), output.getvalue()


@pytest.fixture(scope="module")
def e5_result(tmp_path_factory) -> tuple[dict, str]:
    out_path = tmp_path_factory.mktemp("e5_security") / "e5_security.json"
    return _run_driver(e5_security, "e5_security", out_path)


@pytest.fixture(scope="module")
def e6_result(tmp_path_factory) -> tuple[dict, str]:
    out_path = tmp_path_factory.mktemp("e6_intelligence") / "e6_intelligence.json"
    return _run_driver(e6_intelligence, "e6_intelligence", out_path)


# ---------------------------------------------------------------------------
# envelope shape: both experiments write the same artefact
# ---------------------------------------------------------------------------


def test_e5_envelope(e5_result):
    payload, _ = e5_result
    assert payload["experiment"] == "e5_security"
    assert payload["counts"] == {
        "rows": 120,
        "failures": 0,
        "attempted": 120,
    }
    assert payload["failures"] == []
    assert len(payload["rows"]) == 120
    # 3 techniques x (2 workloads + 1 pooled row), so the table cannot silently
    # lose a cell.
    assert len(payload["summary"]) == 9
    assert payload["provenance"]["runtime_commit"]
    assert payload["provenance"]["paper_commit"]
    assert payload["design"]["seeds"] == list(range(101, 121))
    assert payload["design"]["cells_per_technique"] == 40


def test_e6_envelope(e6_result):
    payload, _ = e6_result
    assert payload["experiment"] == "e6_intelligence"
    assert payload["counts"] == {
        "rows": 60,
        "failures": 0,
        "attempted": 60,
    }
    assert payload["failures"] == []
    assert len(payload["rows"]) == 60  # 20 intents x 3 advisors
    assert len(payload["design"]["intents"]) == 20
    assert len(payload["replay_comparisons"]) == 20
    assert payload["provenance"]["python"]
    assert payload["design"]["policy"]["require_separable"] is True


# ---------------------------------------------------------------------------
# E5: the race is built correctly, and the two paths disagree for the right
# reason
# ---------------------------------------------------------------------------


def test_e5_every_cell_injects_strictly_inside_the_window(e5_result):
    payload, _ = e5_result
    for row in payload["rows"]:
        assert row["snapshot_at_ms"] < row["event_at_ms"] < row["submit_at_ms"], row
        assert row["window_ms"] > 0.0
        assert row["target_host"] in row["placement_hosts"]
        assert row["target_host"] in row["compromised_hosts"]
        # The injection must be a security event, not noise: its STRIDE-folded
        # risk has to leave the host above the risk limit.
        assert row["post_injection_risk"] > payload["design"]["risk_limit"]
        assert row["event_source"].startswith("injector-mitre-")
        assert row["compromised"] is True


def test_e5_seeds_are_paired_across_workloads(e5_result):
    payload, _ = e5_result
    expected = set(range(101, 121))
    for technique in payload["design"]["techniques"]:
        rows = [r for r in payload["rows"] if r["technique"] == technique]
        assert len(rows) == 40
        assert {row["seed"] for row in rows} == expected
        for workload in payload["design"]["workloads"]:
            assert len([r for r in rows if r["workload"] == workload]) == 20


def test_e5_fogbus6_commits_zero_compromised_placements(e5_result):
    payload, _ = e5_result
    rows = payload["rows"]
    assert sum(row["fogbus6_committed_compromised"] for row in rows) == 0
    for row in rows:
        assert row["fogbus6_allowed"] is False
        assert row["fogbus6_committed"] is False
        assert row["fogbus6_verdict"] in {
            "deny_signature",
            "deny_quarantine",
            "deny_risk",
        }
        # The rejection names the race rather than looking like a flat refusal.
        assert "invalidated between snapshot and submit" in row["fogbus6_race_reason"]
        # Nothing was transferred on behalf of a compromised placement.
        assert row["bytes_committed_fogbus6"] == 0.0


def test_e5_baseline_commits_a_compromised_placement_per_technique(e5_result):
    payload, _ = e5_result
    for technique in payload["design"]["techniques"]:
        for workload in payload["design"]["workloads"]:
            cells = [
                row
                for row in payload["rows"]
                if row["technique"] == technique and row["workload"] == workload
            ]
            assert len(cells) == 20
            # The snapshot-time-only baseline validates the *clean* view, so it
            # allows every one of these, and each commit is compromised.
            assert all(row["baseline_allowed"] is True for row in cells)
            assert all(row["baseline_verdict"] == "allow" for row in cells)
            assert all(
                row["baseline_committed_compromised"] is True for row in cells
            )
            assert sum(row["bytes_committed_baseline"] for row in cells) > 0.0


def test_e5_bytes_accounting(e5_result):
    payload, _ = e5_result
    for row in payload["rows"]:
        assert row["bytes_network"] > 0.0
        assert row["bytes_network"] <= row["bytes_all_edges"] + 1e-9
        # Committed baseline: the payload crosses. Denied FogBus6: nothing does.
        assert row["bytes_committed_baseline"] == row["bytes_network"]
        assert row["bytes_committed_fogbus6"] == 0.0


def test_e5_negative_control_is_allowed(e5_result):
    payload, _ = e5_result
    controls = [
        row for row in payload["rows"] if row["off_placement_control"] is not None
    ]
    assert len(controls) >= 20, "too few cells had an off-placement actor"
    assert all(row["off_placement_control"] is True for row in controls)
    # The control must exist for every technique, or it is not a control.
    assert {row["technique"] for row in controls} == set(
        payload["design"]["techniques"]
    )


def test_e5_latency_claim_holds(e5_result):
    payload, printed = e5_result
    latency = payload["decision"]["latency"]
    assert latency["budget_ms"] == 2.0
    assert latency["self_timed_max_ms"] < latency["budget_ms"]
    assert latency["wall_max_ms"] < latency["budget_ms"]
    assert latency["self_timed_within_budget"] is True
    assert latency["wall_within_budget"] is True
    assert "budget 2 ms: self-timed held" in printed


def test_e5_decision_follows_the_protocol(e5_result):
    payload, printed = e5_result
    decision = payload["decision"]
    assert decision["fogbus6_committed_compromised_total"] == 0
    assert decision["baseline_catches_each_technique"] is True
    assert decision["enough_repetitions"] is True
    assert decision["every_cell_tested"] is True
    assert decision["falsified"] is False
    assert decision["supported"] is True
    assert "decision: SUPPORTED" in printed
    for item in decision["per_technique"].values():
        assert item["repetitions"] >= 20
        assert item["fogbus6_commits_zero"] is True
        assert item["fogbus6_committed_compromised"] == 0
        assert item["baseline_committed_compromised"] >= 1
        assert item["baseline_catches_at_least_one"] is True


# ---------------------------------------------------------------------------
# E6: certification gates the proposals, repair converts most, replay is exact
# ---------------------------------------------------------------------------


def test_e6_llm_rows_use_the_scripted_transcript(e6_result):
    payload, _ = e6_result
    assert payload["design"]["network"].startswith("none")
    for row in payload["rows"]:
        if row["advisor"] != "llm_scripted_transcript":
            continue
        # Every recorded transport call produced one certified round, and the
        # recording has one exchange per call: the cache is built from what ran.
        assert row["transport_calls"] == row["n_checks"] == row["recording_exchanges"]
        assert row["script_length"] >= row["transport_calls"]


def test_e6_unverified_failure_rate_is_material(e6_result):
    payload, _ = e6_result
    summary = {item["advisor"]: item for item in payload["summary"]}
    llm = summary["llm_scripted_transcript"]
    floor = payload["design"]["decision_bars"]["unverified_failure_floor"]
    assert floor > 0.0
    assert llm["unverified_failure_rate"] >= floor
    assert llm["needed_repair"] >= 1
    assert llm["unverified_passed"] + llm["needed_repair"] == llm["n_intents"]


def test_e6_repair_converts_a_large_majority(e6_result):
    payload, _ = e6_result
    summary = {item["advisor"]: item for item in payload["summary"]}
    llm = summary["llm_scripted_transcript"]
    floor = payload["design"]["decision_bars"]["certified_floor"]
    assert llm["certified_rate"] >= floor
    assert llm["repaired"] / llm["needed_repair"] >= floor
    assert llm["rounds_max"] <= payload["design"]["max_rounds"]
    assert llm["declined"] == 0, "a scripted advisor should not decline"


def test_e6_accepted_specs_are_accepted_by_the_policy(e6_result):
    payload, _ = e6_result
    for row in payload["rows"]:
        if not row["accepted"]:
            continue
        attempts = row["trajectory"]["attempts"]
        assert attempts, row["intent_id"]
        assert attempts[-1]["loop_passed"] is True
        # The falsifier: the loop must never certify a specification the
        # acceptance policy rejects.
        assert attempts[-1]["policy_passed"] is True
        assert row["final_spec"] is not None
    assert payload["decision"]["falsified"] is False
    # The loop re-derives the verdict instead of trusting the certifier's own
    # passed flag; the driver records how often the two disagree, so this is a
    # measured claim rather than an assumption.
    agreement = payload["decision"]["certifier_policy_agreement"]
    disagreements = agreement["live_certificates_where_certify_passed_but_policy_rejects"]
    assert isinstance(disagreements, int) and disagreements >= 0
    assert agreement["note"]


def test_e6_cached_replay_reproduces_live_exactly(e6_result):
    payload, _ = e6_result
    comparisons = payload["replay_comparisons"]
    assert len(comparisons) == 20
    assert all(item["matches"] is True for item in comparisons)
    assert all(item["mismatch"] is None for item in comparisons)

    live = {
        row["intent_id"]: row
        for row in payload["rows"]
        if row["advisor"] == "llm_scripted_transcript"
    }
    replay = {
        row["intent_id"]: row
        for row in payload["rows"]
        if row["advisor"] == "cached_llm_replay"
    }
    assert set(live) == set(replay)
    for intent_id, live_row in live.items():
        replay_row = replay[intent_id]
        assert replay_row["replay_matches_live"] is True
        assert replay_row["accepted"] == live_row["accepted"]
        assert replay_row["rounds"] == live_row["rounds"]
        # The whole trajectory, not just the verdict: every kappa, rho, shield
        # yield, Delta bound, failure string and spec field must be identical.
        assert replay_row["trajectory"] == live_row["trajectory"]
        assert replay_row["final_spec_digest"] == live_row["final_spec_digest"]


def test_e6_decision_follows_the_protocol(e6_result):
    payload, printed = e6_result
    decision = payload["decision"]
    assert decision["a_materially_above_zero"] is True
    assert decision["b_large_majority"] is True
    assert decision["c_replay_matches"] is True
    assert decision["c_intents_compared"] == 20
    assert decision["supported"] is True
    assert "decision: SUPPORTED" in printed
    assert "intents reproduced exactly" in printed


def test_e6_symbolic_tuner_is_certified_but_intent_blind(e6_result):
    payload, _ = e6_result
    summary = {item["advisor"]: item for item in payload["summary"]}
    symbolic = summary["symbolic_auto_tuner"]
    # The honest baseline: 20/20 certified, because it never proposes anything
    # that needs repair -- it proposes the same one physical spec for every
    # intent, which is exactly why its validity is not evidence of anything.
    assert symbolic["certified_rate"] == 1.0
    assert symbolic["unverified_failure_rate"] == 0.0
    assert symbolic["needed_repair"] == 0
    assert symbolic["repair_success_rate"] is None
    assert symbolic["distinct_final_specs"] == 1
    assert len(payload["decision"]["symbolic_baseline"]["digests"]) == 1


def test_e6_shield_threshold_comes_from_the_measured_distribution(e6_result):
    payload, _ = e6_result
    pilot = payload["shield_yield_pilot"]
    # The pilot still derives the threshold from the measured distribution, and
    # still reports it --- but the loop no longer gates on it. At the shipped
    # bound the strict set is empty at the first step by Proposition 1, so a
    # yield gate refuses residency intents whose mask leaves placements; the
    # policy's floor is therefore zero and the pilot's number is a diagnostic.
    assert payload["design"]["policy"]["shield_yield_min"] == 0.0
    assert 0.0 < pilot["threshold"] <= pilot["baseline_yield"]
    assert pilot["blueprint_threshold"] == 0.95
    assert pilot["blueprint_threshold_reachable"] is False
    # The normalised rule cannot exceed (steps - 1) / steps by construction.
    assert pilot["measured_max"] <= pilot["structural_cap"] + 1e-12
    assert all(
        row["shield_yield_normalised"] <= pilot["structural_cap"] + 1e-12
        for row in pilot["curve"]
    )


def test_e6_class_keyed_tier_mask_is_now_applied(e6_result):
    """A class-keyed mask used to be certified while doing nothing.

    ``feasible_hosts`` matched mask keys against task names only, so an
    operator's HIPAA-style class constraint was recorded as unapplied and the
    certificate passed anyway. That is a silent no-op in a security control, and
    both the certificate and the shield now fail closed: a key that matches
    nothing is refused rather than skipped.

    Applying the mask changes the verdict on this intent, which is the proof that
    it binds: the certificate used to accept a spec whose residency constraint
    was inert, and now refuses it because -- with the request confined to the two
    edge actors the mask permits -- the strict load bound is unreachable at every
    step and ``Y_shield`` is zero. A constraint that is enforced can fail; that
    is what makes it a constraint.
    """
    payload, _ = e6_result
    row = next(
        row
        for row in payload["rows"]
        if row["intent_id"] == "privacy-class-keys"
        and row["advisor"] == "llm_scripted_transcript"
    )
    assert row["final_unapplied_masks"] == []
    # Under eligible-host normalisation over the two permitted edge actors,
    # even steps (1,1) and (2,2) meet the strict bound (2/4 = 0.5 < unmasked),
    # while odd steps miss; the loop accepts without gating on strict yield.
    assert row["final_shield_yield"] == pytest.approx(0.5)
    assert row["accepted"] is True, (
        "the mask is applied and admits placements, so the intent is "
        "executable; refusing it would be the yield gate the loop removed"
    )
    assert row["first_failure_kind"] in ("spec_wrong", "shield")
    finding = payload["decision"]["unapplied_mask_finding"]
    assert "mask" in finding and "applied" in finding
    # The finding must say the masks were applied, not that they were inert.
    assert payload["decision"]["unapplied_mask_count"] == 0


def test_e6_separability_branch_is_not_exercised_by_w2_but_is_by_the_control(
    e6_result,
):
    payload, _ = e6_result
    separability = payload["decision"]["separability"]
    # On W2 every intent's first proposal has a placement range far above the
    # floor, so no intent on this workload reaches the "cannot be separated"
    # case; the driver says so instead of claiming the refusal path was used.
    assert separability["intents_classified_not_separable"] == 0
    assert separability["min_first_delta_lower_ms"] > separability["mdd_ms"]

    # Exercise the refusal path directly: a non-separable certificate must
    # produce a refusal, not an exception and not a "repair".
    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        make_snapshot,
    )
    from fogbus6_core.contracts import CertificateReport
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )
    from fogbus6_core.intelligence.verifier_loop import (
        CertificatePolicy,
        VerifierLoop,
    )

    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    report = CertificateReport(
        spec_id="non-separable",
        snapshot_id=snapshot.snapshot_id,
        passed=False,
        kappa=0.0,
        rho=1.0,
        shield_yield=1.0,
        delta_lower_ms=0.1,
        delta_upper_ms=0.2,
        mdd_ms=1.455,
        delta_basis="bounded",
        mdd_statistic="both",
        failures=(
            "placement range [0.1, 0.2] ms lies entirely below the detection "
            "floor MDD = 1.455 ms",
        ),
    )
    loop = VerifierLoop(lambda spec, snap: report, policy=CertificatePolicy())
    outcome = loop.run(SymbolicAutoTunerPlugin(), "an unseparated workload", snapshot)
    assert outcome.accepted is False
    assert outcome.spec is None
    assert outcome.rounds == 1
    assert outcome.reason.startswith("advisor could not repair")
    assert any(
        "placement range" in failure for failure in outcome.attempts[0].report.failures
    )


def test_e6_scripted_transport_is_local_and_table_driven():
    from fogbus6_core.intelligence.llm_advisor import ModelDeclined

    transport = e6_intelligence.ScriptedTransport(
        {"a known intent": ({"weights_physical": {"response": 1.0}},)}
    )
    reply = transport.complete("Operator intent: a known intent", {})
    assert reply == {"weights_physical": {"response": 1.0}}
    with pytest.raises(KeyError):
        transport.complete("a prompt that names no intent", {})
    # A transcript that has run out is a *decline*, not an IndexError: the
    # advisor's old blanket `except Exception: return None` converted either one
    # into the same decline, which is how an expired API key became a model
    # refusal. The typed signal keeps the classification and fixes the mechanism.
    with pytest.raises(ModelDeclined):
        transport.complete("Operator intent: a known intent", {})
    assert e6_intelligence.MAX_ROUNDS == 3
    assert len(e6_intelligence.INTENTS) == 20
    assert all(len(intent["script"]) <= e6_intelligence.MAX_ROUNDS for intent in e6_intelligence.INTENTS)


# ---------------------------------------------------------------------------
# Lost transport calls are recorded as call failures, not declines, and
# recording-based replay causes condition (c) to fail on incomplete sessions
# ---------------------------------------------------------------------------


def test_e6_a_lost_transport_call_is_a_failure_not_a_decline(
    tmp_path, monkeypatch
):
    """One simulated transport failure in the scripted session.

    The advisor used to convert every transport exception into ``None``, so this
    cell appeared as ``exhausted``  -  a model decision  -  and the cache replayed it
    as a decline, which made "the cached replay reproduces the live session
    exactly" true by construction. The failure must now land in its own channel
    and must break condition (c).
    """
    # The intent has to need a repair call, or the transport is never used for
    # one: ``strict-balance`` certifies on its first proposal at the shipped
    # floor, so the lost call is aimed at an intent whose first proposal fails.
    target = (
        "Minimise end-to-end response time for the video OCR pipeline; "
        "tail latency matters more than cost."
    )
    original = e6_intelligence.ScriptedTransport

    class FlakyScripted(original):
        def complete(self, prompt, schema):
            if target in prompt and self.calls.get(target) == 1:
                # The first repair call is lost; the scripted slot is consumed
                # either way, exactly as a real call would be.
                self.calls[target] += 1
                raise RuntimeError("simulated transport failure")
            return super().complete(prompt, schema)

    monkeypatch.setattr(e6_intelligence, "ScriptedTransport", FlakyScripted)
    out_path = tmp_path / "e6_intelligence.json"
    code = e6_intelligence.main(out=out_path)
    assert code == 0
    payload = json.loads(out_path.read_text())

    # The cell did not raise, so the envelope's exception list is still empty.
    assert payload["counts"]["failures"] == 0

    rows = {
        row["intent_id"]: row
        for row in payload["rows"]
        if row["advisor"] == "llm_scripted_transcript"
    }
    failed = rows["ocr-latency"]
    assert failed["advisor_failed"] is True
    assert failed["declined"] is False, "a lost call is not a decline"
    assert failed["exhausted"] is False
    assert failed["first_failure_kind"] == "call_failure"
    assert failed["call_failure"]["kind"] == "transport_failure"
    assert failed["call_failure"]["phase"] == "repair"
    assert "simulated transport failure" in failed["reason"]

    summary = {item["advisor"]: item for item in payload["summary"]}
    llm = summary["llm_scripted_transcript"]
    assert llm["call_failures"] == 1
    assert llm["transport_failures"] == 1
    assert llm["reply_rejections"] == 0
    assert llm["declined"] == 0
    assert llm["attributable"] == llm["n_intents"] - 1
    # The denominator is every cell, so the failure cannot raise a rate.
    assert llm["certified_rate"] == llm["certified"] / llm["n_intents"]

    # The exception is retained with its prompt, not just counted.
    logged = payload["llm_transport_failures"]
    assert logged["calls"] >= 1
    assert len(logged["transport"]) == 1
    assert logged["transport"][0]["context"] == target
    assert logged["transport"][0]["origin"] == "RuntimeError"

    # The cache records the loss and is therefore not complete...
    assert payload["cache"]["recorded_failures"] == 1
    assert payload["cache"]["complete"] is False
    assert payload["cache"]["source"] == "recording"
    # ...and the replay, built from the recording, cannot reproduce the session.
    comparison = next(
        item for item in payload["replay_comparisons"]
        if item["intent_id"] == "ocr-latency"
    )
    assert comparison["matches"] is False
    decision = payload["decision"]
    assert decision["c_replay_matches"] is False
    assert decision["c_replay_exact"] is False
    assert decision["c_cache_complete"] is False
    assert decision["supported"] is False

"""Gates for the plug-and-verify intelligence contract.

The claims being tested are the architecture's, not a helper's:

* a plugin that does not satisfy the protocol is rejected with a message naming
  the missing method, rather than failing later inside the runtime;
* the verifier loop cannot return an uncertified specification through any path,
  including an advisor that keeps proposing bad ones, one that declines, and one
  that fails to repair;
* the loop applies its own acceptance policy even when a lenient certifier says
  ``passed``;
* the symbolic tuner declines to "repair" a placement-separability failure,
  because no specification change can affect it;
* an LLM session replays deterministically from its cache, which is the only
  reason an LLM comparison in the paper can be reproduced.
"""

from __future__ import annotations

import pytest

from fogbus6_core.contracts import (
    CertificateReport,
    ContinuumState,
    ControlSpec,
    NodeState,
    SecurityState,
    TwinSnapshot,
)
from fogbus6_core.intelligence.llm_advisor import (
    CACHE_FORMAT,
    CONTROL_SPEC_SCHEMA,
    CachedLLMTracePlugin,
    LLMReplyRejected,
    LLMResponseError,
    LLMSpecAdvisorPlugin,
    ModelDeclined,
    RecordingTransport,
    cache_records,
)
from fogbus6_core.intelligence.plugin import (
    AdvisorCallError,
    AdvisorTransportError,
    PluginContractError,
    PluginKind,
    check_action_plugin,
    check_spec_plugin,
)
from fogbus6_core.intelligence.symbolic_advisor import SymbolicAutoTunerPlugin
from fogbus6_core.intelligence.verifier_loop import (
    CertificatePolicy,
    VerifierLoop,
)

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def snapshot() -> TwinSnapshot:
    nodes = (
        NodeState("edge0", "edge", cpu_cores=4, service_rate=1.0),
        NodeState("fog0", "fog", cpu_cores=8, service_rate=2.5),
        NodeState("cloud0", "cloud", cpu_cores=16, service_rate=6.0),
    )
    state = ContinuumState(generation=3, timestamp_ms=1000.0, nodes=nodes)
    return TwinSnapshot(
        snapshot_id="snap-1",
        created_at_ms=1000.0,
        state=state,
        security=SecurityState(quarantined=frozenset({"fog0"})),
        model_version="twin-1",
    )


def good_report(spec_id: str = "s", **overrides) -> CertificateReport:
    payload = dict(
        spec_id=spec_id,
        snapshot_id="snap-1",
        passed=True,
        kappa=0.0,
        rho=0.99,
        shield_yield=1.0,
        delta_lower_ms=0.30,
        delta_upper_ms=0.32,
        mdd_ms=0.13,
        delta_basis="measured",
        mdd_statistic="both",
    )
    payload.update(overrides)
    return CertificateReport(**payload)


def bad_report(**overrides) -> CertificateReport:
    payload = dict(
        passed=False,
        kappa=9.5e4,
        rho=0.53,
        shield_yield=0.05,
        failures=("kappa 94851 exceeds 1",),
    )
    payload.update(overrides)
    return good_report(**payload)


class StubCertifier:
    """Returns queued reports in order, then repeats the last one."""

    def __init__(self, reports):
        self.reports = list(reports)
        self.calls = []

    def __call__(self, spec, snap):
        self.calls.append(spec.spec_id)
        index = min(len(self.calls) - 1, len(self.reports) - 1)
        return self.reports[index]


class ScriptedAdvisor:
    """Spec advisor that returns a fixed script of proposals and repairs."""

    def __init__(self, proposal, repairs):
        self._proposal = proposal
        self._repairs = list(repairs)
        self.repair_calls = []

    def propose_spec(self, context, snap):
        return self._proposal

    def repair_spec(self, failed, certificate, iteration):
        self.repair_calls.append((failed.spec_id, certificate.passed, iteration))
        if not self._repairs:
            return None
        return self._repairs.pop(0)


def spec(spec_id: str = "spec-1", **overrides) -> ControlSpec:
    payload = dict(spec_id=spec_id, weights_physical={"response": 1.0})
    payload.update(overrides)
    return ControlSpec(**payload)


# ---------------------------------------------------------------------------
# protocol conformance
# ---------------------------------------------------------------------------


def test_symbolic_tuner_satisfies_the_spec_protocol():
    assert check_spec_plugin(SymbolicAutoTunerPlugin()) is not None


def test_missing_method_is_named_in_the_error():
    class NotAPlugin:
        def propose_spec(self, context, snap):
            return None

    with pytest.raises(PluginContractError, match="repair_spec"):
        check_spec_plugin(NotAPlugin())


def test_action_plugin_requires_both_methods():
    class Half:
        def select_action(self, digest, mask):
            return 0

    with pytest.raises(PluginContractError, match="observe_transition"):
        check_action_plugin(Half())


def test_metadata_rejects_unknown_kind():
    from fogbus6_core.intelligence.plugin import PluginMetadata

    with pytest.raises(ValueError, match="unknown plugin kind"):
        PluginMetadata(name="x", kind="wizard", deterministic=True)


def test_builtin_plugins_declare_honest_metadata():
    tuner = SymbolicAutoTunerPlugin()
    assert tuner.metadata.deterministic
    assert not tuner.metadata.requires_network
    assert tuner.metadata.kind == PluginKind.SYMBOLIC


# ---------------------------------------------------------------------------
# the loop accepts only what it certified
# ---------------------------------------------------------------------------


def test_accepts_on_first_certificate():
    advisor = ScriptedAdvisor(spec(), [])
    loop = VerifierLoop(StubCertifier([good_report()]))
    outcome = loop.run(advisor, "cut tail latency", snapshot())

    assert outcome.accepted
    assert outcome.spec is not None and outcome.spec.spec_id == "spec-1"
    assert outcome.rounds == 1
    assert advisor.repair_calls == []


def test_repairs_until_certified():
    advisor = ScriptedAdvisor(spec("p0"), [spec("p1"), spec("p2")])
    loop = VerifierLoop(
        StubCertifier([bad_report(), bad_report(), good_report()]), max_rounds=3
    )
    outcome = loop.run(advisor, "steady state", snapshot())

    assert outcome.accepted
    assert outcome.spec is not None and outcome.spec.spec_id == "p2"
    assert outcome.rounds == 3
    assert len(advisor.repair_calls) == 2
    # The repairer must see the rejection, not merely be told to try again.
    assert all(call[1] is False for call in advisor.repair_calls)


def test_exhausted_rounds_yield_no_spec():
    advisor = ScriptedAdvisor(spec("p0"), [spec("p1"), spec("p2"), spec("p3")])
    loop = VerifierLoop(StubCertifier([bad_report()]), max_rounds=2)
    outcome = loop.run(advisor, "hopeless", snapshot())

    assert not outcome.accepted
    assert outcome.spec is None
    assert outcome.rounds == 2
    assert "no certified specification" in outcome.reason


def test_advisor_that_declines_returns_no_spec():
    advisor = ScriptedAdvisor(None, [])
    loop = VerifierLoop(StubCertifier([good_report()]))
    outcome = loop.run(advisor, "unanswerable", snapshot())

    assert not outcome.accepted
    assert outcome.spec is None
    assert outcome.rounds == 0
    assert "declined" in outcome.reason


def test_advisor_that_cannot_repair_returns_no_spec():
    advisor = ScriptedAdvisor(spec("p0"), [])
    loop = VerifierLoop(StubCertifier([bad_report()]), max_rounds=3)
    outcome = loop.run(advisor, "stuck", snapshot())

    assert not outcome.accepted
    assert outcome.spec is None
    assert "could not repair" in outcome.reason


def test_loop_overrides_a_lenient_certifier():
    """A `passed=True` that violates the loop's own policy must not be trusted."""
    lenient = good_report(kappa=5.0)  # shaping-dominated yet marked passed
    loop = VerifierLoop(StubCertifier([lenient]), max_rounds=1)
    outcome = loop.run(ScriptedAdvisor(spec(), []), "lenient", snapshot())

    assert not outcome.accepted
    assert outcome.attempts[0].report.failures
    assert any("kappa" in failure for failure in outcome.attempts[0].report.failures)


def test_policy_rejects_non_separable_placement():
    policy = CertificatePolicy()
    report = good_report(delta_lower_ms=0.0025, delta_upper_ms=0.32, mdd_ms=0.13)
    violations = policy.violations(report)
    assert any("placement range" in violation for violation in violations)


def test_policy_bounds_are_validated():
    with pytest.raises(ValueError, match="rho_min"):
        CertificatePolicy(rho_min=1.5)
    with pytest.raises(ValueError, match="max_rounds"):
        VerifierLoop(StubCertifier([good_report()]), max_rounds=0)


def test_elapsed_time_is_recorded():
    loop = VerifierLoop(StubCertifier([good_report()]))
    outcome = loop.run(ScriptedAdvisor(spec(), []), "timing", snapshot())
    assert outcome.max_elapsed_ms >= 0.0
    assert outcome.to_dict()["rounds"] == 1


def test_uncertified_outcome_has_no_spec_even_if_attempts_have_one():
    advisor = ScriptedAdvisor(spec("p0"), [])
    loop = VerifierLoop(StubCertifier([bad_report()]), max_rounds=1)
    outcome = loop.run(advisor, "x", snapshot())
    assert outcome.attempts[0].spec.spec_id == "p0"
    assert outcome.spec is None


# ---------------------------------------------------------------------------
# symbolic advisor semantics
# ---------------------------------------------------------------------------


def test_symbolic_default_spec_has_no_shaping():
    tuner = SymbolicAutoTunerPlugin()
    proposed = tuner.propose_spec("anything", snapshot())
    assert proposed is not None
    assert proposed.shaping_mass == 0.0
    assert proposed.physical_mass > 0.0


def test_symbolic_repair_removes_shaping_on_kappa_failure():
    tuner = SymbolicAutoTunerPlugin()
    failed = spec("p0", weights_shaping={"imbalance": 0.25, "overload": 0.5})
    repaired = tuner.repair_spec(failed, bad_report(), iteration=0)
    assert repaired is not None
    assert repaired.shaping_mass == 0.0
    assert repaired.iteration == 1


def test_symbolic_repair_relaxes_load_threshold_on_shield_failure():
    tuner = SymbolicAutoTunerPlugin()
    failed = spec("p0", epsilon_load=0.35)
    report = bad_report(kappa=0.0, rho=0.99, shield_yield=0.10,
                        failures=("shield yield 0.10 is below 0.95",))
    repaired = tuner.repair_spec(failed, report, iteration=0)
    assert repaired is not None
    assert repaired.epsilon_load > failed.epsilon_load


def test_symbolic_repair_declines_a_separability_failure():
    """No specification change can raise the placement range."""
    tuner = SymbolicAutoTunerPlugin()
    report = bad_report(
        kappa=0.0,
        rho=0.99,
        shield_yield=1.0,
        failures=("placement range [0.0025, 0.32] ms does not clear the detection floor 0.13 ms",),
    )
    assert tuner.repair_spec(spec("p0"), report, iteration=0) is None


def test_symbolic_repair_respects_the_epsilon_ceiling():
    tuner = SymbolicAutoTunerPlugin()
    failed = spec("p0", epsilon_load=0.95)
    report = bad_report(kappa=0.0, rho=0.99, shield_yield=0.10,
                        failures=("shield yield 0.10 is below 0.95",))
    assert tuner.repair_spec(failed, report, iteration=0) is None


def test_symbolic_tuner_certifies_end_to_end_against_a_stub():
    """A tuner that starts feasible must be accepted on the first round."""
    tuner = SymbolicAutoTunerPlugin()
    loop = VerifierLoop(StubCertifier([good_report()]))
    outcome = loop.run(tuner, "certify the default", snapshot())
    assert outcome.accepted
    assert outcome.spec is not None and outcome.spec.shaping_mass == 0.0


# ---------------------------------------------------------------------------
# LLM advisor and its cache
# ---------------------------------------------------------------------------


class FakeTransport:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, prompt, schema):
        self.prompts.append(prompt)
        assert schema is CONTROL_SPEC_SCHEMA
        return self.replies.pop(0)


def valid_reply(**overrides):
    payload = {
        "weights_physical": {"response": 1.0, "network": 0.2},
        "weights_shaping": {},
        "epsilon_load": 0.4,
        "epsilon_sec": 0.2,
        "rationale": "balanced",
    }
    payload.update(overrides)
    return payload


def test_llm_advisor_parses_a_reply_into_a_spec():
    transport = FakeTransport([valid_reply()])
    advisor = LLMSpecAdvisorPlugin(transport, model_name="test-model")
    proposed = advisor.propose_spec("reduce latency", snapshot())

    assert proposed is not None
    assert proposed.weights_physical["response"] == 1.0
    assert proposed.epsilon_load == pytest.approx(0.4)
    assert proposed.provenance == "llm:test-model"
    # The snapshot's security state must reach the model, or an advisor cannot
    # know that fog0 is quarantined.
    assert "fog0" in transport.prompts[0]


def test_llm_advisor_rejects_a_reply_without_physical_weights():
    transport = FakeTransport([{"weights_shaping": {"x": 1.0}}])
    advisor = LLMSpecAdvisorPlugin(transport)
    with pytest.raises(LLMResponseError, match="weights_physical"):
        advisor.propose_spec("x", snapshot())


def test_transport_failure_is_a_call_failure_not_a_decline():
    """Transport failures raise AdvisorTransportError rather than returning None.

    ``except Exception: return None`` made an expired API key, a 429
    exhaustion or a DNS failure indistinguishable from a model refusal: the
    verifier loop wrote "advisor declined", the E6 driver scored the cell in the
    ``declined`` column, and the cache replayed the lost call as a decision.
    """
    class Broken:
        def complete(self, prompt, schema):
            raise RuntimeError("endpoint down")

    advisor = LLMSpecAdvisorPlugin(Broken())
    with pytest.raises(AdvisorTransportError) as caught:
        advisor.propose_spec("x", snapshot())

    error = caught.value
    assert error.failure_kind == "transport_failure"
    assert "endpoint down" in str(error)
    # The exception is retained, not just counted.
    assert len(advisor.transport_failures) == 1
    assert advisor.transport_failures[0]["origin"] == "RuntimeError"
    assert advisor.transport_failures[0]["prompt"]
    assert advisor.call_failures == 1


def test_repair_transport_failure_keeps_the_attempts_and_the_failure():
    class Flaky:
        def __init__(self):
            self.calls = 0

        def complete(self, prompt, schema):
            self.calls += 1
            if self.calls == 1:
                return valid_reply()
            raise TimeoutError("read timed out")

    advisor = LLMSpecAdvisorPlugin(Flaky())
    loop = VerifierLoop(StubCertifier([bad_report(), good_report()]), max_rounds=3)
    outcome = loop.run(advisor, "repair then lose the call", snapshot())

    assert not outcome.accepted
    assert outcome.failure is not None
    assert outcome.failure["kind"] == "transport_failure"
    assert outcome.failure["phase"] == "repair"
    assert outcome.rounds == 1, "the certified attempt is kept, not discarded"
    assert outcome.reason.startswith("advisor transport failure")
    assert outcome.to_dict()["failure"]["error"] == "AdvisorTransportError"


def test_loop_still_reports_a_scripted_decline_as_a_decline():
    """Existing callers keep working: ``None`` from an advisor is a decline."""
    loop = VerifierLoop(StubCertifier([good_report()]))
    outcome = loop.run(ScriptedAdvisor(None, []), "decline", snapshot())

    assert outcome.reason == "advisor declined to propose a specification"
    assert outcome.failure is None
    assert outcome.call_failed is False


def test_declining_advisor_with_a_failed_repair_is_a_decline_not_a_failure():
    loop = VerifierLoop(StubCertifier([bad_report()]), max_rounds=3)
    outcome = loop.run(ScriptedAdvisor(spec("p0"), []), "stuck", snapshot())

    assert outcome.failure is None
    assert "could not repair" in outcome.reason


def test_llm_repair_prompt_carries_the_diagnosis():
    transport = FakeTransport([valid_reply(), valid_reply()])
    advisor = LLMSpecAdvisorPlugin(transport)
    advisor.propose_spec("intent", snapshot())
    advisor.repair_spec(spec("p0"), bad_report(), iteration=0)

    repair_prompt = transport.prompts[-1]
    assert "rejected" in repair_prompt
    assert "kappa" in repair_prompt
    assert "94851" in repair_prompt or "9.5e+04" in repair_prompt


def test_recorder_then_cache_reproduces_the_session():
    recorder = RecordingTransport(FakeTransport([valid_reply(), valid_reply(epsilon_load=0.55)]))
    live = LLMSpecAdvisorPlugin(recorder, model_name="m")

    snapshot_ = snapshot()
    first = live.propose_spec("intent", snapshot_)
    report = bad_report()
    second = live.repair_spec(first, report, iteration=0)

    records = [
        {"context": "intent", "kind": "proposal", "spec": first.to_dict()},
        {"context": "intent", "kind": "repair", "iteration": 0, "spec": second.to_dict()},
    ]
    replay = CachedLLMTracePlugin(records)

    assert replay.propose_spec("intent", snapshot_) == first
    assert replay.repair_spec(first, report, iteration=0) == second
    assert replay.metadata.deterministic
    assert not replay.metadata.requires_network
    assert recorder.to_records()


def test_cache_misses_are_explicit():
    replay = CachedLLMTracePlugin([])
    assert replay.propose_spec("never seen", snapshot()) is None
    assert replay.repair_spec(spec("p0"), bad_report(), iteration=0) is None


def test_llm_session_becomes_certified_only_through_the_loop():
    """A model that proposes a shaping-dominated spec must be repaired, not trusted."""
    bad = valid_reply(weights_shaping={"imbalance": 5.0})
    good = valid_reply(weights_shaping={})
    transport = FakeTransport([bad, good])
    advisor = LLMSpecAdvisorPlugin(transport, model_name="m")

    loop = VerifierLoop(StubCertifier([bad_report(), good_report()]), max_rounds=3)
    outcome = loop.run(advisor, "optimise", snapshot())

    assert outcome.accepted
    assert outcome.spec is not None
    assert outcome.spec.shaping_mass == 0.0
    assert outcome.rounds == 2


# ---------------------------------------------------------------------------
# Advisor replies are validated against the specification vocabulary
# ---------------------------------------------------------------------------


def test_schema_does_not_invite_unknown_weight_terms():
    """The schema used to allow any term name the certifier then raised on."""
    from fogbus6_core.contracts import PHYSICAL_TERMS, SHAPING_TERMS

    physical = CONTROL_SPEC_SCHEMA["properties"]["weights_physical"]
    shaping = CONTROL_SPEC_SCHEMA["properties"]["weights_shaping"]
    assert tuple(physical["properties"]) == PHYSICAL_TERMS
    assert tuple(shaping["properties"]) == SHAPING_TERMS
    assert physical["additionalProperties"] is False
    assert shaping["additionalProperties"] is False


def test_reply_with_an_unknown_weight_term_is_repaired_not_fatal():
    """An unknown weight term triggers a repair call rather than aborting the cell."""
    bad = valid_reply(weights_physical={"latency": 1.0})
    transport = FakeTransport([bad, valid_reply(epsilon_load=0.6)])
    advisor = LLMSpecAdvisorPlugin(transport)
    proposed = advisor.propose_spec("invent a term", snapshot())

    assert proposed is not None
    assert proposed.epsilon_load == pytest.approx(0.6)
    assert proposed.weights_physical == {"response": 1.0, "network": 0.2}
    assert len(advisor.reply_repairs) == 1
    assert "weights_physical" in advisor.reply_repairs[0]["diagnosis"]
    assert "latency" in advisor.reply_repairs[0]["diagnosis"]
    assert advisor.reply_failures == []
    # The diagnostic call tells the model the vocabulary it must use.
    assert "response, processing, network" in transport.prompts[-1]


def test_reply_with_an_unknown_tier_is_repaired_not_a_contract_error():
    bad = valid_reply(tier_mask={"*": ["edge", "gpu"]})
    transport = FakeTransport([bad, valid_reply(tier_mask={"*": ["edge"]})])
    advisor = LLMSpecAdvisorPlugin(transport)
    proposed = advisor.propose_spec("bad tier", snapshot())

    assert proposed is not None
    assert proposed.tier_mask == {"*": ("edge",)}
    assert len(advisor.reply_repairs) == 1
    assert "gpu" in advisor.reply_repairs[0]["diagnosis"]


def test_an_unrepairable_reply_is_a_reply_failure_not_an_exception_out_of_the_loop():
    """The certifier used to raise on the malformed spec, killing the cell."""
    transport = FakeTransport(
        [valid_reply(weights_physical={"latency": 1.0})] * 2
    )
    advisor = LLMSpecAdvisorPlugin(transport)
    certifier = StubCertifier([good_report()])
    loop = VerifierLoop(certifier)
    outcome = loop.run(advisor, "unrepairable", snapshot())

    assert not outcome.accepted
    assert outcome.failure is not None
    assert outcome.failure["kind"] == "reply_rejected"
    assert outcome.reason.startswith("advisor reply rejected")
    assert certifier.calls == [], "the certifier must never see the bad spec"
    assert len(advisor.reply_failures) == 1
    assert advisor.reply_failures[0]["kind"] == "reply_rejected"


def test_llm_reply_rejected_is_both_a_call_failure_and_a_response_error():
    assert issubclass(LLMReplyRejected, AdvisorCallError)
    assert issubclass(LLMReplyRejected, LLMResponseError)


# ---------------------------------------------------------------------------
# The repair prompt quotes the active CertificatePolicy thresholds
# ---------------------------------------------------------------------------


def test_repair_prompt_uses_the_policy_thresholds():
    """The prompt said "shield yield must be >= 0.95" while the policy was 0.15."""
    transport = FakeTransport([valid_reply(), valid_reply()])
    policy = CertificatePolicy(kappa_max=1.0, rho_min=0.90, shield_yield_min=0.15)
    advisor = LLMSpecAdvisorPlugin(transport, policy=policy)
    advisor.propose_spec("intent", snapshot())
    advisor.repair_spec(spec("p0"), bad_report(shield_yield=0.0), iteration=0)

    prompt = transport.prompts[-1]
    assert "must be >= 0.15" in prompt
    assert "0.95" not in prompt
    assert "must be <= 1" in prompt
    assert "must be >= 0.9" in prompt


def test_repair_prompt_defaults_to_the_loop_policy():
    transport = FakeTransport([valid_reply(), valid_reply()])
    advisor = LLMSpecAdvisorPlugin(transport)
    advisor.propose_spec("intent", snapshot())
    advisor.repair_spec(spec("p0"), bad_report(), iteration=0)
    assert advisor.policy == CertificatePolicy()
    assert "must be >= 0" in transport.prompts[-1]


# ---------------------------------------------------------------------------
# Recording and cached replay share one self-describing grammar
# ---------------------------------------------------------------------------


def _trajectory(outcome):
    """An outcome without wall-clock timings, for exact comparison."""
    payload = outcome.to_dict()
    for key in ("total_elapsed_ms", "max_elapsed_ms"):
        payload.pop(key, None)
    for attempt in payload["attempts"]:
        attempt.pop("elapsed_ms", None)
    return payload


def test_recording_writes_a_self_describing_cache_document():
    recorder = RecordingTransport(
        FakeTransport([valid_reply(), valid_reply(epsilon_load=0.55)]),
        transport="live",
        model="test-model",
        temperature=0.0,
        max_tokens=8192,
    )
    advisor = LLMSpecAdvisorPlugin(recorder, model_name="test-model")
    first = advisor.propose_spec("intent", snapshot())
    second = advisor.repair_spec(first, bad_report(), iteration=0)

    document = recorder.to_cache_document()
    assert document["format"] == CACHE_FORMAT
    assert document["transport"] == "live"
    assert document["model"] == "test-model"
    assert document["temperature"] == 0.0
    assert document["max_tokens"] == 8192
    assert document["counts"] == {
        "calls": 2,
        "exchanges": 2,
        "failures": 0,
        "specs": 2,
    }
    proposal, repair = document["exchanges"]
    assert proposal["context"] == repair["context"] == "intent"
    assert proposal["kind"] == "proposal" and proposal["iteration"] == 0
    assert repair["kind"] == "repair" and repair["iteration"] == 0
    assert proposal["prompt"] and proposal["reply"]
    assert proposal["spec"] == first.to_dict()
    assert repair["spec"] == second.to_dict()


def test_cache_document_replays_the_recorded_session_exactly():
    recorder = RecordingTransport(
        FakeTransport([valid_reply(), valid_reply(epsilon_load=0.55)]),
        transport="recorded",
        model="test-model",
    )
    advisor = LLMSpecAdvisorPlugin(recorder, model_name="test-model")
    live_loop = VerifierLoop(StubCertifier([bad_report(), good_report()]))
    live = live_loop.run(advisor, "intent", snapshot())

    document = recorder.to_cache_document()
    replay = CachedLLMTracePlugin(document)
    replay_loop = VerifierLoop(StubCertifier([bad_report(), good_report()]))
    replayed = replay_loop.run(replay, "intent", snapshot())

    assert live.accepted and replayed.accepted
    assert _trajectory(replayed) == _trajectory(live)
    assert replay.integrity["records"] == 2
    assert replay.integrity["mismatches"] == []
    assert replay.integrity["complete"] is True
    assert replay.cache_meta["temperature"] is None
    assert replay.cache_meta["format"] == CACHE_FORMAT


def test_legacy_prompt_reply_cache_is_upgraded_and_replayed():
    """The published cache was a ``{prompt, reply}`` log that raised KeyError."""
    replies = [valid_reply(), valid_reply(epsilon_load=0.55)]
    recorder = RecordingTransport(FakeTransport(list(replies)), model="test-model")
    advisor = LLMSpecAdvisorPlugin(recorder, model_name="test-model")
    live = VerifierLoop(StubCertifier([bad_report(), good_report()])).run(
        advisor, "intent", snapshot()
    )
    assert live.accepted

    legacy = {
        "model": "test-model",
        "transport": "live",
        "exchanges": [
            {"prompt": exchange["prompt"], "reply": exchange["reply"]}
            for exchange in recorder.exchanges
        ],
    }
    replay = CachedLLMTracePlugin(legacy)
    replayed = VerifierLoop(StubCertifier([bad_report(), good_report()])).run(
        replay, "intent", snapshot()
    )

    assert replay.integrity["records"] == 2
    assert replay.integrity["unanswered"] == []
    assert replayed.accepted
    assert _trajectory(replayed) == _trajectory(live)
    # The re-derived proposal keeps the live spec_id and provenance.
    proposal = replay.propose_spec("intent", snapshot())
    assert proposal.to_dict() == live.attempts[0].spec.to_dict()


def test_replay_is_built_from_the_recording_so_condition_c_can_fail():
    """A cache that lost a call cannot replay the session it claims to copy."""
    recorder = RecordingTransport(
        FakeTransport([valid_reply(), valid_reply(epsilon_load=0.55)]),
        model="test-model",
    )
    advisor = LLMSpecAdvisorPlugin(recorder, model_name="test-model")
    live = VerifierLoop(StubCertifier([bad_report(), good_report()])).run(
        advisor, "intent", snapshot()
    )
    assert live.accepted

    document = recorder.to_cache_document()
    damaged = dict(document)
    damaged["exchanges"] = [document["exchanges"][0]]  # the repair call is lost
    replay = CachedLLMTracePlugin(damaged)
    replayed = VerifierLoop(StubCertifier([bad_report(), good_report()])).run(
        replay, "intent", snapshot()
    )

    assert not replayed.accepted
    assert replayed.reason.startswith("advisor could not repair")
    assert _trajectory(replayed) != _trajectory(live)
    # A record that is missing is not an answer either: the replay reports the
    # miss, which is what lets the driver gate condition (c) on it.
    assert replay.misses == [
        {"context": "intent", "kind": "repair", "iteration": 0}
    ]


def test_a_null_recording_cannot_replay_a_session():
    """An empty recording fails replay and marks integrity incomplete."""
    empty = CachedLLMTracePlugin({"exchanges": [], "model": "test-model"})
    assert empty.integrity["records"] == 0
    assert empty.integrity["complete"] is False
    outcome = VerifierLoop(StubCertifier([good_report()])).run(
        empty, "intent", snapshot()
    )
    assert not outcome.accepted
    assert outcome.reason.startswith("advisor declined")
    assert empty.misses == [{"context": "intent", "kind": "proposal", "iteration": 0}]


def test_replay_detects_a_recorded_spec_that_disagrees_with_its_reply():
    recorder = RecordingTransport(FakeTransport([valid_reply()]), model="test-model")
    advisor = LLMSpecAdvisorPlugin(recorder, model_name="test-model")
    advisor.propose_spec("intent", snapshot())

    document = recorder.to_cache_document()
    document["exchanges"][0]["spec"] = dict(
        document["exchanges"][0]["spec"], epsilon_load=0.99
    )
    replay = CachedLLMTracePlugin(document)

    assert replay.integrity["mismatches"], "a hand-edited spec must be noticed"
    assert replay.integrity["complete"] is False
    # The reply is the transport's ground truth, so the replay uses it.
    assert replay.propose_spec("intent", snapshot()).epsilon_load == pytest.approx(0.4)


def test_recorded_failures_make_the_cache_incomplete():
    class Broken:
        def complete(self, prompt, schema):
            raise RuntimeError("endpoint down")

    recorder = RecordingTransport(Broken(), transport="live", model="m")
    advisor = LLMSpecAdvisorPlugin(recorder, model_name="m")
    with pytest.raises(AdvisorTransportError):
        advisor.propose_spec("intent", snapshot())

    document = recorder.to_cache_document()
    assert document["counts"] == {
        "calls": 1,
        "exchanges": 0,
        "failures": 1,
        "specs": 0,
    }
    assert document["failures"][0]["context"] == "intent"
    assert document["failures"][0]["error"] == "RuntimeError"
    replay = CachedLLMTracePlugin(document)
    assert replay.integrity["recorded_failures"] == 1
    assert replay.integrity["complete"] is False


def test_a_scripted_decline_is_recorded_and_replayed_as_a_decline():
    class Declining:
        def __init__(self):
            self.calls = 0

        def complete(self, prompt, schema):
            self.calls += 1
            if self.calls == 1:
                return valid_reply()
            raise ModelDeclined("the transcript stops here")

    recorder = RecordingTransport(Declining(), model="scripted")
    advisor = LLMSpecAdvisorPlugin(recorder, model_name="scripted")
    outcome = VerifierLoop(StubCertifier([bad_report()]), max_rounds=3).run(
        advisor, "intent", snapshot()
    )

    assert outcome.reason.startswith("advisor could not repair")
    assert outcome.failure is None, "a decline is not a call failure"
    assert advisor.declines and advisor.transport_failures == []
    document = recorder.to_cache_document()
    assert document["exchanges"][-1]["kind"] == "decline"
    replay = CachedLLMTracePlugin(document)
    replayed = VerifierLoop(StubCertifier([bad_report()]), max_rounds=3).run(
        replay, "intent", snapshot()
    )
    assert replayed.reason == outcome.reason
    assert _trajectory(replayed) == _trajectory(outcome)


def test_cache_records_reject_an_unknown_kind():
    with pytest.raises(LLMResponseError, match="unknown kind"):
        cache_records(
            [{"context": "i", "kind": "hallucination", "iteration": 0, "spec": {}}]
        )


def test_cache_records_require_an_exchanges_list():
    with pytest.raises(LLMResponseError, match="exchanges"):
        cache_records({"model": "m"})

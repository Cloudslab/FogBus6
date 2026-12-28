"""Tests for the external comparison arms and the certificate audit.

These are implementation tests, not experiment results: they pin the contract
each arm must satisfy (valid placement, mask binding, determinism where the
method is deterministic), the audit's arithmetic (t distribution, conformal
quantile, zero-noise and high-noise behaviour), and the candidate-set
reconstruction against the certificate's own report.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
FOG = REPO / "experiments" / "fogbus6"
for _path in (FOG, REPO / "experiments", REPO / "fogbus6"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


from external.audit import (  # noqa: E402
    audit_decision,
    conformal_quantile,
    normal_quantile,
    simulate_rules,
    student_t_cdf,
    student_t_quantile,
)
from external.base import (  # noqa: E402
    ArmDecision,
    CandidateSet,
    ExternalArmError,
    build_candidate_set,
    candidate_set_from_report,
    evaluate_placement_ms,
    placements_from_report,
    spec_for_workload,
    task_classes_for,
    validate_placement,
)
from external.heft import CPOPPolicy, HEFTPolicy  # noqa: E402
from external.rtsane import RTSANEPolicy  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    ContinuumProfile,
    build_state,
    get_workload,
    make_snapshot,
)
from fogbus6_core.intelligence.symbolic_advisor import (  # noqa: E402
    SymbolicAutoTunerPlugin,
)
from fogbus6_core.pramana import certify, feasible_hosts  # noqa: E402

SIGMA_MS = 0.7354


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def snapshot():
    return make_snapshot(build_state(ContinuumProfile.emulated()))


@pytest.fixture(scope="module")
def base_spec():
    return SymbolicAutoTunerPlugin().default_spec()


def _spec_for(workload, base_spec):
    return spec_for_workload(base_spec, workload)


def _certify(workload, snapshot, base_spec, family="all", limit=1500):
    spec = _spec_for(workload, base_spec)
    return certify(
        workload.graph,
        snapshot,
        spec,
        task_classes=task_classes_for(workload),
        sigma_ep_ms=SIGMA_MS,
        n_samples=4,
        placement_sample_limit=limit,
        candidate_family=family,
        require_separable=False,
    )


# ---------------------------------------------------------------------------
# candidate set reconstruction
# ---------------------------------------------------------------------------


def test_fused_candidate_set_matches_certificate(snapshot, base_spec):
    workload = get_workload("W1")
    report = _certify(workload, snapshot, base_spec, family="fused")
    rebuilt, space_size, sampled, seed = placements_from_report(
        report, workload.graph
    )
    assert space_size == 6
    assert sampled is False
    assert seed is None
    assert len(rebuilt) == report.samples == 6
    built = build_candidate_set(
        workload.graph,
        snapshot,
        _spec_for(workload, base_spec),
        task_classes=task_classes_for(workload),
        family="fused",
    )
    assert set(map(_freeze, built.placements)) == set(map(_freeze, rebuilt))


def test_all_candidate_set_matches_certificate(snapshot, base_spec):
    workload = get_workload("W1")
    report = _certify(workload, snapshot, base_spec, family="all")
    rebuilt, space_size, sampled, seed = placements_from_report(
        report, workload.graph
    )
    assert (space_size, sampled, seed) == (1296, False, None)
    assert len(rebuilt) == report.samples == 1296
    built = build_candidate_set(
        workload.graph,
        snapshot,
        _spec_for(workload, base_spec),
        task_classes=task_classes_for(workload),
        family="all",
    )
    assert built.space_size == 1296
    assert set(map(_freeze, built.placements)) == set(map(_freeze, rebuilt))


def test_sampled_candidate_set_is_reproducible(snapshot, base_spec):
    workload = get_workload("W3")
    report = _certify(workload, snapshot, base_spec, family="all", limit=50)
    rebuilt, space_size, sampled, seed = placements_from_report(
        report, workload.graph
    )
    assert sampled is True
    assert seed == 0
    assert len(rebuilt) == report.samples == 50
    built = build_candidate_set(
        workload.graph,
        snapshot,
        _spec_for(workload, base_spec),
        task_classes=task_classes_for(workload),
        family="all",
        placement_sample_limit=50,
        rng_seed=0,
    )
    assert built.sampled is True
    assert set(map(_freeze, built.placements)) == set(map(_freeze, rebuilt))


def test_candidate_set_rejects_missing_detail():
    report = SimpleNamespace(detail={}, samples=1)
    with pytest.raises(ExternalArmError):
        placements_from_report(report, get_workload("W1").graph)


# ---------------------------------------------------------------------------
# placement validation
# ---------------------------------------------------------------------------


def test_validate_placement_rejects_mask_violation(snapshot, base_spec):
    workload = get_workload("W3")
    spec = _spec_for(workload, base_spec)
    feasibility = feasible_hosts(
        workload.graph,
        snapshot,
        spec,
        task_classes=task_classes_for(workload),
    )
    placement = {
        task: feasibility.hosts_by_task[task][0]
        for task in workload.graph.task_names
    }
    # ingest_vitals is phi_raw and may not run on cloud; move it there.
    placement["ingest_vitals"] = "cloud0"
    with pytest.raises(ExternalArmError):
        validate_placement(workload.graph, placement, feasibility)


def test_validate_placement_rejects_missing_task(snapshot, base_spec):
    workload = get_workload("W1")
    spec = _spec_for(workload, base_spec)
    feasibility = feasible_hosts(
        workload.graph,
        snapshot,
        spec,
        task_classes=task_classes_for(workload),
    )
    placement = {
        task: feasibility.hosts_by_task[task][0]
        for task in workload.graph.task_names
    }
    placement.pop(next(iter(placement)))
    with pytest.raises(ExternalArmError):
        validate_placement(workload.graph, placement, feasibility)


# ---------------------------------------------------------------------------
# HEFT / CPOP
# ---------------------------------------------------------------------------


def _assert_valid(workload, snapshot, spec, placement):
    feasibility = feasible_hosts(
        workload.graph,
        snapshot,
        spec,
        task_classes=task_classes_for(workload),
    )
    validate_placement(workload.graph, placement, feasibility)


def test_heft_is_valid_deterministic_and_optimal_on_w1(snapshot, base_spec):
    workload = get_workload("W1")
    spec = _spec_for(workload, base_spec)
    candidate_set = build_candidate_set(
        workload.graph,
        snapshot,
        spec,
        task_classes=task_classes_for(workload),
        family="all",
    )
    policy = HEFTPolicy()
    first = policy.place(workload.graph, snapshot, spec,
                         task_classes=task_classes_for(workload))
    second = policy.place(workload.graph, snapshot, spec,
                          task_classes=task_classes_for(workload))
    _assert_valid(workload, snapshot, spec, first.placement)
    assert first.placement == second.placement
    makespan = evaluate_placement_ms(
        workload.graph, first.placement, snapshot.state
    )
    assert makespan == pytest.approx(candidate_set.oracle_ms, abs=1.0e-6)


def test_cpop_is_valid_and_deterministic(snapshot, base_spec):
    workload = get_workload("W2")
    spec = _spec_for(workload, base_spec)
    policy = CPOPPolicy()
    first = policy.place(workload.graph, snapshot, spec,
                         task_classes=task_classes_for(workload))
    second = policy.place(workload.graph, snapshot, spec,
                          task_classes=task_classes_for(workload))
    _assert_valid(workload, snapshot, spec, first.placement)
    assert first.placement == second.placement
    assert math.isfinite(
        evaluate_placement_ms(workload.graph, first.placement, snapshot.state)
    )


# ---------------------------------------------------------------------------
# RT-SANE
# ---------------------------------------------------------------------------


def test_rtsane_private_tasks_stay_on_edge(snapshot, base_spec):
    workload = get_workload("W1")
    spec = _spec_for(workload, base_spec)
    tags = {task: "private" for task in workload.graph.task_names}
    decision = RTSANEPolicy(tags=tags).place(
        workload.graph, snapshot, spec,
        task_classes=task_classes_for(workload),
    )
    _assert_valid(workload, snapshot, spec, decision.placement)
    assert set(decision.placement.values()) <= {"edge0", "edge1"}
    assert decision.security_violations == 0


def test_rtsane_semi_private_excludes_cloud(snapshot, base_spec):
    workload = get_workload("W1")
    spec = _spec_for(workload, base_spec)
    tags = {task: "semi-private" for task in workload.graph.task_names}
    decision = RTSANEPolicy(tags=tags).place(
        workload.graph, snapshot, spec,
        task_classes=task_classes_for(workload),
    )
    assert set(decision.placement.values()) <= {"edge0", "edge1", "fog0", "fog1"}


def test_rtsane_public_task_can_reach_cloud(snapshot, base_spec):
    workload = get_workload("W1")
    spec = _spec_for(workload, base_spec)
    tags = {task: "public" for task in workload.graph.task_names}
    decision = RTSANEPolicy(tags=tags).place(
        workload.graph, snapshot, spec,
        task_classes=task_classes_for(workload),
    )
    assert "cloud0" in set(decision.placement.values()) or "cloud1" in set(
        decision.placement.values()
    )


def test_rtsane_records_mask_trust_conflict(snapshot, base_spec):
    workload = get_workload("W1")
    # The mask permits cloud only; the tags demand edge-only private placement.
    spec = replace(base_spec, tier_mask={"*": ("cloud",)})
    tags = {task: "private" for task in workload.graph.task_names}
    decision = RTSANEPolicy(tags=tags).place(workload.graph, snapshot, spec)
    assert decision.security_violations == len(workload.graph.task_names)
    assert set(decision.placement.values()) == {"cloud0"}


def test_rtsane_deadline_is_met_when_it_can_be(snapshot, base_spec):
    workload = get_workload("W2")
    spec = _spec_for(workload, base_spec)
    deadline = 1.2 * 101.09
    decision = RTSANEPolicy().place(
        workload.graph, snapshot, spec,
        task_classes=task_classes_for(workload),
        deadline_ms=deadline,
    )
    makespan = evaluate_placement_ms(
        workload.graph, decision.placement, snapshot.state
    )
    assert makespan <= deadline
    assert decision.deadline_met_estimate is True


# ---------------------------------------------------------------------------
# GA-DRL
# ---------------------------------------------------------------------------


torch = pytest.importorskip("torch")


def _gadrl():
    from external.gadrl import GADRLConfig, GADRLPolicy

    return GADRLPolicy(
        GADRLConfig(
            hidden=8,
            heads=2,
            layers=1,
            batch_size=4,
            buffer_size=64,
            seed=1,
        )
    )


def test_gadrl_features_and_initial_mask(snapshot, base_spec):
    from external.gadrl import build_features

    workload = get_workload("W1")
    features = build_features(
        workload.graph,
        snapshot,
        _spec_for(workload, base_spec),
        task_classes=task_classes_for(workload),
    )
    assert features.task_x.shape == (4, 8)
    assert features.host_x.shape == (6, 7)
    assert tuple(features.allowed.shape) == (4, 6)
    policy = _gadrl()
    placed, ready, load = policy._initial_state(features)
    valid = policy._valid_mask(features, placed, ready)
    # A four-task chain has exactly one ready task at the start.
    assert int(valid.sum().item()) == 6
    assert int(valid.any(dim=1).sum().item()) == 1


def test_gadrl_places_every_task_validly(snapshot, base_spec):
    workload = get_workload("W2")
    spec = _spec_for(workload, base_spec)
    policy = _gadrl()
    decision = policy.place(
        workload.graph, snapshot, spec,
        task_classes=task_classes_for(workload),
    )
    _assert_valid(workload, snapshot, spec, decision.placement)
    assert set(decision.placement) == set(workload.graph.task_names)
    assert decision.decision_ms >= 0.0


def test_gadrl_training_updates_and_reports(snapshot, base_spec):
    workload = get_workload("W2")
    spec = _spec_for(workload, base_spec)
    policy = _gadrl()
    history = policy.train(
        [(workload.graph, snapshot, spec, task_classes_for(workload))],
        episodes=2,
        seed=3,
    )
    assert len(history) == 2
    assert history[-1]["loss"] == history[-1]["loss"]  # not NaN
    assert policy.episodes_trained == 2
    assert policy.epsilon < 1.0


def test_gadrl_save_and_load_roundtrip(snapshot, base_spec, tmp_path):
    workload = get_workload("W2")
    spec = _spec_for(workload, base_spec)
    policy = _gadrl()
    policy.train(
        [(workload.graph, snapshot, spec, task_classes_for(workload))],
        episodes=2,
        seed=4,
    )
    checkpoint = tmp_path / "gadrl.pt"
    policy.save(str(checkpoint))
    loaded = _gadrl()
    loaded.load(str(checkpoint))
    decision = loaded.place(
        workload.graph, snapshot, spec,
        task_classes=task_classes_for(workload),
    )
    _assert_valid(workload, snapshot, spec, decision.placement)


# ---------------------------------------------------------------------------
# audit arithmetic and decision rules
# ---------------------------------------------------------------------------


def test_student_t_known_values():
    assert student_t_cdf(0.0, 4) == pytest.approx(0.5, abs=1.0e-9)
    assert student_t_cdf(2.776, 4) == pytest.approx(0.975, abs=2.0e-3)
    assert student_t_quantile(0.975, 4) == pytest.approx(2.776, abs=5.0e-2)


def test_normal_and_conformal_quantiles():
    assert normal_quantile(0.975) == pytest.approx(1.959964, abs=1.0e-5)
    assert conformal_quantile(range(1, 11), 0.10) == 10
    assert conformal_quantile(range(1, 11), 0.20) == 9


def _synthetic_set(makespans):
    placements = tuple({"t": f"h{index}"} for index in range(len(makespans)))
    return CandidateSet(
        placements=placements,
        makespans_ms=tuple(float(value) for value in makespans),
        space_size=len(placements),
        sampled=False,
    )


def test_audit_zero_noise_all_rules_commit():
    candidate_set = _synthetic_set([1.0, 2.0, 3.0, 4.0])
    report = SimpleNamespace(detail={"separation": "separable"}, mdd_ms=0.5)
    out = simulate_rules(
        report,
        candidate_set,
        sigma_ms=0.0,
        n_samples=2,
        draws=5,
        seed=0,
    )
    assert out["verdict"] == "separable"
    for rule in ("naive", "significance", "tost", "conformal", "certificate"):
        summary = out["rules"][rule]
        assert summary["commit_rate"] == pytest.approx(1.0), rule
        assert summary["mean_regret_ms"] == pytest.approx(0.0), rule
        assert summary["oracle_hit_rate"] == pytest.approx(1.0), rule
    assert out["rules"]["conformal"]["coverage"] == pytest.approx(1.0)


def test_audit_undetermined_certificate_refuses_naive_commits():
    candidate_set = _synthetic_set([1.0, 1.01, 1.02, 1.03])
    report = SimpleNamespace(detail={"separation": "undetermined"}, mdd_ms=0.5)
    out = simulate_rules(
        report,
        candidate_set,
        sigma_ms=0.5,
        n_samples=4,
        draws=100,
        seed=1,
    )
    assert out["rules"]["certificate"]["commit_rate"] == 0.0
    assert out["rules"]["naive"]["commit_rate"] == 1.0
    # The differences are far below the floor, so a committed choice is not a
    # *material* flip even when it is not the exact optimum.
    assert out["rules"]["naive"]["material_flip_rate"] == 0.0
    assert out["rules"]["naive"]["near_optimal_rate"] == pytest.approx(1.0)


def test_audit_flags_an_in_set_undetermined_commitment(snapshot, base_spec):
    from fogbus6_core.twin import TaskGraph

    workload = get_workload("W1")
    spec = _spec_for(workload, base_spec)
    # Under single-startup Amdahl fusion, W1 fused is definitively sub-floor ("none").
    w1_fused_report = _certify(workload, snapshot, base_spec, family="fused")
    assert w1_fused_report.detail["separation"] == "none"

    # A 0.60 ms/task fused 4-task chain on mu in [1, 8] has multiplicative range
    # 2.10 ms > 1.457 ms and Amdahl (eta=0.5) range 1.05 ms < 1.457 ms, straddling MDD.
    straddle_graph = TaskGraph.chain(["t0", "t1", "t2", "t3"], 0.60, edge_bytes=0.0)
    report = certify(
        straddle_graph,
        snapshot,
        base_spec,
        sigma_ep_ms=SIGMA_MS,
        n_samples=4,
        candidate_family="fused",
        require_separable=False,
    )
    candidate_set = candidate_set_from_report(report, straddle_graph, snapshot)
    decision = HEFTPolicy().place(straddle_graph, snapshot, base_spec)
    row = audit_decision(
        report,
        candidate_set,
        decision,
        graph=straddle_graph,
        snapshot=snapshot,
    )
    assert row["in_certified_set"] is True
    assert row["certificate_verdict"] == "undetermined"
    assert row["committed_on_undetermined"] is True
    assert row["committed_without_separable"] is True


def test_audit_out_of_set_decision_is_flagged_not_scored():
    workload = get_workload("W1")
    candidate_set = _synthetic_set([1.0, 2.0])
    # Build a real placement for the graph, then remove it from the set above.
    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        make_snapshot,
    )

    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    base_spec = SymbolicAutoTunerPlugin().default_spec()
    spec = _spec_for(workload, base_spec)
    feasibility = feasible_hosts(
        workload.graph, snapshot, spec,
        task_classes=task_classes_for(workload),
    )
    placement = {
        task: feasibility.hosts_by_task[task][0]
        for task in workload.graph.task_names
    }
    decision = ArmDecision(arm="test", placement=placement, decision_ms=0.1)
    report = SimpleNamespace(detail={"separation": "undetermined"}, mdd_ms=0.5)
    row = audit_decision(
        report,
        candidate_set,
        decision,
        graph=workload.graph,
        snapshot=snapshot,
    )
    assert row["in_certified_set"] is False
    assert row["regret_ms"] is None
    assert row["committed_on_undetermined"] is False
    assert math.isfinite(row["makespan_ms"])


# ---------------------------------------------------------------------------
# smoke driver
# ---------------------------------------------------------------------------


def test_train_driver_and_checkpoint_evaluation(tmp_path):
    from external.run_smoke import main as smoke_main
    from external.train_gadrl import main as train_main

    checkpoint = tmp_path / "gadrl.pt"
    history = tmp_path / "gadrl-history.json"
    assert (
        train_main(
            [
                "--workloads",
                "W1",
                "--episodes",
                "2",
                "--seed",
                "1",
                "--out",
                str(checkpoint),
                "--report",
                str(history),
            ]
        )
        == 0
    )
    assert checkpoint.exists()
    payload = json.loads(history.read_text())
    assert len(payload["history"]) == 2

    out = tmp_path / "external_smoke.json"
    assert (
        smoke_main(
            [
                "--workloads",
                "W1",
                "--families",
                "fused",
                "--draws",
                "2",
                "--gadrl-checkpoint",
                str(checkpoint),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    envelope = json.loads(out.read_text())
    assert envelope["gadrl_training"]["checkpoint"] == str(checkpoint)
    assert envelope["gadrl_training"]["episodes"] == 2


def test_smoke_driver_writes_an_envelope(tmp_path):
    from external.run_smoke import main as smoke_main

    out = tmp_path / "external_smoke.json"
    code = smoke_main(
        [
            "--workloads",
            "W1",
            "--families",
            "fused",
            "--draws",
            "5",
            "--gadrl-episodes",
            "0",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    payload = json.loads(out.read_text())
    assert payload["experiment"] == "external_smoke"
    assert payload["counts"]["failures"] == 0
    assert payload["counts"]["rows"] > 0
    kinds = {row["kind"] for row in payload["rows"]}
    assert kinds == {"arm", "rule"}
    assert payload["gadrl_training"]["episodes"] == 0


def _freeze(placement):
    return tuple(sorted((str(task), str(host)) for task, host in placement.items()))

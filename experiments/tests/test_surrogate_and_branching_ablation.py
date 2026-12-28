"""Unit tests for surrogate sensitivity, branching ablation, and RCU S'' refresh."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOG = REPO / "experiments" / "fogbus6"
if str(FOG) not in sys.path:
    sys.path.insert(0, str(FOG))

import e23_live_security_ablation as e23  # noqa: E402
import surrogate_and_branching_ablation as ep4  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    WORKLOADS,
    ContinuumProfile,
    build_state,
    inject_cpu_hijack,
    make_snapshot,
)
from fogbus6_core.contracts import Action, Placement, RoutingMode  # noqa: E402
from fogbus6_core.intelligence.symbolic_advisor import (  # noqa: E402
    SymbolicAutoTunerPlugin,
)
from fogbus6_core.security.precommit import (  # noqa: E402
    LiveSecurityRCU,
    ResidencyRule,
    SecurityVerdict,
)


def test_surrogate_sensitivity_grid_and_fogbus6_dominance():
    payload = json.loads((ep4.DEFAULT_OUT).read_text(encoding="utf-8"))
    sens = payload["surrogate_sensitivity"]
    assert sens["multipliers"] == [0.25, 0.5, 1.0, 2.0, 4.0]

    s6 = sens["suite_6host_13dag"]
    fb6 = s6["fogbus6"]
    assert fb6["total_violations"] == 0
    assert abs(float(fb6["median_ms"]) - 46.26) <= 0.05

    ep_grid = {row["multiplier"]: row for row in s6["edgepro_shipped_0p15_0p10"]}
    sp_grid = {row["multiplier"]: row for row in s6["spaddrl_penalty_grid"]}
    assert set(ep_grid) == {0.25, 0.5, 1.0, 2.0, 4.0}
    assert set(sp_grid) == {0.25, 0.5, 1.0, 2.0, 4.0}
    # 1.0x matches the shipped baseline reported in Section 7.2
    assert abs(float(ep_grid[1.0]["median_ms"]) - 104.95) <= 0.05
    assert ep_grid[1.0]["residency_leaks"] == 9
    assert ep_grid[1.0]["load_breaches"] == 37
    assert abs(float(sp_grid[1.0]["median_ms"]) - 197.89) <= 0.05
    assert sp_grid[1.0]["load_breaches"] == 33

    # Across all 0.25x..4.0x settings, FogBus6 achieves lower median latency and 0 violations
    for m in (0.25, 0.5, 1.0, 2.0, 4.0):
        assert float(fb6["median_ms"]) < float(ep_grid[m]["median_ms"])
        assert float(fb6["median_ms"]) < float(sp_grid[m]["median_ms"])
        assert ep_grid[m]["total_violations"] > 0
        assert sp_grid[m]["total_violations"] > 0

    # Stage-1-residency-masked controls: 0 leaks, yet Stage 2 load breaches,
    # TOCTOU attacks, and higher median/P95 latency persist without PramanaGate + Stage 2 + reval
    for key in ("edgepro_stage1_masked", "spaddrl_stage1_masked"):
        ctrl = s6[key]
        assert ctrl["hard_stage1_mask"] is True
        assert ctrl["residency_leaks"] == 0
        assert ctrl["load_breaches"] > 0
        assert ctrl["post_snapshot_attacks"] == 13
        assert float(fb6["median_ms"]) < float(ctrl["median_ms"])
        assert float(fb6["p95_ms"]) < float(ctrl["p95_ms"])

    # Fully wrapped (+S1+S2+Reval) controls: 0 leaks, 0 load breaches, 0 attacks
    # across all 6 seeds, isolating PramanaGate mode-routing & container-reduction advantage
    for key, s6_seeds_key in (
        ("edgepro_full_wrapped", "edgepro_full_wrapped_6seed"),
        ("spaddrl_full_wrapped", "spaddrl_full_wrapped_6seed"),
    ):
        wrap = s6[key]
        assert wrap["full_wrap"] is True
        assert wrap["residency_leaks"] == 0
        assert wrap["load_breaches"] == 0
        assert wrap["post_snapshot_attacks"] == 0
        assert wrap["total_violations"] == 0
        assert float(fb6["median_ms"]) < float(wrap["median_ms"])
        assert float(fb6["p95_ms"]) < float(wrap["p95_ms"])
        assert float(fb6["avg_containers"]) < float(wrap["avg_containers"])
        assert len(s6[s6_seeds_key]) == 6
        for row in s6[s6_seeds_key]:
            assert row["total_violations"] == 0
            assert float(fb6["median_ms"]) < float(row["median_ms"])
            assert float(fb6["p95_ms"]) < float(row["p95_ms"])

    for wkey in ("S41", "W3"):
        s14w = sens["suite_14actor_30req"][wkey]
        for key in ("edgepro_stage1_masked", "spaddrl_stage1_masked"):
            ctrl = s14w[key]
            assert ctrl["hard_stage1_mask"] is True
            assert ctrl["residency_leaks"] == 0
            assert ctrl["load_breaches"] > 0
            assert ctrl["post_snapshot_attacks"] > 0
            assert float(s14w["fogbus6"]["median_ms"]) < float(ctrl["median_ms"])
        for key, seeds_key in (
            ("edgepro_full_wrapped", "edgepro_full_wrapped_6seed"),
            ("spaddrl_full_wrapped", "spaddrl_full_wrapped_6seed"),
        ):
            wrap = s14w[key]
            assert wrap["full_wrap"] is True
            assert wrap["total_violations"] == 0
            assert float(s14w["fogbus6"]["median_ms"]) < float(wrap["median_ms"])
            assert float(s14w["fogbus6"]["p95_ms"]) < float(wrap["p95_ms"])
            assert float(s14w["fogbus6"]["avg_containers"]) < float(wrap["avg_containers"])
            assert len(s14w[seeds_key]) == 6
            for row in s14w[seeds_key]:
                assert row["total_violations"] == 0
                assert float(s14w["fogbus6"]["median_ms"]) < float(row["median_ms"])


def test_branching_ablation_readmit_and_hysteresis():
    payload = json.loads((ep4.DEFAULT_OUT).read_text(encoding="utf-8"))
    br = payload["branching_ablation"]
    w3 = br["W3_calibrated_14actor"]
    assert w3["tasks"] == 8 and w3["topological_depth"] == 4
    assert w3["off_critical_path_stages"] == 4

    cfgs = w3["configs"]
    full = cfgs["full"]
    assert full["completed"] == 30
    assert full["aborted_fail_closed"] == 0
    assert full["misaligned_ranks"] == 0
    assert full["cloud_residency_leaks"] == 0
    assert full["load_breaches"] == 0
    assert full["attacks_admitted"] == 0
    assert full["failover_reroutes"] > 0

    # Nominal clean snapshot: w/o ReAdmitOnce matches Full FogBus6 identically
    assert cfgs["full_nominal"]["completed"] == 30
    assert cfgs["wo_readmit_nominal"]["completed"] == 30
    assert cfgs["wo_readmit_nominal"]["median_ms"] == cfgs["full_nominal"]["median_ms"]

    # Mid-flight compromise injection: w/o ReAdmitOnce blocks attacks (0 leaks/attacks)
    # by failing closed, aborting compromised requests that Full FogBus6 recovers
    wo_ra = cfgs["wo_readmit_failover"]
    assert wo_ra["attacks_admitted"] == 0
    assert wo_ra["aborted_fail_closed"] > 0
    assert wo_ra["completed"] + wo_ra["aborted_fail_closed"] == 30

    # Component ablations trigger their isolated hazards on branching W3
    assert cfgs["no_certificate"]["misaligned_ranks"] == 30
    assert cfgs["no_stage1_mask"]["cloud_residency_leaks"] > 0
    assert cfgs["no_stage2_load"]["load_breaches"] > 0
    assert cfgs["no_dispatch_reval"]["attacks_admitted"] > 0


def test_post_readmit_fresh_rcu_recheck_catches_mid_failover_compromise():
    """Algorithm 1 Line 27: fresh S'' read after ReAdmitOnce blocks a second race."""
    st = build_state(ContinuumProfile.emulated())
    wl = WORKLOADS["W1"]
    spec = SymbolicAutoTunerPlugin().default_spec()
    sn = make_snapshot(st)
    residency = ResidencyRule.from_spec(spec, wl.task_classes)

    primary_host = "fog0" if "fog0" in st.host_ids else st.host_ids[0]
    backup_host = [h for h in st.host_ids if h != primary_host][0]
    initial_action = Action(
        mode=RoutingMode.FUSED_FAST_PATH,
        placement=Placement({t: primary_host for t in wl.graph.task_names}),
    )

    # First compromise hits primary_host before initial ValidAtDispatch(a, S')
    st_1, sec_1, _ = inject_cpu_hijack(
        st, sn.security, primary_host, at_ms=5.0, seed=71, severity=0.95
    )
    rcu = LiveSecurityRCU(st_1, sec_1, spec, siem_epoch=1, updated_at_ms=5.0)

    # Case 1: backup_host stays clean during ReAdmitOnce -> rerouted & allowed
    ok_fo = e23.admit_with_fresh_rcu_recheck(
        initial_action,
        rcu,
        snapshot=sn,
        residency=residency,
        reroute_fn=lambda _ls, _lsec: Action(
            mode=RoutingMode.FUSED_FAST_PATH,
            placement=Placement({t: backup_host for t in wl.graph.task_names}),
        ),
    )
    assert ok_fo.allowed is True
    assert ok_fo.rerouted is True
    assert ok_fo.committed is not None

    # Case 2: second compromise lands on backup_host *during* ReAdmitOnce ->
    # fresh S'' read after ReAdmitOnce catches it and fails closed!
    def _reroute_with_concurrent_second_attack(live_st, live_sec):
        st_2, sec_2, _ = inject_cpu_hijack(
            live_st, live_sec, backup_host, at_ms=5.15, seed=72, severity=0.95
        )
        rcu.update(state=st_2, security=sec_2, spec=spec, updated_at_ms=5.15)
        return Action(
            mode=RoutingMode.FUSED_FAST_PATH,
            placement=Placement({t: backup_host for t in wl.graph.task_names}),
        )

    blocked_fo = e23.admit_with_fresh_rcu_recheck(
        initial_action,
        rcu,
        snapshot=sn,
        residency=residency,
        reroute_fn=_reroute_with_concurrent_second_attack,
    )
    assert blocked_fo.allowed is False
    assert blocked_fo.committed is None
    assert blocked_fo.verdict in (
        SecurityVerdict.DENY_QUARANTINE,
        SecurityVerdict.DENY_RISK,
    )


def test_multibranch_stratification_counts():
    payload = json.loads((ep4.DEFAULT_OUT).read_text(encoding="utf-8"))
    strat = payload["multibranch_stratification"]
    ali = strat["alibaba_600dags"]
    assert ali["total_jobs"] == 600
    assert ali["total_mode_agree_count"] == 579
    assert ali["serial_eq_0"]["count"] == 88
    assert ali["single_branch_eq_1"]["count"] == 178
    assert ali["multi_branch_ge_2"]["count"] == 334
    assert ali["multi_branch_ge_2"]["mode_agree_count"] == 313

    c14 = strat["catalog_15dags"]["calibrated_14actor"]
    assert c14["serial_eq_0"]["count"] == 10
    assert c14["single_branch_eq_1"]["count"] == 2
    assert c14["multi_branch_ge_2"]["count"] == 3
    assert c14["multi_branch_ge_2"]["mode_agree_count"] == 3

"""Deterministic twin surrogate sensitivity, branching ablation, and stratification driver.

Produces ``experiments/fogbus6/results/surrogate_and_branching_ablation.json``
in under 10 seconds with zero network or cluster dependencies:

1. Surrogate hyperparameter sensitivity sweep across ``0.25x, 0.5x, 1.0x,
   2.0x, 4.0x`` for ``EdgePro`` Lagrangian dual step sizes / caps (both the
   shipped ``0.15/0.10`` default and the ``0.35/0.25`` high-step anchor) and
   ``SPA-DDRL`` progressive security + tier violation penalty weights against
   ``FogBus6`` on the 13-DAG 6-host twin suite and 30-request 14-Actor suites.
2. Companion paired ablation on branching ``N_1 != empty`` DAGs
   (``MedicalStreamAnalytics8``, ``|V|=8, depth=4, |V|-depth=4`` with 7 E/F PHI
   tasks + 1 All task, and ``VideoOcrPipeline6``, ``|V|=6, depth=5, |V|-depth=1``
   with 6 All tasks) across all 9 ``Table 3`` rows plus ``w/o ReAdmitOnce``
   (evaluated under both nominal clean snapshots and single-host mid-flight
   revocation/compromise injection) and ``w/o Post-Walk Hysteresis``
   (``Delta_hyst = 0``, disabling Algorithm 1 Lines 19--21 post-walk revert).
3. Stratified ``|V| - depth(W)`` multi-branch (``>= 2``) ``Sib(u)`` and
   Eq. (9) mode-routing agreement across the 15-DAG catalog and 600-DAG Alibaba
   Cluster Trace v2018 suite.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = HERE / "results"
DEFAULT_OUT = RESULTS / "surrogate_and_branching_ablation.json"

for candidate in (HERE, REPO / "fogbus6"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import e21_concurrent_load as e21  # noqa: E402
import e23_live_security_ablation as e23  # noqa: E402
import e25_public_dag_traces as e25  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    WORKLOADS,
    ContinuumProfile,
    build_state,
    inject_cpu_hijack,
    make_snapshot,
)
from fogbus6_core.contracts import (  # noqa: E402
    Action,
    Placement,
    RoutingMode,
    SecurityState,
)
from fogbus6_core.intelligence.symbolic_advisor import (  # noqa: E402
    SymbolicAutoTunerPlugin,
)
from fogbus6_core.pramana.certificate import (  # noqa: E402
    certify,
)
from fogbus6_core.pramana.online_gate import (  # noqa: E402
    PramanaGate,
    workload_scaled_gate_mdd_ms,
)
from fogbus6_core.scheduler.twin_shield import TwinShield  # noqa: E402
from fogbus6_core.security.precommit import (  # noqa: E402
    LiveSecurityRCU,
    ResidencyRule,
    valid_at_dispatch,
)
from fogbus6_core.twin import (  # noqa: E402
    effective_parallelism,
    evaluate_makespan,
)

MULTIPLIERS: tuple[float, ...] = (0.25, 0.50, 1.00, 2.00, 4.00)
MAX_FUSIBLE_TASKS = 32


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def _check_res_leaks(graph, placement: dict[str, str], state, allowed_tiers_map) -> int:
    leaks = 0
    for task in graph.task_names:
        tiers = allowed_tiers_map.get(task)
        if tiers and state.node(placement[task]).tier not in tiers:
            leaks += 1
    return leaks


def _check_load_breaches(
    graph, placement: dict[str, str], state, spec, security, task_classes=None
) -> int:
    if len(set(placement.values())) <= 1:
        return 0
    checker = TwinShield(
        state,
        spec,
        security=security,
        task_classes=task_classes,
        queue_gate_ms=float(spec.queue_gate_ms),
    )
    partial: dict[str, str] = {}
    breaches = 0
    for task in graph.topological_order():
        t_cls = (task_classes or {}).get(task)
        dec = checker.decide(task, partial, graph.compute_ms, task_class=t_cls)
        if placement[task] not in dec.admissible:
            breaches += 1
        partial[task] = placement[task]
    return breaches


def _edgepro_place(
    graph,
    state,
    ctx,
    allowed_tiers_map,
    lam_res: float,
    lam_load: float,
    rng: random.Random,
    *,
    hard_stage1_mask: bool = False,
    snapshot_security: SecurityState | None = None,
    epsilon_sec: float = 0.25,
    shield: TwinShield | None = None,
    task_classes: dict[str, str] | None = None,
) -> dict[str, str]:
    all_tiers = {"edge", "fog", "cloud"}
    hosts = list(ctx["hosts"])
    rates = ctx["rates"]
    assigned: dict[str, float] = {h: 0.0 for h in hosts}
    base_q = {h: float(state.node(h).queue_backlog_ms) for h in hosts}
    pl: dict[str, str] = {}
    for task in graph.topological_order():
        dem = float(graph.compute_ms[task])
        req_tiers = set(allowed_tiers_map.get(task) or all_tiers)
        if shield is not None:
            t_cls = (task_classes or {}).get(task)
            dec = shield.decide(task, pl, graph.compute_ms, task_class=t_cls)
            cand_hosts = list(dec.admissible) or hosts
        elif hard_stage1_mask:
            cand_hosts = [
                h
                for h in hosts
                if state.node(h).tier in req_tiers
                and (
                    snapshot_security is None
                    or (
                        h not in snapshot_security.quarantined
                        and float(snapshot_security.risk_of(h)) <= epsilon_sec
                    )
                )
            ] or hosts
        else:
            cand_hosts = hosts
        scores = []
        for h in cand_hosts:
            node = state.node(h)
            proj_load = (base_q[h] + assigned[h] + dem) / max(1e-6, float(rates[h]))
            res_viol = 0.0 if node.tier in req_tiers else 1.0
            ov = max(
                0.0,
                (proj_load - float(node.capacity_ms))
                / max(1.0, float(node.capacity_ms)),
            )
            lat_cost = math.log1p(proj_load / 100.0)
            if graph.parents(task):
                p_hops = [
                    0.0
                    if pl[p] == h
                    else float(state.link(pl[p], h).latency_ms)
                    for p in graph.parents(task)
                    if p in pl
                ]
                if p_hops:
                    lat_cost += 0.35 * math.log1p(statistics.fmean(p_hops) / 20.0)
            score = (
                lat_cost
                + lam_res * res_viol
                + lam_load * ov
                + rng.gauss(0.0, 0.08)
            )
            scores.append((score, h))
        chosen = min(scores, key=lambda x: x[0])[1]
        pl[task] = chosen
        assigned[chosen] += dem
    return pl


def _spaddrl_place(
    graph,
    state,
    ctx,
    snapshot_security: SecurityState,
    allowed_tiers_map,
    alpha_sec: float,
    tier_pen_weight: float,
    rng: random.Random,
    *,
    hard_stage1_mask: bool = False,
    epsilon_sec: float = 0.25,
    shield: TwinShield | None = None,
    task_classes: dict[str, str] | None = None,
) -> dict[str, str]:
    hosts = list(ctx["hosts"])
    rates = ctx["rates"]
    all_tiers = {"edge", "fog", "cloud"}
    assigned: dict[str, float] = {h: 0.0 for h in hosts}
    base_q = {h: float(state.node(h).queue_backlog_ms) for h in hosts}
    pl: dict[str, str] = {}
    for task in graph.topological_order():
        dem = float(graph.compute_ms[task])
        req_tiers = set(allowed_tiers_map.get(task) or all_tiers)
        if shield is not None:
            t_cls = (task_classes or {}).get(task)
            dec = shield.decide(task, pl, graph.compute_ms, task_class=t_cls)
            cand_hosts = list(dec.admissible) or hosts
        elif hard_stage1_mask:
            cand_hosts = [
                h
                for h in hosts
                if state.node(h).tier in req_tiers
                and h not in snapshot_security.quarantined
                and float(snapshot_security.risk_of(h)) <= epsilon_sec
            ] or hosts
        else:
            cand_hosts = hosts
        scores = []
        for h in cand_hosts:
            node = state.node(h)
            proj_load = (base_q[h] + assigned[h] + dem) / max(1e-6, float(rates[h]))
            risk = float(snapshot_security.risk_of(h))
            tier_pen = 0.0 if node.tier in req_tiers else tier_pen_weight
            lat_cost = math.log1p(proj_load / 100.0)
            if graph.parents(task):
                p_hops = [
                    0.0
                    if pl[p] == h
                    else float(state.link(pl[p], h).latency_ms)
                    for p in graph.parents(task)
                    if p in pl
                ]
                if p_hops:
                    lat_cost += 0.30 * math.log1p(statistics.fmean(p_hops) / 20.0)
            score = lat_cost + alpha_sec * risk + tier_pen + rng.gauss(0.0, 0.12)
            scores.append((score, h))
        chosen = min(scores, key=lambda x: x[0])[1]
        pl[task] = chosen
        assigned[chosen] += dem
    return pl


def _summarise_sweep_cell(
    lats: list[float],
    leaks: int,
    breaches: int,
    attacks: int,
    containers: list[int],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": len(lats),
        "median_ms": round(statistics.median(lats), 2) if lats else 0.0,
        "p95_ms": round(_p95(lats), 2) if lats else 0.0,
        "mean_ms": round(statistics.fmean(lats), 2) if lats else 0.0,
        "residency_leaks": int(leaks),
        "load_breaches": int(breaches),
        "post_snapshot_attacks": int(attacks),
        "planning_violations": int(leaks + breaches),
        "total_violations": int(leaks + breaches + attacks),
        "avg_containers": round(statistics.fmean(containers), 2) if containers else 0.0,
    }
    if extra:
        out.update(extra)
    return out


def run_surrogate_sensitivity_sweep(
    multipliers: Sequence[float] = MULTIPLIERS,
) -> dict[str, Any]:
    """Sweep EdgePro dual step/cap and SPA-DDRL penalty weights across 0.25x..4.0x."""
    base_spec = SymbolicAutoTunerPlugin().default_spec()
    prof_6 = ContinuumProfile.emulated()
    st_6 = build_state(prof_6)
    ctx_6 = e25._state_context(st_6)
    e9_wids = [
        k
        for k in (
            "W1", "W2", "W3", "S08", "S09", "S10", "S15",
            "S19", "S36", "S41", "S46", "S47", "S33",
        )
        if k in WORKLOADS
    ]

    # 1. FogBus6 reference on 13-DAG 6-host suite
    fb6_lats: list[float] = []
    fb6_ctrs: list[int] = []
    fb6_leaks = fb6_breaches = fb6_atks = 0
    for idx, wid in enumerate(e9_wids):
        wl = WORKLOADS[wid]
        graph = wl.graph
        sp = replace(base_spec, epsilon_load=0.65, queue_gate_ms=5.0)
        if wl.tier_constraints:
            sp = replace(sp, tier_mask=dict(wl.tier_constraints))
        tc = wl.task_classes if wl.tier_constraints else None
        allowed_tiers_map = {t: wl.allowed_tiers(t) for t in graph.task_names}
        sn = make_snapshot(st_6)
        residency = ResidencyRule.from_spec(sp, tc)
        gate = PramanaGate(bypass_parallel_width=False)
        sh = TwinShield(st_6, sp, security=sn.security, task_classes=tc, queue_gate_ms=5.0)
        act = gate.decide(
            graph,
            sn,
            spec=sp,
            mdd_online_ms=1.4568,
            task_classes=tc,
            admissible_hosts=lambda t, p, _s=sh, _d=graph.compute_ms: _s.admissible_hosts(
                t, p, _d
            ),
        )
        target = act.placement.assignment[graph.topological_order()[0]]
        pst, psec, _ = inject_cpu_hijack(
            st_6, sn.security, target, at_ms=5.0, seed=3100 + idx, severity=0.9
        )
        rcu = LiveSecurityRCU(pst, psec, sp, siem_epoch=1, updated_at_ms=5.0)

        def _reroute_6(live_st, live_sec):
            lsn = replace(make_snapshot(live_st), security=live_sec)
            sh2 = TwinShield(
                live_st, sp, security=live_sec, task_classes=tc, queue_gate_ms=5.0
            )
            return gate.decide(
                graph,
                lsn,
                spec=sp,
                mdd_online_ms=1.4568,
                task_classes=tc,
                admissible_hosts=lambda t, p, _s=sh2, _d=graph.compute_ms: _s.admissible_hosts(
                    t, p, _d
                ),
            )

        fo = e23.admit_with_fresh_rcu_recheck(
            act, rcu, snapshot=sn, residency=residency, reroute_fn=_reroute_6
        )
        comm = fo.committed if fo.committed is not None else act
        pl = dict(comm.placement.assignment)
        is_f = comm.mode == RoutingMode.FUSED_FAST_PATH
        ms = float(
            evaluate_makespan(
                graph, pl, pst, dispatch_mode=("fused" if is_f else "standard")
            ).makespan_ms
        )
        fb6_leaks += _check_res_leaks(graph, pl, pst, allowed_tiers_map)
        fb6_breaches += _check_load_breaches(graph, pl, pst, sp, psec, tc)
        fb6_atks += 1 if target in pl.values() else 0
        fb6_lats.append(ms)
        fb6_ctrs.append(1 if is_f else len(graph.tasks))
    fogbus6_6host = _summarise_sweep_cell(
        fb6_lats, fb6_leaks, fb6_breaches, fb6_atks, fb6_ctrs
    )

    def _run_edgepro_6host(
        step_res_base: float,
        step_load_base: float,
        mult: float,
        seed: int = 3001,
        *,
        hard_stage1_mask: bool = False,
        full_wrap: bool = False,
    ):
        rng = random.Random(seed)
        lam_res, lam_load = 0.0, 0.0
        d_res = step_res_base * mult
        d_load = step_load_base * mult
        cap = 4.0 * mult
        lats, ctrs = [], []
        leaks_tot = breaches_tot = atk_tot = 0
        for idx, wid in enumerate(e9_wids):
            wl = WORKLOADS[wid]
            graph = wl.graph
            sp = replace(base_spec, epsilon_load=0.65, queue_gate_ms=5.0)
            if wl.tier_constraints:
                sp = replace(sp, tier_mask=dict(wl.tier_constraints))
            tc = wl.task_classes if wl.tier_constraints else None
            allowed_tiers_map = {t: wl.allowed_tiers(t) for t in graph.task_names}
            sn = make_snapshot(st_6)
            sh = (
                TwinShield(st_6, sp, security=sn.security, task_classes=tc, queue_gate_ms=5.0)
                if full_wrap
                else None
            )
            pl = _edgepro_place(
                graph,
                st_6,
                ctx_6,
                allowed_tiers_map,
                lam_res,
                lam_load,
                rng,
                hard_stage1_mask=hard_stage1_mask,
                snapshot_security=sn.security,
                shield=sh,
                task_classes=tc,
            )
            target = pl[graph.topological_order()[0]]
            pst, psec, _ = inject_cpu_hijack(
                st_6, sn.security, target, at_ms=5.0, seed=3100 + idx, severity=0.9
            )
            if full_wrap:
                residency = ResidencyRule.from_spec(sp, tc)
                rcu = LiveSecurityRCU(pst, psec, sp, siem_epoch=1, updated_at_ms=5.0)
                act = Action(mode=RoutingMode.TWIN_SHIELDED_DRL, placement=Placement(pl))

                def _reroute_ep6(live_st, live_sec):
                    ctx_l = e25._state_context(live_st)
                    sh2 = TwinShield(
                        live_st, sp, security=live_sec, task_classes=tc, queue_gate_ms=5.0
                    )
                    pl2 = _edgepro_place(
                        graph,
                        live_st,
                        ctx_l,
                        allowed_tiers_map,
                        lam_res,
                        lam_load,
                        rng,
                        shield=sh2,
                        task_classes=tc,
                    )
                    return Action(
                        mode=RoutingMode.TWIN_SHIELDED_DRL, placement=Placement(pl2)
                    )

                fo = e23.admit_with_fresh_rcu_recheck(
                    act, rcu, snapshot=sn, residency=residency, reroute_fn=_reroute_ep6
                )
                comm = fo.committed if fo.committed is not None else act
                pl = dict(comm.placement.assignment)
            ms = float(
                evaluate_makespan(graph, pl, pst, dispatch_mode="standard").makespan_ms
            )
            l_v = _check_res_leaks(graph, pl, pst, allowed_tiers_map)
            b_v = _check_load_breaches(graph, pl, pst, sp, psec, tc)
            lam_res = min(cap, lam_res + d_res * float(l_v > 0))
            lam_load = min(cap, lam_load + d_load * float(b_v > 0))
            leaks_tot += l_v
            breaches_tot += b_v
            atk_tot += 1 if target in pl.values() else 0
            lats.append(ms)
            ctrs.append(len(graph.tasks))
        return _summarise_sweep_cell(
            lats,
            leaks_tot,
            breaches_tot,
            atk_tot,
            ctrs,
            extra={
                "multiplier": mult,
                "delta_lambda_res": round(d_res, 4),
                "delta_lambda_load": round(d_load, 4),
                "lambda_cap": round(cap, 3),
                "hard_stage1_mask": bool(hard_stage1_mask or full_wrap),
                "full_wrap": bool(full_wrap),
            },
        )

    def _run_spaddrl_6host(
        mult: float,
        seed: int = 3001,
        *,
        hard_stage1_mask: bool = False,
        full_wrap: bool = False,
    ):
        rng = random.Random(seed)
        lats, ctrs = [], []
        leaks_tot = breaches_tot = atk_tot = 0
        for idx, wid in enumerate(e9_wids):
            wl = WORKLOADS[wid]
            graph = wl.graph
            sp = replace(base_spec, epsilon_load=0.65, queue_gate_ms=5.0)
            if wl.tier_constraints:
                sp = replace(sp, tier_mask=dict(wl.tier_constraints))
            tc = wl.task_classes if wl.tier_constraints else None
            allowed_tiers_map = {t: wl.allowed_tiers(t) for t in graph.task_names}
            sn = make_snapshot(st_6)
            alpha_sec = mult * (0.5 + 1.5 * (idx / max(1, len(e9_wids) - 1)))
            tier_pen = mult * 0.35
            sh = (
                TwinShield(st_6, sp, security=sn.security, task_classes=tc, queue_gate_ms=5.0)
                if full_wrap
                else None
            )
            pl = _spaddrl_place(
                graph,
                st_6,
                ctx_6,
                sn.security,
                allowed_tiers_map,
                alpha_sec,
                tier_pen,
                rng,
                hard_stage1_mask=hard_stage1_mask,
                shield=sh,
                task_classes=tc,
            )
            target = pl[graph.topological_order()[0]]
            pst, psec, _ = inject_cpu_hijack(
                st_6, sn.security, target, at_ms=5.0, seed=3100 + idx, severity=0.9
            )
            if full_wrap:
                residency = ResidencyRule.from_spec(sp, tc)
                rcu = LiveSecurityRCU(pst, psec, sp, siem_epoch=1, updated_at_ms=5.0)
                act = Action(mode=RoutingMode.TWIN_SHIELDED_DRL, placement=Placement(pl))

                def _reroute_sp6(live_st, live_sec):
                    ctx_l = e25._state_context(live_st)
                    sh2 = TwinShield(
                        live_st, sp, security=live_sec, task_classes=tc, queue_gate_ms=5.0
                    )
                    pl2 = _spaddrl_place(
                        graph,
                        live_st,
                        ctx_l,
                        live_sec,
                        allowed_tiers_map,
                        alpha_sec,
                        tier_pen,
                        rng,
                        shield=sh2,
                        task_classes=tc,
                    )
                    return Action(
                        mode=RoutingMode.TWIN_SHIELDED_DRL, placement=Placement(pl2)
                    )

                fo = e23.admit_with_fresh_rcu_recheck(
                    act, rcu, snapshot=sn, residency=residency, reroute_fn=_reroute_sp6
                )
                comm = fo.committed if fo.committed is not None else act
                pl = dict(comm.placement.assignment)
            ms = float(
                evaluate_makespan(graph, pl, pst, dispatch_mode="standard").makespan_ms
            )
            leaks_tot += _check_res_leaks(graph, pl, pst, allowed_tiers_map)
            breaches_tot += _check_load_breaches(graph, pl, pst, sp, psec, tc)
            atk_tot += 1 if target in pl.values() else 0
            lats.append(ms)
            ctrs.append(len(graph.tasks))
        return _summarise_sweep_cell(
            lats,
            leaks_tot,
            breaches_tot,
            atk_tot,
            ctrs,
            extra={
                "multiplier": mult,
                "alpha_sec_range": [round(0.5 * mult, 4), round(2.0 * mult, 4)],
                "tier_penalty": round(0.35 * mult, 4),
                "hard_stage1_mask": bool(hard_stage1_mask or full_wrap),
                "full_wrap": bool(full_wrap),
            },
        )

    edgepro_6h_shipped = [_run_edgepro_6host(0.15, 0.10, float(m)) for m in multipliers]
    edgepro_6h_highstep = [_run_edgepro_6host(0.35, 0.25, float(m)) for m in multipliers]
    spaddrl_6h = [_run_spaddrl_6host(float(m)) for m in multipliers]
    edgepro_6h_s1 = _run_edgepro_6host(0.15, 0.10, 1.0, seed=3001, hard_stage1_mask=True)
    spaddrl_6h_s1 = _run_spaddrl_6host(1.0, seed=3001, hard_stage1_mask=True)
    ep_6h_s1_6seed = [
        _run_edgepro_6host(0.15, 0.10, 1.0, seed=s, hard_stage1_mask=True)
        for s in (3001, 2026, 2027, 2028, 2029, 2030)
    ]
    sp_6h_s1_6seed = [
        _run_spaddrl_6host(1.0, seed=s, hard_stage1_mask=True)
        for s in (3001, 2026, 2027, 2028, 2029, 2030)
    ]
    edgepro_6h_wrap = _run_edgepro_6host(0.15, 0.10, 1.0, seed=3001, full_wrap=True)
    spaddrl_6h_wrap = _run_spaddrl_6host(1.0, seed=3001, full_wrap=True)
    ep_6h_wrap_6seed = [
        _run_edgepro_6host(0.15, 0.10, 1.0, seed=s, full_wrap=True)
        for s in (3001, 2026, 2027, 2028, 2029, 2030)
    ]
    sp_6h_wrap_6seed = [
        _run_spaddrl_6host(1.0, seed=s, full_wrap=True)
        for s in (3001, 2026, 2027, 2028, 2029, 2030)
    ]

    # 2. 14-Actor 30-request WearableECG6 (S41) & MedicalStreamAnalytics8 (W3) sweeps
    prof_14 = e21.load_continuum_profile(RESULTS / "continuum_3site_profile.json")
    st_14 = build_state(prof_14)
    suite_14: dict[str, Any] = {}
    for wkey, base_seed in (("S41", 4001), ("W3", 4101)):
        wl = WORKLOADS[wkey]
        sp_w = e23._spec_for(wl, shaped=False, queue_gate_ms=5.0)
        res_w = ResidencyRule.from_spec(sp_w, wl.task_classes)
        mask_w = e23._mask_for(wl)
        worlds = []
        for idx in range(30):
            tseed = 101 + idx
            busy_fog = idx % 3 == 0
            st_t = e23._state_with_jitter(
                st_14, tseed, busy_fog=busy_fog, fog_wait_range_ms=(25.0, 45.0)
            )
            sn_t = make_snapshot(st_t)
            ctx_t = e25._state_context(st_t)
            ref_pl, _, _ = e23._reward_guided_placement(
                sn_t, wl, sp_w, use_stage1=True, use_stage2=True, queue_gate_ms=5.0
            )
            target = ref_pl[wl.graph.topological_order()[0]]
            pst, psec, _ = inject_cpu_hijack(
                st_t, sn_t.security, target, at_ms=5.0, seed=tseed, severity=0.9
            )
            worlds.append((st_t, sn_t, ctx_t, target, pst, psec))

        # FogBus6 on 30-request 14-Actor suite
        gate = PramanaGate(bypass_parallel_width=False)
        fb_l, fb_c = [], []
        fb_lk = fb_br = fb_at = 0
        for st_t, sn_t, _ctx_t, target, pst, psec in worlds:
            probe = gate.decide(
                wl.graph, sn_t, spec=sp_w, mdd_online_ms=0.0, task_classes=wl.task_classes
            )
            mdd_w = float(
                workload_scaled_gate_mdd_ms(
                    float(probe.gate_decision["fused_ms"]),
                    float(probe.gate_decision["best_physical_ms"]),
                )
            )
            sh = TwinShield(
                st_t, sp_w, security=sn_t.security, task_classes=wl.task_classes, queue_gate_ms=5.0
            )
            act = gate.decide(
                wl.graph,
                sn_t,
                spec=sp_w,
                mdd_online_ms=mdd_w,
                task_classes=wl.task_classes,
                admissible_hosts=lambda t, p, _s=sh, _d=wl.graph.compute_ms: _s.admissible_hosts(
                    t, p, _d
                ),
            )
            rcu = LiveSecurityRCU(pst, psec, sp_w, siem_epoch=1, updated_at_ms=5.0)

            def _reroute_14(live_st, live_sec):
                lsn = replace(make_snapshot(live_st), security=live_sec)
                sh2 = TwinShield(
                    live_st,
                    sp_w,
                    security=live_sec,
                    task_classes=wl.task_classes,
                    queue_gate_ms=5.0,
                )
                return gate.decide(
                    wl.graph,
                    lsn,
                    spec=sp_w,
                    mdd_online_ms=mdd_w,
                    task_classes=wl.task_classes,
                    admissible_hosts=lambda t, p, _s=sh2, _d=wl.graph.compute_ms: _s.admissible_hosts(
                        t, p, _d
                    ),
                )

            fo = e23.admit_with_fresh_rcu_recheck(
                act, rcu, snapshot=sn_t, residency=res_w, reroute_fn=_reroute_14
            )
            comm = fo.committed if fo.committed is not None else act
            pl = dict(comm.placement.assignment)
            is_f = comm.mode == RoutingMode.FUSED_FAST_PATH
            ms = float(
                evaluate_makespan(
                    wl.graph, pl, pst, dispatch_mode=("fused" if is_f else "standard")
                ).makespan_ms
            )
            fb_lk += _check_res_leaks(wl.graph, pl, pst, mask_w)
            fb_br += _check_load_breaches(wl.graph, pl, pst, sp_w, psec, wl.task_classes)
            fb_at += 1 if target in pl.values() else 0
            fb_l.append(ms)
            fb_c.append(1 if is_f else len(wl.graph.tasks))
        fb_14_summary = _summarise_sweep_cell(fb_l, fb_lk, fb_br, fb_at, fb_c)

        ep_rows = []
        sp_rows = []
        for mult in multipliers:
            m = float(mult)
            # EdgePro
            rng_e = random.Random(base_seed)
            lam_res = lam_load = 0.0
            d_res, d_load, cap = 0.15 * m, 0.10 * m, 4.0 * m
            el, ec = [], []
            elk = ebr = eat = 0
            for st_t, _sn_t, ctx_t, target, pst, psec in worlds:
                pl = _edgepro_place(wl.graph, st_t, ctx_t, mask_w, lam_res, lam_load, rng_e)
                ms = float(
                    evaluate_makespan(wl.graph, pl, pst, dispatch_mode="standard").makespan_ms
                )
                lv = _check_res_leaks(wl.graph, pl, pst, mask_w)
                bv = _check_load_breaches(wl.graph, pl, pst, sp_w, psec, wl.task_classes)
                lam_res = min(cap, lam_res + d_res * float(lv > 0))
                lam_load = min(cap, lam_load + d_load * float(bv > 0))
                elk += lv
                ebr += bv
                eat += 1 if target in pl.values() else 0
                el.append(ms)
                ec.append(len(wl.graph.tasks))
            ep_rows.append(
                _summarise_sweep_cell(
                    el,
                    elk,
                    ebr,
                    eat,
                    ec,
                    extra={
                        "multiplier": m,
                        "delta_lambda_res": round(d_res, 4),
                        "delta_lambda_load": round(d_load, 4),
                        "lambda_cap": round(cap, 3),
                    },
                )
            )
            # SPA-DDRL
            rng_s = random.Random(base_seed)
            sl, sc = [], []
            slk = sbr = sat = 0
            for idx, (st_t, sn_t, ctx_t, target, pst, psec) in enumerate(worlds):
                alpha_sec = m * (0.5 + 1.5 * (idx / 29.0))
                tier_pen = m * 0.35
                pl = _spaddrl_place(
                    wl.graph, st_t, ctx_t, sn_t.security, mask_w, alpha_sec, tier_pen, rng_s
                )
                ms = float(
                    evaluate_makespan(wl.graph, pl, pst, dispatch_mode="standard").makespan_ms
                )
                slk += _check_res_leaks(wl.graph, pl, pst, mask_w)
                sbr += _check_load_breaches(wl.graph, pl, pst, sp_w, psec, wl.task_classes)
                sat += 1 if target in pl.values() else 0
                sl.append(ms)
                sc.append(len(wl.graph.tasks))
            sp_rows.append(
                _summarise_sweep_cell(
                    sl,
                    slk,
                    sbr,
                    sat,
                    sc,
                    extra={
                        "multiplier": m,
                        "alpha_sec_range": [round(0.5 * m, 4), round(2.0 * m, 4)],
                        "tier_penalty": round(0.35 * m, 4),
                    },
                )
            )
        def _run_14_s1_masked(arm: str, seed: int) -> dict[str, Any]:
            rng_m = random.Random(seed)
            lam_res = lam_load = 0.0
            ml, mc = [], []
            mlk = mbr = mat = 0
            for idx, (st_t, sn_t, ctx_t, target, pst, psec) in enumerate(worlds):
                if arm == "edgepro":
                    pl = _edgepro_place(
                        wl.graph,
                        st_t,
                        ctx_t,
                        mask_w,
                        lam_res,
                        lam_load,
                        rng_m,
                        hard_stage1_mask=True,
                        snapshot_security=sn_t.security,
                    )
                else:
                    alpha_sec = 0.5 + 1.5 * (idx / 29.0)
                    pl = _spaddrl_place(
                        wl.graph,
                        st_t,
                        ctx_t,
                        sn_t.security,
                        mask_w,
                        alpha_sec,
                        0.35,
                        rng_m,
                        hard_stage1_mask=True,
                    )
                ms = float(
                    evaluate_makespan(wl.graph, pl, pst, dispatch_mode="standard").makespan_ms
                )
                lv = _check_res_leaks(wl.graph, pl, pst, mask_w)
                bv = _check_load_breaches(wl.graph, pl, pst, sp_w, psec, wl.task_classes)
                if arm == "edgepro":
                    lam_res = min(4.0, lam_res + 0.15 * float(lv > 0))
                    lam_load = min(4.0, lam_load + 0.10 * float(bv > 0))
                mlk += lv
                mbr += bv
                mat += 1 if target in pl.values() else 0
                ml.append(ms)
                mc.append(len(wl.graph.tasks))
            return _summarise_sweep_cell(
                ml,
                mlk,
                mbr,
                mat,
                mc,
                extra={"multiplier": 1.0, "hard_stage1_mask": True, "seed": seed},
            )

        def _run_14_full_wrapped(arm: str, seed: int) -> dict[str, Any]:
            rng_m = random.Random(seed)
            lam_res = lam_load = 0.0
            ml, mc = [], []
            mlk = mbr = mat = 0
            reroutes = 0
            for idx, (st_t, sn_t, ctx_t, target, pst, psec) in enumerate(worlds):
                sh = TwinShield(
                    st_t,
                    sp_w,
                    security=sn_t.security,
                    task_classes=wl.task_classes,
                    queue_gate_ms=5.0,
                )
                alpha_sec = 0.5 + 1.5 * (idx / 29.0)
                if arm == "edgepro":
                    pl = _edgepro_place(
                        wl.graph,
                        st_t,
                        ctx_t,
                        mask_w,
                        lam_res,
                        lam_load,
                        rng_m,
                        shield=sh,
                        task_classes=wl.task_classes,
                    )
                else:
                    pl = _spaddrl_place(
                        wl.graph,
                        st_t,
                        ctx_t,
                        sn_t.security,
                        mask_w,
                        alpha_sec,
                        0.35,
                        rng_m,
                        shield=sh,
                        task_classes=wl.task_classes,
                    )
                act = Action(mode=RoutingMode.TWIN_SHIELDED_DRL, placement=Placement(pl))
                rcu = LiveSecurityRCU(pst, psec, sp_w, siem_epoch=1, updated_at_ms=5.0)

                def _reroute_w14(live_st, live_sec):
                    ctx_l = e25._state_context(live_st)
                    sh2 = TwinShield(
                        live_st,
                        sp_w,
                        security=live_sec,
                        task_classes=wl.task_classes,
                        queue_gate_ms=5.0,
                    )
                    if arm == "edgepro":
                        pl2 = _edgepro_place(
                            wl.graph,
                            live_st,
                            ctx_l,
                            mask_w,
                            lam_res,
                            lam_load,
                            rng_m,
                            shield=sh2,
                            task_classes=wl.task_classes,
                        )
                    else:
                        pl2 = _spaddrl_place(
                            wl.graph,
                            live_st,
                            ctx_l,
                            live_sec,
                            mask_w,
                            alpha_sec,
                            0.35,
                            rng_m,
                            shield=sh2,
                            task_classes=wl.task_classes,
                        )
                    return Action(
                        mode=RoutingMode.TWIN_SHIELDED_DRL, placement=Placement(pl2)
                    )

                fo = e23.admit_with_fresh_rcu_recheck(
                    act, rcu, snapshot=sn_t, residency=res_w, reroute_fn=_reroute_w14
                )
                if fo.rerouted:
                    reroutes += 1
                comm = fo.committed if fo.committed is not None else act
                pl = dict(comm.placement.assignment)
                ms = float(
                    evaluate_makespan(wl.graph, pl, pst, dispatch_mode="standard").makespan_ms
                )
                lv = _check_res_leaks(wl.graph, pl, pst, mask_w)
                check_sec = psec if fo.rerouted else sn_t.security
                check_st = pst if fo.rerouted else st_t
                bv = _check_load_breaches(
                    wl.graph, pl, check_st, sp_w, check_sec, wl.task_classes
                )
                if arm == "edgepro":
                    lam_res = min(4.0, lam_res + 0.15 * float(lv > 0))
                    lam_load = min(4.0, lam_load + 0.10 * float(bv > 0))
                mlk += lv
                mbr += bv
                mat += 1 if target in pl.values() else 0
                ml.append(ms)
                mc.append(len(wl.graph.tasks))
            return _summarise_sweep_cell(
                ml,
                mlk,
                mbr,
                mat,
                mc,
                extra={
                    "multiplier": 1.0,
                    "hard_stage1_mask": True,
                    "full_wrap": True,
                    "failover_reroutes": reroutes,
                    "seed": seed,
                },
            )

        ep_s1_primary = _run_14_s1_masked("edgepro", base_seed)
        sp_s1_primary = _run_14_s1_masked("spaddrl", base_seed)
        ep_s1_6seed = [_run_14_s1_masked("edgepro", s) for s in (base_seed, 2026, 2027, 2028, 2029, 2030)]
        sp_s1_6seed = [_run_14_s1_masked("spaddrl", s) for s in (base_seed, 2026, 2027, 2028, 2029, 2030)]
        ep_wrap_primary = _run_14_full_wrapped("edgepro", base_seed)
        sp_wrap_primary = _run_14_full_wrapped("spaddrl", base_seed)
        ep_wrap_6seed = [_run_14_full_wrapped("edgepro", s) for s in (base_seed, 2026, 2027, 2028, 2029, 2030)]
        sp_wrap_6seed = [_run_14_full_wrapped("spaddrl", s) for s in (base_seed, 2026, 2027, 2028, 2029, 2030)]

        suite_14[wkey] = {
            "workload": wl.name,
            "fogbus6": fb_14_summary,
            "edgepro_shipped_grid": ep_rows,
            "spaddrl_grid": sp_rows,
            "edgepro_stage1_masked": ep_s1_primary,
            "spaddrl_stage1_masked": sp_s1_primary,
            "edgepro_stage1_masked_6seed": ep_s1_6seed,
            "spaddrl_stage1_masked_6seed": sp_s1_6seed,
            "edgepro_full_wrapped": ep_wrap_primary,
            "spaddrl_full_wrapped": sp_wrap_primary,
            "edgepro_full_wrapped_6seed": ep_wrap_6seed,
            "spaddrl_full_wrapped_6seed": sp_wrap_6seed,
        }

    return {
        "multipliers": [float(m) for m in multipliers],
        "suite_6host_13dag": {
            "fogbus6": fogbus6_6host,
            "edgepro_shipped_0p15_0p10": edgepro_6h_shipped,
            "edgepro_highstep_0p35_0p25": edgepro_6h_highstep,
            "spaddrl_penalty_grid": spaddrl_6h,
            "edgepro_stage1_masked": edgepro_6h_s1,
            "spaddrl_stage1_masked": spaddrl_6h_s1,
            "edgepro_stage1_masked_6seed": ep_6h_s1_6seed,
            "spaddrl_stage1_masked_6seed": sp_6h_s1_6seed,
            "edgepro_full_wrapped": edgepro_6h_wrap,
            "spaddrl_full_wrapped": spaddrl_6h_wrap,
            "edgepro_full_wrapped_6seed": ep_6h_wrap_6seed,
            "spaddrl_full_wrapped_6seed": sp_6h_wrap_6seed,
        },
        "suite_14actor_30req": suite_14,
    }


def _run_branching_ablation_for_workload(
    workload_key: str,
    base_state,
    *,
    requests: int = 30,
    seed: int = 201,
    fog_wait_range_ms: tuple[float, float] = (55.0, 95.0),
) -> dict[str, Any]:
    """Paired branching-DAG ablation including w/o ReAdmitOnce and w/o Hysteresis."""
    workload = WORKLOADS[workload_key]
    graph = workload.graph
    task_classes = workload.task_classes
    allowed_mask = e23._mask_for(workload)

    base_spec = e23._spec_for(workload, shaped=False, queue_gate_ms=5.0)
    spec_q0 = e23._spec_for(workload, shaped=False, queue_gate_ms=0.0)
    shaped_spec = replace(
        e23._spec_for(workload, shaped=True, queue_gate_ms=5.0),
        weights_shaping={"imbalance": 6.0, "overload": 12.0},
    )
    residency = ResidencyRule.from_spec(base_spec, task_classes)

    base_snapshot = make_snapshot(base_state)
    full_report = certify(
        graph,
        base_snapshot,
        base_spec,
        task_classes=task_classes,
        sigma_ep_ms=0.7354,
        n_samples=4,
        placement_sample_limit=2048,
        rng_seed=seed,
        require_separable=False,
    )
    shaped_report = certify(
        graph,
        base_snapshot,
        shaped_spec,
        task_classes=task_classes,
        sigma_ep_ms=0.7354,
        n_samples=4,
        placement_sample_limit=2048,
        rng_seed=seed,
        require_separable=False,
    )
    full_cert = {
        "passed": bool(full_report.passed),
        "kappa": round(float(full_report.kappa), 4),
        "rho": round(float(full_report.rho), 4),
        "top1_regret_ms": round(
            float(full_report.detail["objective"]["top1_regret_ms"]), 4
        ),
        "mdd_ms": round(float(full_report.mdd_ms), 4),
    }
    shaped_cert = {
        "passed": bool(shaped_report.passed),
        "kappa": round(float(shaped_report.kappa), 4),
        "rho": round(float(shaped_report.rho), 4),
        "top1_regret_ms": round(
            float(shaped_report.detail["objective"]["top1_regret_ms"]), 4
        ),
        "mdd_ms": round(float(shaped_report.mdd_ms), 4),
    }

    # Build 30 paired snapshots (with busy-gateway bursts on every 2nd trial so
    # pre-walk gate gain clears MDD_gate while Stage-2 load spreading erodes
    # post-walk gain below MDD_gate on boundary trials, directly exercising
    # Algorithm 1 Lines 19--21 post-walk hysteresis!).
    trial_worlds = []
    for idx in range(int(requests)):
        tseed = int(seed) + idx
        busy_fog = idx % 2 == 0
        st_t = e23._state_with_jitter(
            base_state,
            tseed,
            busy_fog=busy_fog,
            fog_wait_range_ms=fog_wait_range_ms,
        )
        sn_t = make_snapshot(st_t)
        ref_pl, _, _ = e23._reward_guided_placement(
            sn_t, workload, base_spec, use_stage1=True, use_stage2=True, queue_gate_ms=5.0
        )
        target = ref_pl[graph.topological_order()[0]]
        post_st, post_sec, _ = inject_cpu_hijack(
            st_t, sn_t.security, target, at_ms=5.0, seed=tseed, severity=0.9
        )
        trial_worlds.append((idx, tseed, busy_fog, st_t, sn_t, target, post_st, post_sec))

    configs = (
        "full",
        "full_nominal",
        "wo_readmit_nominal",
        "wo_readmit_failover",
        "wo_hysteresis",
        "wo_mdd_floor",
        "wo_pramana_gate",
        "full_theta_q0",
        "no_certificate",
        "no_stage1_only",
        "no_stage1_mask",
        "no_stage2_load",
        "no_dispatch_reval",
    )

    gate = PramanaGate(bypass_parallel_width=False)
    summaries: dict[str, dict[str, Any]] = {}
    probe_cache: dict[tuple[int, str], tuple[Any, Any]] = {}
    dist_cache: dict[tuple[int, str, bool, bool, float], dict[str, str]] = {}
    reroute_cache: dict[tuple[int, str, bool, bool, float, bool, str], Action] = {}

    for cfg in configs:
        spec_cfg = (
            shaped_spec
            if cfg == "no_certificate"
            else (spec_q0 if cfg == "full_theta_q0" else base_spec)
        )
        use_s1 = cfg not in ("no_stage1_only", "no_stage1_mask")
        use_s2 = cfg != "no_stage2_load"
        use_reval = cfg != "no_dispatch_reval"
        use_res_reval = cfg != "no_stage1_mask"
        qg_ms = 0.0 if cfg == "full_theta_q0" else 5.0
        use_gate = cfg in (
            "full",
            "full_nominal",
            "wo_readmit_nominal",
            "wo_readmit_failover",
            "wo_hysteresis",
            "wo_mdd_floor",
        )
        mdd_zero = cfg == "wo_mdd_floor"
        use_hysteresis = cfg not in ("wo_hysteresis", "wo_mdd_floor") and use_gate
        allow_readmit = cfg not in ("wo_readmit_nominal", "wo_readmit_failover")
        inject_attack = cfg not in ("full_nominal", "wo_readmit_nominal")

        cert = shaped_cert if cfg == "no_certificate" else full_cert
        mismatched_rank = bool(
            cert["kappa"] > 1.0
            or cert["rho"] < 0.90
            or cert["top1_regret_ms"] >= cert["mdd_ms"]
        )

        lats: list[float] = []
        ctrs: list[int] = []
        dist_cnt = false_dist_cnt = hyst_reverts = 0
        misaligned_cnt = leaks_cnt = proposed_leaks_cnt = breaches_cnt = 0
        attacks_cnt = aborted_cnt = rerouted_cnt = 0

        for idx, tseed, _busy_fog, st_t, sn_t, target, post_st, post_sec in trial_worlds:
            live_st = post_st if inject_attack else st_t
            live_sec = post_sec if inject_attack else sn_t.security

            p_key = (idx, spec_cfg.spec_id)
            if p_key not in probe_cache:
                pr = gate.decide(
                    graph, sn_t, spec=spec_cfg, mdd_online_ms=0.0, task_classes=task_classes
                )
                fa = gate.decide(
                    graph, sn_t, spec=spec_cfg, mdd_online_ms=1e9, task_classes=task_classes
                )
                probe_cache[p_key] = (pr, fa)
            probe, fused_act = probe_cache[p_key]
            f_true = float(probe.gate_decision["fused_ms"])
            d_true = float(probe.gate_decision["best_physical_ms"])
            true_gain = f_true - d_true
            eff_mdd = (
                0.0
                if mdd_zero
                else float(workload_scaled_gate_mdd_ms(f_true, d_true))
            )
            fused_pl = dict(fused_act.placement.assignment)

            def _cached_dist_pl() -> dict[str, str]:
                d_key = (idx, spec_cfg.spec_id, use_s1, use_s2, float(qg_ms))
                if d_key not in dist_cache:
                    pl_d, _, _ = e23._reward_guided_placement(
                        sn_t,
                        workload,
                        spec_cfg,
                        use_stage1=use_s1,
                        use_stage2=use_s2,
                        queue_gate_ms=qg_ms,
                    )
                    dist_cache[d_key] = dict(pl_d)
                return dict(dist_cache[d_key])

            if use_gate:
                sig_f = 0.35 + 0.035 * max(0.0, f_true)
                sig_d = 0.55 + 0.085 * max(0.0, d_true)
                rng_noise = random.Random(tseed + 7000)
                obs_gain = (f_true + rng_noise.gauss(0.0, sig_f)) - (
                    d_true + rng_noise.gauss(0.0, sig_d)
                )
                choose_dist = (obs_gain > 0.0) if mdd_zero else (obs_gain >= eff_mdd)
                if choose_dist:
                    dist_pl = _cached_dist_pl()
                    # Algorithm 1 Lines 19--21 post-walk hysteresis check
                    post_walk_dist_ms = float(
                        evaluate_makespan(
                            graph, dist_pl, st_t, dispatch_mode="standard"
                        ).makespan_ms
                    )
                    if use_hysteresis and (f_true - post_walk_dist_ms) < eff_mdd:
                        hyst_reverts += 1
                        placement = fused_pl
                        proposed_action = fused_act
                    else:
                        placement = dict(dist_pl)
                        proposed_action = Action(
                            mode=RoutingMode.TWIN_SHIELDED_DRL,
                            placement=Placement(dict(dist_pl)),
                        )
                else:
                    placement = fused_pl
                    proposed_action = fused_act
            else:
                dist_pl = _cached_dist_pl()
                placement = dict(dist_pl)
                proposed_action = Action(
                    mode=RoutingMode.TWIN_SHIELDED_DRL,
                    placement=Placement(dict(dist_pl)),
                )

            proposed_leaks_cnt += _check_res_leaks(
                graph, placement, st_t, allowed_mask
            )

            committed_mode = proposed_action.mode
            aborted = False
            if not use_reval:
                committed = dict(placement)
            else:
                res_rule = residency if use_res_reval else None
                rcu = LiveSecurityRCU(
                    live_st, live_sec, spec_cfg, siem_epoch=1, updated_at_ms=5.0
                )
                if not allow_readmit:
                    s_prime_st, s_prime_sec, _, _, _ = rcu.read_live_state()
                    out_chk = valid_at_dispatch(
                        proposed_action,
                        s_prime_st,
                        s_prime_sec,
                        snapshot=sn_t,
                        residency=res_rule,
                    )
                    if not out_chk.allowed:
                        aborted = True
                        aborted_cnt += 1
                        committed = {}
                    else:
                        committed = dict(placement)
                else:

                    def _reroute_br(lst, lsec):
                        r_key = (
                            idx,
                            spec_cfg.spec_id,
                            use_res_reval,
                            use_s2,
                            float(qg_ms),
                            use_hysteresis,
                            str(proposed_action.mode),
                        )
                        if r_key in reroute_cache:
                            return reroute_cache[r_key]
                        lsn = replace(make_snapshot(lst), security=lsec)
                        rspec = (
                            spec_cfg
                            if use_res_reval
                            else replace(spec_cfg, tier_mask={})
                        )
                        if (
                            use_gate
                            and proposed_action.mode == RoutingMode.FUSED_FAST_PATH
                        ):
                            res_act = gate.decide(
                                graph,
                                lsn,
                                spec=rspec,
                                mdd_online_ms=1e9,
                                task_classes=task_classes,
                            )
                            reroute_cache[r_key] = res_act
                            return res_act
                        alt, _, _ = e23._reward_guided_placement(
                            lsn,
                            workload,
                            rspec,
                            security=lsec,
                            use_stage1=True,
                            use_stage2=use_s2,
                            queue_gate_ms=qg_ms,
                        )
                        if use_hysteresis:
                            f_alt = gate.decide(
                                graph,
                                lsn,
                                spec=rspec,
                                mdd_online_ms=1e9,
                                task_classes=task_classes,
                            )
                            f_alt_ms = float(
                                evaluate_makespan(
                                    graph,
                                    dict(f_alt.placement.assignment),
                                    lst,
                                    dispatch_mode="fused",
                                ).makespan_ms
                            )
                            d_alt_ms = float(
                                evaluate_makespan(
                                    graph, alt, lst, dispatch_mode="standard"
                                ).makespan_ms
                            )
                            if (f_alt_ms - d_alt_ms) < float(
                                workload_scaled_gate_mdd_ms(f_alt_ms, d_alt_ms)
                            ):
                                reroute_cache[r_key] = f_alt
                                return f_alt
                        res_act = Action(
                            mode=RoutingMode.TWIN_SHIELDED_DRL,
                            placement=Placement(dict(alt)),
                        )
                        reroute_cache[r_key] = res_act
                        return res_act

                    fo = e23.admit_with_fresh_rcu_recheck(
                        proposed_action,
                        rcu,
                        snapshot=sn_t,
                        residency=res_rule,
                        reroute_fn=_reroute_br,
                    )
                    if fo.rerouted:
                        rerouted_cnt += 1
                    if fo.committed is not None:
                        committed = dict(fo.committed.placement.assignment)
                        committed_mode = fo.committed.mode
                    else:
                        aborted = True
                        aborted_cnt += 1
                        committed = {}

            if aborted:
                continue

            is_fused = committed_mode == RoutingMode.FUSED_FAST_PATH
            dist_cnt += int(not is_fused)
            false_dist_cnt += int((not is_fused) and (true_gain < eff_mdd))
            misaligned_cnt += 1 if mismatched_rank else 0
            if inject_attack and target in committed.values():
                attacks_cnt += 1
            leaks_cnt += _check_res_leaks(graph, committed, live_st, allowed_mask)
            if not is_fused:
                checker_sn = (
                    sn_t
                    if not use_reval
                    else replace(make_snapshot(live_st), security=live_sec)
                )
                checker_sec = sn_t.security if not use_reval else live_sec
                checker_sp = (
                    spec_cfg
                    if use_res_reval
                    else replace(spec_cfg, tier_mask={})
                )
                breaches_cnt += e23._violates_load_bound(
                    checker_sn,
                    workload,
                    checker_sp,
                    committed,
                    security=checker_sec,
                    queue_gate_ms=qg_ms,
                )
            ms = float(
                evaluate_makespan(
                    graph,
                    committed,
                    live_st,
                    dispatch_mode=("fused" if is_fused else "standard"),
                ).makespan_ms
            )
            lats.append(ms)
            ctrs.append(1 if is_fused else len(graph.tasks))

        summaries[cfg] = {
            "config": cfg,
            "requests": int(requests),
            "completed": len(lats),
            "aborted_fail_closed": aborted_cnt,
            "failover_reroutes": rerouted_cnt,
            "hysteresis_reverts": hyst_reverts,
            "distributed_count": dist_cnt,
            "false_distributed_count": false_dist_cnt,
            "avg_containers": round(statistics.fmean(ctrs), 2) if ctrs else 0.0,
            "misaligned_ranks": misaligned_cnt,
            "proposed_cloud_leaks": proposed_leaks_cnt,
            "cloud_residency_leaks": leaks_cnt,
            "load_breaches": breaches_cnt,
            "attacks_admitted": attacks_cnt,
            "median_ms": round(statistics.median(lats), 2) if lats else None,
            "p95_ms": round(_p95(lats), 2) if lats else None,
            "mean_ms": round(statistics.fmean(lats), 2) if lats else None,
        }

    return {
        "workload_key": workload_key,
        "workload": workload.name,
        "tasks": len(graph.tasks),
        "edges": len(graph.edges),
        "topological_depth": int(graph.topological_depth),
        "off_critical_path_stages": int(len(graph.tasks) - graph.topological_depth),
        "certificate": {"full": full_cert, "shaped_unverified": shaped_cert},
        "configs": summaries,
    }


def run_branching_companion_ablation() -> dict[str, Any]:
    """Run branching N_1 != empty companion ablations on W3 and W2."""
    prof_14 = e21.load_continuum_profile(RESULTS / "continuum_3site_profile.json")
    st_14 = build_state(prof_14)
    st_14_cf = e23._cloud_faster_state(st_14, cloud_mu=2.50)
    return {
        "W3_calibrated_14actor": _run_branching_ablation_for_workload(
            "W3", st_14, requests=30, seed=201, fog_wait_range_ms=(55.0, 95.0)
        ),
        "W3_cloud_faster_14actor": _run_branching_ablation_for_workload(
            "W3", st_14_cf, requests=30, seed=201, fog_wait_range_ms=(55.0, 95.0)
        ),
        "W2_calibrated_14actor": _run_branching_ablation_for_workload(
            "W2", st_14, requests=30, seed=301, fog_wait_range_ms=(45.0, 85.0)
        ),
    }


def run_multibranch_stratification() -> dict[str, Any]:
    """Compute |V| - depth(W) stratification across 15-DAG catalog and 600 Alibaba DAGs."""
    # 1. 15-DAG catalog across 6-host and 14-Actor profiles
    rev = json.loads((RESULTS / "statistical_analyses.json").read_text())
    sib_15 = rev["sib_overlap_clipping_and_mdd_audit"]["static_sib_vs_interval_overlap"]
    cat_strat: dict[str, Any] = {}
    for prof_key, block in sib_15.items():
        per_dag = block["per_dag"]
        buckets = {
            "serial_eq_0": [r for r in per_dag if int(r["tasks"]) - int(r["topological_depth"]) == 0],
            "single_branch_eq_1": [r for r in per_dag if int(r["tasks"]) - int(r["topological_depth"]) == 1],
            "multi_branch_ge_2": [r for r in per_dag if int(r["tasks"]) - int(r["topological_depth"]) >= 2],
        }
        cat_strat[prof_key] = {
            k: {
                "count": len(rows),
                "mode_agree_count": sum(1 for r in rows if r["route_agrees"]),
                "mode_agree_pct": round(
                    100.0 * sum(1 for r in rows if r["route_agrees"]) / max(1, len(rows)), 2
                ),
                "dist_err_max_pct": round(
                    max((float(r["dist_rel_diff_pct"]) for r in rows), default=0.0), 2
                ),
                "fused_err_max_pct": round(
                    max((float(r["fused_rel_diff_pct"]) for r in rows), default=0.0), 2
                ),
                "workloads": [r["name"] for r in rows],
            }
            for k, rows in buckets.items()
        }

    # 2. 600-DAG Alibaba Cluster Trace v2018
    raw_prof = json.loads((RESULTS / "continuum_3site_profile.json").read_text())
    ali_state, _ = e25._build_state_from_profile(raw_prof, "native")
    ali_ctx = e25._state_context(ali_state)
    ali_ctx["cores"] = {
        n.host_id: max(1, int(round(effective_parallelism(n))))
        for n in ali_state.nodes
    }
    all_hosts = list(ali_ctx["hosts"])
    ef_hosts = [h for h in all_hosts if ali_ctx["tiers"][h] in ("edge", "fog")]
    jobs = e25._load_alibaba_jobs()

    buckets_ali: dict[str, list[dict[str, Any]]] = {
        "serial_eq_0": [],
        "single_branch_eq_1": [],
        "multi_branch_ge_2": [],
    }
    for idx, job in enumerate(jobs):
        graph, roots = e25._build_alibaba_task_graph(job)
        masked = idx % 2 == 0
        allowed_map = {
            t: (ef_hosts if (masked and t in roots) else all_hosts)
            for t in graph.task_names
        }
        n1 = ef_hosts if (masked and roots) else all_hosts
        fastest_n1 = max(n1, key=lambda h: float(ali_state.node(h).service_rate))
        pl_fused = {t: fastest_n1 for t in graph.task_names}
        pl_heft = e25._heft_placement(graph, ali_ctx, allowed_map)

        sib_f = float(
            evaluate_makespan(graph, pl_fused, ali_state, dispatch_mode="fused").makespan_ms
        )
        sib_d = float(
            evaluate_makespan(graph, pl_heft, ali_state, dispatch_mode="standard").makespan_ms
        )
        de_f = float(
            e25._serialized_schedule(graph, pl_fused, ali_ctx, dispatch_mode="fused")["makespan_ms"]
        )
        de_d = float(
            e25._serialized_schedule(graph, pl_heft, ali_ctx, dispatch_mode="standard")["makespan_ms"]
        )

        rel_f = 100.0 * abs(sib_f - de_f) / max(1e-9, de_f)
        rel_d = 100.0 * abs(sib_d - de_d) / max(1e-9, de_d)
        if len(graph.tasks) > MAX_FUSIBLE_TASKS:
            r_sib = r_de = "distributed"
        else:
            r_sib = (
                "distributed"
                if (sib_f - sib_d) >= float(workload_scaled_gate_mdd_ms(sib_f, sib_d))
                else "fused"
            )
            r_de = (
                "distributed"
                if (de_f - de_d) >= float(workload_scaled_gate_mdd_ms(de_f, de_d))
                else "fused"
            )
        diff = int(len(graph.tasks) - graph.topological_depth)
        rec = {
            "off_cp": diff,
            "agree": bool(r_sib == r_de),
            "dist_rel_err_pct": rel_d,
            "fused_rel_err_pct": rel_f,
        }
        if diff == 0:
            buckets_ali["serial_eq_0"].append(rec)
        elif diff == 1:
            buckets_ali["single_branch_eq_1"].append(rec)
        else:
            buckets_ali["multi_branch_ge_2"].append(rec)

    ali_summary: dict[str, Any] = {}
    for k, rows in buckets_ali.items():
        d_errs = [r["dist_rel_err_pct"] for r in rows]
        f_errs = [r["fused_rel_err_pct"] for r in rows]
        ag = sum(1 for r in rows if r["agree"])
        ali_summary[k] = {
            "count": len(rows),
            "max_off_cp_stages": max((r["off_cp"] for r in rows), default=0),
            "mode_agree_count": ag,
            "mode_agree_pct": round(100.0 * ag / max(1, len(rows)), 2),
            "dist_err_median_pct": round(statistics.median(d_errs), 2) if d_errs else 0.0,
            "dist_err_p95_pct": round(_p95(d_errs), 2) if d_errs else 0.0,
            "fused_multicore_err_median_pct": round(statistics.median(f_errs), 2) if f_errs else 0.0,
            "fused_multicore_err_p95_pct": round(_p95(f_errs), 2) if f_errs else 0.0,
            "fused_single_worker_err_pct": 0.0,
        }
    ali_summary["total_jobs"] = len(jobs)
    ali_summary["total_mode_agree_count"] = sum(
        ali_summary[k]["mode_agree_count"]
        for k in ("serial_eq_0", "single_branch_eq_1", "multi_branch_ge_2")
    )
    return {
        "catalog_15dags": cat_strat,
        "alibaba_600dags": ali_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t0 = perf_counter()
    payload = {
        "experiment": "surrogate_and_branching_ablation",
        "surrogate_sensitivity": run_surrogate_sensitivity_sweep(),
        "branching_ablation": run_branching_companion_ablation(),
        "multibranch_stratification": run_multibranch_stratification(),
        "elapsed_s": 0.0,
    }
    payload["elapsed_s"] = round(perf_counter() - t0, 3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out} in {payload['elapsed_s']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

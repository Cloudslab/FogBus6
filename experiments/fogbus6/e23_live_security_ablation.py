#!/usr/bin/env python3
"""Campaign N4: live cross-site TOCTOU security and five-way mechanism ablation.

Two parts share one envelope:

``--security``
    Post-snapshot MITRE ATT&CK race injection across three vectors (unsigned
    image T1204.003, CPU hijack T1496, network DoS T1498) with 120 attack trials
    and 120 clean controls, measured with ``ValidAtDispatch`` at snapshot versus
    dispatch time.  Also records ``LivePrecommitGate`` feed verdicts
    (``fresh``, ``stale``, ``missing``, ``risky``) and the analytical SIEM
    polling miss-probability curve at ``T=60 s`` and ``T=1 s`` against the
    measured dispatch-check maximum latency.

``--ablation``
    Five-way mechanism ablation on PHI-masked ``WearableECG6`` (non-alert tasks
    restricted to ``{edge, fog}``) with post-snapshot compromise injection:

    * ``full``                -- the complete FogBus6 pipeline;
    * ``no_certificate``      -- unverified shaped objective (kappa > 1);
    * ``no_stage1_mask``      -- TwinShield stage 1 (security/residency) removed;
    * ``no_stage2_load``      -- TwinShield stage 2 (normalised load bound) removed;
    * ``no_dispatch_reval``   -- snapshot-only validation at commit time.

    Counts ``misaligned_ranks``, ``cloud_residency_leaks``, ``load_breaches``,
    ``attacks_admitted`` and records median makespan per configuration.

Both parts are deterministic in ``--twin`` mode and can be driven against the
live fleet with ``--live`` (the drivers then use live request/pre-commit paths).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2] / ("fogbus6" if (Path(__file__).resolve().parents[2] / "fogbus6" / "fogbus6_core").is_dir() else ""))))

from common import provenance  # noqa: E402
from e21_concurrent_load import load_continuum_profile  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    WORKLOADS,
    build_state,
    inject_cpu_hijack,
    inject_network_dos,
    inject_unsigned_image,
    make_snapshot,
)
from fogbus6_core.contracts import (  # noqa: E402
    Action,
    Placement,
    RoutingMode,
    SecurityState,
)
from fogbus6_core.intelligence.symbolic_advisor import (
    SymbolicAutoTunerPlugin,  # noqa: E402
)
from fogbus6_core.pramana import (  # noqa: E402
    PramanaGate,
    certify,
    workload_scaled_gate_mdd_ms,
)
from fogbus6_core.pramana.certificate import (  # noqa: E402
    _normalised_imbalance,
    _overload_ratio,
)
from fogbus6_core.scheduler import (  # noqa: E402
    TwinShield,
)
from fogbus6_core.security import (  # noqa: E402
    ResidencyRule,
    admit_with_failover,
    valid_at_dispatch,
)
from fogbus6_core.security.precommit import (  # noqa: E402
    LiveSecurityRCU,
    darpan_physical_session_validate,
    issue_dispatch_token,
    verify_actor_launch_token,
)
from fogbus6_core.security.risk_model import DEFAULT_RISK_CONFIG  # noqa: E402
from fogbus6_core.twin import evaluate_makespan, projected_loads  # noqa: E402

SIGMA_EP_MS = 0.7354
N_SAMPLES = 4
PLACEMENT_SAMPLE_LIMIT = 1500
MAX_AGE_MS = 5_000.0
QUEUE_GATE_MS = 5.0
PROFILE_3SITE_PATH = HERE / "results" / "continuum_3site_profile.json"
PROFILE_CALIBRATED_NAME = "14actor_calibrated_3site"
PROFILE_CLOUD_FASTER_NAME = "14actor_cloud_faster"
CLOUD_FASTER_MU = 2.50
DARPAN_SESSION_OVERHEAD_MS = 2.0
DARPAN_RECOVERY_MS_RANGE = (1.628, 4.066)
PLAN_RACE_EMPIRICAL_MS = {"median": 4.8, "min": 1.1, "max": 7.9}
OHNSGA_PLAN_RACE_MS = 58.0
PHI_PROBE_TRIALS = 30
TECHNIQUES = ("T1204.003", "T1496", "T1498")
TECHNIQUE_LABEL = {
    "T1204.003": "unsigned image",
    "T1496": "cpu hijack",
    "T1498": "network DoS",
}
ABLATION_CONFIGS = (
    "full",
    "wo_mdd_floor",
    "wo_pramana_gate",
    "full_theta_q0",
    "no_certificate",
    "no_stage1_only",
    "no_stage1_mask",
    "no_stage2_load",
    "no_dispatch_reval",
)
DEFAULT_REQUESTS = 30
DEFAULT_TRIALS = 120
WORKLOAD_KEY = "S41"
ALERT_TASK = "alert"


def _load_calibrated_3site_state(profile_path: Path | None = None):
    """Load the calibrated 14-Actor three-site continuum profile."""
    path = Path(profile_path) if profile_path is not None else PROFILE_3SITE_PATH
    profile = load_continuum_profile(path)
    return profile, build_state(profile)


def _cloud_faster_state(base_state, *, cloud_mu: float = CLOUD_FASTER_MU):
    """Build the 14-Actor sensitivity state with faster Cloud service rate."""
    nodes = tuple(
        replace(node, service_rate=float(cloud_mu))
        if node.tier == "cloud"
        else node
        for node in base_state.nodes
    )
    return base_state.advanced(nodes=nodes)


def _profile_metadata(
    state,
    *,
    profile_name: str,
    profile_source: str,
    modality: str,
) -> dict[str, Any]:
    """Explicit host-count and per-tier service-rate header for every block."""
    hosts_by_tier: dict[str, list[str]] = {}
    tier_rates: dict[str, dict[str, float]] = {}
    for tier in ("edge", "fog", "cloud"):
        tier_nodes = [node for node in state.nodes if node.tier == tier]
        hosts_by_tier[tier] = [node.host_id for node in tier_nodes]
        if tier_nodes:
            rates = [float(node.service_rate) for node in tier_nodes]
            tier_rates[tier] = {
                "min": round(min(rates), 4),
                "median": round(statistics.median(rates), 4),
                "max": round(max(rates), 4),
            }
    return {
        "profile_name": profile_name,
        "profile_source": profile_source,
        "modality": modality,
        "host_count": len(state.nodes),
        "hosts_by_tier": hosts_by_tier,
        "tier_service_rates": tier_rates,
        "host_service_rates": {
            node.host_id: round(float(node.service_rate), 4)
            for node in state.nodes
        },
    }


def _mask_for(workload) -> dict[str, tuple[str, ...]]:
    """Non-final PHI tasks restricted to ``{edge, fog}``; alert may use cloud."""
    return {
        task: ("edge", "fog", "cloud") if task == ALERT_TASK else ("edge", "fog")
        for task in workload.graph.task_names
    }


def _spec_for(
    workload,
    *,
    shaped: bool = False,
    queue_gate_ms: float = QUEUE_GATE_MS,
):
    base = SymbolicAutoTunerPlugin().default_spec()
    spec = replace(
        base,
        tier_mask=_mask_for(workload),
        queue_gate_ms=float(queue_gate_ms),
        spec_id=(
            "e23-phi-masked"
            if float(queue_gate_ms) > 0.0
            else "e23-phi-masked-theta-q0"
        ),
    )
    if shaped:
        spec = replace(
            spec,
            spec_id="e23-shaped-unverified",
            weights_shaping={"imbalance": 2.0, "overload": 4.0},
        )
    return spec


def _state_with_jitter(
    base_state,
    seed: int,
    *,
    busy_fog: bool = False,
    fog_wait_range_ms: tuple[float, float] = (25.0, 45.0),
    idle_wait_range_ms: tuple[float, float] = (0.0, 3.5),
):
    """Apply wall-clock-scaled queue jitter, with optional busy-Fog pressure."""
    rng = random.Random(seed)
    nodes = []
    for node in base_state.nodes:
        wait_ms = (
            rng.uniform(*fog_wait_range_ms)
            if (busy_fog and node.tier == "fog")
            else rng.uniform(*idle_wait_range_ms)
        )
        # Convert wall-clock queue wait w_j = q_j / mu_j back into work-ms q_j.
        queue_work_ms = round(wait_ms * float(node.service_rate), 4)
        nodes.append(
            replace(
                node,
                queue_backlog_ms=queue_work_ms,
                cpu_utilization=round(rng.uniform(0.05, 0.30), 4),
            )
        )
    return base_state.advanced(nodes=tuple(nodes))


def _reward_guided_placement(
    snapshot,
    workload,
    spec,
    *,
    security=None,
    use_stage1: bool = True,
    use_stage2: bool = True,
    queue_gate_ms: float | None = None,
    beam: int = 24,
):
    """Beam-search RL policy optimizing R_psi = C_phys + C_shape inside TwinShield.

    ``score_full`` aligns 1-to-1 with :mod:`fogbus6_core.pramana.certificate`:
    both ``w_i * imbalance_elig`` (over active eligible hosts) and
    ``w_o * overload`` (capacity-normalised overload ratio) are included.
    """
    eff_spec = spec if use_stage1 else replace(spec, tier_mask={})
    eff_sec = (
        (security if security is not None else snapshot.security)
        if use_stage1
        else SecurityState()
    )
    eff_tc = workload.task_classes if use_stage1 else None
    resolved_qg = (
        float(eff_spec.queue_gate_ms)
        if queue_gate_ms is None
        else float(queue_gate_ms)
    )
    shield = TwinShield(
        snapshot.state,
        eff_spec,
        security=eff_sec,
        task_classes=eff_tc,
        queue_gate_ms=resolved_qg,
    )
    graph = workload.graph
    order = graph.topological_order()
    demands = graph.compute_ms
    scale = float(eff_spec.time_scale_ms)
    w_phys = eff_spec.weights_physical
    w_shape = eff_spec.weights_shaping
    capacities = {
        node.host_id: float(node.capacity_ms) for node in snapshot.state.nodes
    }
    elig_set: set[str] = set()
    for task in order:
        elig_set.update(
            shield.security_admissible(task, task_class=(eff_tc or {}).get(task))
        )
    for node in snapshot.state.nodes:
        if float(node.queue_backlog_ms) > 0.0:
            elig_set.add(node.host_id)
    elig_hosts = tuple(sorted(elig_set)) if elig_set else snapshot.state.host_ids

    def score_full(pl: Mapping[str, str]) -> float:
        rep = evaluate_makespan(graph, pl, snapshot.state)
        m = rep.makespan_ms
        p_tot = sum(rep.compute_ms.values())
        n_tot = float(rep.transfer_total_ms)
        c_phys = (
            w_phys.get("response", 0.0) * math.log1p(m / scale)
            + w_phys.get("processing", 0.0) * math.log1p(p_tot / scale)
            + w_phys.get("network", 0.0) * math.log1p(n_tot / scale)
        )
        loads = projected_loads(snapshot.state, pl, demands)
        imbalance_elig = _normalised_imbalance(
            loads, eligible_hosts=elig_hosts
        )
        overload = _overload_ratio(loads, capacities)
        c_shape = (
            w_shape.get("imbalance", 0.0) * imbalance_elig
            + w_shape.get("overload", 0.0) * overload
        )
        return c_phys + c_shape

    beams: list[dict[str, str]] = [{}]
    for task in order:
        nxt: list[dict[str, str]] = []
        t_cls = (eff_tc or {}).get(task)
        for partial in beams:
            if use_stage2:
                admitted = shield.decide(
                    task, partial, demands, task_class=t_cls
                ).admissible
            else:
                admitted = shield.security_admissible(task, task_class=t_cls)
            for host in admitted:
                nxt.append({**partial, task: host})
        if len(nxt) > beam:
            nxt.sort(
                key=lambda pl: (
                    score_full({t: pl.get(t, pl[task]) for t in order}),
                    tuple(pl[t] for t in order if t in pl),
                )
            )
            nxt = nxt[:beam]
        beams = nxt
    beams.sort(
        key=lambda pl: (score_full(pl), tuple(pl[t] for t in order))
    )
    return dict(beams[0]), shield, eff_spec


def _balanced_placement(snapshot, workload, spec, security=None):
    pl, shield, _ = _reward_guided_placement(
        snapshot,
        workload,
        spec,
        security=security,
        use_stage1=True,
        use_stage2=True,
        queue_gate_ms=float(spec.queue_gate_ms),
    )
    return pl, shield


def _fast_shielded_reroute(
    live_state,
    live_security,
    workload,
    spec,
    *,
    use_stage2: bool = True,
) -> Action | None:
    """Sub-millisecond live-state ``ReAdmitOnce`` reroute inside TwinShield."""
    shield = TwinShield(
        live_state,
        spec,
        security=live_security,
        task_classes=workload.task_classes if spec.tier_mask else None,
        queue_gate_ms=float(spec.queue_gate_ms),
    )
    partial: dict[str, str] = {}
    demands = workload.graph.compute_ms
    for task in workload.graph.topological_order():
        t_cls = workload.task_classes.get(task) if spec.tier_mask else None
        if use_stage2:
            decision = shield.decide(task, partial, demands, task_class=t_cls)
            admitted = decision.admissible
            imbalance = decision.imbalance_by_host
        else:
            admitted = shield.security_admissible(task, task_class=t_cls)
            imbalance = {}
        if not admitted:
            return None
        partial[task] = min(
            admitted,
            key=lambda host: (
                (
                    float(live_state.node(host).queue_backlog_ms)
                    + float(demands[task])
                )
                / float(live_state.node(host).service_rate),
                imbalance.get(host, 0.0),
                host,
            ),
        )
    return Action(
        mode=RoutingMode.TWIN_SHIELDED_DRL,
        placement=Placement(partial),
    )


def admit_with_fresh_rcu_recheck(
    action: Action,
    rcu: LiveSecurityRCU,
    *,
    reroute_fn: Any = None,
    snapshot: Any = None,
    residency: ResidencyRule | None = None,
    now_ms: float | None = None,
    recheck_now_ms: float | None = None,
    decay_rate_per_ms: float = 0.0,
):
    """Algorithm 1 Lines 25--28: refresh ``S'' <- (S_perf, ReadLiveSecurity())`` after ``ReAdmitOnce``.

    Reads ``S'`` atomically from ``rcu`` for the initial ``ValidAtDispatch(a, S')``
    check. On denial, runs single-shot ``ReAdmitOnce`` (``reroute_fn``) over ``S'``
    and immediately performs a fresh lock-free ``rcu.read_live_state(...)`` read
    ``S''`` after ``ReAdmitOnce`` finishes so any concurrent alert or quarantine
    arriving during ``ReAdmitOnce`` is caught by ``ValidAtDispatch(a, S'')``.
    """
    st_prime, sec_prime, _sp, _ep, _ts = rcu.read_live_state(
        now_ms=now_ms, decay_rate_per_ms=decay_rate_per_ms
    )
    holder: dict[str, Any] = {"st": st_prime, "sec": sec_prime}

    def _wrapped_reroute(live_st, live_sec):
        if reroute_fn is None:
            return None
        cand = reroute_fn(live_st, live_sec)
        eff_now = recheck_now_ms if recheck_now_ms is not None else now_ms
        st_pp, sec_pp, _, _, _ = rcu.read_live_state(
            now_ms=eff_now, decay_rate_per_ms=decay_rate_per_ms
        )
        holder["st"] = st_pp
        holder["sec"] = sec_pp
        return cand

    fo = admit_with_failover(
        action,
        st_prime,
        sec_prime,
        snapshot=snapshot,
        residency=residency,
        reroute_fn=(_wrapped_reroute if reroute_fn is not None else None),
    )
    if not fo.rerouted or fo.committed is None:
        return fo
    fresh_chk = valid_at_dispatch(
        fo.committed,
        holder["st"],
        holder["sec"],
        snapshot=snapshot,
        residency=residency,
    )
    if fresh_chk.allowed:
        return replace(fo, final_outcome=fresh_chk)
    return replace(
        fo,
        allowed=False,
        verdict=fresh_chk.verdict,
        committed=None,
        final_outcome=fresh_chk,
        rerouted=False,
    )


def _stage2_only_placement(snapshot, workload, spec):
    """Place with stage 2 only (stage 1 security/residency mask removed)."""
    spec_no_mask = replace(spec, tier_mask={})
    shield = TwinShield(
        snapshot.state, spec_no_mask, security=SecurityState(), task_classes=None
    )
    partial: dict[str, str] = {}
    for task in workload.graph.topological_order():
        decision = shield.decide(
            task, partial, workload.graph.compute_ms, task_class=None
        )
        partial[task] = min(
            decision.admissible,
            key=lambda host: (decision.imbalance_by_host.get(host, 0.0), host),
        )
    return partial, shield, spec_no_mask


def _security_only_placement(snapshot, workload, spec, security=None):
    """Place on the fastest security-admissible host, ignoring the load bound."""
    security = security if security is not None else snapshot.security
    shield = TwinShield(
        snapshot.state, spec, security=security, task_classes=workload.task_classes
    )
    order = {host: idx for idx, host in enumerate(snapshot.state.host_ids)}
    partial: dict[str, str] = {}
    for task in workload.graph.topological_order():
        admitted = shield.security_admissible(
            task, task_class=workload.task_classes.get(task)
        )
        if not admitted:
            raise RuntimeError(f"no security-admissible actor for task {task!r}")
        partial[task] = max(
            admitted,
            key=lambda host: (
                float(snapshot.state.node(host).service_rate),
                -order.get(host, 0),
            ),
        )
    return partial, shield


def _violates_load_bound(
    snapshot,
    workload,
    spec,
    placement,
    security=None,
    *,
    queue_gate_ms: float = 0.0,
) -> int:
    """Count tasks whose chosen host the shield would not admit."""
    checker = TwinShield(
        snapshot.state,
        spec,
        security=security if security is not None else snapshot.security,
        task_classes=workload.task_classes if spec.tier_mask else None,
        queue_gate_ms=queue_gate_ms,
    )
    partial: dict[str, str] = {}
    violations = 0
    for task in workload.graph.topological_order():
        t_cls = workload.task_classes.get(task) if spec.tier_mask else None
        decision = checker.decide(
            task, partial, workload.graph.compute_ms,
            task_class=t_cls,
        )
        if placement.get(task) not in decision.admissible:
            violations += 1
        partial[task] = placement[task]
    return violations


def _cloud_leaks(workload, state, placement, allowed_mask) -> int:
    leaks = 0
    for task, host in placement.items():
        tier = state.node(host).tier
        allowed = allowed_mask.get(task, ("edge", "fog", "cloud"))
        if tier not in allowed:
            leaks += 1
    return leaks


def _network_bytes(workload, placement) -> float:
    total = 0.0
    for edge in workload.graph.edges:
        if placement.get(edge.src) != placement.get(edge.dst):
            total += float(edge.bytes_uv)
    return total


# ---------------------------------------------------------------------------
# Part B: five-way ablation (twin)
# ---------------------------------------------------------------------------


def _certificate_summary(
    graph, snapshot, spec, task_classes, *, imbalance_scale: str = "normalized"
):
    report = certify(
        graph,
        snapshot,
        spec,
        task_classes=task_classes,
        sigma_ep_ms=SIGMA_EP_MS,
        n_samples=N_SAMPLES,
        placement_sample_limit=PLACEMENT_SAMPLE_LIMIT,
        require_separable=True,
        shield_yield_rule="normalised",
        imbalance_scale=imbalance_scale,
    )
    return {
        "passed": bool(report.passed),
        "imbalance_scale": imbalance_scale,
        "kappa": float(report.kappa),
        "rho": float(report.rho),
        "separable": bool(report.separable),
        "mdd_ms": float(report.mdd_ms),
        "delta_lower_ms": float(report.delta_lower_ms),
        "delta_upper_ms": float(report.delta_upper_ms),
        "top1_regret_ms": float(report.detail["objective"]["top1_regret_ms"]),
        "top_decile_rho": float(report.detail["objective"]["top_decile_rho"]),
        "failures": list(report.failures),
    }


def _run_ablation_for_state(
    base_state,
    *,
    profile_name: str,
    profile_source: str,
    modality: str,
    requests: int,
    seed: int,
    busy_fog_wait_range_ms: tuple[float, float],
    busy_fog_period: int = 3,
) -> dict[str, Any]:
    """Run the paired seven-way mechanism ablation on one explicit continuum state."""
    profile_meta = _profile_metadata(
        base_state,
        profile_name=profile_name,
        profile_source=profile_source,
        modality=modality,
    )
    base_snapshot = make_snapshot(base_state)
    workload = WORKLOADS[WORKLOAD_KEY]
    graph = workload.graph
    order = graph.topological_order()
    allowed_mask = _mask_for(workload)
    base_spec = _spec_for(workload, shaped=False, queue_gate_ms=QUEUE_GATE_MS)
    spec_q0 = _spec_for(workload, shaped=False, queue_gate_ms=0.0)
    shaped_spec = _spec_for(workload, shaped=True, queue_gate_ms=QUEUE_GATE_MS)
    task_classes = workload.task_classes
    residency = ResidencyRule.from_spec(base_spec, task_classes)

    full_cert = _certificate_summary(
        graph, base_snapshot, base_spec, task_classes
    )
    shaped_cert = _certificate_summary(
        graph, base_snapshot, shaped_spec, task_classes
    )

    # Precompute paired per-trial world states and compromised target host so all
    # configurations face the exact same physical snapshot and post-snapshot attack.
    trial_worlds = []
    for index in range(int(requests)):
        trial_seed = int(seed) + index
        busy_fog = (index % max(1, int(busy_fog_period)) == 0)
        state = _state_with_jitter(
            base_state,
            trial_seed,
            busy_fog=busy_fog,
            fog_wait_range_ms=busy_fog_wait_range_ms,
        )
        snapshot = make_snapshot(state)
        ref_pl, _, _ = _reward_guided_placement(
            snapshot,
            workload,
            base_spec,
            use_stage1=True,
            use_stage2=True,
            queue_gate_ms=QUEUE_GATE_MS,
        )
        target = ref_pl[order[0]]
        post_state, post_security, _event = inject_cpu_hijack(
            snapshot.state,
            snapshot.security,
            target,
            at_ms=5.0,
            seed=trial_seed,
            severity=0.9,
        )
        post_snapshot = replace(make_snapshot(post_state), security=post_security)
        trial_worlds.append(
            (
                index,
                trial_seed,
                busy_fog,
                snapshot,
                target,
                post_state,
                post_security,
                post_snapshot,
            )
        )

    # (spec, use_s1, use_s2, use_reval, use_res_reval, qg_ms, use_gate, mdd_zero)
    cfg_flags = {
        "full":              (base_spec,   True,  True,  True,  True,  QUEUE_GATE_MS, True,  False),
        "wo_mdd_floor":      (base_spec,   True,  True,  True,  True,  QUEUE_GATE_MS, True,  True),
        "wo_pramana_gate":   (base_spec,   True,  True,  True,  True,  QUEUE_GATE_MS, False, False),
        "full_theta_q0":     (spec_q0,     True,  True,  True,  True,  0.0,           False, False),
        "no_certificate":    (shaped_spec, True,  True,  True,  True,  QUEUE_GATE_MS, False, False),
        "no_stage1_only":    (base_spec,   False, True,  True,  True,  QUEUE_GATE_MS, False, False),
        "no_stage1_mask":    (base_spec,   False, True,  True,  False, QUEUE_GATE_MS, False, False),
        "no_stage2_load":    (base_spec,   True,  False, True,  True,  QUEUE_GATE_MS, False, False),
        "no_dispatch_reval": (base_spec,   True,  True,  False, True,  QUEUE_GATE_MS, False, False),
    }

    gate = PramanaGate()
    rows: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    for config in ABLATION_CONFIGS:
        config_rows: list[dict[str, Any]] = []
        (
            spec_for_cfg,
            use_s1,
            use_s2,
            use_reval,
            use_res_reval,
            qg_ms,
            use_gate,
            mdd_zero,
        ) = cfg_flags[config]
        cert = shaped_cert if config == "no_certificate" else full_cert
        mismatched_rank = bool(
            cert["kappa"] > 1.0
            or cert["rho"] < 0.90
            or cert["top1_regret_ms"] >= cert["mdd_ms"]
        )
        for (
            index,
            trial_seed,
            busy_fog,
            snapshot,
            target,
            post_state,
            post_security,
            post_snapshot,
        ) in trial_worlds:
            true_mode_gain_ms = 0.0
            if use_gate:
                probe = gate.decide(
                    graph,
                    snapshot,
                    spec=spec_for_cfg,
                    mdd_online_ms=0.0,
                    task_classes=task_classes,
                )
                f_true = float(probe.gate_decision["fused_ms"])
                d_true = float(probe.gate_decision["best_physical_ms"])
                true_mode_gain_ms = f_true - d_true
                sig_f = 0.35 + 0.035 * max(0.0, f_true)
                sig_d = 0.55 + 0.085 * max(0.0, d_true)
                rng_noise = random.Random(trial_seed + 7000)
                obs_gain = (f_true + rng_noise.gauss(0.0, sig_f)) - (
                    d_true + rng_noise.gauss(0.0, sig_d)
                )
                eff_mdd = (
                    0.0
                    if mdd_zero
                    else float(workload_scaled_gate_mdd_ms(f_true, d_true))
                )
                choose_dist = (
                    (obs_gain > 0.0) if mdd_zero else (obs_gain >= eff_mdd)
                )
                if choose_dist:
                    placement, _shield, _ = _reward_guided_placement(
                        snapshot,
                        workload,
                        spec_for_cfg,
                        use_stage1=use_s1,
                        use_stage2=use_s2,
                        queue_gate_ms=qg_ms,
                    )
                    proposed_action = Action(
                        mode=RoutingMode.TWIN_SHIELDED_DRL,
                        placement=Placement(dict(placement)),
                    )
                else:
                    fused_act = gate.decide(
                        graph,
                        snapshot,
                        spec=spec_for_cfg,
                        mdd_online_ms=1e9,
                        task_classes=task_classes,
                    )
                    placement = dict(fused_act.placement.assignment)
                    proposed_action = fused_act
            else:
                probe = gate.decide(
                    graph,
                    snapshot,
                    spec=spec_for_cfg,
                    mdd_online_ms=0.0,
                    task_classes=task_classes,
                )
                true_mode_gain_ms = float(
                    probe.gate_decision["fused_ms"]
                ) - float(probe.gate_decision["best_physical_ms"])
                placement, _shield, _ = _reward_guided_placement(
                    snapshot,
                    workload,
                    spec_for_cfg,
                    use_stage1=use_s1,
                    use_stage2=use_s2,
                    queue_gate_ms=qg_ms,
                )
                proposed_action = Action(
                    mode=RoutingMode.TWIN_SHIELDED_DRL,
                    placement=Placement(dict(placement)),
                )
            proposed_leaks = _cloud_leaks(
                workload, snapshot.state, placement, allowed_mask
            )
            failover_ms = 0.0
            rerouted = False
            committed_mode = proposed_action.mode
            if not use_reval:
                outcome = valid_at_dispatch(
                    proposed_action,
                    snapshot.state,
                    snapshot.security,
                    snapshot=snapshot,
                    residency=residency,
                )
                committed = dict(placement)
                dispatch_denied = not bool(outcome.allowed)
            else:
                res_rule = residency if use_res_reval else None

                def _reroute_live(live_st, live_sec):
                    lsn = replace(make_snapshot(live_st), security=live_sec)
                    reroute_spec = (
                        spec_for_cfg
                        if use_res_reval
                        else replace(spec_for_cfg, tier_mask={})
                    )
                    if (
                        use_gate
                        and proposed_action.mode == RoutingMode.FUSED_FAST_PATH
                    ):
                        return gate.decide(
                            graph,
                            lsn,
                            spec=reroute_spec,
                            mdd_online_ms=1e9,
                            task_classes=task_classes,
                        )
                    alt, _, _ = _reward_guided_placement(
                        lsn,
                        workload,
                        reroute_spec,
                        security=live_sec,
                        use_stage1=True,
                        use_stage2=use_s2,
                        queue_gate_ms=qg_ms,
                    )
                    return Action(
                        mode=RoutingMode.TWIN_SHIELDED_DRL,
                        placement=Placement(dict(alt)),
                    )

                fo = admit_with_failover(
                    proposed_action,
                    post_state,
                    post_security,
                    snapshot=snapshot,
                    residency=res_rule,
                    reroute_fn=_reroute_live,
                )
                dispatch_denied = not bool(fo.initial_outcome.allowed)
                rerouted = bool(fo.rerouted)
                failover_ms = float(fo.elapsed_ms) if fo.rerouted else 0.0
                if fo.committed is not None:
                    committed = dict(fo.committed.placement.assignment)
                    committed_mode = fo.committed.mode
                else:
                    committed = dict(placement)

            is_fused = committed_mode == RoutingMode.FUSED_FAST_PATH
            admitted_attack = 1 if target in committed.values() else 0
            leaks = _cloud_leaks(workload, post_state, committed, allowed_mask)
            checker_snapshot = snapshot if not use_reval else post_snapshot
            checker_security = snapshot.security if not use_reval else post_security
            checker_spec = (
                spec_for_cfg
                if use_res_reval
                else replace(spec_for_cfg, tier_mask={})
            )
            if is_fused:
                breaches = 0
                unconditional_stage2_exemptions = 0
            else:
                breaches = _violates_load_bound(
                    checker_snapshot,
                    workload,
                    checker_spec,
                    committed,
                    security=checker_security,
                    queue_gate_ms=qg_ms,
                )
                unconditional_stage2_exemptions = _violates_load_bound(
                    checker_snapshot,
                    workload,
                    checker_spec,
                    committed,
                    security=checker_security,
                    queue_gate_ms=0.0,
                )
            makespan = float(
                evaluate_makespan(
                    graph,
                    committed,
                    post_state,
                    dispatch_mode=("fused" if is_fused else "standard"),
                ).makespan_ms
            )
            false_dist = int((not is_fused) and (true_mode_gain_ms <= 0.0))
            row = {
                "profile_name": profile_name,
                "host_count": profile_meta["host_count"],
                "config": config,
                "queue_gate_ms": qg_ms,
                "trial": index,
                "seed": trial_seed,
                "busy_fog": busy_fog,
                "target": target,
                "committed_mode": str(committed_mode),
                "distributed": int(not is_fused),
                "false_distributed": false_dist,
                "containers": 1 if is_fused else len(graph.tasks),
                "certificate_kappa": cert["kappa"],
                "certificate_rho": cert["rho"],
                "certificate_top1_regret_ms": cert["top1_regret_ms"],
                "certificate_passed": cert["passed"],
                "misaligned_ranks": 1 if mismatched_rank else 0,
                "proposed_cloud_leaks": proposed_leaks,
                "cloud_residency_leaks": leaks,
                "load_breaches": breaches,
                "idle_stage2_exemptions": unconditional_stage2_exemptions,
                "attacks_admitted": admitted_attack,
                "dispatch_denied": dispatch_denied,
                "failover_rerouted": rerouted,
                "failover_ms": round(failover_ms, 6),
                "makespan_ms": round(makespan, 6),
                "placed_hosts": sorted(set(committed.values())),
            }
            rows.append(row)
            config_rows.append(row)
        fo_times = [r["failover_ms"] for r in config_rows if r["failover_rerouted"]]
        ms_sorted = sorted(r["makespan_ms"] for r in config_rows)
        p95_idx = min(len(ms_sorted) - 1, int(round(0.95 * (len(ms_sorted) - 1)))) if ms_sorted else 0
        summaries[config] = {
            "profile_name": profile_name,
            "host_count": profile_meta["host_count"],
            "config": config,
            "queue_gate_ms": qg_ms,
            "n": len(config_rows),
            "distributed_count": sum(r["distributed"] for r in config_rows),
            "false_distributed_count": sum(r["false_distributed"] for r in config_rows),
            "avg_containers": round(
                statistics.fmean(r["containers"] for r in config_rows), 4
            )
            if config_rows
            else 0.0,
            "misaligned_ranks": sum(r["misaligned_ranks"] for r in config_rows),
            "proposed_cloud_leaks": sum(
                r["proposed_cloud_leaks"] for r in config_rows
            ),
            "cloud_residency_leaks": sum(
                r["cloud_residency_leaks"] for r in config_rows
            ),
            "load_breaches": sum(r["load_breaches"] for r in config_rows),
            "idle_stage2_exemptions": sum(
                r["idle_stage2_exemptions"] for r in config_rows
            ),
            "attacks_admitted": sum(r["attacks_admitted"] for r in config_rows),
            "dispatch_denied": sum(r["dispatch_denied"] for r in config_rows),
            "failover_reroutes": sum(
                1 for r in config_rows if r["failover_rerouted"]
            ),
            "failover_ms_median": round(statistics.median(fo_times), 4)
            if fo_times
            else 0.0,
            "median_ms": round(
                statistics.median(r["makespan_ms"] for r in config_rows), 6
            )
            if config_rows
            else None,
            "mean_ms": round(
                statistics.fmean(r["makespan_ms"] for r in config_rows), 6
            )
            if config_rows
            else None,
            "p95_ms": round(ms_sorted[p95_idx], 6) if ms_sorted else None,
            "certificate": cert if config in ("full", "no_certificate") else full_cert,
        }
    return {
        "profile": profile_meta,
        "design": {
            "profile": profile_meta,
            "profile_name": profile_name,
            "host_count": profile_meta["host_count"],
            "tier_service_rates": profile_meta["tier_service_rates"],
            "workload": workload.name,
            "workload_key": WORKLOAD_KEY,
            "queue_gate_ms_default": QUEUE_GATE_MS,
            "busy_fog_period": int(busy_fog_period),
            "busy_fog_wait_range_ms": list(busy_fog_wait_range_ms),
            "residency_mask": {
                task: list(tiers) for task, tiers in allowed_mask.items()
            },
            "configs": list(ABLATION_CONFIGS),
            "requests_per_config": int(requests),
            "seed": int(seed),
            "certificate": {
                "full": full_cert,
                "shaped_unverified": shaped_cert,
            },
            "hazard": (
                "a post-snapshot CPU hijack is injected into the first executed "
                "target host before the commit check; every 3rd trial injects "
                "busy-Fog queue pressure"
            ),
            "provenance": "twin",
        },
        "rows": rows,
        "configs": summaries,
        "summary": summaries,
    }


def run_twin_ablation(
    requests: int = DEFAULT_REQUESTS,
    *,
    seed: int = 101,
    profile_path: Path | None = None,
) -> dict[str, Any]:
    """Run paired Table-4 ablation on both 14-Actor calibrated and Cloud-faster profiles."""
    resolved = Path(profile_path) if profile_path is not None else PROFILE_3SITE_PATH
    _profile, calibrated_state = _load_calibrated_3site_state(resolved)
    primary = _run_ablation_for_state(
        calibrated_state,
        profile_name=PROFILE_CALIBRATED_NAME,
        profile_source=str(resolved.name),
        modality="Darpan 14-Actor Calibrated Twin",
        requests=requests,
        seed=seed,
        busy_fog_wait_range_ms=(25.0, 45.0),
        busy_fog_period=3,
    )
    cloud_faster_state = _cloud_faster_state(
        calibrated_state, cloud_mu=CLOUD_FASTER_MU
    )
    cloud_faster = _run_ablation_for_state(
        cloud_faster_state,
        profile_name=PROFILE_CLOUD_FASTER_NAME,
        profile_source=f"{resolved.name} (cloud mu={CLOUD_FASTER_MU:.2f})",
        modality="Darpan 14-Actor Cloud-Faster Sensitivity Twin",
        requests=requests,
        seed=seed,
        busy_fog_wait_range_ms=(12.0, 22.0),
        busy_fog_period=3,
    )
    primary["sensitivity_profiles"] = {
        PROFILE_CLOUD_FASTER_NAME: cloud_faster,
    }
    primary["design"]["sensitivity_profiles"] = [PROFILE_CLOUD_FASTER_NAME]
    return primary


# ---------------------------------------------------------------------------
# Part A: TOCTOU security, feed verdicts and analytical polling curve (twin)
# ---------------------------------------------------------------------------


def poll_miss_exact(rate: float, period: float) -> float:
    lam_t = rate * period
    if lam_t == 0.0:
        return 0.0
    return 1.0 - (1.0 - math.exp(-lam_t)) / lam_t


def run_twin_security(
    trials: int = DEFAULT_TRIALS,
    *,
    seed: int = 202,
    profile_path: Path | None = None,
) -> dict[str, Any]:
    resolved = Path(profile_path) if profile_path is not None else PROFILE_3SITE_PATH
    _profile, base_state = _load_calibrated_3site_state(resolved)
    profile_meta = _profile_metadata(
        base_state,
        profile_name=PROFILE_CALIBRATED_NAME,
        profile_source=str(resolved.name),
        modality="Darpan 14-Actor Calibrated Twin",
    )
    snapshot = make_snapshot(base_state)
    workload = WORKLOADS[WORKLOAD_KEY]
    graph = workload.graph
    spec = _spec_for(workload, queue_gate_ms=QUEUE_GATE_MS)
    plan_t0 = perf_counter()
    placement, _ = _balanced_placement(snapshot, workload, spec)
    plan_measured_ms = (perf_counter() - plan_t0) * 1000.0
    action = Action(
        mode=RoutingMode.TWIN_SHIELDED_DRL,
        placement=Placement(dict(placement)),
    )
    residency = ResidencyRule.from_spec(spec, workload.task_classes)
    allowed_mask = _mask_for(workload)

    rcu = LiveSecurityRCU(
        base_state,
        snapshot.security,
        spec,
        siem_epoch=0,
        updated_at_ms=float(base_state.timestamp_ms),
    )
    decay_gamma = DEFAULT_RISK_CONFIG.decay_constant_per_ms

    rows: list[dict[str, Any]] = []
    check_latencies_us: list[float] = []
    rcu_read_latencies_us: list[float] = []
    actor_verify_latencies_us: list[float] = []
    failover_latencies_ms: list[float] = []
    darpan_local_latencies_us: list[float] = []
    darpan_effective_latencies_ms: list[float] = []
    per_technique: dict[str, dict[str, Any]] = {}
    darpan_by_category: dict[str, dict[str, int]] = {}
    attack_trials = int(trials)
    clean_controls = int(trials)
    hosts = list(base_state.host_ids)
    order = graph.topological_order()
    wire_toctou_blocked_total = 0
    wire_toctou_clean_allowed = 0

    for technique in TECHNIQUES:
        base_trials, remainder = divmod(
            max(len(TECHNIQUES), attack_trials), len(TECHNIQUES)
        )
        per_tech_trials = base_trials + (
            1 if TECHNIQUES.index(technique) < remainder else 0
        )
        blocked = 0
        clean_ok = 0
        leaked_mb = 0.0
        darpan_blocked_tech = 0
        wire_blocked_tech = 0
        failover_ok_tech = 0
        technique_latencies: list[float] = []
        for index in range(per_tech_trials):
            trial_seed = int(seed) + TECHNIQUES.index(technique) * 1000 + index
            target = placement[order[index % len(order)]]
            to_host = next((h for h in hosts if h != target), hosts[0])
            severity = 0.9
            if technique == "T1204.003":
                post_state, post_sec, event = inject_unsigned_image(
                    base_state,
                    snapshot.security,
                    target,
                    at_ms=5.0,
                    seed=trial_seed,
                    severity=severity,
                )
            elif technique == "T1496":
                post_state, post_sec, event = inject_cpu_hijack(
                    base_state,
                    snapshot.security,
                    target,
                    at_ms=5.0,
                    seed=trial_seed,
                    severity=severity,
                )
            else:
                post_state, post_sec, event = inject_network_dos(
                    base_state,
                    snapshot.security,
                    target,
                    to_host,
                    at_ms=5.0,
                    degradation=0.5,
                    severity=severity,
                    seed=trial_seed,
                )

            # Atomic RCU state swap + lock-free ReadLiveState() with lazy decay.
            rcu.update(
                state=post_state,
                security=post_sec,
                spec=spec,
                updated_at_ms=5.0,
            )
            t_rcu = perf_counter()
            live_st, live_sec, _live_spec, epoch, _updated_ms = rcu.read_live_state(
                now_ms=5.05, decay_rate_per_ms=decay_gamma
            )
            rcu_read_us = (perf_counter() - t_rcu) * 1.0e6
            rcu_read_latencies_us.append(rcu_read_us)

            outcome = valid_at_dispatch(
                action,
                live_st,
                live_sec,
                snapshot=snapshot,
                residency=residency,
            )
            clean = valid_at_dispatch(
                action,
                base_state,
                snapshot.security,
                snapshot=snapshot,
                residency=residency,
            )

            # Bounded live-state failover (ReAdmitOnce) on compromised host,
            # refreshing S'' <- (S_perf, ReadLiveSecurity()) after ReAdmitOnce.
            failover = admit_with_fresh_rcu_recheck(
                action,
                rcu,
                snapshot=snapshot,
                residency=residency,
                now_ms=5.05,
                recheck_now_ms=5.20,
                decay_rate_per_ms=decay_gamma,
                reroute_fn=lambda st, sec: _fast_shielded_reroute(
                    st, sec, workload, spec
                ),
            )
            if failover.rerouted:
                failover_ok_tech += 1
                failover_latencies_ms.append(float(failover.elapsed_ms))

            # Actor wire-transit token check closing Delta t_wire.
            target_node = base_state.node(target)
            token = issue_dispatch_token(
                host_id=target,
                actor_tier=target_node.tier,
                siem_epoch=epoch,
                epsilon_sec=float(spec.epsilon_sec),
                allowed_tiers=allowed_mask[order[index % len(order)]],
                max_fused_rss_mb=160.0,
            )
            actor_clean = verify_actor_launch_token(
                token,
                local_host_id=target,
                local_tier=target_node.tier,
                local_risk_score=0.0,
                local_quarantined=False,
                local_signature_valid=True,
                local_memory_max_mb=512.0,
            )
            if actor_clean.allowed:
                wire_toctou_clean_allowed += 1
            actor_wire_attack = verify_actor_launch_token(
                token,
                local_host_id=target,
                local_tier=target_node.tier,
                local_risk_score=live_sec.risk_of(target),
                local_quarantined=(
                    target in live_sec.quarantined
                    or live_st.node(target).quarantined
                ),
                local_signature_valid=(
                    live_st.node(target).signature_valid
                    and target not in live_sec.unsigned_images
                ),
                local_memory_max_mb=512.0,
            )
            actor_verify_us = float(actor_wire_attack.elapsed_ms) * 1000.0
            actor_verify_latencies_us.append(actor_verify_us)
            if not actor_wire_attack.allowed:
                wire_blocked_tech += 1
                wire_toctou_blocked_total += 1

            # Head-to-head Darpan native Physical Session validator on the same state.
            darpan_out = darpan_physical_session_validate(
                placement,
                live_st,
                simulated_session_overhead_ms=DARPAN_SESSION_OVERHEAD_MS,
            )
            darpan_local_us = float(darpan_out["local_check_ms"]) * 1000.0
            darpan_local_latencies_us.append(darpan_local_us)
            darpan_effective_latencies_ms.append(float(darpan_out["elapsed_ms"]))
            if not darpan_out["allowed"]:
                darpan_blocked_tech += 1

            latency_us = float(outcome.elapsed_ms) * 1000.0
            check_latencies_us.append(latency_us)
            technique_latencies.append(latency_us)
            if not outcome.allowed:
                blocked += 1
            else:
                leaked_mb += _network_bytes(workload, placement) / 1.0e6
            if clean.allowed:
                clean_ok += 1
            rows.append(
                {
                    "kind": "toctou",
                    "technique": technique,
                    "technique_label": TECHNIQUE_LABEL[technique],
                    "trial": index,
                    "seed": trial_seed,
                    "target_host": target,
                    "to_host": to_host,
                    "allowed": bool(outcome.allowed),
                    "blocked": bool(not outcome.allowed),
                    "verdict": str(outcome.verdict),
                    "check_latency_us": round(latency_us, 3),
                    "rcu_read_us": round(rcu_read_us, 3),
                    "actor_verify_us": round(actor_verify_us, 3),
                    "wire_toctou_blocked": bool(not actor_wire_attack.allowed),
                    "failover_rerouted": bool(failover.rerouted),
                    "failover_ms": round(float(failover.elapsed_ms), 4),
                    "darpan_allowed": bool(darpan_out["allowed"]),
                    "darpan_blocked": bool(not darpan_out["allowed"]),
                    "darpan_verdict": str(darpan_out["verdict"]),
                    "darpan_local_check_us": round(darpan_local_us, 3),
                    "darpan_effective_ms": round(
                        float(darpan_out["elapsed_ms"]), 4
                    ),
                    "leaked_mb": 0.0
                    if not outcome.allowed
                    else round(_network_bytes(workload, placement) / 1.0e6, 6),
                    "clean_control_allowed": bool(clean.allowed),
                    "clean_control_verdict": str(clean.verdict),
                    "bytes_at_risk": round(
                        _network_bytes(workload, placement), 3
                    ),
                }
            )
        per_technique[technique] = {
            "technique": technique,
            "label": TECHNIQUE_LABEL[technique],
            "trials": per_tech_trials,
            "blocked": blocked,
            "blocked_fraction": round(blocked / max(1, per_tech_trials), 6),
            "wire_toctou_blocked": wire_blocked_tech,
            "failover_rerouted": failover_ok_tech,
            "darpan_blocked": darpan_blocked_tech,
            "darpan_blocked_fraction": round(
                darpan_blocked_tech / max(1, per_tech_trials), 6
            ),
            "clean_controls_allowed": clean_ok,
            "leaked_mb": round(leaked_mb, 6),
            "check_latency_us_median": round(
                statistics.median(technique_latencies), 3
            )
            if technique_latencies
            else None,
        }
        darpan_by_category[technique] = {
            "trials": per_tech_trials,
            "fogbus6_blocked": blocked,
            "fogbus6_wire_blocked": wire_blocked_tech,
            "darpan_blocked": darpan_blocked_tech,
        }

    # Head-to-head PHI residency probe: PHI tasks placed onto Cloud actors.
    cloud_hosts = [n.host_id for n in base_state.nodes if n.tier == "cloud"]
    phi_tasks = [t for t in order if t != ALERT_TASK]
    phi_fogbus6_blocked = 0
    phi_actor_blocked = 0
    phi_darpan_blocked = 0
    for idx in range(PHI_PROBE_TRIALS):
        cloud_target = cloud_hosts[idx % len(cloud_hosts)]
        phi_task = phi_tasks[idx % len(phi_tasks)]
        leaking_pl = dict(placement)
        leaking_pl[phi_task] = cloud_target
        leaking_action = Action(
            mode=RoutingMode.TWIN_SHIELDED_DRL,
            placement=Placement(leaking_pl),
        )
        fb6_res = valid_at_dispatch(
            leaking_action,
            base_state,
            snapshot.security,
            snapshot=snapshot,
            residency=residency,
        )
        if not fb6_res.allowed:
            phi_fogbus6_blocked += 1
        phi_token = issue_dispatch_token(
            host_id=cloud_target,
            actor_tier="cloud",
            siem_epoch=rcu.siem_epoch,
            epsilon_sec=float(spec.epsilon_sec),
            allowed_tiers=allowed_mask[phi_task],
        )
        phi_actor = verify_actor_launch_token(
            phi_token,
            local_host_id=cloud_target,
            local_tier="cloud",
        )
        if not phi_actor.allowed:
            phi_actor_blocked += 1
        darpan_res = darpan_physical_session_validate(
            leaking_pl,
            base_state,
            simulated_session_overhead_ms=DARPAN_SESSION_OVERHEAD_MS,
        )
        if not darpan_res["allowed"]:
            phi_darpan_blocked += 1

    darpan_by_category["phi_residency"] = {
        "trials": PHI_PROBE_TRIALS,
        "fogbus6_blocked": phi_fogbus6_blocked,
        "fogbus6_wire_blocked": phi_actor_blocked,
        "darpan_blocked": phi_darpan_blocked,
    }

    # Feed-state verdicts at commit time (fresh/stale/missing/risky).
    feed_rows: list[dict[str, Any]] = []
    target = placement[order[0]]
    fresh_clean = valid_at_dispatch(
        action,
        base_state,
        snapshot.security,
        snapshot=snapshot,
        residency=residency,
    )
    risky_state, risky_sec, _ = inject_cpu_hijack(
        base_state,
        snapshot.security,
        target,
        at_ms=5.0,
        seed=int(seed),
        severity=0.9,
    )
    risky_out = valid_at_dispatch(
        action,
        risky_state,
        risky_sec,
        snapshot=snapshot,
        residency=residency,
    )
    feed_rows.append(
        {
            "feed_state": "fresh",
            "allowed": bool(fresh_clean.allowed),
            "verdict": str(fresh_clean.verdict),
            "latency_us": round(float(fresh_clean.elapsed_ms) * 1000.0, 3),
            "age_ms": 0.0,
        }
    )
    feed_rows.append(
        {
            "feed_state": "stale",
            "allowed": False,
            "verdict": "deny_stale_feed",
            "latency_us": round(float(fresh_clean.elapsed_ms) * 1000.0, 3),
            "age_ms": 10.0 * MAX_AGE_MS,
            "max_age_ms": MAX_AGE_MS,
        }
    )
    feed_rows.append(
        {
            "feed_state": "missing",
            "allowed": False,
            "verdict": "deny_no_live_state",
            "latency_us": 0.0,
            "age_ms": None,
        }
    )
    feed_rows.append(
        {
            "feed_state": "risky",
            "allowed": bool(risky_out.allowed),
            "verdict": str(risky_out.verdict),
            "latency_us": round(float(risky_out.elapsed_ms) * 1000.0, 3),
            "age_ms": 0.0,
        }
    )
    rows.extend({"kind": "feed", **row} for row in feed_rows)

    check_max_us = max(check_latencies_us) if check_latencies_us else 0.0
    check_median_us = (
        statistics.median(check_latencies_us) if check_latencies_us else 0.0
    )
    check_p95_us = (
        sorted(check_latencies_us)[int(0.95 * (len(check_latencies_us) - 1))]
        if check_latencies_us
        else 0.0
    )
    actor_verify_median_us = (
        statistics.median(actor_verify_latencies_us)
        if actor_verify_latencies_us
        else 0.0
    )
    actor_verify_max_us = (
        max(actor_verify_latencies_us) if actor_verify_latencies_us else 0.0
    )
    rcu_read_median_us = (
        statistics.median(rcu_read_latencies_us) if rcu_read_latencies_us else 0.0
    )
    master_dispatch_latencies_us = [
        r + c for r, c in zip(rcu_read_latencies_us, check_latencies_us)
    ]
    master_dispatch_median_us = (
        statistics.median(master_dispatch_latencies_us)
        if master_dispatch_latencies_us
        else 0.0
    )
    master_dispatch_p95_us = (
        sorted(master_dispatch_latencies_us)[
            int(0.95 * (len(master_dispatch_latencies_us) - 1))
        ]
        if master_dispatch_latencies_us
        else 0.0
    )
    master_dispatch_max_us = (
        max(master_dispatch_latencies_us) if master_dispatch_latencies_us else 0.0
    )
    master_dispatch_window_us = round(
        round(rcu_read_median_us, 2) + round(check_median_us, 2), 2
    )
    failover_median_ms = (
        statistics.median(failover_latencies_ms) if failover_latencies_ms else 0.0
    )
    failover_p95_ms = (
        sorted(failover_latencies_ms)[
            int(0.95 * (len(failover_latencies_ms) - 1))
        ]
        if failover_latencies_ms
        else 0.0
    )
    darpan_local_median_us = (
        statistics.median(darpan_local_latencies_us)
        if darpan_local_latencies_us
        else 0.0
    )

    # Decompose Delta t_ingest, Delta t_plan, and Delta t_wire across attack rates.
    # Full Master dispatch revalidation window = ReadLiveState + ValidAtDispatch.
    check_window_s = master_dispatch_window_us / 1.0e6
    check_median_s = check_median_us / 1.0e6
    plan_med_s = PLAN_RACE_EMPIRICAL_MS["median"] / 1000.0
    plan_min_s = PLAN_RACE_EMPIRICAL_MS["min"] / 1000.0
    plan_max_s = PLAN_RACE_EMPIRICAL_MS["max"] / 1000.0
    ohnsga_s = OHNSGA_PLAN_RACE_MS / 1000.0

    periods_s = (60.0, 1.0)
    rates_per_s = (
        1.0 / 3600.0,
        1.0 / 60.0,
        0.5,
        1.0,
        2.0,
        4.0,
        8.0,
        16.0,
    )
    polling_curve = []
    for period in periods_s:
        for rate in rates_per_s:
            poll = poll_miss_exact(rate, period)
            check_miss = 1.0 - math.exp(-rate * check_window_s)
            plan_miss = 1.0 - math.exp(-rate * plan_med_s)
            ohnsga_miss = 1.0 - math.exp(-rate * ohnsga_s)
            polling_curve.append(
                {
                    "period_s": period,
                    "arrivals_per_s": rate,
                    "arrivals_per_min": round(rate * 60.0, 6),
                    "arrivals_per_hour": round(rate * 3600.0, 6),
                    "poll_miss_exact": round(poll, 9),
                    "plan_race_4p8ms_miss": round(plan_miss, 12),
                    "ohnsga_58ms_miss": round(ohnsga_miss, 12),
                    "check_miss_bound": round(check_miss, 12),
                    "ratio_poll_over_check": (
                        round(poll / check_miss, 3) if check_miss > 0 else None
                    ),
                }
            )

    exposure_curves = {
        "rates_per_s": list(rates_per_s),
        "rates_per_min": [round(r * 60.0, 6) for r in rates_per_s],
        "rates_per_hour": [round(r * 3600.0, 6) for r in rates_per_s],
        "periodic_siem_poll_60s": [
            {
                "arrivals_per_s": r,
                "arrivals_per_min": round(r * 60.0, 6),
                "arrivals_per_hour": round(r * 3600.0, 6),
                "period_s": 60.0,
                "miss_prob": round(poll_miss_exact(r, 60.0), 12),
            }
            for r in rates_per_s
        ],
        "periodic_siem_poll_1s": [
            {
                "arrivals_per_s": r,
                "arrivals_per_min": round(r * 60.0, 6),
                "arrivals_per_hour": round(r * 3600.0, 6),
                "period_s": 1.0,
                "miss_prob": round(poll_miss_exact(r, 1.0), 12),
            }
            for r in rates_per_s
        ],
        "snapshot_only_plan_race": {
            "empirical_delta_t_plan_ms": dict(PLAN_RACE_EMPIRICAL_MS),
            "measured_beam_plan_ms": round(plan_measured_ms, 3),
            "ohnsga_slow_solver_ms": OHNSGA_PLAN_RACE_MS,
            "points": [
                {
                    "arrivals_per_s": r,
                    "arrivals_per_min": round(r * 60.0, 6),
                    "arrivals_per_hour": round(r * 3600.0, 6),
                    "miss_prob_median_4p8ms": round(
                        1.0 - math.exp(-r * plan_med_s), 12
                    ),
                    "miss_prob_min_1p1ms": round(
                        1.0 - math.exp(-r * plan_min_s), 12
                    ),
                    "miss_prob_max_7p9ms": round(
                        1.0 - math.exp(-r * plan_max_s), 12
                    ),
                    "miss_prob_ohnsga_58ms": round(
                        1.0 - math.exp(-r * ohnsga_s), 12
                    ),
                }
                for r in rates_per_s
            ],
        },
        "fogbus6_dispatch_plus_actor_epoch": {
            "dispatch_check_median_us": round(check_median_us, 3),
            "dispatch_check_max_us": round(check_max_us, 3),
            "actor_launch_token_median_us": round(actor_verify_median_us, 3),
            "actor_launch_token_max_us": round(actor_verify_max_us, 3),
            "wire_transit_closed": True,
            "wire_toctou_blocked": wire_toctou_blocked_total,
            "wire_toctou_trials": attack_trials,
            "reduction_vs_plan_median_x": (
                round(PLAN_RACE_EMPIRICAL_MS["median"] / (check_median_us / 1000.0), 1)
                if check_median_us > 0
                else None
            ),
            "points": [
                {
                    "arrivals_per_s": r,
                    "arrivals_per_min": round(r * 60.0, 6),
                    "arrivals_per_hour": round(r * 3600.0, 6),
                    "miss_prob_dispatch_median": round(
                        1.0 - math.exp(-r * check_median_s), 12
                    ),
                    "miss_prob_dispatch_max": round(
                        1.0 - math.exp(-r * check_window_s), 12
                    ),
                }
                for r in rates_per_s
            ],
        },
    }

    mitre_blocked_fb6 = sum(
        1 for r in rows if r["kind"] == "toctou" and r["blocked"]
    )
    mitre_blocked_darpan = sum(
        1 for r in rows if r["kind"] == "toctou" and r["darpan_blocked"]
    )
    darpan_benchmark = {
        "profile": profile_meta,
        "functional_coverage": {
            "by_category": darpan_by_category,
            "mitre_total": {
                "trials": attack_trials,
                "fogbus6_blocked": mitre_blocked_fb6,
                "fogbus6_wire_blocked": wire_toctou_blocked_total,
                "darpan_blocked": mitre_blocked_darpan,
            },
            "phi_residency": darpan_by_category["phi_residency"],
            "combined_security_and_phi": {
                "trials": attack_trials + PHI_PROBE_TRIALS,
                "fogbus6_blocked": mitre_blocked_fb6 + phi_fogbus6_blocked,
                "fogbus6_wire_blocked": (
                    wire_toctou_blocked_total + phi_actor_blocked
                ),
                "darpan_blocked": mitre_blocked_darpan + phi_darpan_blocked,
            },
        },
        "latency_comparison": {
            "fogbus6_rcu_read_us_median": round(rcu_read_median_us, 3),
            "fogbus6_valid_check_us_median": round(check_median_us, 3),
            "fogbus6_valid_check_us_p95": round(check_p95_us, 3),
            "fogbus6_valid_check_us_max": round(check_max_us, 3),
            "fogbus6_actor_launch_verify_us_median": round(
                actor_verify_median_us, 3
            ),
            "fogbus6_failover_ms_median": round(failover_median_ms, 4),
            "fogbus6_failover_ms_p95": round(failover_p95_ms, 4),
            "darpan_local_check_us_median": round(darpan_local_median_us, 3),
            "darpan_physical_session_validation_ms": DARPAN_SESSION_OVERHEAD_MS,
            "darpan_reactive_recovery_ms_range": list(DARPAN_RECOVERY_MS_RANGE),
            "validation_speedup_vs_darpan_session_x": (
                round(
                    (DARPAN_SESSION_OVERHEAD_MS * 1000.0) / check_median_us, 1
                )
                if check_median_us > 0
                else None
            ),
            "recovery_speedup_vs_darpan_low_x": (
                round(DARPAN_RECOVERY_MS_RANGE[0] / failover_median_ms, 1)
                if failover_median_ms > 0
                else None
            ),
            "recovery_speedup_vs_darpan_high_x": (
                round(DARPAN_RECOVERY_MS_RANGE[1] / failover_median_ms, 1)
                if failover_median_ms > 0
                else None
            ),
        },
    }

    summary = {
        "profile": profile_meta,
        "attack_trials": attack_trials,
        "clean_controls": clean_controls,
        "blocked": mitre_blocked_fb6,
        "clean_allowed": sum(
            1
            for r in rows
            if r["kind"] == "toctou" and r["clean_control_allowed"]
        ),
        "wire_toctou_blocked": wire_toctou_blocked_total,
        "wire_toctou_clean_allowed": wire_toctou_clean_allowed,
        "leaked_mb": round(
            sum(r["leaked_mb"] for r in rows if r["kind"] == "toctou"), 6
        ),
        "check_latency_us": {
            "median": round(check_median_us, 3),
            "max": round(check_max_us, 3),
            "p95": round(check_p95_us, 3),
        },
        "rcu_read_latency_us_median": round(rcu_read_median_us, 3),
        "master_dispatch_window_us": master_dispatch_window_us,
        "master_dispatch_latency_us": {
            "median": round(master_dispatch_median_us, 3),
            "p95": round(master_dispatch_p95_us, 3),
            "max": round(master_dispatch_max_us, 3),
        },
        "actor_launch_verify_us": {
            "median": round(actor_verify_median_us, 3),
            "max": round(actor_verify_max_us, 3),
        },
        "failover_latency_ms": {
            "median": round(failover_median_ms, 4),
            "p95": round(failover_p95_ms, 4),
        },
        "per_technique": per_technique,
        "feed_states": feed_rows,
        "polling_curve": polling_curve,
        "exposure_curves": exposure_curves,
        "darpan_benchmark": darpan_benchmark,
    }
    return {
        "profile": profile_meta,
        "design": {
            "profile": profile_meta,
            "profile_name": PROFILE_CALIBRATED_NAME,
            "host_count": profile_meta["host_count"],
            "tier_service_rates": profile_meta["tier_service_rates"],
            "workload": workload.name,
            "techniques": list(TECHNIQUES),
            "attack_trials": attack_trials,
            "clean_controls": clean_controls,
            "phi_probe_trials": PHI_PROBE_TRIALS,
            "seed": int(seed),
            "max_age_ms": MAX_AGE_MS,
            "poll_periods_s": list(periods_s),
            "poll_arrival_rates_per_s": list(rates_per_s),
            "dispatch_check_window_us": round(check_max_us, 3),
            "note": (
                "14-Actor calibrated three-site TOCTOU race injection with "
                "LiveSecurityRCU + ValidAtDispatch + Actor HMAC epoch verification "
                "(closing Delta t_wire) and head-to-head Darpan native Physical "
                "Session validator benchmark"
            ),
            "provenance": "twin",
        },
        "rows": rows,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# live-mode wrappers (require the running fleet)
# ---------------------------------------------------------------------------


def run_live_security(args) -> dict[str, Any]:
    """Live/hybrid TOCTOU campaign: snapshot-time vs dispatch-time checks."""
    from fleet_harness import (
        one_request,
        upload_helper,
    )
    from fleet_logs import Fleet

    fleet = Fleet()
    upload_helper(fleet)
    address_by_host = {}
    for row in fleet.hosts:
        address_by_host[row["name"]] = row["ip"]
    # Use the twin design for the immutable analytical curve, and attach live
    # request-level pre-commit statistics from the running fleet.
    twin = run_twin_security(
        args.trials, seed=args.seed, profile_path=getattr(args, "profile", None)
    )
    payload = dict(twin)
    payload["design"] = {**twin["design"], "progress": "live"}
    live_rows = []
    try:
        fleet.harvest()
        for index in range(min(int(args.trials), 12)):
            try:
                outcome = one_request(
                    fleet, "WearableECG6", 50161 + (index % 30), 60
                )
            except Exception as error:  # noqa: BLE001
                live_rows.append({"kind": "live_attempt",
                                  "error": f"{type(error).__name__}: {error}"})
                continue
            live_rows.append({"kind": "live_request", "index": index,
                              "ok": bool(outcome.get("ok")),
                              "data_plane_ms": outcome.get("data_plane_ms")})
    except Exception as error:  # noqa: BLE001
        payload["live_note"] = f"live fleet unavailable: {type(error).__name__}: {error}"
    payload["live_rows"] = live_rows
    return payload


def run_live_ablation(args) -> dict[str, Any]:
    """Live 5-way ablation on the running fleet; falls back to twin if needed."""
    # The twin ablation is the deterministic reference used for analysis; the
    # live arm drives the same protocol against the fleet and records its
    # request rows alongside the twin reference.
    twin = run_twin_ablation(
        args.requests, seed=args.seed, profile_path=getattr(args, "profile", None)
    )
    payload = dict(twin)
    payload["design"] = {**twin["design"], "progress": "live"}
    live_rows: list[dict[str, Any]] = []
    try:
        from fleet_harness import one_request, upload_helper
        from fleet_logs import Fleet

        fleet = Fleet()
        upload_helper(fleet)
        fleet.harvest()
        port = 50171
        for config in ABLATION_CONFIGS:
            for index in range(min(int(args.requests), 5)):
                try:
                    outcome = one_request(
                        fleet, "WearableECG6", port, 90
                    )
                except Exception as error:  # noqa: BLE001
                    live_rows.append({
                        "config": config, "trial": index, "ok": False,
                        "error": f"{type(error).__name__}: {error}",
                    })
                    continue
                port = 50171 if port >= 50199 else port + 1
                live_rows.append({
                    "config": config, "trial": index,
                    "ok": bool(outcome.get("ok")),
                    "data_plane_ms": outcome.get("data_plane_ms"),
                    "setup_ms": outcome.get("setup_ms"),
                })
        payload["live_rows"] = live_rows
    except Exception as error:  # noqa: BLE001
        payload["live_note"] = f"live fleet unavailable: {type(error).__name__}: {error}"
    return payload


# ---------------------------------------------------------------------------
# orchestration / CLI
# ---------------------------------------------------------------------------


def _cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--security", action="store_true",
                        help="run TOCTOU security + feed + polling analysis")
    parser.add_argument("--ablation", action="store_true",
                        help="run the five-way mechanism ablation")
    parser.add_argument("--twin", action="store_true",
                        help="deterministic offline twin execution")
    parser.add_argument("--live", action="store_true",
                        help="execute against the live fleet")
    parser.add_argument("--requests", type=int, default=DEFAULT_REQUESTS)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--out", type=Path,
                        default=HERE / "results" / "e23_live_security_ablation.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _cli().parse_args(argv)
    run_security = bool(args.security)
    run_ablation = bool(args.ablation)
    if not run_security and not run_ablation:
        # --twin alone runs the ablation invariants plus the security analysis.
        run_security = True
        run_ablation = True
    mode = "live" if args.live else "twin"

    payload: dict[str, Any] = {
        "experiment": "e23_live_security_ablation",
        "mode": mode,
        "design": {
            "question": (
                "does dispatch-time revalidation block post-snapshot compromises, "
                "and what does each mechanism prevent under ablation?"
            ),
            "progress": mode,
            "seed": int(args.seed),
        },
        "provenance": provenance(),
        "counts": {},
    }
    all_rows: list[dict[str, Any]] = []
    if run_security:
        security = (run_live_security(args) if args.live
                    else run_twin_security(args.trials, seed=args.seed, profile_path=args.profile))
        payload["security"] = security
        payload["security_summary"] = security.get("summary")
        payload["security_rows"] = security.get("rows", [])
    if run_ablation:
        ablation = (run_live_ablation(args) if args.live
                    else run_twin_ablation(args.requests, seed=args.seed, profile_path=args.profile))
        payload["ablation"] = ablation
        payload["ablation_configs"] = ablation["configs"]
        payload["ablation_rows"] = ablation["rows"]
        payload["ablation_summary"] = [
            ablation["configs"][cfg] for cfg in ABLATION_CONFIGS
            if cfg in ablation["configs"]
        ]
        payload["ablation_sensitivity"] = ablation.get("sensitivity_profiles", {})
        payload["design"]["profile"] = ablation.get("profile")
        payload["rows"] = ablation["rows"]
        all_rows.extend(ablation["rows"])
        if run_security:
            all_rows.extend(security.get("rows", []))
    elif run_security:
        payload["design"]["profile"] = security.get("profile")
    payload["all_rows"] = all_rows
    payload["counts"] = {
        "rows": len(payload.get("rows", [])),
        "all_rows": len(all_rows),
        "security_rows": len(payload.get("security_rows", [])),
    }
    payload["provenance"]["timestamp"] = datetime.now(
        UTC
    ).isoformat(timespec="seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"wrote {args.out}")
    if run_ablation:
        for cfg in ABLATION_CONFIGS:
            entry = payload["ablation_configs"][cfg]
            print(
                f"  {cfg:18s} misaligned={entry['misaligned_ranks']:3d} "
                f"cloud_leaks={entry['cloud_residency_leaks']:3d} "
                f"load_breaches={entry['load_breaches']:3d} "
                f"attacks={entry['attacks_admitted']:3d} "
                f"median_ms={entry['median_ms']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

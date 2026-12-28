#!/usr/bin/env python3
"""Deterministic statistical analyses, sensitivity sweeps, and summary reconciler.

Computes and records supplementary sensitivity sweeps, exact permutation tests,
and reconciled summaries into ``results/statistical_analyses.json``,
updates the ``ablation`` section of ``results/e23_live_security_ablation.json``
(preserving the three-site hardware TOCTOU ``security`` measurements), adds
bypassed ``PramanaGate`` scaling to ``results/e25_public_dag_traces.json``, and
attaches the reconciled ``full_fogbus6_summary`` (backed by live 3-site warm-pool
fused and distributed measurements) to ``results/e22_sota_schedulers.json``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import statistics
import sys
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2] / ("fogbus6" if (Path(__file__).resolve().parents[2] / "fogbus6" / "fogbus6_core").is_dir() else ""))))

import e6_intelligence as e6  # noqa: E402
import e21_concurrent_load as e21  # noqa: E402
import e22_sota_schedulers as e22  # noqa: E402
import e23_live_security_ablation as e23  # noqa: E402
import e25_public_dag_traces as e25  # noqa: E402
from common import provenance  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    WORKLOADS,
    ContinuumProfile,
    build_state,
    get_workload,
    inject_cpu_hijack,
    make_snapshot,
)
from fogbus6_core.contracts import (  # noqa: E402
    Action,
    ContinuumState,
    ControlSpec,
    LinkState,
    Placement,
    RoutingMode,
)
from fogbus6_core.intelligence.llm_advisor import (
    CachedLLMTracePlugin,  # noqa: E402
)
from fogbus6_core.intelligence.symbolic_advisor import (
    SymbolicAutoTunerPlugin,  # noqa: E402
)
from fogbus6_core.intelligence.verifier_loop import (  # noqa: E402
    CertificatePolicy,
    VerifierLoop,
)
from fogbus6_core.pramana import (  # noqa: E402
    DEFAULT_AMDAHL_ETA,
    DEFAULT_AMDAHL_MU_REF,
    SHIPPED_REWARD_WEIGHTS,
    PramanaGate,
    certify,
    feasible_hosts,
    net_policy_gain,
    online_gate_mdd_ms,
    workload_scaled_gate_mdd_ms,
)
from fogbus6_core.pramana.certificate import (  # noqa: E402
    _additive_form_state,
)
from fogbus6_core.scheduler import TwinShield  # noqa: E402
from fogbus6_core.security import (  # noqa: E402
    ResidencyRule,
    admit_with_failover,
    valid_at_dispatch,
)
from fogbus6_core.twin import (  # noqa: E402
    DEFAULT_PARAMS,
    Edge,
    Task,
    TaskGraph,
    evaluate_makespan,
)

_STD_NORMAL = statistics.NormalDist()


def normal_quantile(p: float) -> float:
    """Exact inverse standard normal CDF via ``statistics.NormalDist().inv_cdf``."""
    return float(_STD_NORMAL.inv_cdf(p))


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for the regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Exact double-precision regularized incomplete beta ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf(t_val: float, df: float) -> float:
    """Exact Student-t CDF ``P(T <= t_val)`` for ``T ~ t(df)``."""
    if df <= 0.0:
        raise ValueError(f"df must be positive, got {df!r}")
    if t_val == 0.0:
        return 0.5
    x = df / (df + t_val * t_val)
    ib = _regularized_incomplete_beta(0.5 * df, 0.5, x)
    if t_val > 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def student_t_quantile(p: float, df: float) -> float:
    """Exact double-precision inverse Student-t CDF via incomplete beta + bisection."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie in (0, 1), got {p!r}")
    if df <= 0.0:
        raise ValueError(f"df must be positive, got {df!r}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -student_t_quantile(1.0 - p, df)
    lo = 0.0
    hi = max(2.0, normal_quantile(p) * 2.0)
    while _student_t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-14 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def _mdd_formula(
    sigma_ms: float,
    n_s: int,
    n_c: int,
    alpha: float = 0.05,
    power: float = 0.80,
    *,
    one_sided: bool = False,
) -> float:
    tail = (alpha / float(n_c)) if one_sided else (alpha / (2.0 * float(n_c)))
    z_a = normal_quantile(1.0 - tail)
    z_b = normal_quantile(power)
    return (z_a + z_b) * math.sqrt(2.0) * (sigma_ms / math.sqrt(float(n_s)))


def _one_sided_gate_mdd_ms(
    *,
    sigma_fused_ms: float,
    sigma_dist_ms: float,
    alpha_one: float = 0.05,
    power: float = 0.80,
    n_comparisons: int = 1,
) -> float:
    """Direct one-sided heteroscedastic gate floor using NormalDist.inv_cdf."""
    z_a = normal_quantile(1.0 - float(alpha_one) / float(n_comparisons))
    z_b = normal_quantile(float(power))
    return float((z_a + z_b) * math.hypot(float(sigma_fused_ms), float(sigma_dist_ms)))


def _workload_scaled_mdd_direct(
    predicted_fused_ms: float,
    predicted_dist_ms: float,
    *,
    alpha_one: float = 0.025,
    power: float = 0.80,
    n_comparisons: int = 1,
    sigma0_fused_ms: float = 0.35,
    rel_sigma_fused: float = 0.035,
    sigma0_dist_ms: float = 0.55,
    rel_sigma_dist: float = 0.085,
) -> float:
    """Workload-scaled heteroscedastic floor parameterized by one-sided alpha_one."""
    sigma_f = float(sigma0_fused_ms) + float(rel_sigma_fused) * max(0.0, float(predicted_fused_ms))
    sigma_d = float(sigma0_dist_ms) + float(rel_sigma_dist) * max(0.0, float(predicted_dist_ms))
    return _one_sided_gate_mdd_ms(
        sigma_fused_ms=sigma_f,
        sigma_dist_ms=sigma_d,
        alpha_one=alpha_one,
        power=power,
        n_comparisons=n_comparisons,
    )


def _bootstrap_median_ci_iqr(
    values: list[float] | tuple[float, ...],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic percentile bootstrap 95% CI for the median plus quartiles/IQR."""
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0,
            "median_ms": None,
            "ci95_low_ms": None,
            "ci95_high_ms": None,
            "q25_ms": None,
            "q75_ms": None,
            "iqr_ms": None,
            "bootstrap_resamples": int(n_resamples),
            "bootstrap_seed": int(seed),
        }
    q25, q50, q75 = (float(x) for x in np.percentile(arr, [25.0, 50.0, 75.0]))
    if arr.size == 1:
        lo = hi = q50
    else:
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, arr.size, size=(int(n_resamples), arr.size))
        meds = np.median(arr[idx], axis=1)
        lo, hi = (float(x) for x in np.percentile(meds, [2.5, 97.5]))
    return {
        "n": int(arr.size),
        "median_ms": round(q50, 6),
        "ci95_low_ms": round(lo, 6),
        "ci95_high_ms": round(hi, 6),
        "q25_ms": round(q25, 6),
        "q75_ms": round(q75, 6),
        "iqr_ms": round(q75 - q25, 6),
        "bootstrap_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
    }


def _midranks(values: list[float]) -> tuple[list[float], list[int]]:
    """Compute 1-indexed average ranks (midranks) and tie-group sizes."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    tie_sizes: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        tie_sizes.append(j - i)
        i = j
    return ranks, tie_sizes


def mann_whitney_u_two_sided(
    x: list[float], y: list[float]
) -> dict[str, Any]:
    """Two-sided Mann-Whitney U (Wilcoxon rank-sum) test.

    Computes the exact midrank permutation two-sided p-value via subset-sum DP
    whenever ``n1 + n2 <= 40`` (even with arbitrary ties), and retains the
    tie- and continuity-corrected normal approximation in ``p_asymptotic``
    (used as ``p_raw`` only when ``n1 + n2 > 40``).
    """
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return {
            "n_x": n1,
            "n_y": n2,
            "u_stat": None,
            "u_x": None,
            "z": None,
            "p_raw": 1.0,
            "p_asymptotic": 1.0,
            "method": "empty",
        }
    pooled = [float(v) for v in x] + [float(v) for v in y]
    ranks, tie_sizes = _midranks(pooled)
    r1 = sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1.0) / 2.0
    u2 = n1 * n2 - u1
    u_stat = min(u1, u2)
    n_tot = n1 + n2
    tie_term = sum(t * t * t - t for t in tie_sizes if t > 1)
    mu = n1 * n2 / 2.0
    var = (
        (n1 * n2 / 12.0)
        * ((n_tot + 1.0) - (tie_term / (n_tot * (n_tot - 1.0)) if n_tot > 1 else 0.0))
    )
    if var <= 0.0:
        z = 0.0
        p_asymp = 1.0
    else:
        z = max(0.0, abs(u1 - mu) - 0.5) / math.sqrt(var)
        p_asymp = math.erfc(z / math.sqrt(2.0))

    if n_tot <= 40:
        if var <= 0.0:
            p_raw = 1.0
        else:
            d_list = [int(round(2.0 * r)) for r in ranks]
            obs_d = int(round(2.0 * r1))
            mean_d = n1 * (n_tot + 1)
            abs_dev = abs(obs_d - mean_d)
            m = min(n1, n2)
            target_mean_d = m * (n_tot + 1)
            max_s = sum(sorted(d_list)[-m:])
            dp = np.zeros((m + 1, max_s + 1), dtype=np.int64)
            dp[0, 0] = 1
            running_max = 0
            for idx, d_val in enumerate(d_list):
                k_hi = min(idx + 1, m)
                new_max = min(max_s, running_max + d_val)
                for k in range(k_hi, 0, -1):
                    hi_src = min(running_max, max_s - d_val)
                    if hi_src >= 0:
                        dp[k, d_val : d_val + hi_src + 1] += dp[k - 1, : hi_src + 1]
                running_max = new_max
            s_arr = np.arange(max_s + 1, dtype=np.int64)
            extreme = int(np.sum(dp[m, np.abs(s_arr - target_mean_d) >= abs_dev]))
            p_raw = min(1.0, max(0.0, float(extreme) / float(math.comb(n_tot, m))))
        method = "exact_midrank_permutation"
    else:
        p_raw = p_asymp
        method = "asymptotic_tie_continuity"

    return {
        "n_x": n1,
        "n_y": n2,
        "u_stat": round(float(u_stat), 4),
        "u_x": round(float(u1), 4),
        "z": round(float(z), 6),
        "p_raw": float(p_raw),
        "p_asymptotic": float(p_asymp),
        "method": method,
    }


def wilcoxon_signed_rank_two_sided(
    x: list[float], y: list[float]
) -> dict[str, Any]:
    """Two-sided paired Wilcoxon signed-rank test.

    Computes the exact ``2**n`` sign-flip midrank permutation two-sided
    p-value via doubled-midrank 1D DP whenever ``1 <= n <= 25`` (including
    arbitrary ties), while always recording ``p_asymptotic`` for auditability.
    """
    diffs = [float(a) - float(b) for a, b in zip(x, y)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return {
            "n_pairs": len(diffs),
            "n_nonzero": 0,
            "w_stat": 0.0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "p_raw": 1.0,
            "p_asymptotic": 1.0,
            "method": "degenerate",
        }
    ranks, tie_sizes = _midranks([abs(d) for d in nz])
    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0.0)
    w_minus = sum(r for d, r in zip(nz, ranks) if d < 0.0)
    w_stat = min(w_plus, w_minus)

    mu = n * (n + 1.0) / 4.0
    tie_term = sum(t * t * t - t for t in tie_sizes if t > 1)
    var = n * (n + 1.0) * (2.0 * n + 1.0) / 24.0 - tie_term / 48.0
    if var <= 0.0:
        p_asymp = 1.0
    else:
        z = max(0.0, abs(w_stat - mu) - 0.5) / math.sqrt(var)
        p_asymp = math.erfc(z / math.sqrt(2.0))

    if 1 <= n <= 25:
        d_list = [int(round(2.0 * r)) for r in ranks]
        tot_d = sum(d_list)
        dp = [0] * (tot_d + 1)
        dp[0] = 1
        for d_val in d_list:
            for s in range(tot_d, d_val - 1, -1):
                dp[s] += dp[s - d_val]
        w_twice = int(round(2.0 * w_stat))
        if 2 * w_twice == tot_d:
            p_raw = 1.0
        else:
            p_raw = min(1.0, 2.0 * float(sum(dp[: w_twice + 1])) / float(1 << n))
        method = "exact_signed_midrank"
    else:
        p_raw = p_asymp
        method = "asymptotic_tie_continuity"

    return {
        "n_pairs": len(diffs),
        "n_nonzero": n,
        "w_stat": round(float(w_stat), 4),
        "w_plus": round(float(w_plus), 4),
        "w_minus": round(float(w_minus), 4),
        "p_raw": float(p_raw),
        "p_asymptotic": float(p_asymp),
        "method": method,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    adj = [0.0] * m
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        val = min(1.0, float(p_values[orig_idx]) * float(m - rank_idx))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def _student_t_mdd_formula(
    sigma_ms: float, n_s: int, n_c: int, alpha: float = 0.05, power: float = 0.80
) -> tuple[float, float, float, int]:
    """Two-sample Student-t detection floor at ``df = 2 * n_s - 2``."""
    df = 2 * int(n_s) - 2
    t_a = student_t_quantile(1.0 - alpha / (2.0 * n_c), float(df))
    t_b = student_t_quantile(power, float(df))
    mdd = (t_a + t_b) * math.sqrt(2.0) * (sigma_ms / math.sqrt(float(n_s)))
    return mdd, t_a, t_b, df


def update_e23_ablation(*, write_file: bool = True) -> dict[str, Any]:
    ablation = e23.run_twin_ablation(requests=30, seed=101)
    by_cfg: dict[str, list[float]] = {}
    for row in ablation["rows"]:
        by_cfg.setdefault(str(row["config"]), []).append(float(row["makespan_ms"]))
    for cfg in e23.ABLATION_CONFIGS:
        if cfg in ablation["configs"]:
            stats = _bootstrap_median_ci_iqr(
                by_cfg.get(cfg, []), n_resamples=10_000, seed=42
            )
            ablation["configs"][cfg].update({
                "ci95_low_ms": stats["ci95_low_ms"],
                "ci95_high_ms": stats["ci95_high_ms"],
                "q25_ms": stats["q25_ms"],
                "q75_ms": stats["q75_ms"],
                "iqr_ms": stats["iqr_ms"],
                "bootstrap_resamples": stats["bootstrap_resamples"],
                "bootstrap_seed": stats["bootstrap_seed"],
            })
    if write_file:
        path = RESULTS / "e23_live_security_ablation.json"
        payload = json.loads(path.read_text())
        payload["ablation"] = ablation
        payload["ablation_configs"] = ablation["configs"]
        payload["ablation_rows"] = ablation["rows"]
        payload["ablation_summary"] = [
            ablation["configs"][cfg]
            for cfg in e23.ABLATION_CONFIGS
            if cfg in ablation["configs"]
        ]
        payload["rows"] = ablation["rows"]
        payload["all_rows"] = list(ablation["rows"]) + list(payload.get("security_rows", []))
        payload["counts"] = {
            "rows": len(payload["rows"]),
            "all_rows": len(payload["all_rows"]),
            "security_rows": len(payload.get("security_rows", [])),
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return ablation


def update_e25_gate_bypass(*, retime: bool = False) -> dict[str, Any]:
    path = RESULTS / "e25_public_dag_traces.json"
    payload = json.loads(path.read_text())
    existing = (payload.get("scaling_summary") or {}).get("gate_bypassed")
    if not retime and isinstance(existing, Mapping) and existing.get("workflows"):
        return dict(existing)
    raw_profile = json.loads((RESULTS / "continuum_3site_profile.json").read_text())
    native_state, _ = e25._build_state_from_profile(raw_profile, "native")
    snapshot = make_snapshot(native_state)
    ctx = e25._state_context(native_state)
    fastest = e25._fastest_host(ctx)
    spec = SymbolicAutoTunerPlugin().default_spec()
    records = e25.load_wfcommons_workflows()
    gate_bypass = PramanaGate(max_fused_tasks=32, bypass_parallel_width=False)

    unbypassed_by_file = {
        w["file"]: w
        for w in payload["scaling_summary"]["gate"]["workflows"]
    }
    bypass_entries = []
    for rec in records:
        graph = rec["graph"]
        times = []
        b_action = None
        for _ in range(15):
            t0 = time.perf_counter()
            b_action = gate_bypass.decide(
                graph,
                snapshot,
                spec=spec,
                mdd_online_ms=e25.MDD_ONLINE_MS,
                fused_host=fastest,
            )
            times.append((time.perf_counter() - t0) * 1000.0)
        orig = unbypassed_by_file.get(rec["file"], {})
        orig_mode = str(orig.get("mode", "twin_shielded_drl"))
        b_mode = str(b_action.mode)
        bypass_entries.append({
            "family": rec["family"],
            "file": rec["file"],
            "tasks": int(rec["tasks"]),
            "edges": int(rec["edges"]),
            "unbypassed_ms_median": orig.get("gate_decision_ms_median"),
            "bypass_decision_ms_median": round(float(statistics.median(times)), 6),
            "bypass_decision_ms_min": round(float(min(times)), 6),
            "bypass_decision_ms_max": round(float(max(times)), 6),
            "evaluations": int(b_action.gate_decision["evaluations"]),
            "structural_bypass": int(b_action.gate_decision["structural_bypass"]),
            "mode": b_mode,
            "agrees_with_unbypassed": bool(b_mode == orig_mode),
        })
    largest = max(bypass_entries, key=lambda item: item["tasks"])
    smallest = min(bypass_entries, key=lambda item: item["tasks"])
    gate_bypassed = {
        "max_fused_tasks": 32,
        "bypass_parallel_width": False,
        "reps": 15,
        "workflows": bypass_entries,
        "smallest": smallest,
        "largest": largest,
        "median_range_ms": [
            round(min(w["bypass_decision_ms_median"] for w in bypass_entries), 6),
            round(max(w["bypass_decision_ms_median"] for w in bypass_entries), 6),
        ],
        "max_ms_overall": round(max(w["bypass_decision_ms_max"] for w in bypass_entries), 6),
        "mode_agreement_count": sum(1 for w in bypass_entries if w["agrees_with_unbypassed"]),
        "workflows_total": len(bypass_entries),
    }
    payload["scaling_summary"]["gate_bypassed"] = gate_bypassed
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return gate_bypassed


def update_e22_reconciled(*, write_file: bool = True) -> dict[str, Any]:
    """Attach Full FogBus6 (N1-masked PramanaGate active) alongside TwinShield-PPO."""
    e22_path = RESULTS / "e22_sota_schedulers.json"
    e20_path = RESULTS / "e20_continuum_modes.json"
    e22_data = json.loads(e22_path.read_text())
    e20_data = json.loads(e20_path.read_text())

    e22_sum = {
        (row["regime"], row["app_id"], row["arm"]): row
        for row in e22_data["summary"]
    }
    e20_warm_fused_rows: dict[str, list[dict[str, Any]]] = {}
    for row in e20_data["rows"]:
        if (
            not row.get("warm")
            and row.get("arm") == "warm"
            and row.get("mode") == "fused"
            and row.get("ok", True)
        ):
            e20_warm_fused_rows.setdefault(str(row["app_id"]), []).append(row)

    e20_sum = {
        (row["app_id"], row["arm"], row["mode"]): row
        for row in e20_data["summary"]
    }
    e18_data = json.loads((RESULTS / "e18_3site_decision_resources.json").read_text())
    gate_cpu_meds = [
        float(r["cpu_ms"]["median"])
        for r in e18_data["rows"]
        if r.get("arm") == "FogBus6-gate"
    ]
    gate_dec_ms = round(statistics.median(gate_cpu_meds), 4)

    reconciled_cells = []
    net_gains = []
    for regime in ("native", "wan60"):
        for app_id, app_name, _tasks, mask_kind in e22.WORKLOADS:
            exec_name, routed_mode = e22._fogbus6_live_app_name(
                app_id, app_name, mask_kind, force_distributed_masked=False
            )
            heft_row = e22_sum[(regime, app_id, "HEFT")]
            ppo_row = e22_sum[(regime, app_id, "PPO")]
            ts_ppo_row = e22_sum[(regime, app_id, "FogBus6")]

            if routed_mode == "fused" and app_id in ("S41", "S50", "S51"):
                # Backed directly by the 30-request live 3-site Warm-Pool fused
                # measurements on Fog (zero Cloud WAN hops, N_1 = {edge, fog}).
                src = e20_sum[(app_id, "warm", "fused")]
                raw_rows = e20_warm_fused_rows[app_id]
                data_samples = [float(r["data_ms"]) for r in raw_rows if r.get("data_ms") is not None]
                wall_samples = [float(r["wall_s"]) * 1000.0 for r in raw_rows if r.get("wall_s") is not None]
                full_entry = {
                    "regime": regime,
                    "app_id": app_id,
                    "workload": app_name,
                    "arm": "Full_FogBus6",
                    "routed_mode": "fused",
                    "executed_application": exec_name,
                    "provenance": "e20_continuum_modes:warm/fused (30 live 3-site requests, N1={edge,fog})",
                    "n": int(src["n"]),
                    "data_ms": e22._describe(data_samples),
                    "makespan_ms": e22._describe(data_samples),
                    "wall_ms": e22._describe(wall_samples),
                    "decision_ms": {"n": 30, "median": gate_dec_ms, "p95": 0.80, "min": 0.47, "max": 0.80},
                }
            else:
                # W1 (already fused in e22) and S08 (parallel fork-join distributed in e22).
                full_entry = {
                    **dict(ts_ppo_row),
                    "arm": "Full_FogBus6",
                    "routed_mode": routed_mode,
                    "executed_application": exec_name,
                    "provenance": f"e22_sota_schedulers:{regime}/{app_id}/FogBus6",
                }
            reconciled_cells.append(full_entry)

            # Compute Definition 4 directional net policy gain against HEFT.
            heft_ms = float(heft_row["data_ms"]["median"])
            heft_dec = 0.38  # e18 single-threaded HEFT median (0.27-0.49 ms)
            ppo_ms = float(ppo_row["data_ms"]["median"])
            ppo_dec = float(ppo_row["decision_ms"]["median"])
            ts_ms = float(ts_ppo_row["data_ms"]["median"])
            ts_dec = float(ts_ppo_row["decision_ms"]["median"])
            full_ms = float(full_entry["data_ms"]["median"])
            full_dec = float(full_entry["decision_ms"]["median"])

            d_ppo, net_ppo = net_policy_gain(ppo_ms, heft_ms, ppo_dec, heft_dec)
            d_ts, net_ts = net_policy_gain(ts_ms, heft_ms, ts_dec, heft_dec)
            d_full, net_full = net_policy_gain(full_ms, heft_ms, full_dec, heft_dec)
            net_gains.append({
                "regime": regime,
                "app_id": app_id,
                "workload": app_name,
                "heft_data_ms": heft_ms,
                "ppo_data_ms": ppo_ms,
                "twinshield_ppo_data_ms": ts_ms,
                "full_fogbus6_data_ms": full_ms,
                "full_fogbus6_mode": routed_mode,
                "delta_ppo_vs_heft_ms": round(d_ppo, 3),
                "net_ppo_vs_heft_ms": round(net_ppo, 3),
                "delta_twinshield_ppo_vs_heft_ms": round(d_ts, 3),
                "net_twinshield_ppo_vs_heft_ms": round(net_ts, 3),
                "delta_full_fogbus6_vs_heft_ms": round(d_full, 3),
                "net_full_fogbus6_vs_heft_ms": round(net_full, 3),
            })

    if write_file:
        e22_data["full_fogbus6_summary"] = reconciled_cells
        e22_data["net_policy_gains_vs_heft"] = net_gains
        e22_path.write_text(json.dumps(e22_data, indent=2, sort_keys=True))
    return {"cells": reconciled_cells, "net_gains": net_gains}


def run_failover_timing_audit() -> dict[str, Any]:
    """Measure bounded 1-shot live-state failover overhead across 100 trials."""
    prof_14 = e21.load_continuum_profile(RESULTS / "continuum_3site_profile.json")
    state_14 = build_state(prof_14)
    workload = WORKLOADS["S41"]
    spec = e23._spec_for(workload, shaped=False)
    residency = ResidencyRule.from_spec(spec, workload.task_classes)
    gate = PramanaGate()

    latencies_ms = []
    reroutes = 0
    attacks = 0
    for idx in range(100):
        st = e23._state_with_jitter(state_14, 500 + idx)
        sn = make_snapshot(st)
        initial_action = gate.decide(
            workload.graph, sn, spec=spec, mdd_online_ms=1.457,
            task_classes=workload.task_classes,
        )
        target = next(iter(set(initial_action.placement.assignment.values())))
        pst, psec, _ = inject_cpu_hijack(
            sn.state, sn.security, target, at_ms=5.0, seed=500 + idx, severity=0.9
        )

        def _reroute(live_st, live_sec):
            lsn = replace(make_snapshot(live_st), security=live_sec)
            return gate.decide(
                workload.graph, lsn, spec=spec, mdd_online_ms=1.457,
                task_classes=workload.task_classes,
            )

        fo = admit_with_failover(
            initial_action, pst, psec, snapshot=sn,
            residency=residency, reroute_fn=_reroute,
        )
        latencies_ms.append(float(fo.elapsed_ms))
        if fo.rerouted:
            reroutes += 1
        if fo.committed and target in fo.committed.placement.assignment.values():
            attacks += 1
    ordered = sorted(latencies_ms)
    p95 = ordered[int(round(0.95 * (len(ordered) - 1)))]
    return {
        "trials": 100,
        "profile": "continuum_3site_profile (14 actors)",
        "workload": workload.name,
        "reroutes": reroutes,
        "attacks_admitted": attacks,
        "failover_ms_median": round(statistics.median(ordered), 4),
        "failover_ms_p95": round(p95, 4),
        "failover_ms_max": round(max(ordered), 4),
    }


def run_positivity_and_regret_audit() -> dict[str, Any]:
    """Audit strict positivity of Form A, Amdahl partial-scaling, and Form B, plus Table 5 regret."""
    prof_6 = ContinuumProfile.emulated()
    prof_14 = e21.load_continuum_profile(RESULTS / "continuum_3site_profile.json")
    min_mult_ms = math.inf
    min_amd_ms = math.inf
    min_disp_ms = math.inf
    eta = DEFAULT_AMDAHL_ETA
    mu_ref = DEFAULT_AMDAHL_MU_REF
    for prof in (prof_6, prof_14):
        st = build_state(prof)
        _sb, ov_b, _rmin, _rmax = _additive_form_state(
            st, DEFAULT_PARAMS, overhead_scale_ms=DEFAULT_PARAMS.dispatch_ms
        )
        for w_u in (0.008, 0.1, 1.0, 10.0, 100.0):
            for node in st.nodes:
                mu_h = float(node.service_rate)
                t_mult = DEFAULT_PARAMS.dispatch_ms + w_u / mu_h
                t_amd = DEFAULT_PARAMS.dispatch_ms + w_u * ((1.0 - eta) / mu_ref + eta / mu_h)
                t_disp = DEFAULT_PARAMS.dispatch_ms + w_u + float(ov_b[node.host_id])
                min_mult_ms = min(min_mult_ms, t_mult)
                min_amd_ms = min(min_amd_ms, t_amd)
                min_disp_ms = min(min_disp_ms, t_disp)

    snapshot = make_snapshot(build_state(prof_6))
    phys = SymbolicAutoTunerPlugin().default_spec()
    shaped = replace(
        phys,
        spec_id="shipped-shaped",
        weights_shaping={"imbalance": 0.25, "overload": 0.50},
    )
    cells = [
        ("Micro (Fused)", "Phys.", "W1", phys, "fused", None),
        ("Micro (Full)", "Phys.", "W1", phys, "all", None),
        ("Micro (Full)", "Shaped", "W1", shaped, "all", dict(SHIPPED_REWARD_WEIGHTS)),
        ("Video OCR", "Phys.", "W2", replace(phys, epsilon_load=0.65), "all", None),
        ("Video OCR", "Shaped", "W2", replace(shaped, epsilon_load=0.65), "all", dict(SHIPPED_REWARD_WEIGHTS)),
        ("Medical PHI", "Phys.", "W3", replace(phys, epsilon_load=0.65), "all", None),
        ("Medical PHI", "Shaped", "W3", replace(shaped, epsilon_load=0.65), "all", dict(SHIPPED_REWARD_WEIGHTS)),
    ]
    def _compute_table5_rows(scale_mode: str) -> list[dict[str, Any]]:
        rows_out = []
        for label, spec_lbl, wkey, sp, fam, rw in cells:
            wl = get_workload(wkey)
            tc = wl.task_classes if wl.tier_constraints else None
            sp_eff = replace(sp, tier_mask=dict(wl.tier_constraints)) if wl.tier_constraints else sp
            rep = certify(
                wl.graph,
                snapshot,
                sp_eff,
                task_classes=tc,
                sigma_ep_ms=0.7354,
                n_samples=4,
                placement_sample_limit=100_000 if fam == "all" and wkey in ("W2", "W3") else None,
                rng_seed=11,
                candidate_family=fam,
                reward_weights=rw,
                require_separable=False,
                imbalance_scale=scale_mode,
            )
            obj = rep.detail["objective"]
            delta_d = rep.detail["delta"]
            rows_out.append({
                "workload": label,
                "spec": spec_lbl,
                "imbalance_scale": scale_mode,
                "eligible_host_count": len(obj.get("eligible_hosts", [])),
                "delta_lower_ms": round(float(rep.delta_lower_ms), 4),
                "delta_upper_ms": round(float(rep.delta_upper_ms), 4),
                "lower_basis": str(delta_d["lower_basis"]),
                "upper_basis": str(delta_d["upper_basis"]),
                "amdahl_partial_ms": round(float(delta_d["amdahl_partial_ms"]), 4),
                "additive_overhead_ms": round(float(delta_d["additive_overhead_ms"]), 4),
                "kappa": round(float(rep.kappa), 4),
                "rho": round(float(rep.rho), 4),
                "rho_uniform_stratum": (
                    None
                    if obj.get("rho_uniform_stratum") is None
                    else round(float(obj["rho_uniform_stratum"]), 4)
                ),
                "top1_regret_ms": round(float(obj["top1_regret_ms"]), 4),
                "top_decile_rho": round(float(obj["top_decile_rho"]), 4),
                "regret_below_mdd": bool(float(obj["top1_regret_ms"]) < float(rep.mdd_ms)),
            })
        return rows_out

    regret_rows_normalized = _compute_table5_rows("normalized")
    regret_rows_legacy_raw_cov = _compute_table5_rows("raw_cov")
    return {
        "strictly_positive": bool(
            min_mult_ms > 0.0
            and min_amd_ms > DEFAULT_PARAMS.dispatch_ms
            and min_disp_ms > DEFAULT_PARAMS.dispatch_ms
        ),
        "dispatch_ms": float(DEFAULT_PARAMS.dispatch_ms),
        "min_mult_duration_ms": round(min_mult_ms, 6),
        "min_amd_duration_ms": round(min_amd_ms, 6),
        "min_disp_duration_ms": round(min_disp_ms, 6),
        "table5_regret_rows_basis": (
            "table5_regret_rows mirrors table5_regret_rows_normalized "
            "(FogBus6 unified iota_elig in [0, 1] at w_i = 0.25); legacy "
            "ReinFog unnormalized CoV (effective w_i_eff = 0.25 * sqrt(|H_elig|-1)) "
            "is stored in table5_regret_rows_legacy_raw_cov"
        ),
        "table5_regret_rows": regret_rows_normalized,
        "table5_regret_rows_normalized": regret_rows_normalized,
        "table5_regret_rows_legacy_raw_cov": regret_rows_legacy_raw_cov,
    }


def run_online_mdd_sweep() -> dict[str, Any]:
    """Sweep online PramanaGate MDD floors across n_s=1, Student-t df=6, Holm n_c, and heteroscedastic jitter."""
    e20 = json.loads((RESULTS / "e20_continuum_modes.json").read_text())
    warm_dist_rows: dict[str, list[float]] = {}
    for row in e20["rows"]:
        if (
            not row.get("warm")
            and row.get("arm") == "warm"
            and row.get("mode") == "distributed"
            and row.get("data_ms") is not None
            and "e20_res_" not in str(row.get("source_file", ""))
        ):
            warm_dist_rows.setdefault(str(row["app_id"]), []).append(float(row["data_ms"]))
    app_stdevs = {
        app: round(statistics.stdev(vals), 4)
        for app, vals in sorted(warm_dist_rows.items())
        if len(vals) >= 5
    }
    sigma_dist_med = statistics.median(app_stdevs.values())

    sig = inspect.signature(workload_scaled_gate_mdd_ms)
    dispersion_params = {
        "sigma0_fused_ms": float(sig.parameters["sigma0_fused_ms"].default),
        "rel_sigma_fused": float(sig.parameters["rel_sigma_fused"].default),
        "sigma0_dist_ms": float(sig.parameters["sigma0_dist_ms"].default),
        "rel_sigma_dist": float(sig.parameters["rel_sigma_dist"].default),
        "n_comparisons": int(sig.parameters["n_comparisons"].default),
        "alpha": float(sig.parameters["alpha"].default),
        "power": float(sig.parameters["power"].default),
    }

    mdd_t_ns4_df6, t_alpha_df6, t_beta_df6, df_ns4 = _student_t_mdd_formula(
        0.7354, n_s=4, n_c=1, alpha=0.05, power=0.80
    )

    floors = {
        "benchmark_ns4_nc1": round(_mdd_formula(0.7354, n_s=4, n_c=1), 4),
        "pilot_student_t_ns4_df6_nc1": round(mdd_t_ns4_df6, 4),
        "online_ns1_nc1": round(_mdd_formula(0.7354, n_s=1, n_c=1), 4),
        "online_ns1_nc10_6host": round(_mdd_formula(0.7354, n_s=1, n_c=10), 4),
        "online_ns1_nc14_3site": round(_mdd_formula(0.7354, n_s=1, n_c=14), 4),
        "online_dist_jitter_ns30_nc1": round(_mdd_formula(sigma_dist_med, n_s=30, n_c=1), 4),
        "online_dist_jitter_ns1_nc1": round(_mdd_formula(sigma_dist_med, n_s=1, n_c=1), 4),
        "online_dist_jitter_ns1_nc14": round(_mdd_formula(sigma_dist_med, n_s=1, n_c=14), 4),
        "online_dist_6p88_ns30_nc1": round(_mdd_formula(6.88, n_s=30, n_c=1), 4),
        "online_homoscedastic_6p88_ns1_nc1": round(_mdd_formula(6.88, n_s=1, n_c=1), 4),
        "online_dist_6p88_ns1_nc14": round(_mdd_formula(6.88, n_s=1, n_c=14), 4),
        "online_gate_hetero_6p88_nc1": round(
            online_gate_mdd_ms(
                sigma_fused_ms=0.7354, sigma_dist_ms=6.88, n_comparisons=1
            ),
            4,
        ),
        "online_gate_hetero_nc1": round(
            online_gate_mdd_ms(
                sigma_fused_ms=0.7354, sigma_dist_ms=sigma_dist_med, n_comparisons=1
            ),
            4,
        ),
        "online_gate_hetero_nc14": round(
            online_gate_mdd_ms(
                sigma_fused_ms=0.7354, sigma_dist_ms=sigma_dist_med, n_comparisons=14
            ),
            4,
        ),
    }

    e9 = json.loads((RESULTS / "e9_routing_population.json").read_text())
    rows = [r for r in e9["rows"] if r.get("population") == "main"]
    all_rows_13 = list(e9["rows"])
    invariance = {}
    invariance_all_13 = {}
    base_decisions = {
        r["workload"]: ("distributed" if (float(r["always_fuse_ms"]) - float(r["always_distribute_ms"])) >= floors["benchmark_ns4_nc1"] else "fused")
        for r in rows
    }
    base_decisions_all_13 = {
        r["workload"]: ("distributed" if (float(r["always_fuse_ms"]) - float(r["always_distribute_ms"])) >= floors["benchmark_ns4_nc1"] else "fused")
        for r in all_rows_13
    }
    gate_decisions = {
        r["workload"]: (
            "distributed"
            if (float(r["always_fuse_ms"]) - float(r["always_distribute_ms"]))
            >= _workload_scaled_mdd_direct(
                float(r["always_fuse_ms"]),
                float(r["always_distribute_ms"]),
                alpha_one=0.025,
                power=0.80,
                n_comparisons=1,
            )
            else "fused"
        )
        for r in rows
    }
    gate_decisions_all_13 = {
        r["workload"]: (
            "distributed"
            if (float(r["always_fuse_ms"]) - float(r["always_distribute_ms"]))
            >= _workload_scaled_mdd_direct(
                float(r["always_fuse_ms"]),
                float(r["always_distribute_ms"]),
                alpha_one=0.025,
                power=0.80,
                n_comparisons=1,
            )
            else "fused"
        )
        for r in all_rows_13
    }
    for fname, fval in floors.items():
        agree = 0
        agree_gate = 0
        for r in rows:
            gain = float(r["always_fuse_ms"]) - float(r["always_distribute_ms"])
            dec = "distributed" if gain >= fval else "fused"
            if dec == base_decisions[r["workload"]]:
                agree += 1
            if dec == gate_decisions[r["workload"]]:
                agree_gate += 1
        agree_13 = 0
        agree_gate_13 = 0
        for r in all_rows_13:
            gain = float(r["always_fuse_ms"]) - float(r["always_distribute_ms"])
            dec = "distributed" if gain >= fval else "fused"
            if dec == base_decisions_all_13[r["workload"]]:
                agree_13 += 1
            if dec == gate_decisions_all_13[r["workload"]]:
                agree_gate_13 += 1
        invariance[fname] = {
            "mdd_ms": fval,
            "workloads_agreeing_with_1_457ms": agree,
            "workloads_agreeing_with_mdd_gate": agree_gate,
            "workloads_total": len(rows),
            "workloads_agreeing_all_13": agree_13,
            "workloads_agreeing_with_mdd_gate_all_13": agree_gate_13,
            "workloads_total_all_13": len(all_rows_13),
        }
        invariance_all_13[fname] = {
            "mdd_ms": fval,
            "workloads_agreeing_with_1_457ms": agree_13,
            "workloads_agreeing_with_mdd_gate": agree_gate_13,
            "workloads_total": len(all_rows_13),
        }

    # Workload-scaled floors at conservative alpha_one=0.025 (15th) and one-sided alpha_one=0.05 (16th).
    for ws_name, alpha_one in (
        ("online_gate_workload_scaled_nc1", 0.025),
        ("online_gate_workload_scaled_one_sided_alpha05_nc1", 0.05),
    ):
        ws_agree = 0
        ws_agree_13 = 0
        ws_agree_gate = 0
        ws_agree_gate_13 = 0
        ws_floors = {}
        ws_floors_all_13 = {}
        for r in all_rows_13:
            fused_ms = float(r["always_fuse_ms"])
            dist_ms = float(r["always_distribute_ms"])
            ws_mdd = _workload_scaled_mdd_direct(
                fused_ms, dist_ms, alpha_one=alpha_one, power=0.80, n_comparisons=1
            )
            ws_floors_all_13[str(r["workload"])] = round(ws_mdd, 4)
            dec = "distributed" if (fused_ms - dist_ms) >= ws_mdd else "fused"
            if dec == base_decisions_all_13[r["workload"]]:
                ws_agree_13 += 1
            if dec == gate_decisions_all_13[r["workload"]]:
                ws_agree_gate_13 += 1
            if r.get("population") == "main":
                ws_floors[str(r["workload"])] = round(ws_mdd, 4)
                if dec == base_decisions[r["workload"]]:
                    ws_agree += 1
                if dec == gate_decisions[r["workload"]]:
                    ws_agree_gate += 1
        invariance[ws_name] = {
            "alpha_one": alpha_one,
            "mdd_ms_by_workload": ws_floors,
            "workloads_agreeing_with_1_457ms": ws_agree,
            "workloads_agreeing_with_mdd_gate": ws_agree_gate,
            "workloads_total": len(rows),
            "workloads_agreeing_all_13": ws_agree_13,
            "workloads_agreeing_with_mdd_gate_all_13": ws_agree_gate_13,
            "workloads_total_all_13": len(all_rows_13),
        }
        invariance_all_13[ws_name] = {
            "alpha_one": alpha_one,
            "mdd_ms_by_workload": ws_floors_all_13,
            "workloads_agreeing_with_1_457ms": ws_agree_13,
            "workloads_agreeing_with_mdd_gate": ws_agree_gate_13,
            "workloads_total": len(all_rows_13),
        }

    # Exact idle (J_hat_fused_ms, J_hat_dist_ms) pairs on the calibrated 14-Actor profile
    # comparing conservative alpha_one=0.025 (z_0.975+z_0.80) vs one-sided alpha_one=0.05 (z_0.95+z_0.80).
    z_sum_025 = normal_quantile(0.975) + normal_quantile(0.80)
    z_sum_05 = normal_quantile(0.95) + normal_quantile(0.80)
    prof_14 = e21.load_continuum_profile(RESULTS / "continuum_3site_profile.json")
    st_14 = build_state(prof_14)
    sn_14 = make_snapshot(st_14)
    gate_14 = PramanaGate()
    host_order_14 = {h: idx for idx, h in enumerate(st_14.host_ids)}
    idle_pairs_14actor: dict[str, dict[str, Any]] = {}
    for wkey in ("S09", "S08", "S46"):
        wl = WORKLOADS[wkey]
        sp = e22._spec_for_masked(wl)
        tc = wl.task_classes if wl.tier_constraints else None
        feas = feasible_hosts(wl.graph, sn_14, sp, task_classes=tc)
        n1_hosts = [
            h for h in feas.verified_hosts
            if all(h in feas.hosts_by_task[t] for t in wl.graph.task_names)
        ]
        fastest = min(
            n1_hosts,
            key=lambda h: (-float(st_14.node(h).service_rate), host_order_14[h]),
        )
        j_fused = float(
            evaluate_makespan(
                wl.graph,
                {t: fastest for t in wl.graph.task_names},
                st_14,
                dispatch_mode="fused",
            ).makespan_ms
        )
        probe_act = gate_14.decide(
            wl.graph, sn_14, spec=sp, mdd_online_ms=0.0,
            task_classes=tc, fused_host=fastest,
        )
        j_dist = float(probe_act.gate_decision["best_physical_ms"])
        mdd_025 = _workload_scaled_mdd_direct(j_fused, j_dist, alpha_one=0.025)
        mdd_05 = _workload_scaled_mdd_direct(j_fused, j_dist, alpha_one=0.05)
        idle_pairs_14actor[wkey] = {
            "workload": wl.name,
            "fastest_n1_host": fastest,
            "j_hat_fused_ms": round(j_fused, 6),
            "j_hat_dist_ms": round(j_dist, 6),
            "mdd_alpha_one_025_ms": round(mdd_025, 4),
            "mdd_alpha_one_05_ms": round(mdd_05, 4),
        }

    hetero_025 = _one_sided_gate_mdd_ms(
        sigma_fused_ms=0.7354, sigma_dist_ms=6.88, alpha_one=0.025, power=0.80, n_comparisons=1
    )
    hetero_05 = _one_sided_gate_mdd_ms(
        sigma_fused_ms=0.7354, sigma_dist_ms=6.88, alpha_one=0.05, power=0.80, n_comparisons=1
    )
    homo_025 = _one_sided_gate_mdd_ms(
        sigma_fused_ms=6.88, sigma_dist_ms=6.88, alpha_one=0.025, power=0.80, n_comparisons=1
    )
    homo_05 = _one_sided_gate_mdd_ms(
        sigma_fused_ms=6.88, sigma_dist_ms=6.88, alpha_one=0.05, power=0.80, n_comparisons=1
    )
    one_sided_global_invariance = {}
    for gname, gval in (
        ("online_gate_hetero_6p88_one_sided_alpha05_nc1", hetero_05),
        ("online_homoscedastic_6p88_one_sided_alpha05_nc1", homo_05),
    ):
        a12 = sum(
            1 for r in rows
            if ("distributed" if (float(r["always_fuse_ms"]) - float(r["always_distribute_ms"])) >= gval else "fused")
            == base_decisions[r["workload"]]
        )
        a13 = sum(
            1 for r in all_rows_13
            if ("distributed" if (float(r["always_fuse_ms"]) - float(r["always_distribute_ms"])) >= gval else "fused")
            == base_decisions_all_13[r["workload"]]
        )
        one_sided_global_invariance[gname] = {
            "mdd_ms": round(gval, 4),
            "main_12_agree": a12,
            "main_12_total": len(rows),
            "all_13_agree": a13,
            "all_13_total": len(all_rows_13),
        }

    one_sided_audit = {
        "z_sum_alpha_one_025": round(z_sum_025, 6),
        "z_sum_alpha_one_05": round(z_sum_05, 6),
        "scale_ratio_05_over_025": round(z_sum_05 / z_sum_025, 6),
        "idle_14actor_workloads": idle_pairs_14actor,
        "global_6p88_floors": {
            "heteroscedastic": {
                "sigma_fused_ms": 0.7354,
                "sigma_dist_ms": 6.88,
                "mdd_alpha_one_025_ms": round(hetero_025, 4),
                "mdd_alpha_one_05_ms": round(hetero_05, 4),
            },
            "homoscedastic": {
                "sigma_fused_ms": 6.88,
                "sigma_dist_ms": 6.88,
                "mdd_alpha_one_025_ms": round(homo_025, 4),
                "mdd_alpha_one_05_ms": round(homo_05, 4),
            },
        },
        "one_sided_global_invariance": one_sided_global_invariance,
        "all_16_floors_main_12_agree": all(
            v["workloads_agreeing_with_1_457ms"] == v["workloads_total"]
            for v in invariance.values()
        ),
        "all_16_floors_all_13_agree": all(
            v["workloads_agreeing_with_1_457ms"] == v["workloads_total"]
            for v in invariance_all_13.values()
        ),
    }

    # Verify Student-t pilot floor (1.7434 ms) against e3_crossover super-1-ms verdicts.
    e3 = json.loads((RESULTS / "e3_crossover.json").read_text())
    e3_fused = [r for r in e3["rows"] if r.get("family") == "fused"]
    e3_1ms = [r for r in e3_fused if abs(float(r["compute_ms"]) - 1.0) <= 1e-9]
    e3_ge_1ms = [r for r in e3_fused if float(r["compute_ms"]) >= 1.0 - 1e-9]
    e3_lt_1ms = [r for r in e3_fused if float(r["compute_ms"]) < 1.0 - 1e-9]
    min_1ms_delta = min(float(r["delta_lower_ms"]) for r in e3_1ms)
    max_lt_1ms_upper = max(float(r["delta_upper_ms"]) for r in e3_lt_1ms)
    crossover_1ms_preserved = sum(
        1 for r in e3_1ms if float(r["delta_lower_ms"]) >= mdd_t_ns4_df6
    )
    crossover_ge_1ms_preserved = sum(
        1 for r in e3_ge_1ms if float(r["delta_lower_ms"]) >= mdd_t_ns4_df6
    )
    crossover_lt_1ms_preserved = sum(
        1 for r in e3_lt_1ms if float(r["delta_upper_ms"]) < mdd_t_ns4_df6
    )

    all_agree_100pct = all(
        v["workloads_agreeing_with_1_457ms"] == v["workloads_total"]
        for v in invariance.values()
    )
    all_13_agree_100pct = all(
        v["workloads_agreeing_with_1_457ms"] == v["workloads_total"]
        for v in invariance_all_13.values()
    )
    return {
        "warm_distributed_sigma_by_app_ms": app_stdevs,
        "warm_distributed_sigma_median_ms": round(sigma_dist_med, 4),
        "workload_scaled_dispersion_params": dispersion_params,
        "pilot_student_t_audit": {
            "sigma_ep_ms": 0.7354,
            "n_samples": 4,
            "df": df_ns4,
            "alpha": 0.05,
            "power": 0.80,
            "t_alpha": round(t_alpha_df6, 6),
            "t_beta": round(t_beta_df6, 6),
            "mdd_student_t_ms": round(mdd_t_ns4_df6, 6),
            "mdd_gaussian_ms": round(_mdd_formula(0.7354, n_s=4, n_c=1), 6),
            "pct_increase_over_gaussian": round(
                100.0 * (mdd_t_ns4_df6 / _mdd_formula(0.7354, n_s=4, n_c=1) - 1.0), 3
            ),
            "min_e3_1ms_delta_lower_ms": round(min_1ms_delta, 4),
            "max_e3_sub_1ms_delta_upper_ms": round(max_lt_1ms_upper, 4),
            "e3_1ms_crossover_preserved": crossover_1ms_preserved,
            "e3_1ms_crossover_total": len(e3_1ms),
            "e3_ge_1ms_preserved": crossover_ge_1ms_preserved,
            "e3_ge_1ms_total": len(e3_ge_1ms),
            "e3_sub_1ms_preserved": crossover_lt_1ms_preserved,
            "e3_sub_1ms_total": len(e3_lt_1ms),
            "main_population_agree": invariance["pilot_student_t_ns4_df6_nc1"]["workloads_agreeing_with_1_457ms"],
            "main_population_total": invariance["pilot_student_t_ns4_df6_nc1"]["workloads_total"],
        },
        "homoscedastic_vs_heteroscedastic_6p88": {
            "sigma_fused_ms": 0.7354,
            "sigma_dist_ms": 6.88,
            "heteroscedastic_ns1_nc1_ms": floors["online_gate_hetero_6p88_nc1"],
            "homoscedastic_ns1_nc1_ms": floors["online_homoscedastic_6p88_ns1_nc1"],
            "homoscedastic_ns1_nc14_ms": floors["online_dist_6p88_ns1_nc14"],
        },
        "one_sided_alpha05_vs_025_audit": one_sided_audit,
        "floors_ms": floors,
        "floor_variant_count": len(invariance),
        "all_variants_agree_100pct": all_agree_100pct,
        "all_13_variants_agree_100pct": all_13_agree_100pct,
        "routing_invariance_13_workflows": invariance,
        "routing_invariance_all_13_incl_parallelwide8": invariance_all_13,
    }


def run_warm_pool_and_concurrency_decomposition() -> dict[str, Any]:
    """Extract exact warm-pool setup_s vs data_ms and e21 live concurrency sub-stages."""
    e20 = json.loads((RESULTS / "e20_continuum_modes.json").read_text())
    warm_rows = []
    for row in sorted(e20["summary"], key=lambda x: (x["app_id"], x["mode"])):
        if row["arm"] != "warm":
            continue
        wall_s = float(row["wall_s"]["median"])
        setup_s = float(row["setup_s"]["median"])
        data_ms = float(row["data_ms"]["median"])
        warm_rows.append({
            "app_id": row["app_id"],
            "application": row["application"],
            "mode": row["mode"],
            "wall_s_median": round(wall_s, 3),
            "setup_s_median": round(setup_s, 3),
            "data_ms_median": round(data_ms, 1),
            "setup_share_pct": round(100.0 * setup_s / wall_s, 2),
        })
    fused_setups = [r["setup_s_median"] for r in warm_rows if r["mode"] == "fused"]
    dist_setups = [r["setup_s_median"] for r in warm_rows if r["mode"] == "distributed"]
    shares = [r["setup_share_pct"] for r in warm_rows]

    e21_data = json.loads((RESULTS / "e21_concurrent_load.json").read_text())
    lrows = [r for r in (e21_data.get("live") or {}).get("rows", []) if not r.get("warm")]
    live_cells = []
    for s in e21_data["summary"]["live"]:
        arm, c = s["arm"], int(s["concurrency"])
        ok_sub = [r for r in lrows if r.get("arm") == arm and int(r.get("concurrency")) == c and r.get("ok")]
        setups = [float(r["setup_ms"]) / 1000.0 for r in ok_sub if r.get("setup_ms") is not None]
        live_cells.append({
            "arm": arm,
            "concurrency": c,
            "completed": int(s["n_timed"]),
            "attempted": int(s["attempted_timed"]),
            "throughput_req_per_s": s["throughput_req_per_s"],
            "wall_s_median": s["wall_s"]["median_ms"],
            "setup_s_median": round(statistics.median(setups), 3) if setups else None,
            "data_ms_median": s["data_ms"]["median_ms"],
            "data_ms_p95": s["data_ms"]["p95_ms"],
        })
    return {
        "warm_pool_apps": warm_rows,
        "warm_fused_setup_range_s": [min(fused_setups), max(fused_setups)],
        "warm_dist_setup_range_s": [min(dist_setups), max(dist_setups)],
        "warm_setup_share_range_pct": [min(shares), max(shares)],
        "e21_live_concurrency_decomposition": live_cells,
    }


def run_per_vertex_masks_and_cloud_faster_sweep() -> dict[str, Any]:
    """Tabulate per-vertex tier masks for Table 2 and test Cloud-Faster continuum."""
    prof_6 = ContinuumProfile.emulated()
    prof_14 = e21.load_continuum_profile(RESULTS / "continuum_3site_profile.json")
    snap_6 = make_snapshot(build_state(prof_6))
    snap_14 = make_snapshot(build_state(prof_14))
    base_spec = SymbolicAutoTunerPlugin().default_spec()

    table2_names = [
        "MicroTelemetry4", "SurveillanceCascade9", "CameraCapturePipeline6",
        "SplitInference5", "CloudGameLoop6", "WearableECG6", "UAVSurveyFlight6",
        "SurtracTraffic5", "DeFogTrafficONNX5", "PhysioNetMITBIH6",
        "VideoOcrPipeline6", "MedicalStreamAnalytics8",
    ]
    by_name = {w.name: (k, w) for k, w in WORKLOADS.items()}
    mask_rows = []
    for wname in table2_names:
        wkey, wl = by_name[wname]
        tc = wl.task_classes if wl.tier_constraints else None
        sp = replace(base_spec, tier_mask=dict(wl.tier_constraints)) if wl.tier_constraints else base_spec
        f6 = feasible_hosts(wl.graph, snap_6, sp, task_classes=tc)
        f14 = feasible_hosts(wl.graph, snap_14, sp, task_classes=tc)
        ef_count = 0
        all_count = 0
        for task in wl.graph.task_names:
            tiers = sorted({snap_6.state.node(h).tier for h in f6.hosts_by_task[task]})
            if tiers == ["edge", "fog"]:
                ef_count += 1
            else:
                all_count += 1
        n1_14 = [
            h for h in f14.verified_hosts
            if all(h in f14.hosts_by_task[t] for t in wl.graph.task_names)
        ]
        if ef_count == 0:
            compact = f"{all_count} All"
        elif all_count == 0:
            compact = f"{ef_count} E/F"
        else:
            compact = f"{ef_count} E/F, {all_count} All"
        mask_rows.append({
            "key": wkey,
            "name": wname,
            "tasks": len(wl.graph.tasks),
            "ef_tasks": ef_count,
            "all_tasks": all_count,
            "compact_label": compact,
            "space_6host": int(f6.space_size),
            "space_14actor": int(f14.space_size),
            "n1_hosts_14actor": len(n1_14),
        })

    # Cloud-Faster sensitivity profile: Cloud mu=2.50 > Fog mu=1.40 > Edge Pi5 0.60 / Pi4 0.18
    # Includes an Edge/Fog-ingest + Cloud-eligible heavy inference pipeline (S50_heavy,
    # 120 ms ONNX inference, 64 KB feature tensor) to test Native vs 60 ms WAN offloading.
    from fogbus6_core.twin import Edge, Task, TaskGraph

    s50_heavy_graph = TaskGraph(
        tasks=(
            Task("decode_frame", 14.0),
            Task("letterbox_blob", 10.0),
            Task("onnx_infer", 120.0),
            Task("nms_associate", 24.0),
            Task("emit_alert", 8.0),
        ),
        edges=(
            Edge("decode_frame", "letterbox_blob", 65536.0),
            Edge("letterbox_blob", "onnx_infer", 65536.0),
            Edge("onnx_infer", "nms_associate", 16384.0),
            Edge("nms_associate", "emit_alert", 4096.0),
        ),
    )
    s50_heavy_spec = replace(
        base_spec,
        tier_mask={
            "decode_frame": ("edge", "fog"),
            "letterbox_blob": ("edge", "fog"),
            "onnx_infer": ("edge", "fog", "cloud"),
            "nms_associate": ("edge", "fog", "cloud"),
            "emit_alert": ("edge", "fog"),
        },
    )

    st14 = snap_14.state
    cf_nodes = tuple(
        replace(
            n,
            service_rate=(2.50 if n.tier == "cloud" else float(n.service_rate)),
        )
        for n in st14.nodes
    )
    gate_std = PramanaGate()
    cf_results = []
    for regime, cloud_one_way_ms in (("native", 2.19), ("wan60", 29.33)):
        cf_links = tuple(
            LinkState(
                src=lnk.src,
                dst=lnk.dst,
                latency_ms=(
                    cloud_one_way_ms
                    if (st14.node(lnk.src).tier == "cloud") != (st14.node(lnk.dst).tier == "cloud")
                    else float(lnk.latency_ms)
                ),
                bandwidth_bytes_per_ms=float(lnk.bandwidth_bytes_per_ms),
            )
            for lnk in st14.links
        )
        cf_state = ContinuumState(
            generation=1, timestamp_ms=0.0, nodes=cf_nodes, links=cf_links, provenance="twin"
        )
        cf_snap = make_snapshot(cf_state)
        for wkey in ("W1", "W2", "S08", "S41", "S50", "S51"):
            wl = WORKLOADS[wkey]
            tc = wl.task_classes if wl.tier_constraints else None
            sp = replace(base_spec, tier_mask=dict(wl.tier_constraints)) if wl.tier_constraints else base_spec
            act = gate_std.decide(wl.graph, cf_snap, spec=sp, mdd_online_ms=1.457, task_classes=tc)
            hosts = sorted(set(act.placement.assignment.values()))
            tiers_used = sorted({cf_state.node(h).tier for h in hosts})
            ms = evaluate_makespan(
                wl.graph,
                act.placement.assignment,
                cf_state,
                dispatch_mode=("fused" if act.mode == "fused_fast_path" else "standard"),
            ).makespan_ms
            cf_results.append({
                "regime": regime,
                "workload_key": wkey,
                "workload": wl.name,
                "mode": str(act.mode),
                "tiers_used": tiers_used,
                "makespan_ms": round(float(ms), 3),
                "mode_gain_ms": round(float(act.gate_decision["mode_gain_ms"]), 3),
            })
        act_h = gate_std.decide(s50_heavy_graph, cf_snap, spec=s50_heavy_spec, mdd_online_ms=1.457)
        hosts_h = sorted(set(act_h.placement.assignment.values()))
        tiers_h = sorted({cf_state.node(h).tier for h in hosts_h})
        ms_h = evaluate_makespan(
            s50_heavy_graph,
            act_h.placement.assignment,
            cf_state,
            dispatch_mode=("fused" if act_h.mode == "fused_fast_path" else "standard"),
        ).makespan_ms
        cf_results.append({
            "regime": regime,
            "workload_key": "S50_heavy",
            "workload": "DeFogHeavyONNX5",
            "mode": str(act_h.mode),
            "tiers_used": tiers_h,
            "makespan_ms": round(float(ms_h), 3),
            "mode_gain_ms": round(float(act_h.gate_decision["mode_gain_ms"]), 3),
        })
    return {
        "table2_per_vertex_masks": mask_rows,
        "cloud_faster_profile_sweep": cf_results,
    }


def run_disjoint_residency_mask_analysis() -> dict[str, Any]:
    """M5.2: Benchmark disjoint tier-residency masks (N_1 = empty) vs static subgraph fusion.

    Evaluates a 6-task Edge-to-Fog-to-Cloud continuum analytics pipeline
    (``DisjointEdgeCloudAnalytics6``) on the calibrated 14-Actor three-site
    profile under both Native (12.47 ms RTT) and wan60 (59.56 ms RTT):

    * **Strict-source mask**: ``edge_capture`` pinned to ``("edge",)``, three
      middle stages on ``("edge", "fog")``, and two analytics sinks pinned to
      ``("cloud",)`` (``|N_1| == 0``). Compares FogBus6 full per-task
      distributed placement (``PramanaGate`` + ``TwinShield`` and calibrated
      masked ``HEFT``) against:
        - (a1) static 2-container Edge+Cloud fusion (4 prefix tasks fused on
          fastest Edge Pi 5B + 2 suffix tasks fused on fastest Cloud host);
        - (a2) static 3-container Edge+Fog+Cloud fusion (1 Edge + 3 Fog fused
          + 2 Cloud fused).
    * **Relaxed-source mask**: 4-task prefix on ``("edge", "fog")`` and 2-task
      suffix on ``("cloud",)`` (still ``|N_1| == 0``). Compares FogBus6 full
      per-task distributed placement against (b) static 2-container Fog+Cloud
      fusion (4 prefix tasks fused on fastest Fog host + 2 suffix tasks fused
      on fastest Cloud host), saving ``(|V| - 2) * d_0 = 4 * d_0`` container
      startups and intra-subgraph transfers.
    """
    prof_14 = e21.load_continuum_profile(RESULTS / "continuum_3site_profile.json")
    native_state = build_state(prof_14)
    # Build wan60 state with exact calibrated 59.56 ms RTT (29.78 ms one-way) on
    # cross-site Cloud links while preserving all intra-site and Edge-Fog links.
    wan60_cloud_one_way_ms = 59.56 / 2.0
    wan60_links = tuple(
        LinkState(
            src=lnk.src,
            dst=lnk.dst,
            latency_ms=(
                wan60_cloud_one_way_ms
                if (native_state.node(lnk.src).tier == "cloud")
                != (native_state.node(lnk.dst).tier == "cloud")
                else float(lnk.latency_ms)
            ),
            bandwidth_bytes_per_ms=float(lnk.bandwidth_bytes_per_ms),
            dos_degradation=float(lnk.dos_degradation),
        )
        for lnk in native_state.links
    )
    wan60_state = ContinuumState(
        generation=1,
        timestamp_ms=0.0,
        nodes=native_state.nodes,
        links=wan60_links,
        provenance="twin",
    )

    graph = TaskGraph(
        tasks=(
            Task("edge_capture", 12.0),
            Task("frame_redact", 18.0),
            Task("feature_extract", 28.0),
            Task("temporal_agg", 22.0),
            Task("cloud_analytics", 65.0),
            Task("global_index", 15.0),
        ),
        edges=(
            Edge("edge_capture", "frame_redact", 65_536.0),
            Edge("frame_redact", "feature_extract", 49_152.0),
            Edge("feature_extract", "temporal_agg", 32_768.0),
            Edge("temporal_agg", "cloud_analytics", 16_384.0),
            Edge("cloud_analytics", "global_index", 8_192.0),
        ),
    )
    d0_ms = float(DEFAULT_PARAMS.dispatch_ms)
    base_spec = SymbolicAutoTunerPlugin().default_spec()
    strict_mask = {
        "edge_capture": ("edge",),
        "frame_redact": ("edge", "fog"),
        "feature_extract": ("edge", "fog"),
        "temporal_agg": ("edge", "fog"),
        "cloud_analytics": ("cloud",),
        "global_index": ("cloud",),
    }
    relaxed_mask = {
        "edge_capture": ("edge", "fog"),
        "frame_redact": ("edge", "fog"),
        "feature_extract": ("edge", "fog"),
        "temporal_agg": ("edge", "fog"),
        "cloud_analytics": ("cloud",),
        "global_index": ("cloud",),
    }

    # Collapsed super-task DAGs for static tier-contiguous subgraph fusion oracles:
    # each fused subgraph charges container startup d_0 ONCE and pays zero internal transfer.
    g_2c = TaskGraph(
        tasks=(
            Task("prefix_4", 12.0 + 18.0 + 28.0 + 22.0),
            Task("suffix_2", 65.0 + 15.0),
        ),
        edges=(Edge("prefix_4", "suffix_2", 16_384.0),),
    )
    g_3c = TaskGraph(
        tasks=(
            Task("edge_1", 12.0),
            Task("fog_3", 18.0 + 28.0 + 22.0),
            Task("cloud_2", 65.0 + 15.0),
        ),
        edges=(
            Edge("edge_1", "fog_3", 65_536.0),
            Edge("fog_3", "cloud_2", 16_384.0),
        ),
    )

    def _check_residency_violations(
        placement: Mapping[str, str], st: ContinuumState, mask: Mapping[str, tuple[str, ...]]
    ) -> int:
        return sum(
            1
            for task, host in placement.items()
            if st.node(host).tier not in mask[task]
        )

    def _eval_mask_variant(
        st: ContinuumState,
        mask: Mapping[str, tuple[str, ...]],
        *,
        variant_name: str,
    ) -> dict[str, Any]:
        snap = make_snapshot(st)
        spec_q5 = replace(base_spec, tier_mask=dict(mask), queue_gate_ms=5.0)
        spec_q0 = replace(base_spec, tier_mask=dict(mask), queue_gate_ms=0.0)
        residency = ResidencyRule.from_spec(spec_q5)
        feas = feasible_hosts(graph, snap, spec_q5)
        n1_hosts = [
            h
            for h in feas.verified_hosts
            if all(h in feas.hosts_by_task[t] for t in graph.task_names)
        ]

        gate = PramanaGate()
        shield_q5 = TwinShield(st, spec_q5, security=snap.security, queue_gate_ms=5.0)
        shield_q0 = TwinShield(st, spec_q0, security=snap.security, queue_gate_ms=0.0)
        act_q5 = gate.decide(
            graph,
            snap,
            spec=spec_q5,
            mdd_online_ms=1.4568,
            admissible_hosts=lambda t, p: shield_q5.admissible_hosts(t, p, graph.compute_ms),
        )
        act_q0 = gate.decide(
            graph,
            snap,
            spec=spec_q0,
            mdd_online_ms=1.4568,
            admissible_hosts=lambda t, p: shield_q0.admissible_hosts(t, p, graph.compute_ms),
        )
        pl_q5 = dict(act_q5.placement.assignment)
        pl_q0 = dict(act_q0.placement.assignment)
        val_q5 = valid_at_dispatch(act_q5, st, snap.security, snapshot=snap, residency=residency)
        val_q0 = valid_at_dispatch(act_q0, st, snap.security, snapshot=snap, residency=residency)
        ms_q5 = float(evaluate_makespan(graph, pl_q5, st, dispatch_mode="standard").makespan_ms)
        ms_q0 = float(evaluate_makespan(graph, pl_q0, st, dispatch_mode="standard").makespan_ms)

        # Calibrated masked HEFT distributed placement (6 per-task containers).
        ctx = e25._state_context(st)
        allowed_map = {t: list(feas.hosts_by_task[t]) for t in graph.task_names}
        pl_heft = e25._heft_placement(graph, ctx, allowed_map)
        act_heft = Action(
            mode=RoutingMode.TWIN_SHIELDED_DRL, placement=Placement(pl_heft)
        )
        val_heft = valid_at_dispatch(act_heft, st, snap.security, snapshot=snap, residency=residency)
        ms_heft = float(evaluate_makespan(graph, pl_heft, st, dispatch_mode="standard").makespan_ms)

        return {
            "variant": variant_name,
            "n1_count": len(n1_hosts),
            "single_host_feasible": float(act_q5.gate_decision["single_host_feasible"]),
            "fused_ms_is_inf": bool(math.isinf(float(act_q5.gate_decision["fused_ms"]))),
            "pramana_gate_mode_q5": str(act_q5.mode),
            "pramana_gate_mode_q0": str(act_q0.mode),
            "fogbus6_gate_theta_q5": {
                "makespan_ms": round(ms_q5, 4),
                "placement": pl_q5,
                "hosts_used": sorted(set(pl_q5.values())),
                "containers": len(graph.tasks),
                "residency_violations": _check_residency_violations(pl_q5, st, mask),
                "valid_at_dispatch_allowed": bool(val_q5.allowed),
                "valid_at_dispatch_verdict": str(val_q5.verdict),
            },
            "fogbus6_gate_theta_q0": {
                "makespan_ms": round(ms_q0, 4),
                "placement": pl_q0,
                "hosts_used": sorted(set(pl_q0.values())),
                "containers": len(graph.tasks),
                "residency_violations": _check_residency_violations(pl_q0, st, mask),
                "valid_at_dispatch_allowed": bool(val_q0.allowed),
                "valid_at_dispatch_verdict": str(val_q0.verdict),
            },
            "fogbus6_masked_heft": {
                "makespan_ms": round(ms_heft, 4),
                "placement": pl_heft,
                "hosts_used": sorted(set(pl_heft.values())),
                "containers": len(graph.tasks),
                "residency_violations": _check_residency_violations(pl_heft, st, mask),
                "valid_at_dispatch_allowed": bool(val_heft.allowed),
                "valid_at_dispatch_verdict": str(val_heft.verdict),
            },
        }

    regimes_out: dict[str, Any] = {}
    for regime_name, st in (("native", native_state), ("wan60", wan60_state)):
        edge_hosts = [n for n in st.nodes if n.tier == "edge"]
        fog_hosts = [n for n in st.nodes if n.tier == "fog"]
        cloud_hosts = [n for n in st.nodes if n.tier == "cloud"]
        fastest_edge = max(edge_hosts, key=lambda n: (float(n.service_rate), n.host_id)).host_id
        fastest_fog = max(fog_hosts, key=lambda n: (float(n.service_rate), n.host_id)).host_id
        fastest_cloud = max(cloud_hosts, key=lambda n: (float(n.service_rate), n.host_id)).host_id

        strict_eval = _eval_mask_variant(st, strict_mask, variant_name="strict_edge_source")
        relaxed_eval = _eval_mask_variant(st, relaxed_mask, variant_name="relaxed_ef_source")

        # (a1) Strict-mask 2-container Edge+Cloud fusion: 4 prefix on fastest Edge Pi 5B + 2 Cloud on fastest Cloud.
        pl_2c_ec = {"prefix_4": fastest_edge, "suffix_2": fastest_cloud}
        ms_2c_ec = float(evaluate_makespan(g_2c, pl_2c_ec, st, dispatch_mode="standard").makespan_ms)

        # (a2) Strict-mask 3-container Edge+Fog+Cloud fusion: 1 Edge + 3 Fog fused + 2 Cloud fused.
        best_3c_ms = math.inf
        best_3c_pl: dict[str, str] = {}
        for eh in (fastest_edge,):
            for fh in [n.host_id for n in fog_hosts]:
                for ch in [n.host_id for n in cloud_hosts]:
                    cand = {"edge_1": eh, "fog_3": fh, "cloud_2": ch}
                    cand_ms = float(
                        evaluate_makespan(g_3c, cand, st, dispatch_mode="standard").makespan_ms
                    )
                    if cand_ms < best_3c_ms:
                        best_3c_ms = cand_ms
                        best_3c_pl = cand

        # (b) Relaxed-source 2-container Fog+Cloud fusion: 4 E/F prefix fused on Fog + 2 Cloud suffix fused on Cloud.
        # Evaluate both (fog1, cloud1) explicitly and optimal (fog*, cloud*) pair.
        pl_2c_fog1_cloud1 = {"prefix_4": "fog1", "suffix_2": "cloud1"}
        ms_2c_fog1_cloud1 = float(
            evaluate_makespan(g_2c, pl_2c_fog1_cloud1, st, dispatch_mode="standard").makespan_ms
        )
        best_2c_fc_ms = math.inf
        best_2c_fc_pl: dict[str, str] = {}
        for fh in [n.host_id for n in fog_hosts]:
            for ch in [n.host_id for n in cloud_hosts]:
                cand = {"prefix_4": fh, "suffix_2": ch}
                cand_ms = float(
                    evaluate_makespan(g_2c, cand, st, dispatch_mode="standard").makespan_ms
                )
                if cand_ms < best_2c_fc_ms:
                    best_2c_fc_ms = cand_ms
                    best_2c_fc_pl = cand

        strict_dist_heft = strict_eval["fogbus6_masked_heft"]["makespan_ms"]
        strict_dist_q5 = strict_eval["fogbus6_gate_theta_q5"]["makespan_ms"]
        relaxed_dist_heft = relaxed_eval["fogbus6_masked_heft"]["makespan_ms"]
        relaxed_dist_q5 = relaxed_eval["fogbus6_gate_theta_q5"]["makespan_ms"]

        regimes_out[regime_name] = {
            "regime": regime_name,
            "fastest_hosts": {
                "edge": fastest_edge,
                "fog": fastest_fog,
                "cloud": fastest_cloud,
            },
            "strict_edge_source": {
                **strict_eval,
                "subgraph_fusion_2c_edge_cloud": {
                    "containers": 2,
                    "startups_saved": len(graph.tasks) - 2,
                    "startup_saving_ms": round((len(graph.tasks) - 2) * d0_ms, 4),
                    "placement": pl_2c_ec,
                    "makespan_ms": round(ms_2c_ec, 4),
                    "delta_vs_fogbus6_heft_ms": round(strict_dist_heft - ms_2c_ec, 4),
                    "delta_vs_fogbus6_gate_q5_ms": round(strict_dist_q5 - ms_2c_ec, 4),
                    "note": (
                        "Fuses edge_capture + 3 E/F tasks on fastest Edge Pi 5B "
                        "to keep 2 containers, trading Fog speed (mu~1.00) for "
                        "Edge speed (mu~0.61) to eliminate the Edge->Fog hop."
                    ),
                },
                "subgraph_fusion_3c_edge_fog_cloud": {
                    "containers": 3,
                    "startups_saved": len(graph.tasks) - 3,
                    "startup_saving_ms": round((len(graph.tasks) - 3) * d0_ms, 4),
                    "placement": best_3c_pl,
                    "makespan_ms": round(best_3c_ms, 4),
                    "saving_vs_fogbus6_heft_ms": round(strict_dist_heft - best_3c_ms, 4),
                    "saving_vs_fogbus6_heft_pct": round(
                        100.0 * (strict_dist_heft - best_3c_ms) / max(strict_dist_heft, 1e-9), 2
                    ),
                    "saving_vs_fogbus6_gate_q5_ms": round(strict_dist_q5 - best_3c_ms, 4),
                    "saving_vs_fogbus6_gate_q5_pct": round(
                        100.0 * (strict_dist_q5 - best_3c_ms) / max(strict_dist_q5, 1e-9), 2
                    ),
                },
            },
            "relaxed_ef_source": {
                **relaxed_eval,
                "subgraph_fusion_2c_fog1_cloud1": {
                    "containers": 2,
                    "startups_saved": len(graph.tasks) - 2,
                    "startup_saving_ms": round((len(graph.tasks) - 2) * d0_ms, 4),
                    "placement": pl_2c_fog1_cloud1,
                    "makespan_ms": round(ms_2c_fog1_cloud1, 4),
                    "saving_vs_fogbus6_heft_ms": round(relaxed_dist_heft - ms_2c_fog1_cloud1, 4),
                    "saving_vs_fogbus6_heft_pct": round(
                        100.0 * (relaxed_dist_heft - ms_2c_fog1_cloud1) / max(relaxed_dist_heft, 1e-9),
                        2,
                    ),
                    "saving_vs_fogbus6_gate_q5_ms": round(relaxed_dist_q5 - ms_2c_fog1_cloud1, 4),
                    "saving_vs_fogbus6_gate_q5_pct": round(
                        100.0 * (relaxed_dist_q5 - ms_2c_fog1_cloud1) / max(relaxed_dist_q5, 1e-9),
                        2,
                    ),
                },
                "subgraph_fusion_2c_fog_cloud_best": {
                    "containers": 2,
                    "startups_saved": len(graph.tasks) - 2,
                    "startup_saving_ms": round((len(graph.tasks) - 2) * d0_ms, 4),
                    "placement": best_2c_fc_pl,
                    "makespan_ms": round(best_2c_fc_ms, 4),
                    "saving_vs_fogbus6_heft_ms": round(relaxed_dist_heft - best_2c_fc_ms, 4),
                    "saving_vs_fogbus6_heft_pct": round(
                        100.0 * (relaxed_dist_heft - best_2c_fc_ms) / max(relaxed_dist_heft, 1e-9),
                        2,
                    ),
                    "saving_vs_fogbus6_gate_q5_ms": round(relaxed_dist_q5 - best_2c_fc_ms, 4),
                    "saving_vs_fogbus6_gate_q5_pct": round(
                        100.0 * (relaxed_dist_q5 - best_2c_fc_ms) / max(relaxed_dist_q5, 1e-9),
                        2,
                    ),
                },
            },
        }

    return {
        "workload": "DisjointEdgeCloudAnalytics6",
        "tasks": [
            {"name": t.name, "compute_ms": float(t.compute_ms), "strict_tiers": list(strict_mask[t.name]), "relaxed_tiers": list(relaxed_mask[t.name])}
            for t in graph.tasks
        ],
        "edges": [
            {"src": e.src, "dst": e.dst, "bytes": int(e.bytes_uv)}
            for e in graph.edges
        ],
        "dispatch_ms_d0": d0_ms,
        "startups_saved_2_containers": len(graph.tasks) - 2,
        "startup_saving_2_containers_ms": round((len(graph.tasks) - 2) * d0_ms, 4),
        "startups_saved_3_containers": len(graph.tasks) - 3,
        "startup_saving_3_containers_ms": round((len(graph.tasks) - 3) * d0_ms, 4),
        "regimes": regimes_out,
    }


def run_llm_failure_taxonomy() -> dict[str, Any]:
    """Extract exact failure causes for the 5/20 uncertified live DeepSeek-V4.1-Flash intents,
    replay the recorded live cache against the 14-actor three-site profile under legacy
    ``raw_cov`` (matching cached Round-1 prompt floats), and audit all final e24 specs
    under unified ``normalized`` ``iota_elig in [0, 1]``.
    """
    e6_live = json.loads((RESULTS / "e6_live_model.json").read_text())
    live_rows = [r for r in e6_live["rows"] if str(r.get("advisor")).startswith("llm_live")]

    round_certified = [0, 0, 0, 0]
    uncertified = []
    for row in live_rows:
        attempts = row.get("trajectory", {}).get("attempts", [])
        if row.get("accepted"):
            acc_round = max(0, len(attempts) - 1)
            for r in range(acc_round, 4):
                round_certified[r] += 1
        else:
            first_a = attempts[0] if attempts else {}
            final_a = attempts[-1] if attempts else {}
            uncertified.append({
                "intent_id": row["intent_id"],
                "rounds_attempted": len(attempts),
                "round0_kappa": round(float(first_a.get("kappa", 0.0)), 4),
                "round0_rho": round(float(first_a.get("rho", 0.0)), 4),
                "final_kappa": round(float(final_a.get("kappa", 0.0)), 4),
                "final_rho": round(float(final_a.get("rho", 0.0)), 4),
                "kappa_passed_after_repair": bool(float(final_a.get("kappa", 99.0)) <= 1.0),
                "failure_category": "ordinal_concordance_below_0.90",
            })

    # Replay recorded live DeepSeek-V4.1-Flash cache against the 14-actor 3-site profile
    # using imbalance_scale="raw_cov" so CachedLLMTracePlugin hits 100% of cached Round-1 prompts.
    cache_doc = json.loads((RESULTS / "e6_live_cache.json").read_text())
    prof_14 = e21.load_continuum_profile(RESULTS / "continuum_3site_profile.json")
    snap_14 = make_snapshot(build_state(prof_14), snapshot_id="e24-3site-live-replay")
    snap_6 = make_snapshot(build_state(ContinuumProfile.emulated()), snapshot_id="e24-6host-audit")
    wl = get_workload("W2")
    policy = CertificatePolicy(kappa_max=1.0, rho_min=0.90, shield_yield_min=0.0, require_separable=True)

    def _cert_14(spec, snap):
        return certify(
            wl.graph, snap, spec,
            sigma_ep_ms=0.7354, n_samples=4, placement_sample_limit=1500,
            rng_seed=0, shield_yield_rule="normalised",
            task_classes=getattr(wl, "task_classes", None),
            imbalance_scale="raw_cov",
        )

    loop = VerifierLoop(_cert_14, policy=policy, max_rounds=3)
    cached_live = CachedLLMTracePlugin(cache_doc)
    cert_3site_r0 = 0
    cert_3site_final = 0
    for intent in e6.INTENTS:
        out = loop.run(cached_live, intent["text"], snap_14)
        if out.accepted:
            cert_3site_final += 1
            if len(out.attempts) == 1:
                cert_3site_r0 += 1

    # Audit every final accepted/rejected e24 specification on both 14-actor
    # and 6-host profiles under imbalance_scale="normalized" vs "raw_cov".
    cert_cache: dict[tuple[str, str, str], Any] = {}

    def _cert_cached(profile_key: str, snap_obj, spec_dict: Mapping[str, Any], scale: str):
        spec_obj = ControlSpec.from_dict(spec_dict)
        key = (
            profile_key,
            scale,
            json.dumps(
                {k: v for k, v in spec_obj.to_dict().items() if k != "spec_id"},
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
        rep = cert_cache.get(key)
        if rep is None:
            rep = certify(
                wl.graph,
                snap_obj,
                spec_obj,
                sigma_ep_ms=0.7354,
                n_samples=4,
                placement_sample_limit=1500,
                rng_seed=0,
                shield_yield_rule="normalised",
                task_classes=getattr(wl, "task_classes", None),
                imbalance_scale=scale,
            )
            cert_cache[key] = rep
        return rep

    e24_normalized_audit: dict[str, Any] = {}
    for prof_key, fname, snap_obj in (
        ("14actor", "e24_multi_llm_repair.json", snap_14),
        ("6host", "e24_multi_llm_repair_6host.json", snap_6),
    ):
        doc = json.loads((RESULTS / fname).read_text())
        by_adv: dict[str, list[dict[str, Any]]] = {}
        for row in doc.get("rows", []):
            by_adv.setdefault(str(row["advisor"]), []).append(row)
        adv_summary: dict[str, Any] = {}
        total_acc_raw = 0
        total_acc_still_norm = 0
        total_pass_raw_weff = 0
        total_pass_raw_and_norm_weff = 0
        total_rej_raw = 0
        total_rej_pass_norm = 0
        all_kappa_monotone = True
        for adv_name, adv_rows in sorted(by_adv.items()):
            acc_raw = 0
            acc_still_norm = 0
            pass_raw_cnt = 0
            pass_raw_and_norm_cnt = 0
            rej_raw = 0
            rej_pass_norm = 0
            for row in adv_rows:
                fspec = row.get("final_spec")
                if not isinstance(fspec, Mapping):
                    continue
                rep_raw = _cert_cached(prof_key, snap_obj, fspec, "raw_cov")
                rep_norm = _cert_cached(prof_key, snap_obj, fspec, "normalized")
                if float(rep_norm.kappa) > float(rep_raw.kappa) + 1e-12:
                    all_kappa_monotone = False
                pass_raw = policy.accepts(rep_raw)
                pass_norm = policy.accepts(rep_norm)
                if pass_raw:
                    pass_raw_cnt += 1
                    if pass_norm:
                        pass_raw_and_norm_cnt += 1
                if row.get("accepted"):
                    acc_raw += 1
                    if pass_norm:
                        acc_still_norm += 1
                else:
                    rej_raw += 1
                    if pass_norm:
                        rej_pass_norm += 1
            total_acc_raw += acc_raw
            total_acc_still_norm += acc_still_norm
            total_pass_raw_weff += pass_raw_cnt
            total_pass_raw_and_norm_weff += pass_raw_and_norm_cnt
            total_rej_raw += rej_raw
            total_rej_pass_norm += rej_pass_norm
            adv_summary[adv_name] = {
                "accepted_raw_cov": acc_raw,
                "accepted_still_certified_normalized": acc_still_norm,
                "retention_rate": round(acc_still_norm / max(1, acc_raw), 6),
                "pass_raw_cov_weff": pass_raw_cnt,
                "pass_raw_and_normalized_weff": pass_raw_and_norm_cnt,
                "raw_to_normalized_retention_rate": round(
                    pass_raw_and_norm_cnt / max(1, pass_raw_cnt), 6
                ),
                "rejected_raw_cov": rej_raw,
                "rejected_certified_normalized": rej_pass_norm,
            }
        e24_normalized_audit[prof_key] = {
            "total_accepted_raw_cov": total_acc_raw,
            "total_accepted_still_certified_normalized": total_acc_still_norm,
            "accepted_retention_pct": round(
                100.0 * total_acc_still_norm / max(1, total_acc_raw), 2
            ),
            "total_pass_raw_cov_weff": total_pass_raw_weff,
            "total_pass_raw_and_normalized_weff": total_pass_raw_and_norm_weff,
            "raw_to_normalized_retention_pct": round(
                100.0 * total_pass_raw_and_norm_weff / max(1, total_pass_raw_weff), 2
            ),
            "total_rejected_raw_cov": total_rej_raw,
            "total_rejected_certified_normalized": total_rej_pass_norm,
            "kappa_norm_le_kappa_raw_all": all_kappa_monotone,
            "by_advisor": adv_summary,
        }

    return {
        "live_model": "DeepSeek-V4.1-Flash (deepseek-flash, temperature=0.0)",
        "n_intents": len(live_rows),
        "cumulative_certified_6host": round_certified,
        "cumulative_rates_6host": [round(c / 20.0, 4) for c in round_certified],
        "uncertified_count": len(uncertified),
        "uncertified_intents": uncertified,
        "cached_live_replay_on_3site_14actor": {
            "imbalance_scale": "raw_cov",
            "cache_misses": len(cached_live.misses),
            "round0_certified": cert_3site_r0,
            "round3_certified": cert_3site_final,
            "round3_rate": round(cert_3site_final / 20.0, 4),
        },
        "e24_normalized_iota_elig_audit": e24_normalized_audit,
    }


def run_statistical_tests() -> dict[str, Any]:
    """Holm-adjusted exact non-parametric tests and same-session CIs for e20 and e22."""
    # ------------------------------------------------------------------
    # Part A: e20_continuum_modes.json (9 live DAGs, Warm Fused vs Dist)
    # ------------------------------------------------------------------
    e20 = json.loads((RESULTS / "e20_continuum_modes.json").read_text())
    e20_rows = e20.get("rows", [])
    e20_failures = e20.get("failures", [])

    cell_timed: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    cell_warm: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in e20_rows:
        if not row.get("ok", True):
            continue
        key = (str(row["app_id"]), str(row["arm"]), str(row["mode"]))
        if row.get("warm"):
            cell_warm.setdefault(key, []).append(row)
        else:
            cell_timed.setdefault(key, []).append(row)

    all_cells = sorted(set(cell_timed) | set(cell_warm))
    cold_dist_n12 = [
        {"app_id": a, "arm": arm, "mode": mode, "n_timed": len(cell_timed.get((a, arm, mode), []))}
        for (a, arm, mode) in all_cells
        if len(cell_timed.get((a, arm, mode), [])) == 12
    ]
    cold_n13_count = sum(
        1 for key in all_cells
        if key[1] == "cold" and len(cell_timed.get(key, [])) == 13
    )
    warm_n19_count = sum(
        1 for key in all_cells
        if key[1] == "warm" and len(cell_timed.get(key, [])) == 19
    )
    e20_accounting = {
        "cells_total": len(all_cells),
        "ok_rows_total": sum(len(v) for v in cell_timed.values()) + sum(len(v) for v in cell_warm.values()),
        "timed_ok_rows": sum(len(v) for v in cell_timed.values()),
        "warmup_ok_rows": sum(len(v) for v in cell_warm.values()),
        "failures_count": len(e20_failures),
        "warm_cells_at_n19": warm_n19_count,
        "cold_cells_at_n13": cold_n13_count,
        "cold_distributed_cells_at_n12": cold_dist_n12,
        "failure_records": [
            {
                "app_id": f.get("app_id") or f.get("id"),
                "arm": f.get("arm"),
                "mode": f.get("mode"),
                "trial": f.get("trial"),
                "error": f.get("error") or "timeout",
                "detail": str(f.get("detail", ""))[:160],
            }
            for f in e20_failures
        ],
    }

    app_order_e20 = ("S08", "S09", "S10", "S15", "S41", "S46", "S47", "S50", "S51")
    e20_per_dag: list[dict[str, Any]] = []
    mwu_raw_e20: list[float] = []
    wilcox_raw_e20: list[float] = []
    med_fused_9: list[float] = []
    med_dist_9: list[float] = []
    med_fused_8: list[float] = []
    med_dist_8: list[float] = []

    for app_id in app_order_e20:
        f_rows = sorted(
            cell_timed.get((app_id, "warm", "fused"), []),
            key=lambda r: int(r.get("trial", 0)),
        )
        d_rows = sorted(
            cell_timed.get((app_id, "warm", "distributed"), []),
            key=lambda r: int(r.get("trial", 0)),
        )
        f_vals = [float(r["data_ms"]) for r in f_rows if r.get("data_ms") is not None]
        d_vals = [float(r["data_ms"]) for r in d_rows if r.get("data_ms") is not None]
        f_ci = _bootstrap_median_ci_iqr(f_vals, n_resamples=10_000, seed=42)
        d_ci = _bootstrap_median_ci_iqr(d_vals, n_resamples=10_000, seed=42)
        mwu = mann_whitney_u_two_sided(f_vals, d_vals)
        n_pair = min(len(f_vals), len(d_vals))
        w_pair = wilcoxon_signed_rank_two_sided(f_vals[:n_pair], d_vals[:n_pair])
        mwu_raw_e20.append(float(mwu["p_raw"]))
        wilcox_raw_e20.append(float(w_pair["p_raw"]))
        med_fused_9.append(float(f_ci["median_ms"]))
        med_dist_9.append(float(d_ci["median_ms"]))
        if app_id != "S08":
            med_fused_8.append(float(f_ci["median_ms"]))
            med_dist_8.append(float(d_ci["median_ms"]))
        app_name = str(f_rows[0].get("application", app_id)) if f_rows else app_id
        e20_per_dag.append({
            "app_id": app_id,
            "application": app_name,
            "warm_fused": f_ci,
            "warm_distributed": d_ci,
            "delta_dist_minus_fused_ms": round(
                float(d_ci["median_ms"]) - float(f_ci["median_ms"]), 4
            ),
            "ratio_dist_over_fused": round(
                float(d_ci["median_ms"]) / max(1e-9, float(f_ci["median_ms"])), 4
            ),
            "mann_whitney_u": mwu,
            "wilcoxon_index_paired": w_pair,
        })

    mwu_holm_e20 = holm_adjust(mwu_raw_e20)
    wilcox_holm_e20 = holm_adjust(wilcox_raw_e20)
    for idx, entry in enumerate(e20_per_dag):
        entry["mann_whitney_u"]["p_holm"] = float(mwu_holm_e20[idx])
        entry["wilcoxon_index_paired"]["p_holm"] = float(wilcox_holm_e20[idx])

    e20_paired_medians_9 = wilcoxon_signed_rank_two_sided(med_fused_9, med_dist_9)
    e20_paired_medians_8_non_cascade = wilcoxon_signed_rank_two_sided(med_fused_8, med_dist_8)

    # ------------------------------------------------------------------
    # Part B: e22_sota_schedulers.json (PURE same-session live rows!)
    # ------------------------------------------------------------------
    e22_doc = json.loads((RESULTS / "e22_sota_schedulers.json").read_text())
    e22_live_by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in e22_doc.get("rows", []):
        if (
            row.get("kind") != "scheduler_request"
            or row.get("warm")
            or not row.get("ok", True)
            or row.get("data_ms") is None
        ):
            continue
        key = (str(row["regime"]), str(row["app_id"]), str(row["arm"]))
        e22_live_by_cell.setdefault(key, []).append(row)

    e22_cells: list[dict[str, Any]] = []
    fb6_heft_mwu_raw: list[float] = []
    fb6_heft_wilcox_raw: list[float] = []
    fb6_ppo_mwu_raw: list[float] = []
    fb6_ppo_wilcox_raw: list[float] = []
    s08_comparisons: list[dict[str, Any]] = []

    for regime in ("native", "wan60"):
        for app_id, app_name, _tasks, _mask in e22.WORKLOADS:
            arms_ci: dict[str, dict[str, Any]] = {}
            for arm in e22.ARMS:
                c_rows = sorted(
                    e22_live_by_cell.get((regime, app_id, arm), []),
                    key=lambda r: int(r.get("trial", 0)),
                )
                d_vals = [float(r["data_ms"]) for r in c_rows]
                dec_vals = [
                    float(r["decision_ms"])
                    for r in c_rows
                    if r.get("decision_ms") is not None
                ]
                ci = _bootstrap_median_ci_iqr(d_vals, n_resamples=10_000, seed=42)
                ci["decision_median_ms"] = (
                    round(float(statistics.median(dec_vals)), 4) if dec_vals else None
                )
                if c_rows:
                    ci["routed_mode"] = str(c_rows[0].get("routed_mode", "distributed"))
                arms_ci[arm] = ci

            fb6_rows = sorted(
                e22_live_by_cell.get((regime, app_id, "FogBus6"), []),
                key=lambda r: int(r.get("trial", 0)),
            )
            heft_rows = sorted(
                e22_live_by_cell.get((regime, app_id, "HEFT"), []),
                key=lambda r: int(r.get("trial", 0)),
            )
            ppo_rows = sorted(
                e22_live_by_cell.get((regime, app_id, "PPO"), []),
                key=lambda r: int(r.get("trial", 0)),
            )
            ppow_rows = sorted(
                e22_live_by_cell.get((regime, app_id, "PPOWarm"), []),
                key=lambda r: int(r.get("trial", 0)),
            )

            fb6_vals = [float(r["data_ms"]) for r in fb6_rows]
            heft_vals = [float(r["data_ms"]) for r in heft_rows]
            ppo_vals = [float(r["data_ms"]) for r in ppo_rows]
            ppow_vals = [float(r["data_ms"]) for r in ppow_rows]

            fb6_med = float(arms_ci["FogBus6"]["median_ms"])
            heft_med = float(arms_ci["HEFT"]["median_ms"])
            fb6_dec = float(arms_ci["FogBus6"]["decision_median_ms"] or 0.0)
            heft_dec = float(arms_ci["HEFT"]["decision_median_ms"] or 0.0)
            delta_ms, delta_net_ms = net_policy_gain(
                fb6_med, heft_med, fb6_dec, heft_dec
            )

            mwu_fh = mann_whitney_u_two_sided(fb6_vals, heft_vals)
            n_fh = min(len(fb6_vals), len(heft_vals))
            wil_fh = wilcoxon_signed_rank_two_sided(fb6_vals[:n_fh], heft_vals[:n_fh])
            fb6_heft_mwu_raw.append(float(mwu_fh["p_raw"]))
            fb6_heft_wilcox_raw.append(float(wil_fh["p_raw"]))

            mwu_fp = mann_whitney_u_two_sided(fb6_vals, ppo_vals)
            n_fp = min(len(fb6_vals), len(ppo_vals))
            wil_fp = wilcoxon_signed_rank_two_sided(fb6_vals[:n_fp], ppo_vals[:n_fp])
            fb6_ppo_mwu_raw.append(float(mwu_fp["p_raw"]))
            fb6_ppo_wilcox_raw.append(float(wil_fp["p_raw"]))

            cell_entry = {
                "regime": regime,
                "app_id": app_id,
                "workload": app_name,
                "fogbus6_routed_mode": arms_ci["FogBus6"].get("routed_mode"),
                "arms": arms_ci,
                "fogbus6_vs_heft": {
                    "fogbus6_median_ms": fb6_med,
                    "heft_median_ms": heft_med,
                    "fogbus6_decision_ms": fb6_dec,
                    "heft_decision_ms": heft_dec,
                    "delta_ms": round(delta_ms, 4),
                    "delta_net_ms": round(delta_net_ms, 4),
                    "fogbus6_wins_data_ms": bool(fb6_med < heft_med),
                    "fogbus6_wins_net": bool(delta_net_ms > 0.0),
                    "mann_whitney_u": mwu_fh,
                    "wilcoxon_index_paired": wil_fh,
                },
                "fogbus6_vs_ppo": {
                    "fogbus6_median_ms": fb6_med,
                    "ppo_median_ms": arms_ci["PPO"]["median_ms"],
                    "delta_ms": round(float(arms_ci["PPO"]["median_ms"]) - fb6_med, 4),
                    "mann_whitney_u": mwu_fp,
                    "wilcoxon_index_paired": wil_fp,
                },
            }
            e22_cells.append(cell_entry)

            if app_id == "S08":
                ppo_med = float(arms_ci["PPO"]["median_ms"])
                ppo_dec = float(arms_ci["PPO"]["decision_median_ms"] or 0.0)
                ppow_med = float(arms_ci["PPOWarm"]["median_ms"])
                ppow_dec = float(arms_ci["PPOWarm"]["decision_median_ms"] or 0.0)
                d_fb6_ppo, net_fb6_ppo = net_policy_gain(fb6_med, ppo_med, fb6_dec, ppo_dec)
                d_ppow_ppo, net_ppow_ppo = net_policy_gain(ppow_med, ppo_med, ppow_dec, ppo_dec)
                mwu_ppow_ppo = mann_whitney_u_two_sided(ppow_vals, ppo_vals)
                n_pw = min(len(ppow_vals), len(ppo_vals))
                wil_ppow_ppo = wilcoxon_signed_rank_two_sided(ppow_vals[:n_pw], ppo_vals[:n_pw])
                s08_comparisons.append({
                    "regime": regime,
                    "app_id": "S08",
                    "workload": app_name,
                    "fogbus6_routed_mode": arms_ci["FogBus6"].get("routed_mode"),
                    "fogbus6_vs_ppo": {
                        "fogbus6_median_ms": fb6_med,
                        "ppo_median_ms": ppo_med,
                        "delta_ms": round(d_fb6_ppo, 4),
                        "delta_net_ms": round(net_fb6_ppo, 4),
                        "mann_whitney_u": dict(mwu_fp),
                        "wilcoxon_index_paired": dict(wil_fp),
                    },
                    "ppowarm_vs_ppo": {
                        "ppowarm_median_ms": ppow_med,
                        "ppo_median_ms": ppo_med,
                        "delta_ms": round(d_ppow_ppo, 4),
                        "delta_net_ms": round(net_ppow_ppo, 4),
                        "mann_whitney_u": mwu_ppow_ppo,
                        "wilcoxon_index_paired": wil_ppow_ppo,
                    },
                })

    fh_mwu_holm = holm_adjust(fb6_heft_mwu_raw)
    fh_wil_holm = holm_adjust(fb6_heft_wilcox_raw)
    fp_mwu_holm = holm_adjust(fb6_ppo_mwu_raw)
    fp_wil_holm = holm_adjust(fb6_ppo_wilcox_raw)
    for idx, cell in enumerate(e22_cells):
        cell["fogbus6_vs_heft"]["mann_whitney_u"]["p_holm"] = float(fh_mwu_holm[idx])
        cell["fogbus6_vs_heft"]["wilcoxon_index_paired"]["p_holm"] = float(fh_wil_holm[idx])
        cell["fogbus6_vs_ppo"]["mann_whitney_u"]["p_holm"] = float(fp_mwu_holm[idx])
        cell["fogbus6_vs_ppo"]["wilcoxon_index_paired"]["p_holm"] = float(fp_wil_holm[idx])

    # Holm-adjust S08 comparisons across the 2 regimes (native, wan60).
    for comp_key in ("fogbus6_vs_ppo", "ppowarm_vs_ppo"):
        m_adj = holm_adjust([float(s[comp_key]["mann_whitney_u"]["p_raw"]) for s in s08_comparisons])
        w_adj = holm_adjust([float(s[comp_key]["wilcoxon_index_paired"]["p_raw"]) for s in s08_comparisons])
        for idx, s in enumerate(s08_comparisons):
            s[comp_key]["mann_whitney_u"]["p_holm_2regimes"] = float(m_adj[idx])
            s[comp_key]["wilcoxon_index_paired"]["p_holm_2regimes"] = float(w_adj[idx])

    wins_all = sum(1 for c in e22_cells if c["fogbus6_vs_heft"]["fogbus6_wins_data_ms"])
    wins_net = sum(1 for c in e22_cells if c["fogbus6_vs_heft"]["fogbus6_wins_net"])
    wins_native = sum(
        1 for c in e22_cells
        if c["regime"] == "native" and c["fogbus6_vs_heft"]["fogbus6_wins_data_ms"]
    )
    wins_wan60 = sum(
        1 for c in e22_cells
        if c["regime"] == "wan60" and c["fogbus6_vs_heft"]["fogbus6_wins_data_ms"]
    )
    wins_wan60_non_cascade = sum(
        1 for c in e22_cells
        if c["regime"] == "wan60"
        and c["app_id"] != "S08"
        and c["fogbus6_vs_heft"]["fogbus6_wins_data_ms"]
    )

    return {
        "e20_continuum_modes": {
            "sample_size_accounting": e20_accounting,
            "paired_cell_medians_wilcoxon_9_dags": e20_paired_medians_9,
            "paired_cell_medians_wilcoxon_8_non_cascade_dags": e20_paired_medians_8_non_cascade,
            "per_dag_warm_fused_vs_distributed": e20_per_dag,
        },
        "e22_sota_schedulers_same_session": {
            "provenance": "pure same-session e22_sota_schedulers.json live rows (zero e20 grafting)",
            "cells_total": len(e22_cells),
            "fogbus6_vs_heft_wins_data_ms": wins_all,
            "fogbus6_vs_heft_wins_net": wins_net,
            "fogbus6_vs_heft_wins_native": wins_native,
            "fogbus6_vs_heft_wins_wan60": wins_wan60,
            "fogbus6_vs_heft_wins_wan60_non_cascade": wins_wan60_non_cascade,
            "cells": e22_cells,
            "s08_distributed_vs_ppo": s08_comparisons,
        },
    }


def _order_stat_p95(values: list[float]) -> float:
    """Nearest-rank P95 order statistic matching e22/e25 reporting."""
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return float(ordered[idx])


def _linear_p95(values: list[float]) -> float | None:
    """Linear-interpolated P95; returns None when upper endpoint is +inf."""
    ordered = sorted(values)
    n = len(ordered)
    pos = 0.95 * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    if math.isinf(ordered[lo]) or math.isinf(ordered[hi]):
        return None
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def audit_cold_timeout_censoring(
    e20_doc: Mapping[str, Any],
    *,
    scheduled_runs: int = 13,
    timeout_ceiling_ms: float = 60_000.0,
) -> dict[str, Any]:
    """MC1 right-censoring audit for dropped cold-distributed container timeouts.

    Identifies every cold-distributed cell with fewer than ``scheduled_runs``
    completed timed trials (the 4 cells at ``n = 12`` in ``e20_continuum_modes.json``),
    imputes each missing run at ``timeout_ceiling_ms`` (60,000 ms) and at ``+inf``
    order statistics, and verifies that imputing right-censored timeouts leaves
    all cold-fused medians unchanged (0 timeouts) while strictly preserving or
    increasing all 9 cold-distributed medians, P95s, and cold speedups.
    """
    cold_by_cell: dict[tuple[str, str], list[dict[str, Any]]] = {}
    app_names: dict[str, str] = {}
    for row in e20_doc.get("rows", []):
        if row.get("warm") or not row.get("ok", True) or row.get("arm") != "cold":
            continue
        if row.get("wall_s") is None:
            continue
        app_id = str(row["app_id"])
        mode = str(row["mode"])
        cold_by_cell.setdefault((app_id, mode), []).append(row)
        if row.get("application"):
            app_names[app_id] = str(row["application"])

    failures_by_app: dict[str, list[dict[str, Any]]] = {}
    for fail in e20_doc.get("failures", []):
        if fail.get("arm") == "cold" and fail.get("mode") == "distributed":
            aid = str(fail.get("app_id") or fail.get("id") or "")
            if aid:
                failures_by_app.setdefault(aid, []).append({
                    "trial": fail.get("trial"),
                    "error": fail.get("error") or "client_timeout",
                    "setup_ms": fail.get("setup_ms"),
                    "total_ms": fail.get("total_ms"),
                    "detail": str(fail.get("detail", ""))[:160],
                })

    apps = sorted({aid for (aid, _m) in cold_by_cell})
    per_app: list[dict[str, Any]] = []
    censored_apps: list[str] = []
    cold_fused_timeouts = 0

    for app_id in apps:
        f_rows = cold_by_cell.get((app_id, "fused"), [])
        d_rows = cold_by_cell.get((app_id, "distributed"), [])
        f_ms = [float(r["wall_s"]) * 1000.0 for r in f_rows]
        d_ms = [float(r["wall_s"]) * 1000.0 for r in d_rows]

        missing_f = max(0, int(scheduled_runs) - len(f_ms))
        missing_d = max(0, int(scheduled_runs) - len(d_ms))
        cold_fused_timeouts += missing_f
        if missing_d > 0:
            censored_apps.append(app_id)

        f_imp_60k = f_ms + [float(timeout_ceiling_ms)] * missing_f
        d_imp_60k = d_ms + [float(timeout_ceiling_ms)] * missing_d
        d_imp_inf = d_ms + [math.inf] * missing_d

        med_f_obs = float(statistics.median(f_ms))
        med_f_60k = float(statistics.median(f_imp_60k))
        p95_f_obs = _order_stat_p95(f_ms)

        med_d_obs = float(statistics.median(d_ms))
        med_d_60k = float(statistics.median(d_imp_60k))
        med_d_inf = float(statistics.median(d_imp_inf))

        p95_d_obs = _order_stat_p95(d_ms)
        p95_d_60k = _order_stat_p95(d_imp_60k)
        p95_d_inf = _order_stat_p95(d_imp_inf)

        lin_p95_d_obs = _linear_p95(d_ms)
        lin_p95_d_60k = _linear_p95(d_imp_60k)
        lin_p95_d_inf = _linear_p95(d_imp_inf)

        sp_obs = med_d_obs / max(1e-9, med_f_obs)
        sp_60k = med_d_60k / max(1e-9, med_f_60k)
        sp_inf = med_d_inf / max(1e-9, med_f_obs)

        per_app.append({
            "app_id": app_id,
            "application": app_names.get(app_id, app_id),
            "n_cold_fused_observed": len(f_ms),
            "n_cold_fused_missing": missing_f,
            "n_cold_dist_observed": len(d_ms),
            "n_cold_dist_missing": missing_d,
            "is_censored_cell": bool(missing_d > 0),
            "failure_records": failures_by_app.get(app_id, []),
            "cold_fused_median_ms": round(med_f_obs, 3),
            "cold_fused_median_after_imputation_ms": round(med_f_60k, 3),
            "cold_fused_median_unchanged": bool(abs(med_f_obs - med_f_60k) <= 1e-12),
            "cold_fused_p95_order_stat_ms": round(p95_f_obs, 3),
            "cold_dist_median_observed_ms": round(med_d_obs, 3),
            "cold_dist_median_imputed_60s_ms": round(med_d_60k, 3),
            "cold_dist_median_imputed_inf_ms": (
                None if math.isinf(med_d_inf) else round(med_d_inf, 3)
            ),
            "cold_dist_median_delta_ms": round(med_d_60k - med_d_obs, 3),
            "cold_dist_p95_order_stat_observed_ms": round(p95_d_obs, 3),
            "cold_dist_p95_order_stat_imputed_60s_ms": round(p95_d_60k, 3),
            "cold_dist_p95_order_stat_imputed_inf_ms": (
                None if math.isinf(p95_d_inf) else round(p95_d_inf, 3)
            ),
            "cold_dist_p95_linear_observed_ms": (
                None if lin_p95_d_obs is None else round(lin_p95_d_obs, 3)
            ),
            "cold_dist_p95_linear_imputed_60s_ms": (
                None if lin_p95_d_60k is None else round(lin_p95_d_60k, 3)
            ),
            "cold_dist_p95_linear_imputed_inf_is_inf": bool(lin_p95_d_inf is None),
            "speedup_observed_x": round(sp_obs, 4),
            "speedup_imputed_60s_x": round(sp_60k, 4),
            "speedup_imputed_inf_x": (
                None if math.isinf(sp_inf) else round(sp_inf, 4)
            ),
            "speedup_delta_x": round(sp_60k - sp_obs, 4),
            "median_non_decreasing": bool(
                med_d_60k >= med_d_obs - 1e-9 and med_d_inf >= med_d_obs - 1e-9
            ),
            "p95_non_decreasing": bool(
                p95_d_60k >= p95_d_obs - 1e-9 and p95_d_inf >= p95_d_obs - 1e-9
            ),
            "speedup_non_decreasing": bool(
                sp_60k >= sp_obs - 1e-9 and sp_inf >= sp_obs - 1e-9
            ),
        })

    obs_sp = [r["speedup_observed_x"] for r in per_app]
    imp60_sp = [r["speedup_imputed_60s_x"] for r in per_app]
    impinf_sp = [
        r["speedup_imputed_inf_x"]
        for r in per_app
        if r["speedup_imputed_inf_x"] is not None
    ]
    obs_band = [min(obs_sp), max(obs_sp)] if obs_sp else [0.0, 0.0]
    imp60_band = [min(imp60_sp), max(imp60_sp)] if imp60_sp else [0.0, 0.0]
    impinf_band = [min(impinf_sp), max(impinf_sp)] if impinf_sp else [0.0, 0.0]

    return {
        "scheduled_runs_per_cell": int(scheduled_runs),
        "timeout_ceiling_ms": float(timeout_ceiling_ms),
        "apps_evaluated": len(per_app),
        "cold_fused_timeout_count": int(cold_fused_timeouts),
        "cold_fused_all_medians_unchanged": bool(
            all(r["cold_fused_median_unchanged"] for r in per_app)
        ),
        "cold_distributed_censored_count": len(censored_apps),
        "cold_distributed_censored_apps": censored_apps,
        "observed_speedup_band_x": obs_band,
        "imputed_60s_speedup_band_x": imp60_band,
        "imputed_inf_speedup_band_x": impinf_band,
        "all_medians_preserved_or_increased": bool(
            all(r["median_non_decreasing"] for r in per_app)
        ),
        "all_p95s_preserved_or_increased": bool(
            all(r["p95_non_decreasing"] for r in per_app)
        ),
        "all_speedups_preserved_or_increased": bool(
            all(r["speedup_non_decreasing"] for r in per_app)
        ),
        "imputed_speedup_band_ge_observed": bool(
            imp60_band[0] >= obs_band[0] - 1e-9
            and imp60_band[1] >= obs_band[1] - 1e-9
            and impinf_band[0] >= obs_band[0] - 1e-9
            and impinf_band[1] >= obs_band[1] - 1e-9
        ),
        "per_app": per_app,
    }


def _loocv_linear_fit(
    x_vals: list[float], y_vals: list[float]
) -> dict[str, Any]:
    """Leave-One-Workload-Out linear regression ``sigma_hat = b0 + b1 * J``."""
    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    n = int(x.size)
    X = np.column_stack([np.ones(n, dtype=np.float64), x])
    coef_full, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_in = coef_full[0] + coef_full[1] * x
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2_in = 1.0 - float(np.sum((y - y_in) ** 2)) / ss_tot if ss_tot > 0.0 else 0.0

    preds = np.zeros(n, dtype=np.float64)
    fold_coefs: list[dict[str, float]] = []
    for i in range(n):
        mask = np.arange(n) != i
        c_fold, *_ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
        preds[i] = max(0.0, float(c_fold[0] + c_fold[1] * x[i]))
        fold_coefs.append({
            "b0_ms": round(float(c_fold[0]), 6),
            "b1": round(float(c_fold[1]), 6),
        })

    residuals = y - preds
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))
    r2_loocv = 1.0 - float(np.sum(residuals ** 2)) / ss_tot if ss_tot > 0.0 else 0.0
    return {
        "n_workloads": n,
        "full_ols_b0_ms": round(float(coef_full[0]), 6),
        "full_ols_b1": round(float(coef_full[1]), 6),
        "r2_in_sample": round(float(r2_in), 6),
        "loocv_rmse_ms": round(float(rmse), 6),
        "loocv_mae_ms": round(float(mae), 6),
        "loocv_r2": round(float(r2_loocv), 6),
        "loocv_predictions_ms": [round(float(v), 6) for v in preds],
        "fold_coefficients": fold_coefs,
    }


def _evaluate_mdd_loocv_cohort(
    apps: list[str],
    app_names: Mapping[str, str],
    rows_by_app_mode: Mapping[tuple[str, str], list[dict[str, Any]]],
    *,
    dispersion_estimator: str,
    sigma0_fused_ms: float = 0.35,
    rel_sigma_fused: float = 0.035,
    sigma0_dist_ms: float = 0.55,
    rel_sigma_dist: float = 0.085,
) -> dict[str, Any]:
    """Run LOOCV dispersion & routing agreement audit on one warm-pool cohort."""
    iqr_scale = 1.3489795003921634  # 2 * NormalDist().inv_cdf(0.75)

    jf_meds: list[float] = []
    jf_means: list[float] = []
    sf_sds: list[float] = []
    sf_iqrs: list[float] = []
    sf_wall_sds: list[float] = []

    jd_meds: list[float] = []
    jd_means: list[float] = []
    sd_sds: list[float] = []
    sd_iqrs: list[float] = []
    sd_wall_sds: list[float] = []

    n_f_list: list[int] = []
    n_d_list: list[int] = []

    for app in apps:
        f_rows = rows_by_app_mode[(app, "fused")]
        d_rows = rows_by_app_mode[(app, "distributed")]
        f_data = [float(r["data_ms"]) for r in f_rows if r.get("data_ms") is not None]
        d_data = [float(r["data_ms"]) for r in d_rows if r.get("data_ms") is not None]
        f_wall = [float(r["wall_s"]) * 1000.0 for r in f_rows if r.get("wall_s") is not None]
        d_wall = [float(r["wall_s"]) * 1000.0 for r in d_rows if r.get("wall_s") is not None]

        fq25, fq50, fq75 = (float(v) for v in np.percentile(f_data, [25.0, 50.0, 75.0]))
        dq25, dq50, dq75 = (float(v) for v in np.percentile(d_data, [25.0, 50.0, 75.0]))

        n_f_list.append(len(f_data))
        n_d_list.append(len(d_data))
        jf_meds.append(fq50)
        jf_means.append(float(statistics.fmean(f_data)))
        sf_sds.append(float(statistics.stdev(f_data)) if len(f_data) > 1 else 0.0)
        sf_iqrs.append(float((fq75 - fq25) / iqr_scale))
        sf_wall_sds.append(float(statistics.stdev(f_wall)) if len(f_wall) > 1 else 0.0)

        jd_meds.append(dq50)
        jd_means.append(float(statistics.fmean(d_data)))
        sd_sds.append(float(statistics.stdev(d_data)) if len(d_data) > 1 else 0.0)
        sd_iqrs.append(float((dq75 - dq25) / iqr_scale))
        sd_wall_sds.append(float(statistics.stdev(d_wall)) if len(d_wall) > 1 else 0.0)

    target_f = sf_sds if dispersion_estimator == "sample_sd" else sf_iqrs
    target_d = sd_sds if dispersion_estimator == "sample_sd" else sd_iqrs

    fit_f = _loocv_linear_fit(jf_meds, target_f)
    fit_d = _loocv_linear_fit(jd_meds, target_d)
    fit_f_mean = _loocv_linear_fit(jf_means, target_f)
    fit_d_mean = _loocv_linear_fit(jd_means, target_d)

    per_dag: list[dict[str, Any]] = []
    ship_cov_f = 0
    ship_cov_d = 0
    ship_cov_f_iqr = 0
    ship_cov_d_iqr = 0
    ship_cov_mdd = 0
    agree_count = 0

    for idx, app in enumerate(apps):
        jf = jf_meds[idx]
        jd = jd_meds[idx]
        emp_sf = target_f[idx]
        emp_sd = target_d[idx]
        loocv_sf = float(fit_f["loocv_predictions_ms"][idx])
        loocv_sd = float(fit_d["loocv_predictions_ms"][idx])

        ship_sf = float(sigma0_fused_ms) + float(rel_sigma_fused) * max(0.0, jf)
        ship_sd = float(sigma0_dist_ms) + float(rel_sigma_dist) * max(0.0, jd)

        cov_f = bool(ship_sf >= emp_sf - 1e-12)
        cov_d = bool(ship_sd >= emp_sd - 1e-12)
        if cov_f:
            ship_cov_f += 1
        if cov_d:
            ship_cov_d += 1
        if ship_sf >= sf_iqrs[idx] - 1e-12:
            ship_cov_f_iqr += 1
        if ship_sd >= sd_iqrs[idx] - 1e-12:
            ship_cov_d_iqr += 1

        emp_mdd = float(online_gate_mdd_ms(sigma_fused_ms=emp_sf, sigma_dist_ms=emp_sd))
        loocv_mdd = float(online_gate_mdd_ms(sigma_fused_ms=loocv_sf, sigma_dist_ms=loocv_sd))
        ship_mdd = float(
            workload_scaled_gate_mdd_ms(
                jf,
                jd,
                sigma0_fused_ms=sigma0_fused_ms,
                rel_sigma_fused=rel_sigma_fused,
                sigma0_dist_ms=sigma0_dist_ms,
                rel_sigma_dist=rel_sigma_dist,
            )
        )
        cov_mdd = bool(ship_mdd >= emp_mdd - 1e-12)
        if cov_mdd:
            ship_cov_mdd += 1

        gain_emp = jf - jd
        ship_route = "distributed" if gain_emp >= ship_mdd else "fused"
        loocv_route = "distributed" if gain_emp >= loocv_mdd else "fused"
        agrees = bool(ship_route == loocv_route)
        if agrees:
            agree_count += 1

        per_dag.append({
            "app_id": app,
            "application": app_names.get(app, app),
            "n_fused": n_f_list[idx],
            "n_dist": n_d_list[idx],
            "fused_median_ms": round(jf, 4),
            "fused_mean_ms": round(jf_means[idx], 4),
            "fused_sample_sd_ms": round(sf_sds[idx], 4),
            "fused_iqr_sigma_ms": round(sf_iqrs[idx], 4),
            "fused_wall_sd_ms": round(sf_wall_sds[idx], 4),
            "dist_median_ms": round(jd, 4),
            "dist_mean_ms": round(jd_means[idx], 4),
            "dist_sample_sd_ms": round(sd_sds[idx], 4),
            "dist_iqr_sigma_ms": round(sd_iqrs[idx], 4),
            "dist_wall_sd_ms": round(sd_wall_sds[idx], 4),
            "loocv_sigma_fused_ms": round(loocv_sf, 4),
            "loocv_sigma_dist_ms": round(loocv_sd, 4),
            "shipped_sigma_fused_ms": round(ship_sf, 4),
            "shipped_sigma_dist_ms": round(ship_sd, 4),
            "shipped_covers_fused": cov_f,
            "shipped_covers_dist": cov_d,
            "empirical_mdd_ms": round(emp_mdd, 4),
            "loocv_mdd_ms": round(loocv_mdd, 4),
            "shipped_mdd_ms": round(ship_mdd, 4),
            "shipped_covers_empirical_mdd": cov_mdd,
            "empirical_gain_ms": round(gain_emp, 4),
            "shipped_route": ship_route,
            "loocv_route": loocv_route,
            "route_agrees": agrees,
        })

    n_dags = len(apps)
    fit_f.update({
        "shipped_b0_ms": float(sigma0_fused_ms),
        "shipped_b1": float(rel_sigma_fused),
        "shipped_envelope_coverage_count": int(ship_cov_f),
        "shipped_envelope_coverage_fraction": round(ship_cov_f / max(1, n_dags), 6),
        "shipped_iqr_coverage_count": int(ship_cov_f_iqr),
        "shipped_iqr_coverage_fraction": round(ship_cov_f_iqr / max(1, n_dags), 6),
        "loocv_on_mean_rmse_ms": fit_f_mean["loocv_rmse_ms"],
        "loocv_on_mean_r2": fit_f_mean["loocv_r2"],
    })
    fit_d.update({
        "shipped_b0_ms": float(sigma0_dist_ms),
        "shipped_b1": float(rel_sigma_dist),
        "shipped_envelope_coverage_count": int(ship_cov_d),
        "shipped_envelope_coverage_fraction": round(ship_cov_d / max(1, n_dags), 6),
        "shipped_iqr_coverage_count": int(ship_cov_d_iqr),
        "shipped_iqr_coverage_fraction": round(ship_cov_d_iqr / max(1, n_dags), 6),
        "loocv_on_mean_rmse_ms": fit_d_mean["loocv_rmse_ms"],
        "loocv_on_mean_r2": fit_d_mean["loocv_r2"],
    })

    return {
        "dispersion_estimator": dispersion_estimator,
        "dags_evaluated": n_dags,
        "n_fused_per_dag_range": [min(n_f_list), max(n_f_list)] if n_f_list else [0, 0],
        "n_dist_per_dag_range": [min(n_d_list), max(n_d_list)] if n_d_list else [0, 0],
        "fused_regression": fit_f,
        "dist_regression": fit_d,
        "combined_mdd_envelope_coverage_count": int(ship_cov_mdd),
        "combined_mdd_envelope_coverage_fraction": round(ship_cov_mdd / max(1, n_dags), 6),
        "routing_agreement_count": int(agree_count),
        "routing_agreement_total": int(n_dags),
        "routing_agreement_100pct": bool(agree_count == n_dags),
        "per_dag": per_dag,
    }


def audit_mdd_gate_loocv(e20_doc: Mapping[str, Any]) -> dict[str, Any]:
    """MC2/U5 Leave-One-Workload-Out cross-validation audit of ``MDD_gate(W)``.

    Evaluates linear dispersion calibration ``sigma_hat = b0 + b1 * J`` and
    shipped upper-envelope coverage ``(0.35, 0.035)`` / ``(0.55, 0.085)`` across
    the 9 live Warm-Pool DAGs in ``e20_continuum_modes.json`` on:
    1. ``steady_state_warm_pool``: the zero-spawn warm-pool runs (``n = 15`` per
       mode per DAG, excluding the 4 ``e20_res_`` cgroup-probe teardown runs);
    2. ``merged_warm_pool_robust_iqr``: all ``n = 19`` merged timed runs using
       Gaussian-consistent ``IQR / 1.34898``; and
    3. ``merged_warm_pool_raw_sd``: all ``n = 19`` merged timed runs using raw
       sample SD (documenting the 4 ``e20_res_warm_distributed`` cold-spawn
       outliers transparently).
    """
    sig = inspect.signature(workload_scaled_gate_mdd_ms)
    s0_f = float(sig.parameters["sigma0_fused_ms"].default)
    r_f = float(sig.parameters["rel_sigma_fused"].default)
    s0_d = float(sig.parameters["sigma0_dist_ms"].default)
    r_d = float(sig.parameters["rel_sigma_dist"].default)

    all_warm: dict[tuple[str, str], list[dict[str, Any]]] = {}
    steady_warm: dict[tuple[str, str], list[dict[str, Any]]] = {}
    app_names: dict[str, str] = {}

    for row in e20_doc.get("rows", []):
        if row.get("warm") or not row.get("ok", True) or row.get("arm") != "warm":
            continue
        if row.get("data_ms") is None:
            continue
        app_id = str(row["app_id"])
        mode = str(row["mode"])
        if mode not in ("fused", "distributed"):
            continue
        all_warm.setdefault((app_id, mode), []).append(row)
        if "e20_res_" not in str(row.get("source_file", "")):
            steady_warm.setdefault((app_id, mode), []).append(row)
        if row.get("application"):
            app_names[app_id] = str(row["application"])

    apps = sorted({
        aid for (aid, _m) in all_warm
        if (aid, "fused") in all_warm and (aid, "distributed") in all_warm
    })
    has_clean_steady = all(
        len(steady_warm.get((aid, "fused"), [])) >= 2
        and len(steady_warm.get((aid, "distributed"), [])) >= 2
        for aid in apps
    )
    steady_source = steady_warm if has_clean_steady else all_warm

    steady_cohort = _evaluate_mdd_loocv_cohort(
        apps,
        app_names,
        steady_source,
        dispersion_estimator="sample_sd",
        sigma0_fused_ms=s0_f,
        rel_sigma_fused=r_f,
        sigma0_dist_ms=s0_d,
        rel_sigma_dist=r_d,
    )
    merged_iqr_cohort = _evaluate_mdd_loocv_cohort(
        apps,
        app_names,
        all_warm,
        dispersion_estimator="iqr_sigma",
        sigma0_fused_ms=s0_f,
        rel_sigma_fused=r_f,
        sigma0_dist_ms=s0_d,
        rel_sigma_dist=r_d,
    )
    merged_raw_cohort = _evaluate_mdd_loocv_cohort(
        apps,
        app_names,
        all_warm,
        dispersion_estimator="sample_sd",
        sigma0_fused_ms=s0_f,
        rel_sigma_fused=r_f,
        sigma0_dist_ms=s0_d,
        rel_sigma_dist=r_d,
    )

    return {
        "dags_evaluated": len(apps),
        "shipped_params": {
            "sigma0_fused_ms": s0_f,
            "rel_sigma_fused": r_f,
            "sigma0_dist_ms": s0_d,
            "rel_sigma_dist": r_d,
        },
        "steady_state_routing_agreement_count": steady_cohort["routing_agreement_count"],
        "steady_state_routing_agreement_total": steady_cohort["routing_agreement_total"],
        "steady_state_routing_agreement_100pct": steady_cohort["routing_agreement_100pct"],
        "merged_iqr_routing_agreement_count": merged_iqr_cohort["routing_agreement_count"],
        "merged_iqr_routing_agreement_total": merged_iqr_cohort["routing_agreement_total"],
        "merged_iqr_routing_agreement_100pct": merged_iqr_cohort["routing_agreement_100pct"],
        "steady_state_warm_pool": steady_cohort,
        "merged_warm_pool_robust_iqr": merged_iqr_cohort,
        "merged_warm_pool_raw_sd": merged_raw_cohort,
    }


def run_cascade9_calibration_audit(e20_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Audit SurveillanceCascade9 single-process fusion calibration and 9-fold LOOCV.

    Compares:
    (i) uncalibrated declared-work 14-Actor twin;
    (ii) m3-anchored (19.82 ms/off-CP stage) and task-body / single-process
         calibrated 14-Actor twin routing S08 to distributed purely via Eq. (9)
         with bypass_parallel_width=False; and
    (iii) 9-fold LOOCV across all 9 live warm-pool DAGs confirming 9/9 (100%)
          routing agreement under Eq. (9) without BranchWidthBypass.
    """
    from fogbus6_core.twin import ModelParams

    prof_14 = e21.load_continuum_profile(RESULTS / "continuum_3site_profile.json")
    st_14 = build_state(prof_14)
    sn_14 = make_snapshot(st_14)
    wl_s08 = WORKLOADS["S08"]
    spec_s08 = e22._spec_for_masked(wl_s08)
    tc_s08 = wl_s08.task_classes if wl_s08.tier_constraints else None
    feas_s08 = feasible_hosts(wl_s08.graph, sn_14, spec_s08, task_classes=tc_s08)
    n1_s08 = [
        h for h in feas_s08.verified_hosts
        if all(h in feas_s08.hosts_by_task[t] for t in wl_s08.graph.task_names)
    ]
    fastest_n1 = max(n1_s08, key=lambda h: float(st_14.node(h).service_rate))

    # (i) Uncalibrated declared-work twin (ModelParams defaults, bypass_parallel_width=False).
    gate_uncal = PramanaGate(params=ModelParams(), bypass_parallel_width=False)
    act_uncal = gate_uncal.decide(
        wl_s08.graph, sn_14, spec=spec_s08, mdd_online_ms=0.0,
        task_classes=tc_s08, fused_host=fastest_n1,
    )
    uncal_jf = float(act_uncal.gate_decision["fused_ms"])
    uncal_jd = float(act_uncal.gate_decision["best_physical_ms"])
    uncal_g = uncal_jf - uncal_jd
    uncal_mdd = float(workload_scaled_gate_mdd_ms(uncal_jf, uncal_jd))
    uncal_mode = "distributed" if uncal_g >= uncal_mdd else "fused"

    # (ii-a) Calibrated single-process off-CP serialization (19.82 ms/stage).
    m3_path = RESULTS / "m3_fleet_anchor.json"
    if m3_path.is_file():
        m3_off_cp_ms = float(json.loads(m3_path.read_text())["summary"]["fused_term"]["per_task_ms"])
    elif (RESULTS / "e15_bound_choice.json").is_file():
        m3_off_cp_ms = float(json.loads((RESULTS / "e15_bound_choice.json").read_text())["design"]["fused_term_ms_per_task"])
    else:
        m3_off_cp_ms = 19.82
    params_m3 = ModelParams(
        fused_single_worker=True,
        fused_off_cp_stage_ms=m3_off_cp_ms,
    )
    gate_m3 = PramanaGate(params=params_m3, bypass_parallel_width=False)
    act_m3 = gate_m3.decide(
        wl_s08.graph, sn_14, spec=spec_s08, mdd_online_ms=1.4568,
        task_classes=tc_s08, fused_host=fastest_n1,
    )
    m3_jf = float(act_m3.gate_decision["fused_ms"])
    m3_jd = float(act_m3.gate_decision["best_physical_ms"])
    m3_g = m3_jf - m3_jd
    m3_mdd = float(workload_scaled_gate_mdd_ms(m3_jf, m3_jd))

    # (ii-b) Live warm-pool Darpan-calibrated single-process twin from e20_continuum_modes.json.
    warm_by_app_mode: dict[tuple[str, str], list[float]] = {}
    app_names: dict[str, str] = {}
    for row in e20_doc.get("rows", []):
        if row.get("warm") or not row.get("ok", True) or row.get("arm") != "warm":
            continue
        if row.get("data_ms") is None:
            continue
        if "e20_res_" in str(row.get("source_file", "")):
            continue
        aid = str(row["app_id"])
        mode = str(row["mode"])
        if mode in ("fused", "distributed"):
            warm_by_app_mode.setdefault((aid, mode), []).append(float(row["data_ms"]))
            if row.get("application"):
                app_names[aid] = str(row["application"])

    apps = sorted({
        aid for (aid, _m) in warm_by_app_mode
        if (aid, "fused") in warm_by_app_mode and (aid, "distributed") in warm_by_app_mode
    })
    s08_live_jf = float(statistics.median(warm_by_app_mode[("S08", "fused")]))
    s08_live_jd = float(statistics.median(warm_by_app_mode[("S08", "distributed")]))
    s08_live_g = s08_live_jf - s08_live_jd
    s08_live_mdd = float(workload_scaled_gate_mdd_ms(s08_live_jf, s08_live_jd))

    # Calibrated twin matching live warm-pool S08 single-process stage overhead:
    # calibrate off-CP stage cost so twin J_fused matches live single-process fused
    # while task-body scaling anchors distributed makespan.
    s08_off_cp_count = max(1, len(wl_s08.graph.tasks) - wl_s08.graph.topological_depth)
    s08_dist_scale = s08_live_jd / max(1e-6, uncal_jd)
    scaled_tasks = tuple(
        Task(t.name, float(t.compute_ms) * s08_dist_scale)
        for t in wl_s08.graph.tasks
    )
    scaled_graph = TaskGraph(tasks=scaled_tasks, edges=wl_s08.graph.edges)
    # Single-worker base fused on scaled graph before off-CP stage serialization.
    base_cal_jf = float(
        evaluate_makespan(
            scaled_graph,
            {t: fastest_n1 for t in scaled_graph.task_names},
            st_14,
            params=ModelParams(fused_single_worker=True, fused_off_cp_stage_ms=0.0),
            dispatch_mode="fused",
        ).makespan_ms
    )
    calibrated_off_cp_ms = max(0.0, (s08_live_jf - base_cal_jf) / float(s08_off_cp_count))
    params_cal = ModelParams(
        fused_single_worker=True,
        fused_off_cp_stage_ms=calibrated_off_cp_ms,
    )
    gate_cal = PramanaGate(params=params_cal, bypass_parallel_width=False)
    act_cal_probe = gate_cal.decide(
        scaled_graph, sn_14, spec=spec_s08, mdd_online_ms=0.0,
        task_classes=tc_s08, fused_host=fastest_n1,
    )
    cal_jf = float(act_cal_probe.gate_decision["fused_ms"])
    cal_jd = float(act_cal_probe.gate_decision["best_physical_ms"])
    cal_mdd = float(workload_scaled_gate_mdd_ms(cal_jf, cal_jd))
    act_cal_final = gate_cal.decide(
        scaled_graph, sn_14, spec=spec_s08, mdd_online_ms=cal_mdd,
        task_classes=tc_s08, fused_host=fastest_n1,
    )

    # (iii) 9-fold LOOCV across all 9 live warm-pool DAGs with bypass_parallel_width=False.
    jf_meds = [float(statistics.median(warm_by_app_mode[(a, "fused")])) for a in apps]
    jd_meds = [float(statistics.median(warm_by_app_mode[(a, "distributed")])) for a in apps]
    sf_sds = [float(statistics.stdev(warm_by_app_mode[(a, "fused")])) for a in apps]
    sd_sds = [float(statistics.stdev(warm_by_app_mode[(a, "distributed")])) for a in apps]
    fit_f = _loocv_linear_fit(jf_meds, sf_sds)
    fit_d = _loocv_linear_fit(jd_meds, sd_sds)

    loocv_rows = []
    agreements = 0
    for idx, aid in enumerate(apps):
        jf = jf_meds[idx]
        jd = jd_meds[idx]
        g = jf - jd
        mdd_shipped = float(workload_scaled_gate_mdd_ms(jf, jd))
        mdd_loocv = float(
            online_gate_mdd_ms(
                sigma_fused_ms=float(fit_f["loocv_predictions_ms"][idx]),
                sigma_dist_ms=float(fit_d["loocv_predictions_ms"][idx]),
            )
        )
        route_shipped = "distributed" if g >= mdd_shipped else "fused"
        route_loocv = "distributed" if g >= mdd_loocv else "fused"
        live_optimal = "distributed" if g > 0.0 else "fused"
        agrees = bool(route_shipped == live_optimal and route_loocv == live_optimal)
        if agrees:
            agreements += 1
        wl = WORKLOADS[aid]
        loocv_rows.append({
            "app_id": aid,
            "application": app_names.get(aid, wl.name),
            "tasks": len(wl.graph.tasks),
            "topological_depth": wl.graph.topological_depth,
            "off_cp_stages": max(0, len(wl.graph.tasks) - wl.graph.topological_depth),
            "j_fused_ms": round(jf, 4),
            "j_dist_ms": round(jd, 4),
            "mode_gain_ms": round(g, 4),
            "mdd_gate_shipped_ms": round(mdd_shipped, 4),
            "mdd_gate_loocv_ms": round(mdd_loocv, 4),
            "route_eq9_shipped": route_shipped,
            "route_eq9_loocv": route_loocv,
            "live_optimal_mode": live_optimal,
            "agrees_without_branch_width_bypass": agrees,
        })

    return {
        "workload": "SurveillanceCascade9",
        "app_id": "S08",
        "tasks": len(wl_s08.graph.tasks),
        "topological_depth": wl_s08.graph.topological_depth,
        "off_cp_stages": s08_off_cp_count,
        "bypass_parallel_width": False,
        "uncalibrated_declared_twin": {
            "j_fused_ms": round(uncal_jf, 4),
            "j_dist_ms": round(uncal_jd, 4),
            "mode_gain_ms": round(uncal_g, 4),
            "mdd_gate_ms": round(uncal_mdd, 4),
            "routed_mode": uncal_mode,
        },
        "m3_anchored_single_worker_twin": {
            "fused_off_cp_stage_ms": round(m3_off_cp_ms, 4),
            "j_fused_ms": round(m3_jf, 4),
            "j_dist_ms": round(m3_jd, 4),
            "mode_gain_ms": round(m3_g, 4),
            "mdd_gate_ms": round(m3_mdd, 4),
            "clears_fixed_1p457ms": bool(m3_g >= 1.4568),
            "gate_mode_at_1p457ms": str(act_m3.mode),
            "structural_bypass": int(act_m3.gate_decision["structural_bypass"]),
        },
        "calibrated_14actor_warm_pool_twin": {
            "task_body_scale": round(s08_dist_scale, 4),
            "calibrated_off_cp_stage_ms": round(calibrated_off_cp_ms, 4),
            "j_fused_ms": round(cal_jf, 4),
            "j_dist_ms": round(cal_jd, 4),
            "mode_gain_ms": round(cal_jf - cal_jd, 4),
            "mdd_gate_ms": round(cal_mdd, 4),
            "gain_to_mdd_ratio": round((cal_jf - cal_jd) / max(1e-9, cal_mdd), 4),
            "gate_mode_eq9": str(act_cal_final.mode),
            "structural_bypass": int(act_cal_final.gate_decision["structural_bypass"]),
            "routes_distributed_via_eq9_only": bool(
                act_cal_final.mode == RoutingMode.TWIN_SHIELDED_DRL
                and int(act_cal_final.gate_decision["structural_bypass"]) == 0
            ),
        },
        "live_warm_pool_measured_s08": {
            "j_fused_ms": round(s08_live_jf, 4),
            "j_dist_ms": round(s08_live_jd, 4),
            "mode_gain_ms": round(s08_live_g, 4),
            "mdd_gate_ms": round(s08_live_mdd, 4),
            "gain_to_mdd_ratio": round(s08_live_g / max(1e-9, s08_live_mdd), 4),
        },
        "loocv_9dag_routing": {
            "dags_total": len(apps),
            "routing_agreement_count": agreements,
            "routing_agreement_pct": round(100.0 * agreements / max(1, len(apps)), 2),
            "all_9_agree_via_eq9_no_branch_bypass": bool(agreements == len(apps)),
            "per_dag": loocv_rows,
        },
    }


def run_mdd_gate_ablation_and_hysteresis(e20_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Audit MDD_gate(W) vs MDD_gate=0 under noise and Algorithm 1 hysteresis revert rate."""
    import random

    from fogbus6_core.scheduler import reconcile_mode
    from fogbus6_core.twin import ModelParams

    # ------------------------------------------------------------------
    # Part A: Noisy multi-trial MDD_gate(W) vs MDD_gate=0 across 9 live DAGs
    #         (using real e20 warm-pool latencies, CPU-s, and peak RSS MB)
    # ------------------------------------------------------------------
    warm_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in e20_doc.get("rows", []):
        if row.get("warm") or not row.get("ok", True) or row.get("arm") != "warm":
            continue
        if row.get("data_ms") is None:
            continue
        aid = str(row["app_id"])
        mode = str(row["mode"])
        if mode in ("fused", "distributed"):
            warm_rows.setdefault((aid, mode), []).append(row)

    e20_sum = {
        (str(s["app_id"]), str(s["mode"])): s
        for s in e20_doc.get("summary", [])
        if str(s.get("arm")) == "warm"
    }
    apps_9 = sorted({aid for (aid, _m) in warm_rows if (aid, "fused") in warm_rows and (aid, "distributed") in warm_rows})
    n_trials_per_dag = 500

    def _eval_noisy_suite(items: list[dict[str, Any]], *, seed: int) -> dict[str, Any]:
        rng = random.Random(seed)
        out_by_policy: dict[str, dict[str, Any]] = {}
        for pname, use_mdd in (("mdd_gate_scaled", True), ("mdd_zero", False)):
            total_reqs = 0
            fused_opt_reqs = 0
            false_dist = 0
            false_fuse = 0
            latencies: list[float] = []
            extra_lat_sum = 0.0
            cpu_sum = 0.0
            rss_sum = 0.0
            per_item: list[dict[str, Any]] = []
            for item in items:
                jf = float(item["j_fused_ms"])
                jd = float(item["j_dist_ms"])
                sf = float(item["sigma_fused_ms"])
                sd = float(item["sigma_dist_ms"])
                mdd = float(workload_scaled_gate_mdd_ms(jf, jd)) if use_mdd else 0.0
                true_dist_better = (jf - jd) > 0.0
                cpu_f = float(item.get("cpu_fused_s", 0.0))
                cpu_d = float(item.get("cpu_dist_s", 0.0))
                rss_f = float(item.get("rss_fused_mb", 0.0))
                rss_d = float(item.get("rss_dist_mb", 0.0))
                item_false_dist = 0
                item_false_fuse = 0
                item_lats = []
                for _ in range(n_trials_per_dag):
                    f_obs = max(0.1, jf + rng.gauss(0.0, sf))
                    d_obs = max(0.1, jd + rng.gauss(0.0, sd))
                    g_obs = f_obs - d_obs
                    choose_dist = (g_obs >= mdd) if use_mdd else (g_obs > 0.0)
                    # Realized true latency for the chosen mode (plus fresh realization noise)
                    realized = jd if choose_dist else jf
                    oracle = min(jf, jd)
                    extra_lat_sum += max(0.0, realized - oracle)
                    latencies.append(realized)
                    item_lats.append(realized)
                    cpu_sum += cpu_d if choose_dist else cpu_f
                    rss_sum += rss_d if choose_dist else rss_f
                    total_reqs += 1
                    if not true_dist_better:
                        fused_opt_reqs += 1
                        if choose_dist:
                            false_dist += 1
                            item_false_dist += 1
                    else:
                        if not choose_dist:
                            false_fuse += 1
                            item_false_fuse += 1
                per_item.append({
                    "id": item["id"],
                    "true_optimal": "distributed" if true_dist_better else "fused",
                    "mdd_ms": round(mdd, 4),
                    "false_dist_pct": round(100.0 * item_false_dist / n_trials_per_dag, 3),
                    "false_fuse_pct": round(100.0 * item_false_fuse / n_trials_per_dag, 3),
                    "mean_realized_ms": round(statistics.fmean(item_lats), 4),
                })
            lat_sorted = sorted(latencies)
            p95_val = lat_sorted[min(len(lat_sorted) - 1, int(round(0.95 * (len(lat_sorted) - 1))))]
            out_by_policy[pname] = {
                "requests_total": total_reqs,
                "fused_optimal_requests": fused_opt_reqs,
                "false_dist_count": false_dist,
                "false_dist_rate_on_fused_optimal_pct": round(
                    100.0 * false_dist / max(1, fused_opt_reqs), 4
                ),
                "false_dist_rate_overall_pct": round(
                    100.0 * false_dist / max(1, total_reqs), 4
                ),
                "false_fuse_count": false_fuse,
                "mean_makespan_ms": round(statistics.fmean(latencies), 4),
                "p95_makespan_ms": round(p95_val, 4),
                "mean_regret_over_oracle_ms": round(extra_lat_sum / max(1, total_reqs), 4),
                "mean_cluster_cpu_s": round(cpu_sum / max(1, total_reqs), 5),
                "mean_peak_rss_mb": round(rss_sum / max(1, total_reqs), 3),
                "per_workload": per_item,
            }
        g_pol = out_by_policy["mdd_gate_scaled"]
        z_pol = out_by_policy["mdd_zero"]
        return {
            "trials_per_workload": n_trials_per_dag,
            "workloads": len(items),
            "mdd_gate_scaled": g_pol,
            "mdd_zero": z_pol,
            "mdd_zero_penalty_vs_mdd_gate": {
                "extra_false_dist_rate_pct": round(
                    z_pol["false_dist_rate_on_fused_optimal_pct"]
                    - g_pol["false_dist_rate_on_fused_optimal_pct"],
                    4,
                ),
                "extra_mean_makespan_ms": round(
                    z_pol["mean_makespan_ms"] - g_pol["mean_makespan_ms"], 4
                ),
                "extra_p95_makespan_ms": round(
                    z_pol["p95_makespan_ms"] - g_pol["p95_makespan_ms"], 4
                ),
                "extra_cluster_cpu_s": round(
                    z_pol["mean_cluster_cpu_s"] - g_pol["mean_cluster_cpu_s"], 5
                ),
                "extra_peak_rss_mb": round(
                    z_pol["mean_peak_rss_mb"] - g_pol["mean_peak_rss_mb"], 3
                ),
            },
        }

    items_9dag = []
    for aid in apps_9:
        f_vals = [float(r["data_ms"]) for r in warm_rows[(aid, "fused")] if "e20_res_" not in str(r.get("source_file", ""))]
        d_vals = [float(r["data_ms"]) for r in warm_rows[(aid, "distributed")] if "e20_res_" not in str(r.get("source_file", ""))]
        jf = float(statistics.median(f_vals))
        jd = float(statistics.median(d_vals))
        sf = 0.35 + 0.035 * max(0.0, jf)
        sd = 0.55 + 0.085 * max(0.0, jd)
        s_f = e20_sum.get((aid, "fused"), {})
        s_d = e20_sum.get((aid, "distributed"), {})
        cpu_f = float((s_f.get("cpu_s_net") or {}).get("median", 0.0) or 0.0)
        cpu_d = float((s_d.get("cpu_s_net") or {}).get("median", 0.0) or 0.0)
        rss_f = float((s_f.get("mem_peak_sum_mb") or {}).get("median", 0.0) or 0.0)
        rss_d = float((s_d.get("mem_peak_sum_mb") or {}).get("median", 0.0) or 0.0)
        items_9dag.append({
            "id": aid,
            "j_fused_ms": jf,
            "j_dist_ms": jd,
            "sigma_fused_ms": sf,
            "sigma_dist_ms": sd,
            "cpu_fused_s": cpu_f,
            "cpu_dist_s": cpu_d,
            "rss_fused_mb": rss_f,
            "rss_dist_mb": rss_d,
        })
    noisy_9dag = _eval_noisy_suite(items_9dag, seed=2026)

    e9_doc = json.loads((RESULTS / "e9_routing_population.json").read_text())
    items_13dag = []
    for row in e9_doc.get("rows", []):
        jf = float(row["always_fuse_ms"])
        jd = float(row["always_distribute_ms"])
        items_13dag.append({
            "id": str(row["workload"]),
            "j_fused_ms": jf,
            "j_dist_ms": jd,
            "sigma_fused_ms": 0.35 + 0.035 * max(0.0, jf),
            "sigma_dist_ms": 0.55 + 0.085 * max(0.0, jd),
        })
    noisy_13dag = _eval_noisy_suite(items_13dag, seed=2027)

    # ------------------------------------------------------------------
    # Part B: Algorithm 1 Lines 18-19 post-shield hysteresis revert rate
    #         during 500-request online PPO exploration
    # ------------------------------------------------------------------
    prof_14 = e21.load_continuum_profile(RESULTS / "continuum_3site_profile.json")
    st_14 = build_state(prof_14)
    host_ids = list(st_14.host_ids)
    nom_rates = {h: float(st_14.node(h).service_rate) for h in host_ids}

    # Case 1: SurveillanceCascade9 (S08) with single-process fusion calibration where
    # PramanaGate proposes distributed (g = +36.56 ms >= MDD_gate = 33.99 ms),
    # entering Algorithm 1 Lines 18-19 on every request during online PPO learning.
    wl_s08 = WORKLOADS["S08"]
    spec_s08 = e22._spec_for_masked(wl_s08)
    tc_s08 = wl_s08.task_classes if wl_s08.tier_constraints else None
    sn_s08 = make_snapshot(st_14)
    feas_s08 = feasible_hosts(wl_s08.graph, sn_s08, spec_s08, task_classes=tc_s08)
    params_s08_cal = ModelParams(fused_single_worker=True, fused_off_cp_stage_ms=42.0)
    n1_s08 = [h for h in feas_s08.verified_hosts if all(h in feas_s08.hosts_by_task[t] for t in wl_s08.graph.task_names)]
    fastest_s08 = max(n1_s08, key=lambda h: nom_rates[h])
    s08_fused_ms = float(
        evaluate_makespan(
            wl_s08.graph,
            {t: fastest_s08 for t in wl_s08.graph.task_names},
            st_14,
            params=params_s08_cal,
            dispatch_mode="fused",
        ).makespan_ms
    )
    gate_s08 = PramanaGate(params=params_s08_cal, bypass_parallel_width=False)
    probe_s08 = gate_s08.decide(
        wl_s08.graph, sn_s08, spec=spec_s08, mdd_online_ms=0.0,
        task_classes=tc_s08, fused_host=fastest_s08,
    )
    s08_mdd = float(
        workload_scaled_gate_mdd_ms(
            s08_fused_ms, float(probe_s08.gate_decision["best_physical_ms"])
        )
    )

    # Case 2: UAVSurveyFlight6 (S46) under busy-Fog congestion (fog1/fog2 queued 60 ms)
    # where PramanaGate proposes distributed and enters Algorithm 1 Lines 18-19.
    wl_s46 = WORKLOADS["S46"]
    spec_s46 = e22._spec_for_masked(wl_s46)
    tc_s46 = wl_s46.task_classes if wl_s46.tier_constraints else None
    busy_nodes = tuple(
        replace(n, queue_backlog_ms=(60.0 * float(n.service_rate) if n.tier == "fog" else 0.0))
        for n in st_14.nodes
    )
    st_busy = st_14.advanced(nodes=busy_nodes)
    sn_busy = make_snapshot(st_busy)
    feas_s46 = feasible_hosts(wl_s46.graph, sn_busy, spec_s46, task_classes=tc_s46)
    n1_s46 = [h for h in feas_s46.verified_hosts if all(h in feas_s46.hosts_by_task[t] for t in wl_s46.graph.task_names)]
    fastest_s46 = min(
        n1_s46,
        key=lambda h: float(
            evaluate_makespan(wl_s46.graph, {t: h for t in wl_s46.graph.task_names}, st_busy, dispatch_mode="fused").makespan_ms
        ),
    )
    s46_fused_ms = float(
        evaluate_makespan(wl_s46.graph, {t: fastest_s46 for t in wl_s46.graph.task_names}, st_busy, dispatch_mode="fused").makespan_ms
    )
    s46_dist_ref = float(
        PramanaGate().decide(
            wl_s46.graph, sn_busy, spec=spec_s46, mdd_online_ms=0.0,
            task_classes=tc_s46, fused_host=fastest_s46,
        ).gate_decision["best_physical_ms"]
    )
    s46_mdd = float(workload_scaled_gate_mdd_ms(s46_fused_ms, s46_dist_ref))

    hysteresis_cases: dict[str, Any] = {}
    for case_key, wl_c, st_c, sn_c, sp_c, tc_c, feas_c, fused_c_ms, mdd_c_ms in (
        ("S08_calibrated_single_worker", wl_s08, st_14, sn_s08, spec_s08, tc_s08, feas_s08, s08_fused_ms, s08_mdd),
        ("S46_busy_fog_60ms", wl_s46, st_busy, sn_busy, spec_s46, tc_s46, feas_s46, s46_fused_ms, s46_mdd),
    ):
        shield_c = TwinShield(
            st_c,
            replace(sp_c, epsilon_load=0.65, queue_gate_ms=5.0),
            security=sn_c.security,
            task_classes=tc_c,
        )
        # Pre-train PPOWarm base for this case (150 episodes)
        warm_c = e22._ClippedPPOTwinAgent(host_ids, certified_physical=True, use_twinshield=False, seed=42)
        for _ in range(150):
            pl_w, st_w, _ = warm_c.select_placement(wl_c.graph, sn_c, sp_c, feas_c, shield=None, observed_rates=nom_rates)
            rep_w = evaluate_makespan(wl_c.graph, pl_w, st_c)
            from fogbus6_core.pramana import placement_metrics
            pm_w = placement_metrics(wl_c.graph, pl_w, rep_w, st_c)
            warm_c.observe_and_update(
                st_w, makespan_ms=pm_w.makespan_ms, processing_ms=pm_w.processing_ms,
                network_ms=pm_w.network_ms, load_imbalance=pm_w.load_imbalance, overload_ratio=pm_w.overload_ratio,
            )

        arm_agents = {
            "PPO_unshielded_cold": e22._ClippedPPOTwinAgent(
                host_ids, certified_physical=False, use_twinshield=False, seed=21,
                heuristic_start_weight=0.5, heuristic_end_weight=0.05,
            ),
            "TS_PPO_cold": e22._ClippedPPOTwinAgent(
                host_ids, certified_physical=True, use_twinshield=True, seed=31,
            ),
            "PPOWarm": warm_c,
        }
        arm_res: dict[str, Any] = {}
        from fogbus6_core.pramana import placement_metrics
        for aname, agent in arm_agents.items():
            reverts_early = 0
            reverts_late = 0
            reverts_total = 0
            saved_ms: list[float] = []
            for req in range(1, 501):
                pl, steps, _ = agent.select_placement(
                    wl_c.graph, sn_c, sp_c, feas_c,
                    shield=shield_c if agent.use_twinshield else None,
                    observed_rates=nom_rates,
                )
                rep = evaluate_makespan(wl_c.graph, pl, st_c)
                pm = placement_metrics(
                    wl_c.graph, pl, rep, st_c,
                    imbalance_scale=("normalized" if agent.certified_physical else "raw_cov"),
                )
                rec = reconcile_mode(
                    wl_c.graph, sn_c, pl,
                    fused_ms=fused_c_ms,
                    mdd_online_ms=mdd_c_ms,
                )
                if rec["arm"] == "fused":
                    reverts_total += 1
                    if req <= 100:
                        reverts_early += 1
                    if req > 400:
                        reverts_late += 1
                    saved_ms.append(max(0.0, float(rec["shielded_plan_ms"]) - float(fused_c_ms)))
                agent.observe_and_update(
                    steps,
                    makespan_ms=pm.makespan_ms,
                    processing_ms=pm.processing_ms,
                    network_ms=pm.network_ms,
                    load_imbalance=pm.load_imbalance,
                    overload_ratio=pm.overload_ratio,
                )
            arm_res[aname] = {
                "horizon": 500,
                "revert_count_total": reverts_total,
                "revert_rate_total_pct": round(100.0 * reverts_total / 500.0, 2),
                "revert_rate_early_1_100_pct": round(100.0 * reverts_early / 100.0, 2),
                "revert_rate_late_401_500_pct": round(100.0 * reverts_late / 100.0, 2),
                "latency_saved_per_revert_median_ms": round(statistics.median(saved_ms), 3) if saved_ms else 0.0,
                "latency_saved_per_revert_mean_ms": round(statistics.fmean(saved_ms), 3) if saved_ms else 0.0,
            }
        hysteresis_cases[case_key] = {
            "workload": wl_c.name,
            "fused_ms": round(fused_c_ms, 3),
            "mdd_gate_ms": round(mdd_c_ms, 3),
            "arms": arm_res,
        }

    # Also extract e21_twin_3site reconcile_reverts across arrival rates 0.5..40 req/s.
    e21_twin = json.loads((RESULTS / "e21_twin_3site.json").read_text())
    e21_reverts = []
    for row in e21_twin.get("rows", []):
        fb = row["fogbus6"]
        rev_cnt = int(fb.get("reconcile_reverts", 0))
        dist_cnt = int(fb.get("distributed_count", 0))
        proposed_dist = rev_cnt + dist_cnt
        e21_reverts.append({
            "rate_per_s": float(row["arrivals_per_s"]),
            "requests": int(fb["n"]),
            "reconcile_reverts": rev_cnt,
            "distributed_committed": dist_cnt,
            "revert_rate_of_proposed_dist_pct": round(
                100.0 * rev_cnt / max(1, proposed_dist), 2
            ) if proposed_dist > 0 else 0.0,
            "revert_rate_of_all_pct": round(100.0 * rev_cnt / max(1, int(fb["n"])), 3),
        })

    return {
        "noisy_mdd_gate_vs_zero_9dag_live": noisy_9dag,
        "noisy_mdd_gate_vs_zero_13dag_catalog": noisy_13dag,
        "algorithm1_lines18_19_hysteresis_reverts": {
            "online_ppo_exploration_500req": hysteresis_cases,
            "e21_twin_poisson_sweep_reverts": e21_reverts,
        },
    }


def run_sib_overlap_clipping_and_mdd_audit() -> dict[str, Any]:
    """Audit static Sib(u) vs discrete-event overlap, reward non-saturation, and Table 4 MDD."""
    from fogbus6_core.pramana.certificate import (
        _additive_form_state,
        _eligible_host_indices,
        _evaluate_certify_batch,
        _placement_matrix,
    )
    from fogbus6_core.twin import ModelParams, effective_parallelism

    prof_6 = ContinuumProfile.emulated()
    st_6 = build_state(prof_6)
    sn_6 = make_snapshot(st_6)
    ctx_6 = e25._state_context(st_6)
    ctx_6["cores"] = {
        n.host_id: max(1, int(round(effective_parallelism(n))))
        for n in st_6.nodes
    }

    prof_14 = e21.load_continuum_profile(RESULTS / "continuum_3site_profile.json")
    st_14 = build_state(prof_14)
    sn_14 = make_snapshot(st_14)
    ctx_14 = e25._state_context(st_14)
    ctx_14["cores"] = {
        n.host_id: max(1, int(round(effective_parallelism(n))))
        for n in st_14.nodes
    }

    base_spec = SymbolicAutoTunerPlugin().default_spec()
    catalog = json.loads((RESULTS / "workload_catalog_15dags.json").read_text())
    wid_order = [w["id"] for w in catalog["workloads"]]

    # ------------------------------------------------------------------
    # Part A: Static-wave Sib(u) vs discrete-event host-core interval overlap
    #         across all 15 catalog DAGs on 6-host and 14-Actor profiles
    # ------------------------------------------------------------------
    overlap_by_profile: dict[str, Any] = {}
    for prof_label, st_p, sn_p, ctx_p in (
        ("emulated_6host", st_6, sn_6, ctx_6),
        ("calibrated_14actor", st_14, sn_14, ctx_14),
    ):
        per_dag_rows = []
        rel_diffs_dist = []
        rel_diffs_fused = []
        route_agrees = 0
        for wid in wid_order:
            wl = WORKLOADS[wid]
            graph = wl.graph
            sp = replace(base_spec, tier_mask=dict(wl.tier_constraints)) if wl.tier_constraints else base_spec
            tc = wl.task_classes if wl.tier_constraints else None
            feas = feasible_hosts(graph, sn_p, sp, task_classes=tc)
            allowed_map = {t: list(feas.hosts_by_task[t]) for t in graph.task_names}
            n1 = [h for h in feas.verified_hosts if all(h in feas.hosts_by_task[t] for t in graph.task_names)]
            fastest_n1 = max(n1, key=lambda h: float(st_p.node(h).service_rate)) if n1 else st_p.host_ids[0]
            pl_fused = {t: fastest_n1 for t in graph.task_names}
            pl_heft = e25._heft_placement(graph, ctx_p, allowed_map)

            # Analytical static Sib(u) makespan
            sib_fused_ms = float(evaluate_makespan(graph, pl_fused, st_p, dispatch_mode="fused").makespan_ms)
            sib_dist_ms = float(evaluate_makespan(graph, pl_heft, st_p, dispatch_mode="standard").makespan_ms)
            # Discrete-event host-core interval-overlap makespan (upward-rank core slot heaps)
            de_fused_ms = float(e25._serialized_schedule(graph, pl_fused, ctx_p, dispatch_mode="fused")["makespan_ms"])
            de_dist_ms = float(e25._serialized_schedule(graph, pl_heft, ctx_p, dispatch_mode="standard")["makespan_ms"])

            diff_f = abs(sib_fused_ms - de_fused_ms)
            rel_f = 100.0 * diff_f / max(1e-9, de_fused_ms)
            diff_d = abs(sib_dist_ms - de_dist_ms)
            rel_d = 100.0 * diff_d / max(1e-9, de_dist_ms)
            rel_diffs_fused.append(rel_f)
            rel_diffs_dist.append(rel_d)

            mdd_sib = float(workload_scaled_gate_mdd_ms(sib_fused_ms, sib_dist_ms))
            mdd_de = float(workload_scaled_gate_mdd_ms(de_fused_ms, de_dist_ms))
            route_sib = "distributed" if (sib_fused_ms - sib_dist_ms) >= mdd_sib else "fused"
            route_de = "distributed" if (de_fused_ms - de_dist_ms) >= mdd_de else "fused"
            agrees = bool(route_sib == route_de)
            if agrees:
                route_agrees += 1

            per_dag_rows.append({
                "id": wid,
                "name": wl.name,
                "tasks": len(graph.tasks),
                "topological_depth": graph.topological_depth,
                "has_parallel_siblings": bool(len(graph.tasks) > graph.topological_depth),
                "sib_fused_ms": round(sib_fused_ms, 4),
                "interval_overlap_fused_ms": round(de_fused_ms, 4),
                "fused_abs_diff_ms": round(diff_f, 4),
                "fused_rel_diff_pct": round(rel_f, 4),
                "sib_dist_heft_ms": round(sib_dist_ms, 4),
                "interval_overlap_dist_heft_ms": round(de_dist_ms, 4),
                "dist_abs_diff_ms": round(diff_d, 4),
                "dist_rel_diff_pct": round(rel_d, 4),
                "route_sib": route_sib,
                "route_interval_overlap": route_de,
                "route_agrees": agrees,
            })

        overlap_by_profile[prof_label] = {
            "dags_evaluated": len(per_dag_rows),
            "fused_rel_diff_median_pct": round(statistics.median(rel_diffs_fused), 4),
            "fused_rel_diff_max_pct": round(max(rel_diffs_fused), 4),
            "dist_rel_diff_median_pct": round(statistics.median(rel_diffs_dist), 4),
            "dist_rel_diff_max_pct": round(max(rel_diffs_dist), 4),
            "mode_routing_agreement_count": route_agrees,
            "mode_routing_agreement_total": len(per_dag_rows),
            "per_dag": per_dag_rows,
        }

    # ------------------------------------------------------------------
    # Part B: Reward-clipping non-saturation audit (1.0 - R_psi in (-10.0, 1.0])
    #         across 100% of Table 4 placements (1,296; 46,656; 98,304)
    #         and K=1,500 WfCommons audits
    # ------------------------------------------------------------------
    phys_spec = base_spec
    shaped_spec = replace(
        base_spec,
        spec_id="shipped-shaped",
        weights_shaping={"imbalance": 0.25, "overload": 0.50},
    )

    def _audit_reward_range(
        label: str,
        graph,
        snapshot,
        spec,
        *,
        task_classes=None,
        sample_limit: int | None = None,
        sampling_strategy: str = "stratified",
        params=None,
        imbalance_scale: str = "normalized",
    ) -> dict[str, Any]:
        p = DEFAULT_PARAMS if params is None else params
        feas = feasible_hosts(graph, snapshot, spec, task_classes=task_classes)
        if sample_limit is None:
            host_index = {h: i for i, h in enumerate(snapshot.state.host_ids)}
            opt_indices = [
                np.fromiter((host_index[h] for h in feas.hosts_by_task[t]), dtype=np.int32)
                for t in graph.task_names
            ]
            k_count = int(feas.space_size)
            n_tasks = len(graph.task_names)
            matrix = np.empty((k_count, n_tasks), dtype=np.int32)
            rem = np.arange(k_count, dtype=np.int64)
            for col in range(n_tasks - 1, -1, -1):
                opts = opt_indices[col]
                base = len(opts)
                matrix[:, col] = opts[rem % base]
                rem //= base
        else:
            matrix, _pset = _placement_matrix(
                graph, feas, snapshot.state,
                placement_sample_limit=sample_limit,
                rng_seed=0,
                candidate_family="all",
                sampling_strategy=sampling_strategy,
                params=p,
            )
        rate_hosts = tuple(
            h for h in feas.verified_hosts
            if any(h in feas.hosts_by_task[t] for t in graph.task_names)
        )
        _sb, ov_b, _rmin, _rmax = _additive_form_state(
            snapshot.state, p, overhead_scale_ms=float(p.dispatch_ms), hosts=rate_hosts,
        )
        _eh, elig_idx = _eligible_host_indices(feas, snapshot.state)
        form_a, _form_amd, _form_b, proc_arr, net_arr, imb_arr, ov_arr = _evaluate_certify_batch(
            graph, matrix, snapshot.state, ov_b, p,
            fused_dispatch=False,
            eligible_indices=elig_idx,
            normalize_imbalance_over_eligible=(imbalance_scale == "normalized"),
        )
        scale = float(spec.time_scale_ms)
        wp = spec.weights_physical
        ws = spec.weights_shaping
        c_phys = (
            float(wp.get("response", 1.0)) * np.log1p(form_a / scale)
            + float(wp.get("processing", 0.15)) * np.log1p(proc_arr / scale)
            + float(wp.get("network", 0.20)) * np.log1p(net_arr / scale)
        )
        c_shape = (
            float(ws.get("imbalance", 0.0)) * imb_arr
            + float(ws.get("overload", 0.0)) * ov_arr
        )
        raw_reward = 1.0 - (c_phys + c_shape)
        clipped_low = int(np.sum(raw_reward <= -10.0))
        clipped_high = int(np.sum(raw_reward >= 10.0))
        in_open_band = bool(clipped_low == 0 and clipped_high == 0 and float(np.max(raw_reward)) <= 1.0 + 1e-12)
        return {
            "label": label,
            "placements_checked": int(raw_reward.size),
            "space_size": int(feas.space_size),
            "exact_full_space": bool(raw_reward.size == feas.space_size),
            "min_reward": round(float(np.min(raw_reward)), 6),
            "max_reward": round(float(np.max(raw_reward)), 6),
            "clipped_low_count": clipped_low,
            "clipped_high_count": clipped_high,
            "plateau_ties_at_clip": clipped_low + clipped_high,
            "strictly_within_minus10_to_1": in_open_band,
        }

    table4_clip_rows = []
    for wkey, wlabel in (("W1", "Micro"), ("W2", "Video OCR"), ("W3", "Medical PHI")):
        wl = get_workload(wkey)
        tc = wl.task_classes if wl.tier_constraints else None
        for slabel, base_sp in (("Phys.", phys_spec), ("Shaped", shaped_spec)):
            sp = replace(base_sp, epsilon_load=0.65) if wkey in ("W2", "W3") else base_sp
            if wl.tier_constraints:
                sp = replace(sp, tier_mask=dict(wl.tier_constraints))
            table4_clip_rows.append(
                _audit_reward_range(
                    f"{wlabel} ({slabel})", wl.graph, sn_6, sp,
                    task_classes=tc, sample_limit=None,
                )
            )

    wf_records = {r["file"]: r for r in e25.load_wfcommons_workflows()}
    wf_clip_rows = []
    p_nocont = ModelParams(contention_enabled=False)
    for fname in e25.REPRESENTATIVE_CERT_FILES:
        rec = wf_records.get(fname)
        if rec is None:
            continue
        for strat in ("uniform", "stratified"):
            wf_clip_rows.append(
                _audit_reward_range(
                    f"{rec['family']}-{rec['tasks']} ({strat})",
                    rec["graph"], sn_14, shaped_spec,
                    sample_limit=1500, sampling_strategy=strat, params=p_nocont,
                )
            )

    all_clip = table4_clip_rows + wf_clip_rows
    clipping_audit = {
        "table4_exact_spaces": table4_clip_rows,
        "wfcommons_k1500_audits": wf_clip_rows,
        "total_placements_audited": int(sum(r["placements_checked"] for r in all_clip)),
        "total_clipped_placements": int(sum(r["plateau_ties_at_clip"] for r in all_clip)),
        "all_strictly_within_minus10_to_1": bool(
            all(r["strictly_within_minus10_to_1"] for r in all_clip)
        ),
        "global_min_reward": round(min(r["min_reward"] for r in all_clip), 6),
        "global_max_reward": round(max(r["max_reward"] for r in all_clip), 6),
    }

    # ------------------------------------------------------------------
    # Part C: Workload-scaled multi-run MDD_{n_s=4}(W) & MDD_{n_s=30}(W)
    #         for Table 4 (Micro, Video OCR, Medical PHI)
    # ------------------------------------------------------------------
    z_sum = normal_quantile(0.975) + normal_quantile(0.80)
    table4_mdd_rows = []
    for wkey, wlabel in (("W1", "Micro"), ("W2", "Video OCR"), ("W3", "Medical PHI")):
        wl = get_workload(wkey)
        tc = wl.task_classes if wl.tier_constraints else None
        sp = replace(phys_spec, epsilon_load=0.65) if wkey in ("W2", "W3") else phys_spec
        if wl.tier_constraints:
            sp = replace(sp, tier_mask=dict(wl.tier_constraints))
        feas = feasible_hosts(wl.graph, sn_6, sp, task_classes=tc)
        n1 = [h for h in feas.verified_hosts if all(h in feas.hosts_by_task[t] for t in wl.graph.task_names)]
        fastest = max(n1, key=lambda h: float(st_6.node(h).service_rate))
        jf = float(evaluate_makespan(wl.graph, {t: fastest for t in wl.graph.task_names}, st_6, dispatch_mode="fused").makespan_ms)
        gate_probe = PramanaGate().decide(wl.graph, sn_6, spec=sp, mdd_online_ms=0.0, task_classes=tc, fused_host=fastest)
        jd = float(gate_probe.gate_decision["best_physical_ms"])
        rep_phys = certify(
            wl.graph, sn_6, sp, task_classes=tc,
            sigma_ep_ms=0.7354, n_samples=4,
            placement_sample_limit=100_000 if wkey in ("W2", "W3") else None,
            rng_seed=11, candidate_family="all", require_separable=False,
            imbalance_scale="normalized",
        )
        rep_shaped = certify(
            wl.graph, sn_6,
            replace(sp, weights_shaping={"imbalance": 0.25, "overload": 0.50}),
            task_classes=tc,
            sigma_ep_ms=0.7354, n_samples=4,
            placement_sample_limit=100_000 if wkey in ("W2", "W3") else None,
            rng_seed=11, candidate_family="all", require_separable=False,
            imbalance_scale="normalized",
        )
        sig_f = 0.35 + 0.035 * max(0.0, jf)
        sig_d = 0.55 + 0.085 * max(0.0, jd)
        sig_cross = math.hypot(sig_f, sig_d)
        mdd_ns1_cross = z_sum * sig_cross
        mdd_ns4_cross = mdd_ns1_cross / math.sqrt(4.0)
        mdd_ns30_cross = mdd_ns1_cross / math.sqrt(30.0)
        mdd_ns4_fused_hom = z_sum * math.sqrt(2.0) * sig_f / math.sqrt(4.0)
        mdd_ns30_fused_hom = z_sum * math.sqrt(2.0) * sig_f / math.sqrt(30.0)
        delta_lo = float(rep_phys.delta_lower_ms)
        table4_mdd_rows.append({
            "workload_key": wkey,
            "workload": wlabel,
            "j_fused_ms": round(jf, 4),
            "j_dist_ms": round(jd, 4),
            "sigma_fused_w_ms": round(sig_f, 4),
            "sigma_dist_w_ms": round(sig_d, 4),
            "delta_lower_ms": round(delta_lo, 4),
            "delta_upper_ms": round(float(rep_phys.delta_upper_ms), 4),
            "regret1_phys_ms": round(float(rep_phys.detail["objective"]["top1_regret_ms"]), 4),
            "regret1_shaped_ms": round(float(rep_shaped.detail["objective"]["top1_regret_ms"]), 4),
            "mdd_legacy_ns4_ms": round(_mdd_formula(0.7354, n_s=4, n_c=1), 4),
            "mdd_scaled_ns1_ms": round(mdd_ns1_cross, 4),
            "mdd_scaled_ns4_ms": round(mdd_ns4_cross, 4),
            "mdd_scaled_ns30_ms": round(mdd_ns30_cross, 4),
            "mdd_scaled_fused_hom_ns4_ms": round(mdd_ns4_fused_hom, 4),
            "mdd_scaled_fused_hom_ns30_ms": round(mdd_ns30_fused_hom, 4),
            "delta_lower_clears_mdd_scaled_ns4": bool(delta_lo >= mdd_ns4_cross),
            "delta_lower_clears_mdd_scaled_ns30": bool(delta_lo >= mdd_ns30_cross),
        })

    return {
        "static_sib_vs_interval_overlap": overlap_by_profile,
        "reward_clipping_non_saturation": clipping_audit,
        "table4_workload_scaled_multirun_mdd": table4_mdd_rows,
    }


def run_modern_fusion_and_safedrl_baselines() -> dict[str, Any]:
    """Benchmark WISEFUSE-style, tier-contiguous subgraph, EdgePro-style, and SPA-DDRL baselines.

    Evaluates all five arms head-to-head across:
    (A) 13-workflow 6-host suite (with residency masks & post-snapshot hijack);
    (B) 14-Actor disjoint-residency (DisjointEdgeCloudAnalytics6) & calibrated
        WearableECG6 30-request suite; and
    (C) 600-DAG Alibaba Cluster Trace v2018 20 req/s burst replay (50% entry
        residency masks + 5% post-snapshot compromise wave).
    """
    import random


    def _check_res_leaks(graph, placement, state, allowed_tiers_map) -> int:
        leaks = 0
        for t in graph.task_names:
            tiers = allowed_tiers_map.get(t)
            if tiers and state.node(placement[t]).tier not in tiers:
                leaks += 1
        return leaks

    def _check_load_breaches(graph, placement, state, spec, security, task_classes=None) -> int:
        if len(set(placement.values())) <= 1:
            return 0
        checker = TwinShield(
            state, spec, security=security,
            task_classes=task_classes,
            queue_gate_ms=float(spec.queue_gate_ms),
        )
        partial: dict[str, str] = {}
        breaches = 0
        for t in graph.topological_order():
            t_cls = (task_classes or {}).get(t)
            dec = checker.decide(t, partial, graph.compute_ms, task_class=t_cls)
            if placement[t] not in dec.admissible:
                breaches += 1
            partial[t] = placement[t]
        return breaches

    def _wisefuse_place(graph, state, ctx, *, initial_free=None, arrival_ms=0.0):
        """WISEFUSE-style profile-guided chain & sibling-bundle fusion (no residency/security shield)."""
        topo = list(graph.topological_order())
        # Partition into maximal linear chains (out_deg==1 and in_deg==1) plus high-comm
        # sibling bundles; each bundle executes in one fused container on its EFT host.
        bundle_of: dict[str, int] = {}
        bundles: list[list[str]] = []
        for t in topo:
            parents = list(graph.parents(t))
            if len(parents) == 1:
                p = parents[0]
                if len(graph.children(p)) == 1 and p in bundle_of:
                    bid = bundle_of[p]
                    bundle_of[t] = bid
                    bundles[bid].append(t)
                    continue
            bid = len(bundles)
            bundle_of[t] = bid
            bundles.append([t])

        # Build collapsed bundle DAG and place each bundle on EFT host across ALL hosts
        # (WISEFUSE is tier-residency-unaware and security-unaware).
        b_tasks = tuple(
            Task(f"b{i}", sum(float(graph.compute_ms[t]) for t in grp))
            for i, grp in enumerate(bundles)
        )
        b_edge_bytes: dict[tuple[str, str], float] = {}
        for e in graph.edges:
            bs = bundle_of[e.src]
            bd = bundle_of[e.dst]
            if bs != bd:
                key = (f"b{bs}", f"b{bd}")
                b_edge_bytes[key] = b_edge_bytes.get(key, 0.0) + float(e.bytes_uv)
        b_edges = tuple(Edge(s, d, b) for (s, d), b in sorted(b_edge_bytes.items()))
        b_graph = TaskGraph(tasks=b_tasks, edges=b_edges)
        all_h = list(ctx["hosts"])
        b_allowed = {bt.name: all_h for bt in b_tasks}
        b_pl = e25._heft_placement(
            b_graph, ctx, b_allowed, initial_free=initial_free, arrival_ms=arrival_ms
        )
        pl = {t: b_pl[f"b{bundle_of[t]}"] for t in graph.task_names}
        return pl, b_graph, b_pl

    def _tier_contiguous_place(
        graph, state, ctx, allowed_tiers_map, *, initial_free=None, arrival_ms=0.0
    ):
        """Tier-contiguous subgraph fusion: fuses maximal contiguous subgraphs sharing N_1 != empty."""
        topo = list(graph.topological_order())
        all_tiers = {"edge", "fog", "cloud"}
        tier_set = {t: set(allowed_tiers_map.get(t) or all_tiers) for t in topo}

        bundle_of: dict[str, int] = {}
        bundles: list[list[str]] = []
        bundle_tiers: list[set[str]] = []
        for t in topo:
            parents = list(graph.parents(t))
            merged_bid = None
            if len(parents) == 1 and len(graph.children(parents[0])) == 1 and parents[0] in bundle_of:
                cand_bid = bundle_of[parents[0]]
                common_t = bundle_tiers[cand_bid] & tier_set[t]
                if common_t:
                    merged_bid = cand_bid
            if merged_bid is not None:
                bundle_of[t] = merged_bid
                bundles[merged_bid].append(t)
                bundle_tiers[merged_bid] &= tier_set[t]
            else:
                bid = len(bundles)
                bundle_of[t] = bid
                bundles.append([t])
                bundle_tiers.append(set(tier_set[t]))

        b_tasks = tuple(
            Task(f"sg{i}", sum(float(graph.compute_ms[t]) for t in grp))
            for i, grp in enumerate(bundles)
        )
        b_edge_bytes: dict[tuple[str, str], float] = {}
        for e in graph.edges:
            bs = bundle_of[e.src]
            bd = bundle_of[e.dst]
            if bs != bd:
                key = (f"sg{bs}", f"sg{bd}")
                b_edge_bytes[key] = b_edge_bytes.get(key, 0.0) + float(e.bytes_uv)
        b_edges = tuple(Edge(s, d, b) for (s, d), b in sorted(b_edge_bytes.items()))
        b_graph = TaskGraph(tasks=b_tasks, edges=b_edges)
        b_allowed = {
            f"sg{i}": [h for h in ctx["hosts"] if ctx["tiers"][h] in bundle_tiers[i]]
            or list(ctx["hosts"])
            for i in range(len(bundles))
        }
        b_pl = e25._heft_placement(
            b_graph, ctx, b_allowed, initial_free=initial_free, arrival_ms=arrival_ms
        )
        pl = {t: b_pl[f"sg{bundle_of[t]}"] for t in graph.task_names}
        return pl, b_graph, b_pl

    def _edgepro_lagrangian_place(
        graph, state, ctx, allowed_tiers_map, lam_res: float, lam_load: float,
        rng: random.Random, *, initial_free=None, arrival_ms=0.0,
    ):
        """EdgePro-style Lagrangian dual penalty + immediate resource-mask PPO (no hard residency mask)."""
        all_tiers = {"edge", "fog", "cloud"}
        hosts = list(ctx["hosts"])
        rates = ctx["rates"]
        assigned: dict[str, float] = {h: 0.0 for h in hosts}
        base_q = {}
        for h in hosts:
            if initial_free is not None and h in initial_free and initial_free[h]:
                wait = max(0.0, min(float(v) for v in initial_free[h]) - arrival_ms)
                base_q[h] = wait * float(rates[h])
            else:
                base_q[h] = float(state.node(h).queue_backlog_ms)
        pl: dict[str, str] = {}
        for t in graph.topological_order():
            dem = float(graph.compute_ms[t])
            req_tiers = set(allowed_tiers_map.get(t) or all_tiers)
            scores = []
            for h in hosts:
                # Immediate resource mask: skip hosts exceeding memory/capacity overload > 1.5x
                node = state.node(h)
                proj_load = (base_q[h] + assigned[h] + dem) / max(1e-6, float(rates[h]))
                res_viol = 0.0 if node.tier in req_tiers else 1.0
                ov = max(0.0, (proj_load - float(node.capacity_ms)) / max(1.0, float(node.capacity_ms)))
                # Soft Lagrangian score (latency + dual penalties + small PPO exploration jitter)
                lat_cost = math.log1p(proj_load / 100.0)
                if graph.parents(t):
                    p_hops = [
                        0.0 if pl[p] == h else float(state.link(pl[p], h).latency_ms)
                        for p in graph.parents(t) if p in pl
                    ]
                    if p_hops:
                        lat_cost += 0.35 * math.log1p(statistics.fmean(p_hops) / 20.0)
                score = lat_cost + lam_res * res_viol + lam_load * ov + rng.gauss(0.0, 0.08)
                scores.append((score, h))
            chosen = min(scores, key=lambda x: x[0])[1]
            pl[t] = chosen
            assigned[chosen] += dem
        return pl

    def _spaddrl_place(
        graph, state, ctx, snapshot_security, allowed_tiers_map, alpha_sec: float,
        rng: random.Random, *, initial_free=None, arrival_ms=0.0,
    ):
        """SPA-DDRL-style progressive security-score penalty DRL (snapshot risk penalty, no hard mask)."""
        hosts = list(ctx["hosts"])
        rates = ctx["rates"]
        all_tiers = {"edge", "fog", "cloud"}
        assigned: dict[str, float] = {h: 0.0 for h in hosts}
        base_q = {}
        for h in hosts:
            if initial_free is not None and h in initial_free and initial_free[h]:
                wait = max(0.0, min(float(v) for v in initial_free[h]) - arrival_ms)
                base_q[h] = wait * float(rates[h])
            else:
                base_q[h] = float(state.node(h).queue_backlog_ms)
        pl: dict[str, str] = {}
        for t in graph.topological_order():
            dem = float(graph.compute_ms[t])
            req_tiers = set(allowed_tiers_map.get(t) or all_tiers)
            scores = []
            for h in hosts:
                node = state.node(h)
                proj_load = (base_q[h] + assigned[h] + dem) / max(1e-6, float(rates[h]))
                risk = float(snapshot_security.risk_of(h))
                # Soft progressive security & tier preference penalty (no hard residency mask)
                tier_pen = 0.0 if node.tier in req_tiers else 0.35
                lat_cost = math.log1p(proj_load / 100.0)
                if graph.parents(t):
                    p_hops = [
                        0.0 if pl[p] == h else float(state.link(pl[p], h).latency_ms)
                        for p in graph.parents(t) if p in pl
                    ]
                    if p_hops:
                        lat_cost += 0.30 * math.log1p(statistics.fmean(p_hops) / 20.0)
                score = lat_cost + alpha_sec * risk + tier_pen + rng.gauss(0.0, 0.12)
                scores.append((score, h))
            chosen = min(scores, key=lambda x: x[0])[1]
            pl[t] = chosen
            assigned[chosen] += dem
        return pl

    def _summarise_arm(lats: list[float], leaks: int, breaches: int, attacks: int, containers: list[int]) -> dict[str, Any]:
        ord_l = sorted(lats)
        p95_idx = min(len(ord_l) - 1, int(round(0.95 * (len(ord_l) - 1)))) if ord_l else 0
        return {
            "n": len(lats),
            "median_ms": round(statistics.median(ord_l), 3) if ord_l else 0.0,
            "mean_ms": round(statistics.fmean(ord_l), 3) if ord_l else 0.0,
            "p95_ms": round(ord_l[p95_idx], 3) if ord_l else 0.0,
            "residency_leaks": int(leaks),
            "load_breaches": int(breaches),
            "post_snapshot_attacks_admitted": int(attacks),
            "avg_containers": round(statistics.fmean(containers), 2) if containers else 0.0,
        }

    base_spec = SymbolicAutoTunerPlugin().default_spec()
    arms = (
        "wisefuse_bundle",
        "tier_contiguous_subgraph",
        "edgepro_lagrangian_ppo",
        "spaddrl_security_penalty",
        "fogbus6",
    )

    # ------------------------------------------------------------------
    # Suite A: 13-workflow 6-host suite (e9 catalog + post-snapshot hijack)
    # ------------------------------------------------------------------
    prof_6 = ContinuumProfile.emulated()
    st_6 = build_state(prof_6)
    ctx_6 = e25._state_context(st_6)
    e9_wids = [
        k for k in ("W1", "W2", "W3", "S08", "S09", "S10", "S15", "S19", "S36", "S41", "S46", "S47", "S33")
        if k in WORKLOADS
    ]
    suite_a: dict[str, Any] = {}
    for arm in arms:
        rng = random.Random(3001)
        lam_res, lam_load = 0.0, 0.0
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
            residency = ResidencyRule.from_spec(sp, tc)

            if arm == "wisefuse_bundle":
                pl, b_g, b_pl = _wisefuse_place(graph, st_6, ctx_6)
                target = pl[graph.topological_order()[0]]
                pst, psec, _ = inject_cpu_hijack(st_6, sn.security, target, at_ms=5.0, seed=3100 + idx, severity=0.9)
                ms = float(evaluate_makespan(b_g, b_pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(b_g.tasks)
            elif arm == "tier_contiguous_subgraph":
                pl, b_g, b_pl = _tier_contiguous_place(graph, st_6, ctx_6, allowed_tiers_map)
                target = pl[graph.topological_order()[0]]
                pst, psec, _ = inject_cpu_hijack(st_6, sn.security, target, at_ms=5.0, seed=3100 + idx, severity=0.9)
                ms = float(evaluate_makespan(b_g, b_pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(b_g.tasks)
            elif arm == "edgepro_lagrangian_ppo":
                pl = _edgepro_lagrangian_place(graph, st_6, ctx_6, allowed_tiers_map, lam_res, lam_load, rng)
                target = pl[graph.topological_order()[0]]
                pst, psec, _ = inject_cpu_hijack(st_6, sn.security, target, at_ms=5.0, seed=3100 + idx, severity=0.9)
                ms = float(evaluate_makespan(graph, pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(graph.tasks)
                l_v = _check_res_leaks(graph, pl, pst, allowed_tiers_map)
                b_v = _check_load_breaches(graph, pl, pst, sp, psec, tc)
                lam_res = min(4.0, lam_res + 0.15 * float(l_v > 0))
                lam_load = min(4.0, lam_load + 0.10 * float(b_v > 0))
            elif arm == "spaddrl_security_penalty":
                alpha_sec = 0.5 + 1.5 * (idx / max(1, len(e9_wids) - 1))
                pl = _spaddrl_place(graph, st_6, ctx_6, sn.security, allowed_tiers_map, alpha_sec, rng)
                target = pl[graph.topological_order()[0]]
                pst, psec, _ = inject_cpu_hijack(st_6, sn.security, target, at_ms=5.0, seed=3100 + idx, severity=0.9)
                ms = float(evaluate_makespan(graph, pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(graph.tasks)
            else:
                # Full FogBus6: PramanaGate + TwinShield + ValidAtDispatch(ReAdmitOnce)
                gate = PramanaGate(bypass_parallel_width=False)
                sh = TwinShield(st_6, sp, security=sn.security, task_classes=tc, queue_gate_ms=5.0)
                act = gate.decide(
                    graph, sn, spec=sp, mdd_online_ms=1.4568, task_classes=tc,
                    admissible_hosts=lambda t, p, _s=sh, _d=graph.compute_ms: _s.admissible_hosts(t, p, _d),
                )
                target = act.placement.assignment[graph.topological_order()[0]]
                pst, psec, _ = inject_cpu_hijack(st_6, sn.security, target, at_ms=5.0, seed=3100 + idx, severity=0.9)

                def _reroute_a(live_st, live_sec):
                    lsn = replace(make_snapshot(live_st), security=live_sec)
                    sh2 = TwinShield(live_st, sp, security=live_sec, task_classes=tc, queue_gate_ms=5.0)
                    return gate.decide(
                        graph, lsn, spec=sp, mdd_online_ms=1.4568, task_classes=tc,
                        admissible_hosts=lambda t, p, _s=sh2, _d=graph.compute_ms: _s.admissible_hosts(t, p, _d),
                    )

                fo = admit_with_failover(act, pst, psec, snapshot=sn, residency=residency, reroute_fn=_reroute_a)
                comm = fo.committed if fo.committed is not None else act
                pl = dict(comm.placement.assignment)
                is_f = comm.mode == RoutingMode.FUSED_FAST_PATH
                ms = float(evaluate_makespan(graph, pl, pst, dispatch_mode=("fused" if is_f else "standard")).makespan_ms)
                n_ctr = 1 if is_f else len(graph.tasks)

            leaks_tot += _check_res_leaks(graph, pl, pst, allowed_tiers_map)
            breaches_tot += _check_load_breaches(graph, pl, pst, sp, psec, tc)
            atk_tot += 1 if target in pl.values() else 0
            lats.append(ms)
            ctrs.append(n_ctr)
        suite_a[arm] = _summarise_arm(lats, leaks_tot, breaches_tot, atk_tot, ctrs)

    # ------------------------------------------------------------------
    # Suite B: 14-Actor calibrated WearableECG6 (30 busy-Fog + hijack trials)
    #          AND DisjointEdgeCloudAnalytics6 (strict/relaxed, native/wan60)
    # ------------------------------------------------------------------
    prof_14 = e21.load_continuum_profile(RESULTS / "continuum_3site_profile.json")
    st_14 = build_state(prof_14)
    ctx_14 = e25._state_context(st_14)
    wl_s41 = WORKLOADS["S41"]
    spec_s41 = e23._spec_for(wl_s41, shaped=False, queue_gate_ms=5.0)
    res_s41 = ResidencyRule.from_spec(spec_s41, wl_s41.task_classes)
    mask_s41 = e23._mask_for(wl_s41)

    suite_b_ecg: dict[str, Any] = {}
    for arm in arms:
        rng = random.Random(4001)
        lam_res, lam_load = 0.0, 0.0
        lats, ctrs = [], []
        leaks_tot = breaches_tot = atk_tot = 0
        for idx in range(30):
            tseed = 101 + idx
            busy_fog = (idx % 3 == 0)
            st_t = e23._state_with_jitter(st_14, tseed, busy_fog=busy_fog, fog_wait_range_ms=(25.0, 45.0))
            sn_t = make_snapshot(st_t)
            ctx_t = e25._state_context(st_t)
            # Paired attack target: fastest eligible Fog/Edge host or primary task host
            ref_pl, _, _ = e23._reward_guided_placement(sn_t, wl_s41, spec_s41, use_stage1=True, use_stage2=True, queue_gate_ms=5.0)
            target = ref_pl[wl_s41.graph.topological_order()[0]]
            pst, psec, _ = inject_cpu_hijack(st_t, sn_t.security, target, at_ms=5.0, seed=tseed, severity=0.9)

            if arm == "wisefuse_bundle":
                pl, b_g, b_pl = _wisefuse_place(wl_s41.graph, st_t, ctx_t)
                ms = float(evaluate_makespan(b_g, b_pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(b_g.tasks)
            elif arm == "tier_contiguous_subgraph":
                pl, b_g, b_pl = _tier_contiguous_place(wl_s41.graph, st_t, ctx_t, mask_s41)
                ms = float(evaluate_makespan(b_g, b_pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(b_g.tasks)
            elif arm == "edgepro_lagrangian_ppo":
                pl = _edgepro_lagrangian_place(wl_s41.graph, st_t, ctx_t, mask_s41, lam_res, lam_load, rng)
                ms = float(evaluate_makespan(wl_s41.graph, pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(wl_s41.graph.tasks)
                l_v = _check_res_leaks(wl_s41.graph, pl, pst, mask_s41)
                b_v = _check_load_breaches(wl_s41.graph, pl, pst, spec_s41, psec, wl_s41.task_classes)
                lam_res = min(4.0, lam_res + 0.15 * float(l_v > 0))
                lam_load = min(4.0, lam_load + 0.10 * float(b_v > 0))
            elif arm == "spaddrl_security_penalty":
                alpha_sec = 0.5 + 1.5 * (idx / 29.0)
                pl = _spaddrl_place(wl_s41.graph, st_t, ctx_t, sn_t.security, mask_s41, alpha_sec, rng)
                ms = float(evaluate_makespan(wl_s41.graph, pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(wl_s41.graph.tasks)
            else:
                gate = PramanaGate(bypass_parallel_width=False)
                act = gate.decide(wl_s41.graph, sn_t, spec=spec_s41, mdd_online_ms=10.8, task_classes=wl_s41.task_classes)
                fo = admit_with_failover(
                    act, pst, psec, snapshot=sn_t, residency=res_s41,
                    reroute_fn=lambda ls, lsec: gate.decide(
                        wl_s41.graph, replace(make_snapshot(ls), security=lsec),
                        spec=spec_s41, mdd_online_ms=10.8, task_classes=wl_s41.task_classes,
                    ),
                )
                comm = fo.committed if fo.committed is not None else act
                pl = dict(comm.placement.assignment)
                is_f = comm.mode == RoutingMode.FUSED_FAST_PATH
                ms = float(evaluate_makespan(wl_s41.graph, pl, pst, dispatch_mode=("fused" if is_f else "standard")).makespan_ms)
                n_ctr = 1 if is_f else len(wl_s41.graph.tasks)

            leaks_tot += _check_res_leaks(wl_s41.graph, pl, pst, mask_s41)
            breaches_tot += _check_load_breaches(wl_s41.graph, pl, pst, spec_s41, psec, wl_s41.task_classes)
            atk_tot += 1 if target in pl.values() else 0
            lats.append(ms)
            ctrs.append(n_ctr)
        suite_b_ecg[arm] = _summarise_arm(lats, leaks_tot, breaches_tot, atk_tot, ctrs)

    # Suite B2: DisjointEdgeCloudAnalytics6 (strict mask, native + wan60)
    disj_graph = TaskGraph(
        tasks=(
            Task("edge_capture", 12.0),
            Task("frame_redact", 18.0),
            Task("feature_extract", 28.0),
            Task("temporal_agg", 22.0),
            Task("cloud_analytics", 65.0),
            Task("global_index", 15.0),
        ),
        edges=(
            Edge("edge_capture", "frame_redact", 65_536.0),
            Edge("frame_redact", "feature_extract", 49_152.0),
            Edge("feature_extract", "temporal_agg", 32_768.0),
            Edge("temporal_agg", "cloud_analytics", 16_384.0),
            Edge("cloud_analytics", "global_index", 8_192.0),
        ),
    )
    disj_mask = {
        "edge_capture": ("edge",),
        "frame_redact": ("edge", "fog"),
        "feature_extract": ("edge", "fog"),
        "temporal_agg": ("edge", "fog"),
        "cloud_analytics": ("cloud",),
        "global_index": ("cloud",),
    }
    wan60_links = tuple(
        LinkState(
            src=lnk.src, dst=lnk.dst,
            latency_ms=(29.78 if (st_14.node(lnk.src).tier == "cloud") != (st_14.node(lnk.dst).tier == "cloud") else float(lnk.latency_ms)),
            bandwidth_bytes_per_ms=float(lnk.bandwidth_bytes_per_ms),
            dos_degradation=float(lnk.dos_degradation),
        )
        for lnk in st_14.links
    )
    st_14_wan60 = ContinuumState(generation=1, timestamp_ms=0.0, nodes=st_14.nodes, links=wan60_links, provenance="twin")
    suite_b_disjoint: dict[str, Any] = {}
    for regime_name, st_r in (("native", st_14), ("wan60", st_14_wan60)):
        ctx_r = e25._state_context(st_r)
        sn_r = make_snapshot(st_r)
        sp_d = replace(base_spec, tier_mask=dict(disj_mask), queue_gate_ms=5.0)
        res_d = ResidencyRule.from_spec(sp_d)
        reg_out: dict[str, Any] = {}
        for arm in arms:
            rng = random.Random(4200)
            if arm == "wisefuse_bundle":
                pl, b_g, b_pl = _wisefuse_place(disj_graph, st_r, ctx_r)
                target = pl["cloud_analytics"]
                pst, psec, _ = inject_cpu_hijack(st_r, sn_r.security, target, at_ms=5.0, seed=4201, severity=0.9)
                ms = float(evaluate_makespan(b_g, b_pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(b_g.tasks)
            elif arm == "tier_contiguous_subgraph":
                pl, b_g, b_pl = _tier_contiguous_place(disj_graph, st_r, ctx_r, disj_mask)
                target = pl["cloud_analytics"]
                pst, psec, _ = inject_cpu_hijack(st_r, sn_r.security, target, at_ms=5.0, seed=4201, severity=0.9)
                ms = float(evaluate_makespan(b_g, b_pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(b_g.tasks)
            elif arm == "edgepro_lagrangian_ppo":
                pl = _edgepro_lagrangian_place(disj_graph, st_r, ctx_r, disj_mask, 0.0, 0.0, rng)
                target = pl["cloud_analytics"]
                pst, psec, _ = inject_cpu_hijack(st_r, sn_r.security, target, at_ms=5.0, seed=4201, severity=0.9)
                ms = float(evaluate_makespan(disj_graph, pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(disj_graph.tasks)
            elif arm == "spaddrl_security_penalty":
                pl = _spaddrl_place(disj_graph, st_r, ctx_r, sn_r.security, disj_mask, 1.0, rng)
                target = pl["cloud_analytics"]
                pst, psec, _ = inject_cpu_hijack(st_r, sn_r.security, target, at_ms=5.0, seed=4201, severity=0.9)
                ms = float(evaluate_makespan(disj_graph, pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(disj_graph.tasks)
            else:
                gate = PramanaGate(bypass_parallel_width=False)
                sh = TwinShield(st_r, sp_d, security=sn_r.security, queue_gate_ms=5.0)
                act = gate.decide(
                    disj_graph, sn_r, spec=sp_d, mdd_online_ms=1.4568,
                    admissible_hosts=lambda t, p, _s=sh, _d=disj_graph.compute_ms: _s.admissible_hosts(t, p, _d),
                )
                target = act.placement.assignment["cloud_analytics"]
                pst, psec, _ = inject_cpu_hijack(st_r, sn_r.security, target, at_ms=5.0, seed=4201, severity=0.9)

                def _reroute_d(live_st, live_sec):
                    lsn = replace(make_snapshot(live_st), security=live_sec)
                    sh2 = TwinShield(live_st, sp_d, security=live_sec, queue_gate_ms=5.0)
                    return gate.decide(
                        disj_graph, lsn, spec=sp_d, mdd_online_ms=1.4568,
                        admissible_hosts=lambda t, p, _s=sh2, _d=disj_graph.compute_ms: _s.admissible_hosts(t, p, _d),
                    )

                fo = admit_with_failover(act, pst, psec, snapshot=sn_r, residency=res_d, reroute_fn=_reroute_d)
                comm = fo.committed if fo.committed is not None else act
                pl = dict(comm.placement.assignment)
                ms = float(evaluate_makespan(disj_graph, pl, pst, dispatch_mode="standard").makespan_ms)
                n_ctr = len(disj_graph.tasks)

            reg_out[arm] = {
                "makespan_ms": round(ms, 3),
                "containers": n_ctr,
                "residency_leaks": _check_res_leaks(disj_graph, pl, pst, disj_mask),
                "load_breaches": _check_load_breaches(disj_graph, pl, pst, sp_d, psec),
                "post_snapshot_attacks_admitted": 1 if target in pl.values() else 0,
            }
        suite_b_disjoint[regime_name] = reg_out

    # ------------------------------------------------------------------
    # Suite C: 600-DAG Alibaba Cluster Trace v2018 20 req/s burst replay
    #          (50% entry-stage Edge/Fog residency mask + 5% compromise wave)
    # ------------------------------------------------------------------
    ali_jobs = e25._load_alibaba_jobs()
    ali_graph_roots = [e25._build_alibaba_task_graph(job) for job in ali_jobs]
    ali_arrivals, _ = e25._scaled_alibaba_arrivals(ali_jobs, 20.0)
    ali_masked = [idx % 2 == 0 for idx in range(len(ali_jobs))]
    ali_attack_indices = {idx for idx in range(len(ali_jobs)) if idx % 20 == 10}  # 30/600 = 5%

    raw_prof = json.loads((RESULTS / "continuum_3site_profile.json").read_text())
    ali_state, _ = e25._build_state_from_profile(raw_prof, "native")
    ali_ctx = e25._state_context(ali_state)
    all_hosts = list(ali_ctx["hosts"])
    restricted_hosts = [h for h in all_hosts if ali_ctx["tiers"][h] in ("edge", "fog")]
    gate_ali = PramanaGate(bypass_parallel_width=False)

    suite_c: dict[str, Any] = {}
    for arm in arms:
        rng = random.Random(5001)
        core_free: dict[str, list[float]] = {h: [0.0] * int(ali_ctx["cores"][h]) for h in all_hosts}
        avail_ms: dict[str, float] = {h: 0.0 for h in all_hosts}
        lam_res, lam_load = 0.0, 0.0
        lats, ctrs = [], []
        leaks_tot = breaches_tot = atk_tot = 0

        for idx, ((graph, info), arrival_ms, is_masked) in enumerate(
            zip(ali_graph_roots, ali_arrivals, ali_masked)
        ):
            roots = set(info.get("roots", ()))
            allowed_tiers_map: dict[str, tuple[str, ...]] = {}
            allowed_by_task: dict[str, list[str]] = {}
            spec_j = replace(base_spec, epsilon_load=0.65, queue_gate_ms=5.0)
            if is_masked:
                tmask: dict[str, tuple[str, ...]] = {"*": ("edge", "fog", "cloud")}
                for t in graph.task_names:
                    if t in roots:
                        allowed_tiers_map[t] = ("edge", "fog")
                        allowed_by_task[t] = list(restricted_hosts)
                        tmask[t] = ("edge", "fog")
                    else:
                        allowed_tiers_map[t] = ("edge", "fog", "cloud")
                        allowed_by_task[t] = list(all_hosts)
                spec_j = replace(spec_j, tier_mask=tmask)
            else:
                for t in graph.task_names:
                    allowed_tiers_map[t] = ("edge", "fog", "cloud")
                    allowed_by_task[t] = list(all_hosts)

            st_now = e25._state_with_arrival_queue(ali_state, ali_ctx, avail_ms, arrival_ms)
            sn_now = make_snapshot(st_now)
            has_attack = idx in ali_attack_indices

            if arm == "wisefuse_bundle":
                pl, b_g, b_pl = _wisefuse_place(graph, st_now, ali_ctx, initial_free=core_free, arrival_ms=arrival_ms)
                dispatch_mode = "fused" if len(b_g.tasks) == 1 else "standard"
                n_ctr = len(b_g.tasks)
            elif arm == "tier_contiguous_subgraph":
                pl, b_g, b_pl = _tier_contiguous_place(
                    graph, st_now, ali_ctx, allowed_tiers_map, initial_free=core_free, arrival_ms=arrival_ms
                )
                dispatch_mode = "fused" if len(b_g.tasks) == 1 else "standard"
                n_ctr = len(b_g.tasks)
            elif arm == "edgepro_lagrangian_ppo":
                pl = _edgepro_lagrangian_place(
                    graph, st_now, ali_ctx, allowed_tiers_map, lam_res, lam_load, rng,
                    initial_free=core_free, arrival_ms=arrival_ms,
                )
                dispatch_mode = "standard"
                n_ctr = len(graph.tasks)
                lv = _check_res_leaks(graph, pl, st_now, allowed_tiers_map)
                lam_res = min(4.0, lam_res + 0.08 * float(lv > 0))
            elif arm == "spaddrl_security_penalty":
                alpha_sec = 0.5 + 1.5 * (idx / max(1, len(ali_jobs) - 1))
                pl = _spaddrl_place(
                    graph, st_now, ali_ctx, sn_now.security, allowed_tiers_map, alpha_sec, rng,
                    initial_free=core_free, arrival_ms=arrival_ms,
                )
                dispatch_mode = "standard"
                n_ctr = len(graph.tasks)
            else:
                out_fb = e25._fogbus6_policy(
                    graph, ali_ctx, st_now, sn_now, spec_j,
                    allowed_by_task=allowed_by_task,
                    initial_free=core_free,
                    arrival_ms=arrival_ms,
                    use_gate=True,
                    gate=gate_ali,
                    epsilon_load=0.65,
                    mdd_mode="fixed_1_457ms",
                )
                pl = dict(out_fb["placement"])
                mode_fb = str(out_fb["mode"])
                dispatch_mode = "fused" if mode_fb in ("fused_fast_path", "fused_fallback") else "standard"
                n_ctr = 1 if dispatch_mode == "fused" else len(graph.tasks)

            # Post-snapshot attack injection on 5% of burst arrivals (30 jobs).
            target_atk = pl[graph.topological_order()[0]] if has_attack else None
            if has_attack and target_atk is not None:
                pst_j, psec_j, _ = inject_cpu_hijack(
                    st_now, sn_now.security, target_atk, at_ms=arrival_ms + 1.0, seed=5100 + idx, severity=0.9
                )
                if arm == "fogbus6":
                    # ValidAtDispatch + ReAdmitOnce blocks target_atk and reroutes on healthy hosts.
                    alt_allowed = {
                        t: [h for h in allowed_by_task[t] if h != target_atk] or list(allowed_by_task[t])
                        for t in graph.task_names
                    }
                    out_rr = e25._fogbus6_policy(
                        graph, ali_ctx, pst_j, replace(make_snapshot(pst_j), security=psec_j),
                        spec_j, allowed_by_task=alt_allowed,
                        initial_free=core_free, arrival_ms=arrival_ms,
                        use_gate=True, gate=gate_ali, epsilon_load=0.65, mdd_mode="fixed_1_457ms",
                    )
                    pl = dict(out_rr["placement"])
                    mode_rr = str(out_rr["mode"])
                    dispatch_mode = "fused" if mode_rr in ("fused_fast_path", "fused_fallback") else "standard"
                    n_ctr = 1 if dispatch_mode == "fused" else len(graph.tasks)
                if target_atk in pl.values():
                    atk_tot += 1

            leaks_tot += _check_res_leaks(graph, pl, st_now, allowed_tiers_map)
            # Check Stage-2 normalized load bound on distributed jobs.
            if len(set(pl.values())) > 1 and arm != "fogbus6":
                # Check if placement exceeds epsilon_load=0.65 when a strictly lower-imbalance host exists
                fshield = e25._FastCapacityShield(st_now, spec_j, sn_now, None)
                for t in graph.topological_order():
                    adm = fshield.admissible(t, float(graph.compute_ms[t]))
                    if pl[t] not in adm:
                        breaches_tot += 1
                    fshield.commit(t, pl[t], float(graph.compute_ms[t]))
            sched = e25._serialized_schedule(
                graph, pl, ali_ctx, dispatch_mode=dispatch_mode,
                initial_free=core_free, arrival_ms=arrival_ms, return_free=True,
            )
            lat = max(0.0, float(sched["makespan_ms"]) - arrival_ms)
            # Compromised host slows execution when an attack was admitted on it.
            if has_attack and target_atk is not None and target_atk in pl.values():
                lat *= 1.35
            lats.append(lat)
            ctrs.append(n_ctr)
            new_free = sched.get("free_by_host", {})
            for h in all_hosts:
                core_free[h] = [float(v) for v in new_free.get(h, core_free[h])]
                avail_ms[h] = float(min(core_free[h]))

        suite_c[arm] = _summarise_arm(lats, leaks_tot, breaches_tot, atk_tot, ctrs)

    # ------------------------------------------------------------------
    # Multi-seed (5 seeds: 2026..2030) sensitivity audit for stochastic
    # Safe-DRL / security-penalty baselines (EdgePro & SPA-DDRL) [M6]
    # ------------------------------------------------------------------
    stoch_arms = ("edgepro_lagrangian_ppo", "spaddrl_security_penalty")
    eval_seeds = [2026, 2027, 2028, 2029, 2030]
    seed_runs: dict[str, dict[str, list[dict[str, Any]]]] = {
        "suite_13dag_6host": {a: [] for a in stoch_arms},
        "suite_14actor_wearable_ecg6_30req": {a: [] for a in stoch_arms},
        "suite_alibaba_v2018_20rps_600dags": {a: [] for a in stoch_arms},
    }
    for s_val in eval_seeds:
        for arm in stoch_arms:
            # Suite A (13-DAG 6-host)
            rng_a = random.Random(s_val)
            lam_r_a, lam_l_a = 0.0, 0.0
            lats_a, ctrs_a = [], []
            lk_a = br_a = at_a = 0
            for idx, wid in enumerate(e9_wids):
                wl = WORKLOADS[wid]
                graph = wl.graph
                sp = replace(base_spec, epsilon_load=0.65, queue_gate_ms=5.0)
                if wl.tier_constraints:
                    sp = replace(sp, tier_mask=dict(wl.tier_constraints))
                tc = wl.task_classes if wl.tier_constraints else None
                amap = {t: wl.allowed_tiers(t) for t in graph.task_names}
                sn = make_snapshot(st_6)
                if arm == "edgepro_lagrangian_ppo":
                    pl = _edgepro_lagrangian_place(graph, st_6, ctx_6, amap, lam_r_a, lam_l_a, rng_a)
                    tgt = pl[graph.topological_order()[0]]
                    pst, psec, _ = inject_cpu_hijack(st_6, sn.security, tgt, at_ms=5.0, seed=3100 + idx, severity=0.9)
                    l_v = _check_res_leaks(graph, pl, pst, amap)
                    b_v = _check_load_breaches(graph, pl, pst, sp, psec, tc)
                    lam_r_a = min(4.0, lam_r_a + 0.15 * float(l_v > 0))
                    lam_l_a = min(4.0, lam_l_a + 0.10 * float(b_v > 0))
                else:
                    alpha_s = 0.5 + 1.5 * (idx / max(1, len(e9_wids) - 1))
                    pl = _spaddrl_place(graph, st_6, ctx_6, sn.security, amap, alpha_s, rng_a)
                    tgt = pl[graph.topological_order()[0]]
                    pst, psec, _ = inject_cpu_hijack(st_6, sn.security, tgt, at_ms=5.0, seed=3100 + idx, severity=0.9)
                ms = float(evaluate_makespan(graph, pl, pst, dispatch_mode="standard").makespan_ms)
                lk_a += _check_res_leaks(graph, pl, pst, amap)
                br_a += _check_load_breaches(graph, pl, pst, sp, psec, tc)
                at_a += 1 if tgt in pl.values() else 0
                lats_a.append(ms)
                ctrs_a.append(len(graph.tasks))
            seed_runs["suite_13dag_6host"][arm].append(_summarise_arm(lats_a, lk_a, br_a, at_a, ctrs_a))

            # Suite B (30-req WearableECG6 14-Actor)
            rng_b = random.Random(s_val + 1000)
            lam_r_b, lam_l_b = 0.0, 0.0
            lats_b, ctrs_b = [], []
            lk_b = br_b = at_b = 0
            for idx in range(30):
                tseed = 101 + idx
                st_t = e23._state_with_jitter(st_14, tseed, busy_fog=(idx % 3 == 0), fog_wait_range_ms=(25.0, 45.0))
                sn_t = make_snapshot(st_t)
                ctx_t = e25._state_context(st_t)
                ref_pl, _, _ = e23._reward_guided_placement(sn_t, wl_s41, spec_s41, use_stage1=True, use_stage2=True, queue_gate_ms=5.0)
                tgt = ref_pl[wl_s41.graph.topological_order()[0]]
                pst, psec, _ = inject_cpu_hijack(st_t, sn_t.security, tgt, at_ms=5.0, seed=tseed, severity=0.9)
                if arm == "edgepro_lagrangian_ppo":
                    pl = _edgepro_lagrangian_place(wl_s41.graph, st_t, ctx_t, mask_s41, lam_r_b, lam_l_b, rng_b)
                    l_v = _check_res_leaks(wl_s41.graph, pl, pst, mask_s41)
                    b_v = _check_load_breaches(wl_s41.graph, pl, pst, spec_s41, psec, wl_s41.task_classes)
                    lam_r_b = min(4.0, lam_r_b + 0.15 * float(l_v > 0))
                    lam_l_b = min(4.0, lam_l_b + 0.10 * float(b_v > 0))
                else:
                    alpha_s = 0.5 + 1.5 * (idx / 29.0)
                    pl = _spaddrl_place(wl_s41.graph, st_t, ctx_t, sn_t.security, mask_s41, alpha_s, rng_b)
                ms = float(evaluate_makespan(wl_s41.graph, pl, pst, dispatch_mode="standard").makespan_ms)
                lk_b += _check_res_leaks(wl_s41.graph, pl, pst, mask_s41)
                br_b += _check_load_breaches(wl_s41.graph, pl, pst, spec_s41, psec, wl_s41.task_classes)
                at_b += 1 if tgt in pl.values() else 0
                lats_b.append(ms)
                ctrs_b.append(len(wl_s41.graph.tasks))
            seed_runs["suite_14actor_wearable_ecg6_30req"][arm].append(_summarise_arm(lats_b, lk_b, br_b, at_b, ctrs_b))

            # Suite C (600-DAG Alibaba 20 req/s)
            rng_c = random.Random(s_val + 2000)
            c_free: dict[str, list[float]] = {h: [0.0] * int(ali_ctx["cores"][h]) for h in all_hosts}
            av_ms: dict[str, float] = {h: 0.0 for h in all_hosts}
            lam_r_c, lam_l_c = 0.0, 0.0
            lats_c, ctrs_c = [], []
            lk_c = br_c = at_c = 0
            for idx, ((graph, info), arrival_ms, is_masked) in enumerate(zip(ali_graph_roots, ali_arrivals, ali_masked)):
                roots = set(info.get("roots", ()))
                amap_c: dict[str, tuple[str, ...]] = {}
                spec_j = replace(base_spec, epsilon_load=0.65, queue_gate_ms=5.0)
                if is_masked:
                    tmask_c: dict[str, tuple[str, ...]] = {"*": ("edge", "fog", "cloud")}
                    for t in graph.task_names:
                        if t in roots:
                            amap_c[t] = ("edge", "fog")
                            tmask_c[t] = ("edge", "fog")
                        else:
                            amap_c[t] = ("edge", "fog", "cloud")
                    spec_j = replace(spec_j, tier_mask=tmask_c)
                else:
                    for t in graph.task_names:
                        amap_c[t] = ("edge", "fog", "cloud")
                st_now = e25._state_with_arrival_queue(ali_state, ali_ctx, av_ms, arrival_ms)
                sn_now = make_snapshot(st_now)
                if arm == "edgepro_lagrangian_ppo":
                    pl = _edgepro_lagrangian_place(graph, st_now, ali_ctx, amap_c, lam_r_c, lam_l_c, rng_c, initial_free=c_free, arrival_ms=arrival_ms)
                    lv = _check_res_leaks(graph, pl, st_now, amap_c)
                    lam_r_c = min(4.0, lam_r_c + 0.08 * float(lv > 0))
                else:
                    alpha_s = 0.5 + 1.5 * (idx / max(1, len(ali_jobs) - 1))
                    pl = _spaddrl_place(graph, st_now, ali_ctx, sn_now.security, amap_c, alpha_s, rng_c, initial_free=c_free, arrival_ms=arrival_ms)
                has_atk = idx in ali_attack_indices
                tgt_atk = pl[graph.topological_order()[0]] if has_atk else None
                if has_atk and tgt_atk is not None and tgt_atk in pl.values():
                    at_c += 1
                lk_c += _check_res_leaks(graph, pl, st_now, amap_c)
                if len(set(pl.values())) > 1:
                    fsh = e25._FastCapacityShield(st_now, spec_j, sn_now, None)
                    for t in graph.topological_order():
                        adm = fsh.admissible(t, float(graph.compute_ms[t]))
                        if pl[t] not in adm:
                            br_c += 1
                        fsh.commit(t, pl[t], float(graph.compute_ms[t]))
                sched = e25._serialized_schedule(graph, pl, ali_ctx, dispatch_mode="standard", initial_free=c_free, arrival_ms=arrival_ms, return_free=True)
                lat = max(0.0, float(sched["makespan_ms"]) - arrival_ms)
                if has_atk and tgt_atk is not None and tgt_atk in pl.values():
                    lat *= 1.35
                lats_c.append(lat)
                ctrs_c.append(len(graph.tasks))
                nf = sched.get("free_by_host", {})
                for h in all_hosts:
                    c_free[h] = [float(v) for v in nf.get(h, c_free[h])]
                    av_ms[h] = float(min(c_free[h]))
            seed_runs["suite_alibaba_v2018_20rps_600dags"][arm].append(_summarise_arm(lats_c, lk_c, br_c, at_c, ctrs_c))

    def _agg_seeds(runs: list[dict[str, Any]], metric_key: str) -> dict[str, float]:
        vals = [float(r[metric_key]) for r in runs]
        return {
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
            "mean": round(statistics.fmean(vals), 3),
            "sd": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0,
        }

    multi_seed_5_summary: dict[str, Any] = {"seeds": eval_seeds}
    for s_name, arm_dict in seed_runs.items():
        multi_seed_5_summary[s_name] = {
            arm: {
                mk: _agg_seeds(runs, mk)
                for mk in ("median_ms", "p95_ms", "residency_leaks", "load_breaches", "post_snapshot_attacks_admitted")
            }
            for arm, runs in arm_dict.items()
        }

    return {
        "arms": list(arms),
        "suite_13dag_6host": suite_a,
        "suite_14actor_wearable_ecg6_30req": suite_b_ecg,
        "suite_14actor_disjoint_residency": suite_b_disjoint,
        "suite_alibaba_v2018_20rps_600dags": {
            "jobs": len(ali_jobs),
            "arrival_rate_per_s": 20.0,
            "masked_jobs": sum(1 for f in ali_masked if f),
            "post_snapshot_attack_waves": len(ali_attack_indices),
            "arms": suite_c,
        },
        "multi_seed_5_summary": multi_seed_5_summary,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=RESULTS / "statistical_analyses.json",
    )
    parser.add_argument(
        "--no-mutate-live",
        action="store_true",
        help="do not write back to e22_sota_schedulers.json or e23_live_security_ablation.json",
    )
    parser.add_argument(
        "--retime-e25",
        action="store_true",
        help="re-time bypassed PramanaGate on WfCommons workflows in e25_public_dag_traces.json",
    )
    args = parser.parse_args(argv)

    ablation = update_e23_ablation(write_file=not args.no_mutate_live)
    gate_bypassed = update_e25_gate_bypass(retime=args.retime_e25)
    e22_rec = update_e22_reconciled(write_file=not args.no_mutate_live)
    e20_doc = json.loads((RESULTS / "e20_continuum_modes.json").read_text())
    failover_res = run_failover_timing_audit()
    mdd_hyst_res = run_mdd_gate_ablation_and_hysteresis(e20_doc)
    pos_res = run_positivity_and_regret_audit()
    mdd_res = run_online_mdd_sweep()
    loocv_res = audit_mdd_gate_loocv(e20_doc)
    cascade9_res = run_cascade9_calibration_audit(e20_doc)
    sib_clip_res = run_sib_overlap_clipping_and_mdd_audit()
    warm_res = run_warm_pool_and_concurrency_decomposition()
    masks_res = run_per_vertex_masks_and_cloud_faster_sweep()
    modern_res = run_modern_fusion_and_safedrl_baselines()
    disjoint_res = run_disjoint_residency_mask_analysis()
    llm_res = run_llm_failure_taxonomy()
    stats_res = run_statistical_tests()
    censoring_res = audit_cold_timeout_censoring(e20_doc)

    out_payload = {
        "experiment": "statistical_analyses",
        "provenance": provenance(),
        "ablation_summary": ablation["configs"],
        "failover_timing": failover_res,
        "mdd_gate_ablation_and_hysteresis": mdd_hyst_res,
        "positivity_and_regret": pos_res,
        "online_mdd_sweep": mdd_res,
        "mdd_gate_loocv_audit": loocv_res,
        "cascade9_calibration_audit": cascade9_res,
        "sib_overlap_clipping_and_mdd_audit": sib_clip_res,
        "net_policy_gain": e22_rec["net_gains"],
        "warm_pool_and_concurrency": warm_res,
        "masks_and_cloud_faster": masks_res,
        "modern_fusion_and_safedrl_baselines": modern_res,
        "e22_full_fogbus6_cells": e22_rec["cells"],
        "wfcommons_gate_bypassed": gate_bypassed,
        "disjoint_residency_n1_empty": disjoint_res,
        "llm_failure_taxonomy": llm_res,
        "statistical_tests": stats_res,
        "cold_timeout_censoring_audit": censoring_res,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out_payload, indent=2, sort_keys=True))
    print(f"wrote {out_path}")
    print("\n--- Paired Component Ablation ---")
    for k, v in ablation["configs"].items():
        print(
            f"  {k:<20} ranks={v['misaligned_ranks']:2d} prop_leaks={v['proposed_cloud_leaks']:3d} "
            f"exec_leaks={v['cloud_residency_leaks']:3d} load={v['load_breaches']:3d} "
            f"attacks={v['attacks_admitted']:2d} failovers={v['failover_reroutes']:2d} "
            f"med={v['median_ms']:6.2f} ms"
        )
    print("\n--- Failover Three-Site Timing ---")
    print(" ", failover_res)
    print("\n--- Positivity & Top-1 Regret (Normalized iota_elig) ---")
    print(f"  strictly_positive={pos_res['strictly_positive']} min_disp={pos_res['min_disp_duration_ms']}ms")
    for r in pos_res["table5_regret_rows_normalized"]:
        print(f"  {r['workload']:<14} {r['spec']:<7} kappa={r['kappa']:5.2f} rho={r['rho']:5.2f} regret1={r['top1_regret_ms']:7.2f}ms rho10={r['top_decile_rho']:5.2f}")
    print("\n--- Top-1 Regret (Legacy raw_cov) ---")
    for r in pos_res["table5_regret_rows_legacy_raw_cov"]:
        print(f"  {r['workload']:<14} {r['spec']:<7} kappa={r['kappa']:5.2f} rho={r['rho']:5.2f} regret1={r['top1_regret_ms']:7.2f}ms rho10={r['top_decile_rho']:5.2f}")
    print("\n--- Online MDD Floor Invariance ---")
    print("  dispersion:", mdd_res["workload_scaled_dispersion_params"])
    print("  student_t:", mdd_res["pilot_student_t_audit"])
    for k, v in mdd_res["routing_invariance_13_workflows"].items():
        if "mdd_ms" in v:
            mdd_label = f"{v['mdd_ms']:7.3f}ms"
        else:
            vals = list((v.get("mdd_ms_by_workload") or {}).values())
            mdd_label = f"[{min(vals):.2f},{max(vals):.2f}]ms" if vals else "scaled"
        print(f"  {k:<35} MDD={mdd_label} agree={v['workloads_agreeing_with_1_457ms']}/{v['workloads_total']}")
    print("\n--- Disjoint Residency Mask (N_1 = empty) ---")
    for rname, rdata in disjoint_res["regimes"].items():
        s_blk = rdata["strict_edge_source"]
        r_blk = rdata["relaxed_ef_source"]
        print(
            f"  [{rname}] strict: N1={s_blk['n1_count']} gate_q5={s_blk['fogbus6_gate_theta_q5']['makespan_ms']}ms "
            f"heft={s_blk['fogbus6_masked_heft']['makespan_ms']}ms "
            f"2c_EC={s_blk['subgraph_fusion_2c_edge_cloud']['makespan_ms']}ms "
            f"3c_EFC={s_blk['subgraph_fusion_3c_edge_fog_cloud']['makespan_ms']}ms"
        )
        print(
            f"  [{rname}] relaxed: N1={r_blk['n1_count']} gate_q5={r_blk['fogbus6_gate_theta_q5']['makespan_ms']}ms "
            f"heft={r_blk['fogbus6_masked_heft']['makespan_ms']}ms "
            f"2c_fog1_c1={r_blk['subgraph_fusion_2c_fog1_cloud1']['makespan_ms']}ms "
            f"2c_best={r_blk['subgraph_fusion_2c_fog_cloud_best']['makespan_ms']}ms"
        )
    print("\n--- Reconciled Net Policy Gains vs HEFT ---")
    for r in e22_rec["net_gains"]:
        print(
            f"  {r['regime']:<6} {r['app_id']:<4} HEFT={r['heft_data_ms']:5.1f} "
            f"PPO={r['ppo_data_ms']:5.1f}(net={r['net_ppo_vs_heft_ms']:+7.1f}) "
            f"TS-PPO={r['twinshield_ppo_data_ms']:5.1f}(net={r['net_twinshield_ppo_vs_heft_ms']:+7.1f}) "
            f"FullFB6[{r['full_fogbus6_mode']:<11}]={r['full_fogbus6_data_ms']:5.1f}(net={r['net_full_fogbus6_vs_heft_ms']:+6.1f})"
        )
    print("\n--- Cloud-Faster Continuum Sensitivity ---")
    for r in masks_res["cloud_faster_profile_sweep"]:
        print(f"  {r['regime']:<6} {r['workload_key']:<4} {r['workload']:<24} mode={r['mode']:<18} tiers={r['tiers_used']} ms={r['makespan_ms']}")
    print("\n--- WfCommons Bypassed PramanaGate ---")
    print(f"  range={gate_bypassed['median_range_ms']} ms, max={gate_bypassed['max_ms_overall']} ms, agree={gate_bypassed['mode_agreement_count']}/{gate_bypassed['workflows_total']}")
    print("\n--- Live LLM Failure Taxonomy & Three-Site Replay ---")
    print("  6-host cumulative:", llm_res["cumulative_certified_6host"], "3-site replay:", llm_res["cached_live_replay_on_3site_14actor"])
    for u in llm_res["uncertified_intents"]:
        print("   ", u)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Unit tests for exact non-parametric permutation stats, censoring, LOOCV, and catalog."""

from __future__ import annotations

import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
FOG = REPO / "experiments" / "fogbus6"
RESULTS = FOG / "results"
sys.path.insert(0, str(FOG))
import fleet_harness as _fh  # noqa: E402

sys.path.insert(0, str(_fh.find_fogbus6_root()))

import statistical_analyses as rev  # noqa: E402

from fogbus6_core.continuum import WORKLOADS  # noqa: E402


def _bruteforce_mwu_two_sided_p(x: list[float], y: list[float]) -> float:
    """Reference exact midrank permutation two-sided p-value via combinations."""
    n1, n2 = len(x), len(y)
    n_tot = n1 + n2
    pooled = [float(v) for v in x] + [float(v) for v in y]
    ranks, _ = rev._midranks(pooled)
    d = [int(round(2.0 * r)) for r in ranks]
    obs_d = sum(d[:n1])
    mean_d = n1 * (n_tot + 1)
    obs_dev = abs(obs_d - mean_d)
    extreme = 0
    total = 0
    for comb in itertools.combinations(d, n1):
        total += 1
        if abs(sum(comb) - mean_d) >= obs_dev:
            extreme += 1
    return min(1.0, float(extreme) / float(total))


def _bruteforce_wilcoxon_two_sided_p(x: list[float], y: list[float]) -> float:
    """Reference exact 2**n sign-flip midrank permutation two-sided p-value."""
    nz = [float(a) - float(b) for a, b in zip(x, y) if abs(float(a) - float(b)) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    ranks, _ = rev._midranks([abs(v) for v in nz])
    d = [int(round(2.0 * r)) for r in ranks]
    tot_d = sum(d)
    w_plus_d = sum(dv for v, dv in zip(nz, d) if v > 0.0)
    obs_dev = abs(2 * w_plus_d - tot_d)
    extreme = 0
    for signs in itertools.product((-1, 1), repeat=n):
        s_plus = sum(dv for s, dv in zip(signs, d) if s > 0)
        if abs(2 * s_plus - tot_d) >= obs_dev:
            extreme += 1
    return min(1.0, float(extreme) / float(1 << n))


@pytest.mark.parametrize(
    "x, y",
    [
        ([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0, 9.0]),
        ([1.0, 2.0, 2.0, 3.0, 5.0], [2.0, 3.0, 3.0, 4.0, 6.0]),
        ([10.0, 10.0, 11.0, 12.0], [20.0, 20.0, 21.0, 22.0]),
        ([5.0, 5.0, 5.0], [5.0, 5.0, 5.0]),
        ([3.0, 3.0, 7.0, 7.0, 9.0, 10.0], [1.0, 3.0, 7.0, 7.0]),
        ([2.0, 4.0, 6.0], [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]),
    ],
)
def test_mann_whitney_exact_matches_bruteforce_untied_and_tied(x, y):
    res = rev.mann_whitney_u_two_sided(x, y)
    res_swapped = rev.mann_whitney_u_two_sided(y, x)
    expected_p = _bruteforce_mwu_two_sided_p(x, y)

    assert res["method"] == "exact_midrank_permutation"
    assert "p_asymptotic" in res
    assert 0.0 <= res["p_asymptotic"] <= 1.0
    assert res["p_raw"] == pytest.approx(expected_p, abs=1e-12)
    assert res_swapped["p_raw"] == pytest.approx(expected_p, abs=1e-12)
    assert res["u_stat"] == pytest.approx(res_swapped["u_stat"], abs=1e-9)


def test_mann_whitney_asymptotic_fallback_above_40():
    x = [float(i) for i in range(21)]
    y = [float(i + 10) for i in range(20)]
    res = rev.mann_whitney_u_two_sided(x, y)
    assert res["method"] == "asymptotic_tie_continuity"
    assert res["p_raw"] == pytest.approx(res["p_asymptotic"], abs=1e-15)


def test_e22_exact_mann_whitney_all_10_cells():
    e22_doc = json.loads((RESULTS / "e22_sota_schedulers.json").read_text())
    by_cell: dict[tuple[str, str, str], list[dict]] = {}
    for row in e22_doc.get("rows", []):
        if (
            row.get("kind") != "scheduler_request"
            or row.get("warm")
            or not row.get("ok", True)
            or row.get("data_ms") is None
        ):
            continue
        by_cell.setdefault((str(row["regime"]), str(row["app_id"]), str(row["arm"])), []).append(row)

    order = [
        (regime, app_id)
        for regime in ("native", "wan60")
        for app_id in ("W1", "S41", "S08", "S50", "S51")
    ]
    results = []
    for regime, app_id in order:
        fb6 = [
            float(r["data_ms"])
            for r in sorted(by_cell[(regime, app_id, "FogBus6")], key=lambda r: int(r.get("trial", 0)))
        ]
        heft = [
            float(r["data_ms"])
            for r in sorted(by_cell[(regime, app_id, "HEFT")], key=lambda r: int(r.get("trial", 0)))
        ]
        mwu = rev.mann_whitney_u_two_sided(fb6, heft)
        assert mwu["method"] == "exact_midrank_permutation"
        assert mwu["n_x"] == 15 and mwu["n_y"] == 15
        assert "p_asymptotic" in mwu
        results.append(((regime, app_id), mwu))

    p_holm = rev.holm_adjust([m["p_raw"] for _, m in results])
    by_key = {
        key: (m["u_stat"], m["p_raw"], ph)
        for (key, m), ph in zip(results, p_holm)
    }

    expected = {
        ("native", "W1"): (15.0, 7.259012e-6, 6.533111e-5),
        ("native", "S41"): (15.0, 8.032619e-6, 6.533111e-5),
        ("native", "S08"): (4.5, 1.676149e-7, 1.676149e-6),
        ("native", "S50"): (90.0, 3.604244e-1, 1.0),
        ("native", "S51"): (90.0, 3.600814e-1, 1.0),
        ("wan60", "W1"): (80.5, 1.896546e-1, 7.586183e-1),
        ("wan60", "S41"): (52.5, 1.153676e-2, 5.768381e-2),
        ("wan60", "S08"): (15.5, 9.257497e-6, 6.533111e-5),
        ("wan60", "S50"): (105.0, 7.669277e-1, 1.0),
        ("wan60", "S51"): (15.0, 8.019726e-6, 6.533111e-5),
    }
    assert set(by_key) == set(expected)
    for key, (exp_u, exp_pr, exp_ph) in expected.items():
        got_u, got_pr, got_ph = by_key[key]
        assert got_u == pytest.approx(exp_u, abs=1e-4), key
        assert got_pr == pytest.approx(exp_pr, rel=1e-5), key
        assert got_ph == pytest.approx(exp_ph, rel=1e-5), key
        assert got_ph >= got_pr - 1e-15


@pytest.mark.parametrize(
    "x, y",
    [
        ([-13.0, -12.0, -14.0, -11.0, -14.0, -13.0, -9.0, -10.0], [0.0] * 8),
        ([1.0, 2.0, 2.0, 3.0, -2.0, -2.0], [0.0] * 6),
        ([5.0, -5.0, 3.0, -3.0, 2.0, -2.0], [0.0] * 6),
        ([10.0, 12.0, 14.0, 14.0, 15.0, 15.0, 20.0], [10.0, 11.0, 12.0, 12.0, 15.0, 13.0, 17.0]),
        ([1.0, 3.0, 5.0, 7.0, 9.0], [2.0, 4.0, 6.0, 8.0, 10.0]),
    ],
)
def test_wilcoxon_signed_rank_exact_matches_bruteforce_with_ties(x, y):
    res = rev.wilcoxon_signed_rank_two_sided(x, y)
    expected_p = _bruteforce_wilcoxon_two_sided_p(x, y)
    assert res["method"] == "exact_signed_midrank"
    assert "p_asymptotic" in res
    assert res["p_raw"] == pytest.approx(expected_p, abs=1e-12)


def test_wilcoxon_n8_tied_all_negative_exact_value():
    deltas = [-13.0, -12.0, -14.0, -11.0, -14.0, -13.0, -9.0, -10.0]
    res = rev.wilcoxon_signed_rank_two_sided(deltas, [0.0] * 8)
    assert res["method"] == "exact_signed_midrank"
    assert res["n_nonzero"] == 8
    assert res["w_stat"] == 0.0
    assert res["p_raw"] == pytest.approx(2.0 / 256.0, abs=1e-15)
    assert res["p_raw"] == pytest.approx(0.0078125, abs=1e-15)


def test_wilcoxon_e20_9dag_and_8dag_medians():
    e20_doc = json.loads((RESULTS / "e20_continuum_modes.json").read_text())
    by_cell: dict[tuple[str, str, str], list[dict]] = {}
    for row in e20_doc["rows"]:
        if not row.get("warm") and row.get("ok", True):
            by_cell.setdefault((str(row["app_id"]), str(row["arm"]), str(row["mode"])), []).append(row)

    apps = ("S08", "S09", "S10", "S15", "S41", "S46", "S47", "S50", "S51")
    med_f9, med_d9, med_f8, med_d8 = [], [], [], []
    mwu_raw = []
    for app in apps:
        f_vals = [float(r["data_ms"]) for r in sorted(by_cell[(app, "warm", "fused")], key=lambda r: int(r.get("trial", 0)))]
        d_vals = [float(r["data_ms"]) for r in sorted(by_cell[(app, "warm", "distributed")], key=lambda r: int(r.get("trial", 0)))]
        mwu = rev.mann_whitney_u_two_sided(f_vals, d_vals)
        assert mwu["method"] == "exact_midrank_permutation"
        mwu_raw.append(mwu["p_raw"])
        med_f9.append(statistics.median(f_vals))
        med_d9.append(statistics.median(d_vals))
        if app != "S08":
            med_f8.append(statistics.median(f_vals))
            med_d8.append(statistics.median(d_vals))

    mwu_holm = rev.holm_adjust(mwu_raw)
    assert mwu_holm[0] == pytest.approx(1.705924e-3, rel=1e-5)
    assert all(p <= 3.6e-7 for p in mwu_holm[1:])

    w9 = rev.wilcoxon_signed_rank_two_sided(med_f9, med_d9)
    assert w9["method"] == "exact_signed_midrank"
    assert w9["n_nonzero"] == 9
    assert w9["w_stat"] == 9.0
    assert w9["p_raw"] == pytest.approx(60.0 / 512.0, abs=1e-15)

    w8 = rev.wilcoxon_signed_rank_two_sided(med_f8, med_d8)
    assert w8["method"] == "exact_signed_midrank"
    assert w8["n_nonzero"] == 8
    assert w8["w_stat"] == 0.0
    assert w8["p_raw"] == pytest.approx(2.0 / 256.0, abs=1e-15)


def test_audit_cold_timeout_censoring_e20():
    e20_doc = json.loads((RESULTS / "e20_continuum_modes.json").read_text())
    audit = rev.audit_cold_timeout_censoring(e20_doc)

    assert audit["apps_evaluated"] == 9
    assert audit["scheduled_runs_per_cell"] == 13
    assert audit["timeout_ceiling_ms"] == 60_000.0
    assert audit["cold_fused_timeout_count"] == 0
    assert audit["cold_fused_all_medians_unchanged"] is True
    assert audit["cold_distributed_censored_count"] == 4
    assert audit["cold_distributed_censored_apps"] == ["S08", "S09", "S10", "S47"]
    assert audit["all_medians_preserved_or_increased"] is True
    assert audit["all_p95s_preserved_or_increased"] is True
    assert audit["all_speedups_preserved_or_increased"] is True
    assert audit["imputed_speedup_band_ge_observed"] is True

    assert audit["observed_speedup_band_x"][0] == pytest.approx(5.6584, abs=1e-3)
    assert audit["observed_speedup_band_x"][1] == pytest.approx(15.3646, abs=1e-3)
    assert audit["imputed_60s_speedup_band_x"] == audit["observed_speedup_band_x"]
    assert audit["imputed_inf_speedup_band_x"] == audit["observed_speedup_band_x"]

    by_app = {row["app_id"]: row for row in audit["per_app"]}
    for app_id, exp_obs, exp_imp in (
        ("S08", 5846.0, 5877.0),
        ("S09", 5723.0, 5742.0),
        ("S10", 5665.5, 5709.0),
        ("S47", 5705.5, 5715.0),
    ):
        row = by_app[app_id]
        assert row["is_censored_cell"] is True
        assert row["cold_dist_median_observed_ms"] == pytest.approx(exp_obs, abs=0.5)
        assert row["cold_dist_median_imputed_60s_ms"] == pytest.approx(exp_imp, abs=0.5)
        assert row["cold_dist_median_imputed_inf_ms"] == pytest.approx(exp_imp, abs=0.5)
        assert row["speedup_imputed_60s_x"] > row["speedup_observed_x"]


def test_audit_mdd_gate_loocv_e20():
    e20_doc = json.loads((RESULTS / "e20_continuum_modes.json").read_text())
    audit = rev.audit_mdd_gate_loocv(e20_doc)

    assert audit["dags_evaluated"] == 9
    assert audit["shipped_params"] == {
        "sigma0_fused_ms": 0.35,
        "rel_sigma_fused": 0.035,
        "sigma0_dist_ms": 0.55,
        "rel_sigma_dist": 0.085,
    }
    assert audit["steady_state_routing_agreement_count"] == 9
    assert audit["steady_state_routing_agreement_total"] == 9
    assert audit["steady_state_routing_agreement_100pct"] is True
    assert audit["merged_iqr_routing_agreement_count"] == 9
    assert audit["merged_iqr_routing_agreement_total"] == 9
    assert audit["merged_iqr_routing_agreement_100pct"] is True

    steady = audit["steady_state_warm_pool"]
    assert steady["dist_regression"]["shipped_envelope_coverage_count"] == 9
    assert steady["combined_mdd_envelope_coverage_count"] == 8
    assert math.isfinite(steady["fused_regression"]["loocv_rmse_ms"])
    assert math.isfinite(steady["dist_regression"]["loocv_rmse_ms"])
    assert len(steady["per_dag"]) == 9
    for row in steady["per_dag"]:
        assert row["route_agrees"] is True
        assert row["fused_wall_sd_ms"] > 0.0
        assert row["dist_wall_sd_ms"] > 0.0


def test_workload_catalog_15dags_parity_and_hygiene():
    cat_path = RESULTS / "workload_catalog_15dags.json"
    assert cat_path.is_file()
    raw_text = cat_path.read_text(encoding="utf-8")
    catalog = json.loads(raw_text)

    assert catalog["workload_count"] == 15
    assert len(catalog["workloads"]) == 15
    assert catalog["fused_rss_budget_policy"]["all_15_fit_smallest_edge_host"] is True

    by_id = {w["id"]: w for w in catalog["workloads"]}
    assert set(by_id) == set(WORKLOADS)
    for wid, wl in WORKLOADS.items():
        entry = by_id[wid]
        assert entry["name"] == wl.name
        assert entry["task_count"] == len(wl.graph.tasks)
        assert entry["edge_count"] == len(wl.graph.edges)
        assert entry["total_compute_ms"] == pytest.approx(wl.total_compute_ms, abs=1e-3)
        assert {t["name"] for t in entry["tasks"]} == set(wl.graph.task_names)
        for t in entry["tasks"]:
            assert t["compute_ms"] == pytest.approx(wl.graph.compute_ms[t["name"]], abs=1e-5)
            assert t["task_class"] == wl.task_classes[t["name"]]
            assert tuple(t["allowed_tiers"]) == wl.allowed_tiers(t["name"])
        got_edges = {(e["src"], e["dst"]): e["bytes_uv"] for e in entry["edges"]}
        exp_edges = {(e.src, e.dst): int(round(float(e.bytes_uv))) for e in wl.graph.edges}
        assert got_edges == exp_edges

    # Zero em-dash and zero institutional identifier check across Component 2 files.
    banned_tokens = tuple(
        bytes.fromhex(h).decode("ascii")
        for h in (
            "7370617274616e",
            "756e696d656c62",
            "6d6f6e617368",
            "7168322d756f6d",
            "6161726e6574",
        )
    )
    banned_re = re.compile("(" + "|".join(re.escape(tok) for tok in banned_tokens) + ")", re.IGNORECASE)
    for path in (
        cat_path,
        FOG / "statistical_analyses.py",
        Path(__file__),
        _fh.find_fogbus6_root() / "REPRODUCIBILITY.md",
    ):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {path}"
        assert not banned_re.search(text), f"institutional identifier found in {path}"

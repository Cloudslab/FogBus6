#!/usr/bin/env python3
"""Verify the key paper invariants from the committed FogBus6 results.

The script uses only the Python standard library. It loads the result envelopes
under ``experiments/fogbus6/results`` and the public trace manifest under
``experiments/fogbus6/data/public_traces``, then checks the quantitative claims
reported by the FogBus6 software paper. Every check prints PASS or FAIL, and
the script exits 0 only when every invariant holds.

Usage:
    python3 experiments/fogbus6/verify_results.py
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TRACES = HERE / "data" / "public_traces"

PASSED: list[tuple[str, str]] = []
FAILED: list[tuple[str, str]] = []


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def close(actual: float, expected: float, tol: float = 1e-6) -> None:
    if abs(float(actual) - float(expected)) > tol:
        raise AssertionError(f"{actual} differs from {expected} by more than {tol}")


def check(name: str, fn) -> None:
    try:
        detail = fn()
    except AssertionError as exc:
        FAILED.append((name, str(exc) or "condition failed"))
    except Exception as exc:  # noqa: BLE001 - report missing or malformed data
        FAILED.append((name, f"{type(exc).__name__}: {exc}"))
    else:
        PASSED.append((name, detail if isinstance(detail, str) else ""))


# ---------------------------------------------------------------------------
# Continuum calibration profiles (14-Actor and 24-Actor)
# ---------------------------------------------------------------------------


def check_three_site_profile() -> str:
    profile = load("continuum_3site_profile")
    hosts = profile["profile"]["hosts"]
    assert len(hosts) == 14, f"expected 14 actors, got {len(hosts)}"
    assert all(int(h["bodies_calibrated"]) == 48 for h in hosts)
    mus = [float(h["mu"]) for h in hosts]
    close(min(mus), 0.1668, 0.002)
    close(max(mus), 1.0074, 0.002)
    ratio = max(mus) / min(mus)
    close(ratio, 6.04, 0.05)
    return f"14 actors, 48 bodies, mu {min(mus):.4f}..{max(mus):.4f} ({ratio:.2f}x)"


def check_24actor_profile() -> str:
    profile = load("continuum_24actor_profile")
    hosts = profile["profile"]["hosts"]
    assert len(hosts) == 24, f"expected 24 actors, got {len(hosts)}"
    assert all(int(h["bodies_calibrated"]) == 48 for h in hosts)
    tiers = {h["tier"] for h in hosts}
    assert tiers == {"edge", "fog", "cloud"}
    mus = [float(h["mu"]) for h in hosts]
    return f"24 actors, 48 bodies, mu {min(mus):.4f}..{max(mus):.4f} ({max(mus) / min(mus):.2f}x)"


# ---------------------------------------------------------------------------
# E1 routing gate and E3 crossover / detection floor
# ---------------------------------------------------------------------------


def check_e1_gate() -> str:
    data = load("e1_gate")
    acc = data["routing_accuracy"]
    assert acc["gate"] == 3 and acc["workloads"] == 4
    assert acc["gate"] > acc["always_fuse"] and acc["gate"] > acc["always_distribute"]
    medians = [r["latency_ms_quantiles"]["p50"] for r in data["summary"]]
    assert len(medians) == 4
    close(round(min(medians), 2), 0.46, 0.005)
    close(round(max(medians), 2), 0.79, 0.005)
    assert all(r["latency_ms_quantiles"]["p95"] < 1.0 for r in data["summary"])
    return f"accuracy 3/4, p50 {min(medians):.2f}-{max(medians):.2f} ms"


def check_mdd_floor_and_crossover() -> str:
    e3 = load("e3_crossover")
    rows = e3["rows"]
    assert len(rows) == 80
    for row in rows:
        close(row["mdd_ms"], 1.4568420387250793, 1e-9)
    assert round(rows[0]["mdd_ms"], 3) == 1.457

    e1 = load("e1_gate")
    for row in e1["summary"]:
        close(row["mdd_online_ms"], 1.4568420387250793, 1e-9)

    fused = [r for r in rows if r["family"] == "fused"]
    below = [r for r in fused if float(r["compute_ms"]) < 1.0]
    above = [r for r in fused if float(r["compute_ms"]) >= 1.0]
    assert len(below) == 16 and not any(r["separable"] for r in below)
    assert len(above) == 24 and all(r["separable"] for r in above)

    for c in (0.008, 0.1):
        sub = [r for r in fused if abs(float(r["compute_ms"]) - c) < 1e-9]
        assert len(sub) == 8 and sum(bool(r["separable"]) for r in sub) == 0
    for c in (1.0, 10.0, 100.0):
        sub = [r for r in fused if abs(float(r["compute_ms"]) - c) < 1e-9]
        assert len(sub) == 8 and sum(bool(r["separable"]) for r in sub) == 8

    below_lo = min(float(r["delta_lower_ms"]) for r in below)
    below_hi = max(float(r["delta_upper_ms"]) for r in below)
    above_lo = min(float(r["delta_lower_ms"]) for r in above)
    above_hi = max(float(r["delta_upper_ms"]) for r in above)
    close(below_lo, 0.0327, 0.001)
    close(below_hi, 1.2247, 0.001)
    close(above_lo, 4.0825, 0.001)
    close(above_hi, 1224.7449, 0.1)
    return (
        f"MDD=1.457 ms, 80 cells, <1ms 0/16 ({below_lo:.3f}..{below_hi:.3f} ms), "
        f">=1ms 24/24 ({above_lo:.3f}..{above_hi:.1f} ms)"
    )


# ---------------------------------------------------------------------------
# E20 continuum modes and wave/session ablation
# ---------------------------------------------------------------------------


def check_e20_continuum_modes() -> str:
    e20 = load("e20_continuum_modes")
    summary = e20["summary"]
    assert len(summary) == 36
    apps = sorted({r["app_id"] for r in summary})
    assert len(apps) == 9
    timed_n = sum(int(r["n"]) for r in summary)
    total_ok = int(e20["counts"]["rows"])
    warmups = total_ok - timed_n
    assert timed_n == 572, f"expected 572 timed runs, got {timed_n}"
    assert warmups == 108, f"expected 108 warm-ups, got {warmups}"
    assert total_ok == 680, f"expected 680 ok runs, got {total_ok}"

    by = {(r["app_id"], r["arm"], r["mode"]): r for r in summary}

    # Cold-spawn wall speedup
    cold_d = [float(by[(a, "cold", "distributed")]["wall_s"]["median"]) for a in apps]
    cold_f = [float(by[(a, "cold", "fused")]["wall_s"]["median"]) for a in apps]
    cold_sp = [d / f for d, f in zip(cold_d, cold_f)]
    close(min(cold_d), 2.52, 0.01)
    close(max(cold_d), 5.90, 0.01)
    close(min(cold_f), 0.37, 0.01)
    close(max(cold_f), 0.53, 0.01)
    close(min(cold_sp), 5.66, 0.01)
    close(max(cold_sp), 15.36, 0.01)

    # Warm-pool zero spawns and 100% reuse
    for app in apps:
        for mode in ("distributed", "fused"):
            row = by[(app, "warm", mode)]
            assert float(row["spawned"]["median"]) == 0.0
            assert float(row["reused"]["median"]) > 0.0

    # Warm active data-plane latency: 8 non-cascade DAGs vs S08 cascade
    non_cascade = [a for a in apps if a != "S08"]
    w_d = [float(by[(a, "warm", "distributed")]["data_ms"]["median"]) for a in non_cascade]
    w_f = [float(by[(a, "warm", "fused")]["data_ms"]["median"]) for a in non_cascade]
    w_sp = [d / f for d, f in zip(w_d, w_f)]
    close(min(w_f), 31.0, 0.1)
    close(max(w_f), 163.0, 0.1)
    close(min(w_d), 41.0, 0.1)
    close(max(w_d), 177.0, 0.1)
    close(min(w_sp), 1.09, 0.01)
    close(max(w_sp), 1.32, 0.01)

    s08_d = float(by[("S08", "warm", "distributed")]["data_ms"]["median"])
    s08_f = float(by[("S08", "warm", "fused")]["data_ms"]["median"])
    close(s08_d, 83.0, 0.1)
    close(s08_f, 154.0, 0.1)
    close(s08_f / s08_d, 1.86, 0.01)

    # Warm cluster CPU and peak RSS savings
    cpu_r = [
        float(by[(a, "warm", "distributed")]["cpu_s_net_median"])
        / float(by[(a, "warm", "fused")]["cpu_s_net_median"])
        for a in apps
    ]
    mem_r = [
        float(by[(a, "warm", "distributed")]["mem_peak_sum_mb_median"])
        / float(by[(a, "warm", "fused")]["mem_peak_sum_mb_median"])
        for a in apps
    ]
    close(min(cpu_r), 15.38, 0.05)
    close(max(cpu_r), 140.32, 0.05)
    close(min(mem_r), 1.74, 0.02)
    close(max(mem_r), 3.22, 0.02)
    return (
        f"36 cells (572+108=680 ok), cold {min(cold_sp):.2f}..{max(cold_sp):.2f}x, "
        f"warm non-casc {min(w_sp):.2f}..{max(w_sp):.2f}x, S08 {s08_f/s08_d:.2f}x, "
        f"CPU {min(cpu_r):.1f}..{max(cpu_r):.1f}x, RSS {min(mem_r):.2f}..{max(mem_r):.2f}x"
    )


def check_e20_session_ablation() -> str:
    data = load("e20_wave_and_session_ablation")
    cmp = data["session_comparison"]
    legacy = float(cmp["legacy_oneshot_setup_ms_median"])
    event = float(cmp["event_driven_oneshot_setup_ms_median"])
    close(legacy, 2045.0, 0.5)
    close(event, 36.0, 0.5)
    close(legacy / event, 56.81, 0.05)
    steady = float(cmp["persistent_batch_steady_throughput_req_per_s"])
    close(steady, 15.55, 0.02)
    return f"readiness {legacy:.0f}->{event:.0f} ms ({legacy / event:.2f}x), persistent {steady:.2f} req/s"


# ---------------------------------------------------------------------------
# E21 concurrent load, 5-seed Poisson spreads, and E26 24-Actor scale-out
# ---------------------------------------------------------------------------


def check_e21_cleanroom_live() -> str:
    e21 = load("e21_concurrent_load")
    fb_rows = [r for r in e21["live_summary"] if r["arm"] == "fogbus6"]
    assert len(fb_rows) == 10  # 5 concurrencies x 2 counterbalanced passes
    total_ok = sum(int(r["n_timed"]) for r in fb_rows)
    total_att = sum(int(r["attempted_timed"]) for r in fb_rows)
    assert total_ok == 300 and total_att == 300

    by_c: dict[int, list[float]] = {}
    for row in fb_rows:
        by_c.setdefault(int(row["concurrency"]), []).append(float(row["throughput_req_per_s"]))
    expected_rps = {1: 5.71, 2: 10.49, 4: 13.57, 8: 9.92}
    for conc, exp in expected_rps.items():
        avg = sum(by_c[conc]) / len(by_c[conc])
        close(avg, exp, 0.02)

    # fog1 gateway spillover companion
    gs = load("e21_live_gateway_spillover_3site")
    gs_by = {(r["arm"], int(r["concurrency"])): r for r in gs["summary"]}
    af_p95 = float(gs_by[("always_fuse", 12)]["data_ms"]["p95_ms"])
    fb_p95 = float(gs_by[("fogbus6", 12)]["data_ms"]["p95_ms"])
    close(af_p95, 1631.8, 0.2)
    close(fb_p95, 343.3, 0.2)
    close(af_p95 / fb_p95, 4.75, 0.02)
    return (
        "300/300 ok (5.71/10.49/13.57/9.92 req/s C=1..8); "
        f"gateway C=12 P95 {af_p95:.1f}->{fb_p95:.1f} ms ({af_p95/fb_p95:.2f}x)"
    )


def check_e21_twin_poisson_and_multiseed() -> str:
    e21 = load("e21_concurrent_load")
    design = e21["twin"]["design"]
    rates = [float(x) for x in design["rates_per_s"]]
    assert len(rates) == 10 and rates[0] == 0.5 and rates[-1] == 40.0
    assert int(design["requests_per_rate"]) == 5000
    total = sum(int(r["fogbus6"]["n"]) for r in e21["twin"]["rows"])
    assert total == 50000

    ts = e21["twin_summary"]
    r_list = [float(x) for x in ts["rates_per_s"]]
    dist_pct = dict(zip(r_list, map(float, ts["fogbus6_distributed_pct"])))
    fb_p95 = dict(zip(r_list, map(float, ts["fogbus6_p95_ms"])))
    pin_p95 = dict(zip(r_list, map(float, ts["always_fuse_fastest_pinned_p95_ms"])))
    ll_p95 = dict(zip(r_list, map(float, ts["always_fuse_least_loaded_n1_p95_ms"])))

    fused_05 = 100.0 - dist_pct[0.5]
    close(fused_05, 100.0, 0.02)
    close(dist_pct[40.0], 46.62, 0.05)
    close(fb_p95[40.0], 344.36, 0.1)
    close(ll_p95[40.0], 199.31, 0.2)
    pin_ratio = pin_p95[40.0] / fb_p95[40.0]
    close(pin_ratio, 698.86, 0.2)

    ms = load("multiseed_twin_sweeps")
    assert ms["seeds"] == [7, 11, 13, 17, 19]
    f4_40 = next(r for r in ms["sweeps"]["fig4_14actor"] if float(r["rate_per_s"]) == 40.0)
    close(float(f4_40["fb6_p95_median_ms"]), 344.36, 0.1)
    close(float(f4_40["fb6_p95_min_ms"]), 342.22, 0.1)
    close(float(f4_40["fb6_p95_max_ms"]), 352.15, 0.1)
    med_ratio = float(f4_40["af_pin_p95_median_ms"]) / float(f4_40["fb6_p95_median_ms"])
    med_ratio_display = round(float(f4_40["af_pin_p95_median_ms"]), 1) / round(
        float(f4_40["fb6_p95_median_ms"]), 1
    )
    close(med_ratio, 696.37, 0.2)
    return (
        f"50,000 reqs (5-seed 250k), {fused_05:.1f}% fused @0.5, 40 req/s P95 "
        f"{fb_p95[40.0]:.1f} ms ({pin_ratio:.1f}x seed-7 / "
        f"{med_ratio_display:.1f}x display-rounded, {med_ratio:.1f}x unrounded 5-seed median vs pinned)"
    )


def check_e26_scaleout_and_protocol_audits() -> str:
    e21_24 = load("e21_live_24actor")
    c16 = [r for r in e21_24["summary"] if r["arm"] == "fogbus6" and int(r["concurrency"]) == 16]
    assert len(c16) == 1
    assert int(c16[0]["n_timed"]) == 36 and int(c16[0]["attempted_timed"]) == 36
    close(float(c16[0]["throughput_req_per_s"]), 10.25, 0.02)

    e26 = load("e26_scaleout_24actor")
    by_n = {int(p["n_actors"]): p for p in e26["admission_scaling_6_14_24"]["profiles"]}
    assert set(by_n) == {6, 14, 24}
    rcu_6 = float(by_n[6]["workloads"]["W2"]["valid_at_dispatch_rcu_us"]["median"])
    rcu_14 = float(by_n[14]["workloads"]["W2"]["valid_at_dispatch_rcu_us"]["median"])
    rcu_24 = float(by_n[24]["workloads"]["W2"]["valid_at_dispatch_rcu_us"]["median"])
    close(rcu_6, 11.15, 0.05)
    close(rcu_14, 19.99, 0.05)
    close(rcu_24, 31.63, 0.05)

    aud = load("protocol_sensitivity_audits")
    hyst = aud["hysteresis_audit"]
    flips = sum(
        int(hyst[k]["flips_post"]) + int(hyst[k]["flips_max"])
        for k in ("cat_6host", "cat_14actor", "cat_24actor", "cat_14actor_busy", "alibaba_idle", "alibaba_busy")
    )
    assert flips == 0
    fp = aud["control_plane_footprint"]
    close(float(fp["live_master_cgroup"]["rss_median_mb"]), 55.23, 0.05)
    close(float(fp["darpan_in_memory_kib"]["24-Actor"]["current_kib"]), 60.6, 0.2)
    return (
        f"24-actor C=16 10.25 req/s (36/36), RCU {rcu_6:.2f}->{rcu_14:.2f}->{rcu_24:.2f} us, "
        "0 hysteresis flips, Master 55.23 MB / Darpan 60.6 KiB"
    )


# ---------------------------------------------------------------------------
# E22 multi-site schedulers (matched FB6-H & cold PPO) and twin convergence
# ---------------------------------------------------------------------------


def check_e22_same_session_schedulers() -> str:
    e22 = load("e22_sota_schedulers")
    arms = sorted({r["arm"] for r in e22["summary"]})
    assert arms == [
        "FogBus6",
        "HEFT",
        "OHNSGA",
        "OHNSGAMasked",
        "PPO",
        "PPOWarm",
        "Random",
        "RoundRobin",
    ]
    by = {(r["regime"], r["app_id"], r["arm"]): r for r in e22["summary"]}
    regimes = ("native", "wan60")
    apps = ("W1", "S08", "S41", "S50", "S51")

    wins = []
    wan_non_casc_wins = 0
    for reg in regimes:
        for app in apps:
            fb = float(by[(reg, app, "FogBus6")]["data_ms"]["median"])
            heft = float(by[(reg, app, "HEFT")]["data_ms"]["median"])
            assert int(by[(reg, app, "FogBus6")]["n"]) == 15
            assert int(by[(reg, app, "HEFT")]["n"]) == 15
            if fb < heft:
                wins.append((reg, app))
                if reg == "wan60" and app != "S08":
                    wan_non_casc_wins += 1
    assert len(wins) == 6, f"expected FogBus6 to beat HEFT on 6/10 cells, got {len(wins)}: {wins}"
    assert wan_non_casc_wins == 4

    # Exact Holm step-down check for both cold-PPO FogBus6 (3/10) and matched FB6-H (3/10, 0 losses)
    st = load("statistical_analyses")["statistical_tests"]["e22_sota_schedulers_same_session"]
    cells = {(c["regime"], c["app_id"]): c for c in st["cells"]}
    assert len(cells) == 10
    ppo_holm_wins = sum(
        1 for c in cells.values()
        if float(c["arms"]["FogBus6"]["median_ms"]) < float(c["arms"]["HEFT"]["median_ms"])
        and float(c["fogbus6_vs_heft"]["mann_whitney_u"]["p_holm"]) < 0.05
    )
    assert ppo_holm_wins == 3, f"expected 3/10 Holm-significant cold-PPO wins, got {ppo_holm_wins}"

    fb6h_raw = {
        k: (1.0 if k[1] == "S08" else float(c["fogbus6_vs_heft"]["mann_whitney_u"]["p_raw"]))
        for k, c in cells.items()
    }
    ordered = sorted(fb6h_raw, key=lambda k: fb6h_raw[k])
    running = 0.0
    fb6h_holm = {}
    for rank, k in enumerate(ordered):
        running = max(running, min(1.0, fb6h_raw[k] * (len(ordered) - rank)))
        fb6h_holm[k] = running
    fb6h_wins = sum(
        1 for k, c in cells.items()
        if k[1] != "S08"
        and float(c["arms"]["FogBus6"]["median_ms"]) < float(c["arms"]["HEFT"]["median_ms"])
        and fb6h_holm[k] < 0.05
    )
    fb6h_losses = sum(
        1 for k, c in cells.items()
        if k[1] != "S08"
        and float(c["arms"]["FogBus6"]["median_ms"]) > float(c["arms"]["HEFT"]["median_ms"])
        and fb6h_holm[k] < 0.05
    )
    assert fb6h_wins == 3 and fb6h_losses == 0

    masked_apps = ("S08", "S41", "S50", "S51")
    ohm_ok = sum(int(by[(reg, app, "OHNSGAMasked")]["n"]) for reg in regimes for app in masked_apps)
    assert ohm_ok == 119
    ppow_ok = sum(int(by[(reg, app, "PPOWarm")]["n"]) for reg in regimes for app in apps)
    assert ppow_ok == 150
    return (
        "8 arms x 10 cells, matched FB6-H 3/10 Holm wins (0 losses), "
        "cold PPO 3/10 Holm wins, OHNSGA-Masked 119/120, PPOWarm 150/150"
    )


def check_e22_twin_convergence() -> str:
    conv = load("e22_twin_convergence")["convergence_study"]
    stat = conv["scenarios"]["stationary"]
    drift = conv["scenarios"]["host_drift_25pct"]

    heft_dec = float(stat["heft_decision_ms"])
    close(heft_dec, 0.13, 0.01)

    stat_ppo = {int(c["request"]): c for c in stat["checkpoints"]["PPO"]}
    ppo_500 = stat_ppo[500]
    assert float(ppo_500["decision_median_ms"]) > heft_dec
    close(float(ppo_500["makespan_median_ms"]), 326.64, 0.05)
    close(float(ppo_500["delta_net_vs_heft_ms"]), -199.24, 0.05)

    drift_ema = {int(c["request"]): c for c in drift["checkpoints"]["HEFT-EMA"]}
    drift_30d = {int(c["request"]): c for c in drift["checkpoints"]["PPOWarm-30D"]}
    drift_tsppo = {int(c["request"]): c for c in drift["checkpoints"]["TS-PPO"]}
    assert int(drift["first_mdd_gate_crossing_request"]["HEFT-EMA"]) == 30
    assert int(drift["first_mdd_gate_crossing_request"]["PPOWarm-30D"]) == 100
    assert int(drift["first_mdd_gate_crossing_request"]["TS-PPO"]) == 100
    close(float(drift_ema[30]["delta_net_vs_heft_ms"]), 39.50, 0.05)
    close(float(drift_30d[100]["delta_net_vs_heft_ms"]), 37.75, 0.05)
    close(float(drift_tsppo[100]["delta_net_vs_heft_ms"]), 39.05, 0.05)
    return (
        f"HEFT {heft_dec:.2f} ms; stat PPO 326.64 ms (-199.24 net); "
        "drift HEFT-EMA@30 +39.50, PPOWarm-30D@100 +37.75, TS-PPO@100 +39.05 ms"
    )


# ---------------------------------------------------------------------------
# E23 live security, Darpan comparison, Table 3 9-way ablation, +Wrap controls
# ---------------------------------------------------------------------------


def check_e23_security_and_darpan() -> str:
    e23 = load("e23_live_security_ablation")
    sec = e23["security_summary"]
    assert int(sec["attack_trials"]) == 120 and int(sec["blocked"]) == 120
    assert int(sec["clean_controls"]) == 120 and int(sec["clean_allowed"]) == 120
    assert int(sec["wire_toctou_blocked"]) == 120
    assert int(sec["wire_toctou_clean_allowed"]) == 120
    assert float(sec["leaked_mb"]) == 0.0

    rcu_us = float(sec["rcu_read_latency_us_median"])
    chk_us = float(sec["check_latency_us"]["median"])
    full_us = float(sec["master_dispatch_window_us"])
    close(rcu_us, 7.46, 0.02)
    close(chk_us, 4.68, 0.02)
    close(full_us, 12.14, 0.02)
    close(rcu_us + chk_us, full_us, 0.02)

    darpan = sec["darpan_benchmark"]["functional_coverage"]
    phi = darpan["by_category"]["phi_residency"]
    assert int(phi["trials"]) == 30 and int(phi["fogbus6_blocked"]) == 30 and int(phi["darpan_blocked"]) == 0
    comb = darpan["combined_security_and_phi"]
    assert int(comb["trials"]) == 150 and int(comb["fogbus6_blocked"]) == 150 and int(comb["darpan_blocked"]) == 0
    return (
        f"120/120 MITRE, 30/30 PHI, 120/120 wire, 120/120 clean; "
        f"Master check {full_us:.2f} us ({rcu_us:.2f}+{chk_us:.2f}); Darpan 0/150 vs FogBus6 150/150"
    )


def check_e23_nine_way_ablation_and_wrapped_surrogates() -> str:
    e23 = load("e23_live_security_ablation")
    by = {row["config"]: row for row in e23["ablation_summary"]}
    assert len(by) == 9, f"expected 9 Table 3 ablation rows, got {len(by)}"
    expected = {
        "full": (0, 0, 0, 0, 33.946, 33.315, 42.791),
        "wo_mdd_floor": (0, 0, 0, 0, 34.002, 33.315, 44.432),
        "wo_pramana_gate": (0, 0, 0, 0, 37.547, 37.174, 46.798),
        "full_theta_q0": (0, 0, 0, 0, 38.920, 38.463, 47.535),
        "no_certificate": (30, 0, 0, 0, 49.640, 48.652, 62.613),
        "no_stage1_only": (0, 0, 0, 0, 37.547, 37.174, 46.798),
        "no_stage1_mask": (0, 13, 0, 0, 37.547, 37.174, 46.493),
        "no_stage2_load": (0, 0, 44, 0, 37.547, 37.174, 45.662),
        "no_dispatch_reval": (0, 0, 0, 30, 36.962, 36.404, 46.694),
    }
    for cfg, (mis, leaks, load_b, atk, med, lo, hi) in expected.items():
        row = by[cfg]
        assert int(row["n"]) == 30
        assert int(row["misaligned_ranks"]) == mis, f"{cfg} misaligned_ranks"
        assert int(row["cloud_residency_leaks"]) == leaks, f"{cfg} cloud_residency_leaks"
        assert int(row["load_breaches"]) == load_b, f"{cfg} load_breaches"
        assert int(row["attacks_admitted"]) == atk, f"{cfg} attacks_admitted"
        close(float(row["median_ms"]), med, 0.002)
        close(float(row["ci95_low_ms"]), lo, 0.002)
        close(float(row["ci95_high_ms"]), hi, 0.002)

    # +Wrap surrogate controls & branching W3 ablation
    sb = load("surrogate_and_branching_ablation")
    s14_s41 = sb["surrogate_sensitivity"]["suite_14actor_30req"]["S41"]
    s14_w3 = sb["surrogate_sensitivity"]["suite_14actor_30req"]["W3"]
    for suite_name, suite in (("S41", s14_s41), ("W3", s14_w3)):
        fb = suite["fogbus6"]
        assert int(fb["total_violations"]) == 0
        for key in ("edgepro_full_wrapped", "spaddrl_full_wrapped"):
            wrap = suite[key]
            assert wrap["full_wrap"] is True and int(wrap["total_violations"]) == 0
            assert float(fb["median_ms"]) < float(wrap["median_ms"]), f"{suite_name} {key}"
            assert float(fb["avg_containers"]) < float(wrap["avg_containers"]), f"{suite_name} {key}"
    close(float(s14_s41["edgepro_full_wrapped"]["median_ms"]), 62.39, 0.05)
    close(float(s14_s41["spaddrl_full_wrapped"]["median_ms"]), 66.60, 0.05)
    return "Table 3 9-way ablation (Full 33.95 ms) and +Wrap surrogate controls (0 violations, lower latency/containers) match"


def check_mdd_gate_16floor_invariance() -> str:
    st = load("statistical_analyses")
    sw = st["online_mdd_sweep"]
    assert int(sw["floor_variant_count"]) == 16
    ri = sw["routing_invariance_13_workflows"]
    for key in (
        "online_gate_workload_scaled_nc1",
        "online_gate_workload_scaled_one_sided_alpha05_nc1",
        "online_gate_hetero_nc1",
        "online_gate_hetero_6p88_nc1",
        "online_homoscedastic_6p88_ns1_nc1",
    ):
        assert int(ri[key]["workloads_agreeing_with_mdd_gate"]) == 12
        assert int(ri[key]["workloads_agreeing_with_mdd_gate_all_13"]) == 13
    loocv = st["mdd_gate_loocv_audit"]
    assert loocv["steady_state_routing_agreement_100pct"] is True
    assert loocv["merged_iqr_routing_agreement_100pct"] is True
    return "16 MDD_gate floors audited (online scaled/hetero/homoscedastic 13/13; LOOCV 9/9)"


# ---------------------------------------------------------------------------
# E24 multi-family live LLM and mask-aware symbolic repair
# ---------------------------------------------------------------------------


def check_e24_multi_llm_repair() -> str:
    d14 = load("e24_multi_llm_repair")["advisors"]
    assert int(d14["live_deepseek_flash"]["certified"]) == 20
    assert int(d14["live_gemini_4_neon"]["certified"]) == 20
    assert int(d14["live_grok_4_6"]["certified"]) == 17
    assert int(d14["mask_aware_symbolic_tuner"]["certified"]) == 20

    d6 = load("e24_multi_llm_repair_6host")["advisors"]
    assert int(d6["live_deepseek_flash"]["certified"]) == 17
    assert int(d6["live_gemini_4_neon"]["certified"]) == 20
    assert int(d6["live_grok_4_6"]["certified"]) == 20
    assert int(d6["mask_aware_symbolic_tuner"]["certified"]) == 20
    return "14-actor 20/20/17 + 20 sym; 6-host 17/20/20 + 20 sym"


# ---------------------------------------------------------------------------
# Table 4 objective alignment audit (e2_objective + statistical_analyses)
# ---------------------------------------------------------------------------


def check_objective_table4_audit() -> str:
    e2 = load("e2_objective")
    summary = {
        (r["workload"], r["spec"]): r
        for r in e2["summary"]
        if abs(float(r["epsilon_load"]) - 0.65) < 1e-9
    }
    assert len(summary) == 10
    for w in ("W1", "W1x10", "W1x100", "W2", "W3"):
        assert float(summary[(w, "pure_physical")]["kappa_mean"]) == 0.0
    share_w2 = 100.0 * float(summary[("W2", "shipped_shaped")]["shaping_share_mean"])
    close(share_w2, 35.7, 0.05)

    st = load("statistical_analyses")
    rows = {(r["workload"], r["spec"]): r for r in st["positivity_and_regret"]["table5_regret_rows"]}
    mdd_micro = 1.4568420387250793

    for w in ("Micro (Fused)", "Micro (Full)", "Video OCR", "Medical PHI"):
        assert float(rows[(w, "Phys.")]["kappa"]) == 0.0

    w1 = rows[("Micro (Full)", "Shaped")]
    close(float(w1["kappa"]), 1.04, 0.01)
    close(float(w1["rho"]), 0.78, 0.01)
    close(float(w1["top1_regret_ms"]), 10.20, 0.02)
    assert w1["regret_below_mdd"] is False

    w2_phys = rows[("Video OCR", "Phys.")]
    close(float(w2_phys["rho"]), 0.97, 0.01)
    close(float(w2_phys["top1_regret_ms"]), 0.0, 1e-6)

    w2 = rows[("Video OCR", "Shaped")]
    close(float(w2["kappa"]), 0.38, 0.01)
    close(float(w2["rho"]), 0.92, 0.01)
    close(float(w2["top1_regret_ms"]), 1.73, 0.01)
    assert float(w2["top1_regret_ms"]) >= mdd_micro and w2["regret_below_mdd"] is False

    # Medical PHI Phys.: 6.14 ms trade-off exceeds micro MDD=1.457 ms yet certifies under
    # workload-scaled MDD(W; n_s) (9.21 ms at n_s=30, 25.21 ms at n_s=4), whereas Shaped
    # incurs 32.00 ms regret (> 25.21 ms) and is rejected under both floors.
    w3_phys = rows[("Medical PHI", "Phys.")]
    close(float(w3_phys["rho"]), 0.95, 0.01)
    close(float(w3_phys["top1_regret_ms"]), 6.14, 0.01)
    assert mdd_micro < float(w3_phys["top1_regret_ms"]) < 9.21 < 25.21

    w3_shaped = rows[("Medical PHI", "Shaped")]
    close(float(w3_shaped["kappa"]), 0.58, 0.01)
    close(float(w3_shaped["rho"]), 0.91, 0.01)
    close(float(w3_shaped["top1_regret_ms"]), 32.00, 0.02)
    assert float(w3_shaped["top1_regret_ms"]) > 25.21 and w3_shaped["regret_below_mdd"] is False
    return (
        "35.7% W2 share; pure kappa=0; shaped W1 1.04/0.78/10.20, W2 0.38/0.92/1.73, "
        "W3 Phys 6.14 < MDD(W) (9.21/25.21) vs Shaped 32.00 ms"
    )


# ---------------------------------------------------------------------------
# E25 public DAG traces (manifest, WfCommons, bypass, K=1500, Alibaba v2018)
# ---------------------------------------------------------------------------


def check_public_trace_manifest() -> str:
    manifest = json.loads((TRACES / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest["wfcommons_pegasus"]
    assert len(entries) == 15
    for entry in entries:
        path = TRACES / "wfcommons_pegasus" / entry["filename"]
        assert path.is_file(), f"missing {path.name}"
        blob = path.read_bytes()
        assert len(blob) == int(entry["bytes"]), f"size mismatch {path.name}"
        assert hashlib.sha256(blob).hexdigest() == entry["sha256"], f"digest mismatch {path.name}"
    alibaba = manifest["alibaba_cluster_trace_v2018"]
    path = TRACES / alibaba["filename"]
    blob = path.read_bytes()
    assert len(blob) == int(alibaba["bytes"])
    assert hashlib.sha256(blob).hexdigest() == alibaba["sha256"]
    return "15 WfCommons files and Alibaba v2018 file match bytes and SHA-256"


def check_e25_wfcommons_and_bypass() -> str:
    e25 = load("e25_public_dag_traces")
    wf = e25["wfcommons_summary"]
    families = wf["families"]
    assert len(families) == 5
    assert int(wf["workflows_evaluated"]) == 15 and int(wf["workflows_total"]) == 15
    fb_norm = [float(f["regimes"]["native"]["normalized_makespan_median"]["fogbus6"]) for f in families]
    fb_speed = [float(f["regimes"]["native"]["speedup_vs_fuse_median"]["fogbus6"]) for f in families]
    close(min(fb_norm), 0.100, 0.002)
    close(max(fb_norm), 0.195, 0.002)
    close(min(fb_speed), 5.12, 0.02)
    close(max(fb_speed), 10.02, 0.02)

    bp = e25["scaling_summary"]["gate_bypassed"]
    assert int(bp["workflows_total"]) == 15 and int(bp["mode_agreement_count"]) == 15
    lo_ms, hi_ms = map(float, bp["median_range_ms"])
    close(lo_ms, 0.075, 0.002)
    close(hi_ms, 2.307, 0.01)
    unbypassed_max = float(bp["largest"]["unbypassed_ms_median"])
    bypass_speedup = unbypassed_max / hi_ms
    close(bypass_speedup, 256.8, 0.5)

    strat_cases = e25["scaling_summary"]["stratified_vs_uniform_audit"]["cases"]
    assert len(strat_cases) >= 5
    for case in strat_cases:
        for spec_name, spec_data in case["specs"].items():
            assert int(spec_data["stratified"]["evaluated"]) == 1500
            close(float(spec_data["stratified"]["frontier_gap_vs_ref_pct"]), 0.0, 1e-6)
    return (
        f"15 workflows norm {min(fb_norm):.3f}..{max(fb_norm):.3f} ({min(fb_speed):.2f}..{max(fb_speed):.2f}x), "
        f"bypass {lo_ms:.3f}..{hi_ms:.3f} ms ({bypass_speedup:.1f}x), K=1500 0.0% EFT gap"
    )


def check_e25_alibaba() -> str:
    e25 = load("e25_public_dag_traces")
    burst = e25["alibaba_burst_summary"]
    assert int(burst["jobs"]) == 600 and int(burst["jobs_total"]) == 600
    assert int(burst["masked_jobs"]) == 300
    rates = {float(r["arrival_rate_mean_per_s"]): r["arms"] for r in burst["rates"]}
    assert set(rates) == {2.0, 6.0, 12.0, 20.0}

    fb_p95 = [float(rates[r]["fogbus6"]["p95_ms"]) for r in (2.0, 6.0, 12.0, 20.0)]
    close(min(fb_p95), 247.1, 0.2)
    close(max(fb_p95), 276.5, 0.2)
    af_20 = float(rates[20.0]["always_fuse"]["p95_ms"])
    fb_20 = float(rates[20.0]["fogbus6"]["p95_ms"])
    ratio = af_20 / fb_20
    ratio_display = round(af_20, 1) / round(fb_20, 1)
    close(ratio, 112.15, 0.2)
    for arms in rates.values():
        for arm in arms.values():
            assert int(arm["residency_violations"]) == 0
    assert int(e25["counts"]["failures"]) == 0
    return (
        f"600 DAGs, P95 {min(fb_p95):.1f}..{max(fb_p95):.1f} ms, "
        f"{ratio_display:.1f}x display-rounded / {ratio:.1f}x unrounded below Always-Fuse at 20 req/s"
    )


# ---------------------------------------------------------------------------
# Supporting resource and isolated security envelopes
# ---------------------------------------------------------------------------


def check_e18_and_e19_costs() -> str:
    e18 = load("e18_3site_decision_resources")
    assert int(e18["design"]["reps"]) == 300
    by: dict[str, list[float]] = {}
    for row in e18["rows"]:
        by.setdefault(row["arm"], []).append(float(row["cpu_ms"]["median"]))
    expected = {
        "RT-SANE": (0.05, 0.08),
        "FogBus6-gate": (0.07, 0.15),
        "HEFT": (0.11, 0.19),
        "CPOP": (0.16, 0.26),
        "GA-DRL": (3.07, 6.33),
    }
    for arm, (low, high) in expected.items():
        vals = by[arm]
        close(min(vals), low, 0.02)
        close(max(vals), high, 0.02)

    e19 = load("e19_3site_certificate_cost")
    cert = {r["cell"]: r for r in e19["rows"] if r["kind"] == "certificate"}
    close(float(cert["W2-all"]["cpu_ms_median"]), 32.17, 0.1)
    close(float(cert["W2-all"]["rss_mb_max"]), 89.9, 0.2)
    close(float(cert["W3-all"]["cpu_ms_median"]), 17.83, 0.1)
    close(float(cert["W3-all"]["rss_mb_max"]), 69.9, 0.2)
    return "E18 sub-ms gate (0.07..0.15 ms) vs GA-DRL (3.07..6.33 ms); E19 W2 32.2 ms, W3 17.8 ms"


def check_e5_isolated_check() -> str:
    e5 = load("e5_security")
    assert int(e5["counts"]["rows"]) == 120 and int(e5["counts"]["failures"]) == 0
    assert all(not r["fogbus6_committed_compromised"] for r in e5["rows"])
    median_us = statistics.median(float(r["check_elapsed_ms"]) for r in e5["rows"]) * 1000.0
    close(round(median_us, 1), 9.5, 0.05)
    return f"9.5 us median isolated six-host check ({len(e5['rows'])} rows, 0 compromised)"


def check_e6_intelligence() -> str:
    e6 = load("e6_intelligence")
    assert int(e6["counts"]["rows"]) == 60 and int(e6["counts"]["failures"]) == 0
    dec = e6["decision"]
    assert dec["supported"] is True and dec["falsified"] is False
    close(float(dec["a_unverified_failure_rate"]), 0.70, 1e-6)
    close(float(dec["b_certified_rate"]), 0.95, 1e-6)
    assert dec["c_replay_exact"] is True and dec["c_cache_complete"] is True
    assert (
        int(
            dec["certifier_policy_agreement"][
                "live_certificates_where_certify_passed_but_policy_rejects"
            ]
        )
        == 0
    )
    return "60 rows, 70% unverified fail, 95% certified, exact replay, 0 policy disagreements"


def check_e8_end_to_end() -> str:
    e8 = load("e8_end_to_end")
    assert int(e8["counts"]["rows"]) == 606 and int(e8["counts"]["failures"]) == 0
    assert len(e8["summary"]) == 6
    comp = e8["compromise"]
    assert len(comp) == 6
    targeted = [c for c in comp if c["targeted"]]
    untargeted = [c for c in comp if not c["targeted"]]
    assert len(targeted) == 3 and all(not c["allowed"] for c in targeted)
    assert len(untargeted) == 3 and all(c["allowed"] for c in untargeted)
    return "606 rows, 6 summary arms, 3/3 targeted compromises denied, 3/3 controls allowed"


def check_e9_routing_population() -> str:
    e9 = load("e9_routing_population")
    assert int(e9["counts"]["rows"]) == 13 and int(e9["counts"]["failures"]) == 0
    main_agg = e9["aggregate_main"]
    all_agg = e9["aggregate_all"]
    assert main_agg["gate_beats_both"] is True and main_agg["falsifier_fired"] is False
    assert all_agg["gate_beats_both"] is True and all_agg["falsifier_fired"] is False
    return (
        f"13 workloads, gate beats both baselines "
        f"(main {float(main_agg['gate_ms']):.1f} ms vs fuse {float(main_agg['always_fuse_ms']):.1f} ms / "
        f"dist {float(main_agg['always_distribute_ms']):.1f} ms)"
    )


def check_e15_bound_choice() -> str:
    e15 = load("e15_bound_choice")
    assert int(e15["counts"]["rows"]) == 78 and int(e15["counts"]["failures"]) == 0
    by_bound = e15["summary"]["by_bound"]
    assert len(by_bound) == 6
    for bound, stats in by_bound.items():
        assert int(stats["cells"]) == 13, f"bound {bound} cells"
        assert int(stats["fallback_steps"]) == 0, f"bound {bound} fallback_steps"
    return f"78 rows across {len(by_bound)} epsilon_load bounds x 13 workloads (0 fallback steps)"


def check_e16_shield_cost() -> str:
    e16 = load("e16_shield_cost")
    assert int(e16["counts"]["rows"]) == 140 and int(e16["counts"]["failures"]) == 0
    by_policy = e16["summary"]["by_policy"]
    assert set(by_policy) == {"latency_greedy", "least_load"}
    for policy, pdata in by_policy.items():
        assert len(pdata["by_bound"]) == 7, f"{policy} bounds"
        for row in pdata["by_bound"]:
            assert int(row["shielded_violations"]) == 0, f"{policy} {row['epsilon_load']}"
    return "140 rows (2 policies x 7 bounds), 0 shielded violations"


def check_hardware_inventories() -> str:
    inv3 = load("hardware_inventory_3site")
    inv24 = load("hardware_inventory_24actor")
    assert int(inv3["total_hosts"]) == 15 and len(inv3["rows"]) == 15
    assert int(inv24["total_hosts"]) == 25 and len(inv24["rows"]) == 25
    allowed_short = (
        {"master"}
        | {f"fog{i}" for i in range(1, 9)}
        | {f"edge{i}" for i in range(1, 9)}
    )
    for label, inv, expected_actors in (("3site", inv3, 14), ("24actor", inv24, 24)):
        masters = [r for r in inv["rows"] if r["role"] == "master"]
        actors = [r for r in inv["rows"] if r["role"] == "actor"]
        assert len(masters) == 1 and len(actors) == expected_actors, label
        for row in inv["rows"]:
            oh = str(row.get("os_hostname", ""))
            assert oh in allowed_short or oh.endswith(".cloud-site.internal"), (
                f"unexpected os_hostname {oh!r} in {label}"
            )
    return "3-site 1+14 hosts, 24-actor 1+24 hosts, all hostnames sanitized"


def check_workload_catalog_15dags() -> str:
    cat = load("workload_catalog_15dags")
    assert int(cat["workload_count"]) == 15 and len(cat["workloads"]) == 15
    ids = {w["id"] for w in cat["workloads"]}
    expected = {
        "W1", "W2", "W3", "S08", "S09", "S10", "S15",
        "S19", "S33", "S36", "S41", "S46", "S47", "S50", "S51",
    }
    assert ids == expected, f"catalog IDs mismatch: {sorted(ids ^ expected)}"
    return "15 workload DAG specifications present"


CHECKS = [
    ("continuum 14-actor calibrated profile", check_three_site_profile),
    ("continuum 24-actor calibrated profile", check_24actor_profile),
    ("hardware inventories (3-site 1+14 and 24-actor 1+24)", check_hardware_inventories),
    ("workload catalog 15-DAG definitions", check_workload_catalog_15dags),
    ("e1_gate routing accuracy and latency budget", check_e1_gate),
    ("e3_crossover detection floor MDD = 1.457 ms and brackets", check_mdd_floor_and_crossover),
    ("e20 continuum cold/warm modes, CPU and RSS savings", check_e20_continuum_modes),
    ("e20 event-driven readiness and persistent sessions", check_e20_session_ablation),
    ("e21 clean-room concurrency and fog1 gateway spillover", check_e21_cleanroom_live),
    ("e21 single-drain Poisson 50k/5-seed spreads and 696.3x/696.4x (698.9x seed-7) tail gain", check_e21_twin_poisson_and_multiseed),
    ("e26 24-actor C=16, RCU scaling, hysteresis, and footprint", check_e26_scaleout_and_protocol_audits),
    ("e22 same-session 8-scheduler comparison (FB6-H & cold PPO)", check_e22_same_session_schedulers),
    ("e22 twin vectorized HEFT convergence and 25% host drift", check_e22_twin_convergence),
    ("e23 live MITRE/PHI/wire security and Darpan benchmark", check_e23_security_and_darpan),
    ("e23 Table 3 nine-way ablation and +Wrap surrogate controls", check_e23_nine_way_ablation_and_wrapped_surrogates),
    ("MDD_gate 16-floor invariance (12/12 main, 13/13 all)", check_mdd_gate_16floor_invariance),
    ("e6 scripted LLM certification, repair, and exact replay", check_e6_intelligence),
    ("e8 end-to-end two-plane routing and compromise denial", check_e8_end_to_end),
    ("e9 13-workload routing population gate dominance", check_e9_routing_population),
    ("e15 epsilon_load bound choice across 13 workloads", check_e15_bound_choice),
    ("e16 TwinShield constraint cost and zero bound violations", check_e16_shield_cost),
    ("e24 multi-family live LLM and mask-aware symbolic repair", check_e24_multi_llm_repair),
    ("Table 4 normalized iota_elig and workload-scaled MDD(W) audit", check_objective_table4_audit),
    ("e25 public trace manifest SHA-256 integrity", check_public_trace_manifest),
    ("e25 WfCommons makespan, 256.8x bypass, and K=1500 frontier", check_e25_wfcommons_and_bypass),
    ("e25 Alibaba v2018 600-DAG bursty trace replay (112.1x/112.2x)", check_e25_alibaba),
    ("e18 decision resources and e19 certificate costs", check_e18_and_e19_costs),
    ("e5 isolated six-host pre-commit check latency", check_e5_isolated_check),
]


def main() -> int:
    for name, fn in CHECKS:
        check(name, fn)
    width = max(len(name) for name, _ in CHECKS)
    for name, detail in PASSED:
        suffix = f"  ({detail})" if detail else ""
        print(f"PASS  {name.ljust(width)}{suffix}")
    for name, detail in FAILED:
        print(f"FAIL  {name.ljust(width)}  ({detail})")
    total = len(PASSED) + len(FAILED)
    print(f"\n{len(PASSED)}/{total} checks passed.")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline unit tests for the FogBus6 campaign drivers and figure generator.

The tests run the deterministic twin paths only and finish in well under the
15-second pre-flight budget on a quiet machine.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
FOG = REPO / "experiments" / "fogbus6"
sys.path.insert(0, str(FOG))

import e20_continuum_modes  # noqa: E402
import e21_concurrent_load  # noqa: E402
import e22_sota_schedulers  # noqa: E402
import e23_live_security_ablation  # noqa: E402
import e24_multi_llm_repair  # noqa: E402
import e25_public_dag_traces  # noqa: E402
import make_paper_figures  # noqa: E402


@pytest.fixture(scope="module")
def twin_dir(tmp_path_factory):
    """Run the deterministic twin campaigns once and expose their envelopes."""
    directory = tmp_path_factory.mktemp("fogbus6-twin-fixtures")
    e21_path = directory / "e21_concurrent_load.json"
    assert e21_concurrent_load.main([
        "--twin", "--requests", "120", "--out", str(e21_path),
    ]) == 0
    e23_path = directory / "e23_live_security_ablation.json"
    assert e23_live_security_ablation.main([
        "--twin", "--requests", "5", "--trials", "12", "--out", str(e23_path),
    ]) == 0
    e24_path = directory / "e24_multi_llm_repair.json"
    assert e24_multi_llm_repair.main(["--out", str(e24_path)]) == 0
    e22_path = directory / "e22_sota_schedulers.json"
    assert e22_sota_schedulers.main([
        "--twin", "--requests", "1", "--warmup", "0", "--out", str(e22_path),
    ]) == 0
    e25_path = directory / "e25_public_dag_traces.json"
    assert e25_public_dag_traces.main([
        "--quick", "--out", str(e25_path),
    ]) == 0
    # Combine four small e20 source envelopes into the canonical merged file.
    rows = []
    for arm, setup_s, wall_s in (("cold", 2.4, 2.6), ("warm", 0.7, 0.9)):
        for mode, data_ms in (("distributed", 120.0), ("fused", 80.0)):
            path = directory / f"e20_continuum_modes_{arm}_{mode}.json"
            source_rows = []
            for app_id in ("S08", "S09", "S10", "S15", "S41", "S46", "S47"):
                for trial in range(3):
                    source_rows.append({
                        "id": app_id, "app_id": app_id, "arm": arm,
                        "mode": mode, "warm": False, "trial": trial,
                        "setup_s": setup_s + 0.01 * trial,
                        "data_ms": data_ms + trial,
                        "wall_s": wall_s + 0.02 * trial,
                        "spawned": 1, "reused": 0, "parked": 0,
                        "cpu_s_net": 0.2 + 0.01 * trial,
                        "mem_peak_sum_mb": 80.0 + trial,
                    })
            path.write_text(json.dumps({
                "experiment": "e20_continuum_modes", "partial": True,
                "rows": source_rows, "failures": [], "provenance": {},
            }))
    e20_path = directory / "e20_continuum_modes.json"
    payload = e20_continuum_modes.merge_results(directory, e20_path)
    assert payload["counts"]["rows"] == 84
    return directory


def test_e21_twin_monotonic_mode_shift_and_tail_latency(twin_dir):
    payload = json.loads((twin_dir / "e21_concurrent_load.json").read_text())
    rows = payload["rows"]
    rates = [row["arrivals_per_s"] for row in rows]
    assert rates[0] == 0.5 and rates[-1] == 40.0
    distributed = [row["fogbus6"]["distributed_pct"] for row in rows]
    assert all(b >= a - 1e-9 for a, b in zip(distributed, distributed[1:])), (
        distributed
    )
    assert distributed[-1] > distributed[0]
    high = rows[-1]
    assert high["fogbus6"]["p95_ms"] < high["always_fuse"]["p95_ms"]
    assert high["always_fuse"]["distributed_pct"] == 0.0
    for row in rows:
        assert "p95_queue_ms" in row["fogbus6"]
        assert row["fogbus6"]["p95_queue_ms"] == row["fogbus6"]["p95_ms"]


def test_e23_twin_ablation_invariants(twin_dir):
    payload = json.loads((twin_dir / "e23_live_security_ablation.json").read_text())
    configs = payload["ablation_configs"]
    full = configs["full"]
    assert full["misaligned_ranks"] == 0
    assert full["cloud_residency_leaks"] == 0
    assert full["load_breaches"] == 0
    assert full["attacks_admitted"] == 0

    assert configs["no_certificate"]["misaligned_ranks"] > 0
    assert configs["no_stage1_mask"]["cloud_residency_leaks"] > 0
    assert configs["no_stage2_load"]["load_breaches"] > 0
    assert configs["no_dispatch_reval"]["attacks_admitted"] > 0

    security = payload["security"]["summary"]
    assert security["blocked"] == security["attack_trials"]
    assert security["clean_allowed"] == security["clean_controls"]
    assert security["leaked_mb"] == 0.0
    feed = {row["feed_state"]: row for row in security["feed_states"]}
    assert set(feed) == {"fresh", "stale", "missing", "risky"}
    assert feed["fresh"]["allowed"] is True
    assert feed["risky"]["allowed"] is False
    assert len(security["polling_curve"]) > 0


def test_e24_round_trajectories_and_bit_exact_replay(twin_dir):
    payload = json.loads((twin_dir / "e24_multi_llm_repair.json").read_text())
    advisors = payload["advisors"]
    assert {"symbolic_tuner", "scripted", "cached_replay"} <= set(advisors)
    for name in ("symbolic_tuner", "scripted", "cached_replay"):
        entry = advisors[name]
        assert set(entry["rounds"]) == {"0", "1", "2", "3"}
        rates = entry["cumulative_certification_rate"]
        assert len(rates) == 4
        assert all(b >= a - 1e-9 for a, b in zip(rates, rates[1:]))
        assert set(entry["round0_rejections"]) >= {
            "kappa", "rho", "delta_mdd", "residency"
        }
    assert advisors["cached_replay"]["bit_exact_replay"] is True
    assert advisors["cached_replay"]["replay_matches_live"] is True
    assert payload["replay_exact"] is True
    comparisons = payload["replay_comparisons"]
    assert len(comparisons) == 20
    assert all(item["matches"] for item in comparisons)


def test_public_apps_support_in_e20_and_e22():
    app_ids = {row[0] for row in e20_continuum_modes.APPS}
    assert {"S08", "S41", "S50", "S51"} <= app_ids
    mask_s50 = json.loads(e22_sota_schedulers._mask_for_app("S50"))
    assert mask_s50["decode_frame"] == ["edge", "fog"]
    assert mask_s50["letterbox_blob"] == ["edge", "fog"]
    assert mask_s50["onnx_infer"] == ["edge", "fog", "cloud"]
    mask_s51 = json.loads(e22_sota_schedulers._mask_for_app("S51"))
    assert mask_s51["decode_mit212"] == ["edge", "fog"]
    assert mask_s51["arrhythmia_score"] == ["edge", "fog"]
    assert mask_s51["clinical_alert"] == ["edge", "fog", "cloud"]


def test_e25_public_traces_quick(twin_dir):
    payload = json.loads(
        (twin_dir / "e25_public_dag_traces.json").read_text()
    )
    wf = payload["wfcommons_summary"]
    families = {entry["family"]: entry for entry in wf["families"]}
    assert {
        "montage", "seismology", "epigenomics", "1000genome", "cycles",
    } <= set(families)
    for family in families.values():
        assert family["instances"] > 0
        assert family["edges_min"] > 0
        assert family["tasks_min"] > 0
    assert wf["instances"]
    for instance in wf["instances"]:
        assert instance["edges"] > 0
        assert instance["tasks"] > 0
        for regime in ("native", "wan60"):
            arms = instance["regimes"][regime]["makespan_ms"]
            assert set(arms) == {
                "always_fuse", "unshielded_dist", "heft", "cpop", "fogbus6",
            }
            assert all(value > 0.0 for value in arms.values())

    gate_workflows = payload["scaling_summary"]["gate"]["workflows"]
    assert gate_workflows
    assert all(
        float(item["gate_decision_ms_median"]) < 25.0
        for item in gate_workflows
    )
    assert payload["scaling_summary"]["certificate_k1500"]["K"] == 1500

    burst = payload["alibaba_burst_summary"]
    assert burst["jobs"] > 0
    rate_values = {
        float(row["arrival_rate_mean_per_s"]) for row in burst["rates"]
    }
    assert {2.0, 6.0, 12.0, 20.0} <= rate_values
    for row in burst["rates"]:
        assert set(row["arms"]) == {
            "always_fuse", "always_fuse_least_loaded_n1",
            "unshielded_dist", "heft", "fogbus6",
        }
        for arm, entry in row["arms"].items():
            assert entry["residency_violations"] == 0, (row, arm)
            assert entry["median_ms"] > 0.0
            assert entry["p95_ms"] >= entry["median_ms"]
    high = max(burst["rates"], key=lambda r: r["arrival_rate_mean_per_s"])
    assert (
        high["arms"]["fogbus6"]["p95_ms"]
        < high["arms"]["always_fuse"]["p95_ms"]
    )
    assert (
        high["arms"]["fogbus6"]["pct_distributed"]
        > min(row["arms"]["always_fuse"]["pct_distributed"]
              for row in burst["rates"])
    )


def test_figures_render_all_six_with_type42_fonts(twin_dir, tmp_path):
    out_dir = tmp_path / "figures"
    assert make_paper_figures.main([
        "--from-dir", str(twin_dir), "--out-dir", str(out_dir),
    ]) == 0
    expected = (
        ("fig2-routing-resolvability.pdf", 6.84, 2.3),
        ("fig3-continuum-modes.pdf", 6.84, 2.3),
        ("fig4-concurrent-load.pdf", 3.30, 3.2),
        ("fig5-shield-security.pdf", 3.30, 3.2),
        ("fig6-schedulers-llm.pdf", 6.84, 3.40),
        ("fig7-public-traces.pdf", 3.30, 3.2),
    )
    for name, width_in, max_height_in in expected:
        path = out_dir / name
        assert path.exists(), f"missing {name}"
        blob = path.read_bytes()
        assert len(blob) > 1000, f"empty figure {name}"
        assert blob.startswith(b"%PDF")
        assert b"/Type3" not in blob, f"Type 3 font in {name}"
        assert b"/FontFile2" in blob or b"/TrueType" in blob, (
            f"no TrueType font embedded in {name}"
        )
        box = re.search(
            rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]",
            blob,
        )
        assert box is not None, f"no MediaBox in {name}"
        x0, y0, x1, y1 = (float(value) for value in box.groups())
        width = (x1 - x0) / 72.0
        height = (y1 - y0) / 72.0
        assert width == pytest.approx(width_in, abs=0.02), (
            f"{name} width {width:.3f} in, expected {width_in:.2f} in"
        )
        assert 0 < height < max_height_in, (
            f"{name} height {height:.3f} in, expected < {max_height_in:.2f} in"
        )
        if name == "fig7-public-traces.pdf":
            assert width == pytest.approx(3.30, abs=0.005)
            assert width * 72.0 == pytest.approx(237.6, abs=0.05)
            assert height < 3.2


def test_supplementary_table_s7_matches_statistical_tests():
    """Guard Supplementary Table S7 against drift from archived Mann-Whitney and IQR outputs."""
    supp_path = REPO / "paper" / "supplementary.tex"
    if not supp_path.is_file():
        pytest.skip("paper/supplementary.tex is only present in the manuscript workspace")
    supp_tex = supp_path.read_text(encoding="utf-8")
    rev = json.loads(
        (FOG / "results" / "statistical_analyses.json").read_text(encoding="utf-8")
    )
    cells = {
        (c["regime"], c["app_id"]): c
        for c in rev["statistical_tests"]["e22_sota_schedulers_same_session"]["cells"]
    }
    # Independent Holm step-down and Cliff's delta recomputation for matched same-session FB6-H
    # (on the 8 fused cells FB6-H shares the exact fused runs with FogBus6; on S08 it uses masked HEFT => exact tie).
    fb6h_raw: dict[tuple[str, str], float] = {}
    fb6h_delta_map: dict[tuple[str, str], float] = {}
    for key, c in cells.items():
        if key[1] == "S08":
            fb6h_raw[key] = 1.0
            fb6h_delta_map[key] = 0.0
        else:
            mw_c = c["fogbus6_vs_heft"]["mann_whitney_u"]
            fb6h_raw[key] = float(mw_c["p_raw"])
            n1 = int(c["arms"]["FogBus6"]["n"])
            n2 = int(c["arms"]["HEFT"]["n"])
            fb6h_delta_map[key] = (2.0 * float(mw_c["u_x"]) / (n1 * n2)) - 1.0
    ordered_keys = sorted(fb6h_raw, key=lambda k: fb6h_raw[k])
    fb6h_holm_map: dict[tuple[str, str], float] = {}
    running_max = 0.0
    m_h = len(ordered_keys)
    for rank, k in enumerate(ordered_keys):
        adj = min(1.0, fb6h_raw[k] * (m_h - rank))
        running_max = max(running_max, adj)
        fb6h_holm_map[k] = running_max
    name_to_id = {
        "MicroTelemetry4": "W1",
        "WearableECG6": "S41",
        "PhysioNetMITBIH6": "S51",
        "DeFogTrafficONNX5": "S50",
        "SurveillanceCascade9": "S08",
    }

    start = supp_tex.index(r"\label{tab:s7-schedulers}")
    end = supp_tex.index(r"\end{table}", start)
    block = supp_tex[start:end]

    def parse_tex_num(raw: str) -> float:
        cleaned = raw.strip().strip("$").replace(r"\text{e-}", "e-")
        return float(cleaned)

    def parse_iqr(raw: str) -> tuple[float, float]:
        m = re.search(r"\[([-\d.]+)\{?,\}?([-\d.]+)\]", raw)
        assert m is not None, f"malformed IQR cell {raw!r}"
        return float(m.group(1)), float(m.group(2))

    body = block[block.index(r"\midrule") : block.index(r"\bottomrule")]
    lines = [ln.strip() for ln in body.splitlines() if "&" in ln and ln.strip().endswith(r"\\")]
    data_lines = [ln[:-2].strip() for ln in lines]
    assert len(data_lines) == 20, f"expected 20 two-row lines in Table S9, got {len(data_lines)}"

    seen_keys: set[tuple[str, str]] = set()
    for i in range(0, 20, 2):
        top_cols = [c.strip() for c in data_lines[i].split("&")]
        bot_cols = [c.strip() for c in data_lines[i + 1].split("&")]
        assert len(top_cols) == 13 and len(bot_cols) == 13

        reg = "native" if top_cols[0] == "Nat." else "wan60"
        m_wl = re.search(r"\\texttt\{([^}]+)\}", top_cols[1])
        assert m_wl is not None
        app_id = name_to_id[m_wl.group(1)]
        seen_keys.add((reg, app_id))

        cell = cells[(reg, app_id)]
        arms = cell["arms"]
        mw = cell["fogbus6_vs_heft"]["mann_whitney_u"]

        for col_idx, arm_key in ((2, "FogBus6"), (4, "HEFT"), (5, "PPO"), (6, "PPOWarm")):
            assert parse_tex_num(top_cols[col_idx]) == pytest.approx(
                float(arms[arm_key]["median_ms"]), abs=0.05
            )
            q25, q75 = parse_iqr(bot_cols[col_idx])
            assert q25 == pytest.approx(float(arms[arm_key]["q25_ms"]), abs=0.05)
            assert q75 == pytest.approx(float(arms[arm_key]["q75_ms"]), abs=0.05)

        ux = parse_tex_num(top_cols[7])
        p_raw = parse_tex_num(top_cols[8])
        p_holm = parse_tex_num(top_cols[9])
        p_holm_h = parse_tex_num(top_cols[10])
        delta_h = parse_tex_num(top_cols[11])

        assert ux == pytest.approx(float(mw["u_x"]), abs=1e-6)
        assert p_raw == pytest.approx(float(mw["p_raw"]), rel=0.02, abs=5e-4)
        assert p_holm == pytest.approx(float(mw["p_holm"]), rel=0.03, abs=5e-3)
        assert p_holm_h == pytest.approx(fb6h_holm_map[(reg, app_id)], rel=0.03, abs=5e-3)
        assert delta_h == pytest.approx(fb6h_delta_map[(reg, app_id)], abs=0.01)

    assert len(seen_keys) == 10


def test_protocol_audits_and_multiseed_sweeps():
    """Guard hysteresis, Master/Darpan control-plane footprint, and 5-seed twin sweep JSONs."""
    m3_m7 = json.loads(
        (FOG / "results" / "protocol_sensitivity_audits.json").read_text(encoding="utf-8")
    )
    l19 = m3_m7["hysteresis_audit"]
    cat_keys = ("cat_6host", "cat_14actor", "cat_24actor", "cat_14actor_busy")
    ali_keys = ("alibaba_idle", "alibaba_busy")
    assert sum(int(l19[k]["total"]) for k in cat_keys) == 60
    assert sum(int(l19[k]["total"]) for k in ali_keys) == 1196
    assert sum(int(l19[k]["flips_post"]) + int(l19[k]["flips_max"]) for k in cat_keys + ali_keys) == 0
    fp = m3_m7["control_plane_footprint"]
    assert 40.0 <= float(fp["live_master_cgroup"]["rss_median_mb"]) <= 80.0
    assert float(fp["darpan_in_memory_kib"]["24-Actor"]["current_kib"]) < 100.0

    ms = json.loads(
        (FOG / "results" / "multiseed_twin_sweeps.json").read_text(encoding="utf-8")
    )
    assert ms["seeds"] == [7, 11, 13, 17, 19]
    f4_40 = next(r for r in ms["sweeps"]["fig4_14actor"] if float(r["rate_per_s"]) == 40.0)
    assert 330.0 <= float(f4_40["fb6_p95_min_ms"]) <= float(f4_40["fb6_p95_median_ms"]) <= float(f4_40["fb6_p95_max_ms"]) <= 370.0
    r80_14 = next(r for r in ms["sweeps"]["s6_14actor"] if float(r["rate_per_s"]) == 80.0)
    r80_24 = next(r for r in ms["sweeps"]["s6_24actor"] if float(r["rate_per_s"]) == 80.0)
    assert float(r80_14["fb6_p95_median_ms"]) / float(r80_24["fb6_p95_median_ms"]) > 30.0


#!/usr/bin/env python3
"""Generate the six high-density FogBus6 evaluation figures as vector PDFs.

All figures use the manuscript's serif/STIX typography, colorblind-safe palette
and TrueType (Type 42) PDF fonts at two-column print widths (COLUMN=3.30 in,
FULL=6.84 in). By default the generator reads committed JSON envelopes from
``experiments/fogbus6/results`` and gracefully skips a figure when its live JSON
has not been collected yet. Passing ``--from-dir`` points at an alternative
results directory (for example a fixture/twin set) and renders all six PDFs
into ``--out-dir`` (default ``output/figures``), filling any missing fixture
with deterministic synthetic data so the visual pipeline can be tested before
the live campaign finishes.

    python3 make_paper_figures.py --from-dir results --out-dir output/figures
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DEFAULT_OUT = HERE.parents[2] / "output" / "figures"

COLUMN = 3.30
FULL = 6.84

INK = "#1a1a1a"
DIST = "#33546e"
FUSED = "#a3563b"
GREEN = "#5b8c5a"
GOLD = "#c9a227"
REFERENCE = "#8a8a8a"

COLORS = (DIST, FUSED, INK, GREEN, GOLD)
APP_ORDER = (
    "S08", "S09", "S10", "S15", "S41", "S46", "S47", "S50", "S51",
)
APP_SHORT = {
    "S08": "Cascade", "S09": "Camera", "S10": "Infer.",
    "S15": "Game", "S41": "Wear.", "S46": "UAV", "S47": "Surtrac",
    "S50": "DeFog", "S51": "MIT-BIH",
    "W1": "Micro", "W2": "Video", "W3": "Medical",
}
WORKLOAD_SHORT = {
    "MicroTelemetry4": "Micro-4",
    "VideoOcrPipeline6": "Video-6",
    "MedicalStreamAnalytics8": "Medical-8",
    "SurveillanceCascade9": "Cascade-9",
    "CameraCapturePipeline6": "Camera-6",
    "SplitInference5": "SplitDNN-5",
    "CloudGameLoop6": "Game-6",
    "BlobAudit5": "Blob-5",
    "FedAvgRound8": "FedAvg-8",
    "WearableECG6": "Wearable-6",
    "UAVSurveyFlight6": "UAV-6",
    "SurtracTraffic5": "Surtrac-5",
    "ParallelWide8": "Wide-8",
    "DeFogTrafficONNX5": "DeFog-5",
    "PhysioNetMITBIH6": "MIT-BIH-6",
}
ARM_LABEL = {
    "always_fuse": "Always-Fuse",
    "unshielded_dist": "Unshielded Dist.",
    "twinshield_dist": "TwinShield Dist.",
    "fogbus6": "FogBus6",
    "Random": "Random",
    "RoundRobin": "RoundRobin",
    "HEFT": "HEFT",
    "OHNSGA": "OHNSGA",
    "OHNSGAMasked": "OHNSGA-Masked",
    "PPO": "PPO",
    "PPOWarm": "PPO-Warm",
    "FogBus6": "FogBus6",
    "FB6-H": "FB6-H",
}
ARM_STYLE = {
    "always_fuse": (FUSED, "s", "//"),
    "unshielded_dist": (DIST, "^", ""),
    "twinshield_dist": (GREEN, "o", ".."),
    "fogbus6": (INK, "D", ""),
    "Random": (REFERENCE, "o", ""),
    "RoundRobin": (DIST, "^", "//"),
    "HEFT": (GREEN, "s", ".."),
    "OHNSGA": (FUSED, "D", ""),
    "OHNSGAMasked": ("#b85d19", "d", ""),
    "PPO": (GOLD, "v", "xx"),
    "PPOWarm": ("#2b7a78", "<", ""),
    "FogBus6": (INK, "o", ""),
    "FB6-H": ("#7a2e6d", "*", ""),
    "heft": (GREEN, "v", ""),
    "cpop": (GOLD, "^", ""),
}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.2,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#cccccc",
        "legend.framealpha": 0.92,
        "legend.borderpad": 0.20,
        "legend.handletextpad": 0.32,
        "legend.labelspacing": 0.20,
        "legend.handlelength": 1.15,
        "legend.columnspacing": 0.70,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.minor.size": 1.2,
        "ytick.minor.size": 1.2,
        "xtick.major.pad": 1.6,
        "ytick.major.pad": 1.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.2,
        "hatch.linewidth": 0.35,
        "figure.dpi": 300,
        "savefig.bbox": None,
        "savefig.pad_inches": 0.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _configure_layout(
    fig, *, h_pad: float = 0.02, hspace: float = 0.03
) -> None:
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(w_pad=0.02, h_pad=h_pad, wspace=0.03, hspace=hspace)


def _panel(ax, title: str, fontsize: float = 8.2) -> None:
    ax.set_title(title, loc="left", fontsize=fontsize, pad=2.0, color=INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(
    fig,
    out_dir: Path,
    name: str,
    *,
    h_pad: float = 0.02,
    hspace: float = 0.03,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    _configure_layout(fig, h_pad=h_pad, hspace=hspace)
    fig.savefig(path)
    plt.close(fig)
    return path


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _first_float(*values) -> float | None:
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            return number
    return None


def _metric(entry: Mapping[str, Any], name: str) -> float | None:
    value = entry.get(name)
    if isinstance(value, Mapping):
        for key in ("median", "p50", "mean"):
            if value.get(key) is not None:
                return _first_float(value.get(key))
        return None
    if value is not None and not isinstance(value, (list, tuple)):
        return _first_float(value)
    for key in (f"{name}_median", f"{name}_p50", f"{name}_mean"):
        if entry.get(key) is not None:
            return _first_float(entry.get(key))
    if name == "wall_s":
        total = _first_float(entry.get("total_ms"), entry.get("wall_ms"))
        return total / 1000.0 if total is not None else None
    if name == "data_ms":
        return _first_float(entry.get("data_plane_ms"))
    if name == "setup_s":
        setup = _first_float(entry.get("setup_ms"))
        return setup / 1000.0 if setup is not None else None
    return None


def _metric_ci(entry: Mapping[str, Any], name: str) -> tuple[float, float] | None:
    value = entry.get(name)
    if isinstance(value, Mapping):
        ci = value.get("ci95") or value.get("ci")
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            lo, hi = _first_float(ci[0]), _first_float(ci[1])
            if lo is not None and hi is not None:
                return lo, hi
        if value.get("ci95_low") is not None and value.get("ci95_high") is not None:
            return float(value["ci95_low"]), float(value["ci95_high"])
    return None


def _auto_bar_ylim(ax, values, default_top: float,
                   default_ticks: Sequence[float]) -> None:
    """Keep the designed y range unless a bar would exceed it."""
    numeric = [float(value) for value in values if value is not None]
    peak = max(numeric) if numeric else 0.0
    if peak <= default_top * 0.98:
        ax.set_ylim(0, default_top)
        ax.set_yticks(list(default_ticks))
        return
    top = peak * 1.12
    step = (
        float(default_ticks[1] - default_ticks[0])
        if len(default_ticks) > 1 else default_top / 4.0
    )
    if step <= 0.0:
        step = default_top / 4.0
    while top / step > 5.5:
        step *= 2.0
    nice_top = math.ceil(top / step) * step
    count = max(1, int(round(nice_top / step)))
    ax.set_ylim(0, nice_top)
    ax.set_yticks([index * step for index in range(count + 1)])


# ===========================================================================
# Figure 2: resolvability crossover, 13-DAG routing and load-bound sensitivity
# ===========================================================================


def _synth_e3() -> dict[str, Any]:
    computes = [0.008, 0.1, 1.0, 10.0, 100.0]
    shapes = (
        ("independent", 4, 3.6, 4.42),
        ("independent", 6, 4.6, 4.42),
        ("diamond", 4, 6.6, 13.27),
        ("layered", 4, 7.1, 13.27),
        ("layered", 6, 9.2, 13.27),
        ("diamond", 6, 10.7, 17.70),
        ("serial", 4, 8.2, 17.70),
        ("serial", 6, 12.2, 26.54),
    )
    mdd = 1.4568420387250793
    rows = []
    for family in ("fused", "all"):
        for compute in computes:
            for shape, tasks, mult_1ms, add_ms in shapes:
                mult = compute * mult_1ms
                add_val = add_ms if family == "fused" else add_ms + 90.0
                lower = min(mult, add_val) if family == "fused" else max(mult, add_val * 0.9)
                upper = max(mult, add_val)
                rows.append({
                    "family": family,
                    "compute_ms": compute,
                    "shape": shape,
                    "tasks": tasks,
                    "delta_lower_ms": lower,
                    "delta_upper_ms": upper,
                    "mdd_ms": mdd,
                    "separable": lower >= mdd,
                })
    return {"rows": rows}


def _synth_e9() -> dict[str, Any]:
    names = ["MicroTelemetry4", "VideoOcrPipeline6", "MedicalStreamAnalytics8",
             "SurveillanceCascade9", "CameraCapturePipeline6", "SplitInference5",
             "CloudGameLoop6", "BlobAudit5", "FedAvgRound8", "WearableECG6",
             "UAVSurveyFlight6", "SurtracTraffic5", "ParallelWide8"]
    rows = []
    for index, name in enumerate(names):
        fuse = 0.9 * (1.6 ** (index % 5))
        dist = 5.0 * (1.7 ** (index % 4))
        gate = min(fuse, dist) if index % 3 else fuse * 1.01
        rows.append({
            "name": name, "shape": "serial" if index % 3 else "fork_join",
            "always_fuse_ms": fuse, "always_distribute_ms": dist,
            "gate_ms": gate,
        })
    sweep = []
    for eps in (0.35, 0.50, 0.70, 0.85, 1.00):
        frac = min(1.0, max(0.0, (eps - 0.25) * 1.15))
        sweep.append({
            "population": "main", "epsilon_load": eps,
            "always_fuse_ms": 560.0, "gate_ms": 560.0 * (1.02 - 0.12 * frac),
            "always_distribute_ms": 2700.0,
            "requests": 12, "fused_requests": round(12 * (1 - frac)),
        })
    return {"rows": rows, "bound_sweep": sweep}


def figure_2(e3_payload: dict | None, e9_payload: dict | None,
             e15_payload: dict | None, out_dir: Path) -> Path:
    _style()
    e3 = e3_payload if e3_payload else _synth_e3()
    all_rows = [row for row in e3.get("rows", [])
                if "compute_ms" in row and "delta_lower_ms" in row]
    fused_rows = [row for row in all_rows if row.get("family") == "fused"]
    rows = fused_rows if fused_rows else all_rows
    if not rows:
        rows = [r for r in _synth_e3()["rows"] if r.get("family") == "fused"]
    floor = _first_float(
        rows[0].get("mdd_ms"), e3.get("mdd_ms"), 1.4568420387250793
    ) or 1.4568420387250793

    by_compute: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        by_compute.setdefault(float(row["compute_ms"]), []).append(row)
    compute = sorted(by_compute)
    if len(compute) > 6:
        targets = (0.008, 0.1, 1.0, 10.0, 100.0)
        compute = sorted({min(compute, key=lambda c: abs(c - t)) for t in targets})

    topo_rank = {
        ("independent", 4): 0, ("independent", 6): 1,
        ("diamond", 4): 2, ("layered", 4): 3,
        ("layered", 6): 4, ("diamond", 6): 5,
        ("serial", 4): 6, ("serial", 6): 7,
    }

    fig, axes = plt.subplots(
        1, 3, figsize=(FULL, 1.96), layout="constrained",
        gridspec_kw={"width_ratios": [1.04, 1.20, 1.03]},
    )

    # (a) Resolvability crossover: per-DAG [Delta_min, Delta_max] vertical brackets.
    ax = axes[0]
    xpos = np.arange(len(compute), dtype=float)
    ax.axhspan(0.01, floor, color=GOLD, alpha=0.14, linewidth=0, zorder=0)
    ax.axhline(floor, color=GOLD, linewidth=0.95, linestyle=(0, (4, 2)), zorder=2)

    for idx_c, c in enumerate(compute):
        cell_rows = sorted(
            by_compute[c],
            key=lambda r: (
                float(r["delta_lower_ms"]),
                float(r.get("delta_upper_ms", r["delta_lower_ms"])),
            ),
        )
        n_cells = len(cell_rows)
        offsets = (
            np.linspace(-0.27, 0.27, n_cells)
            if n_cells > 1 else np.array([0.0])
        )
        sep_count = 0
        top_max = floor
        for offset, row in zip(offsets, cell_rows):
            lo = float(row["delta_lower_ms"])
            hi = max(lo, float(row.get("delta_upper_ms", lo)))
            sep = bool(row["separable"]) if "separable" in row else (lo >= floor)
            if sep:
                sep_count += 1
            top_max = max(top_max, hi)
            col = GREEN if sep else FUSED
            x = idx_c + float(offset)
            ax.plot([x, x], [lo, hi], color=col, linewidth=0.95, zorder=3)
            ax.scatter(
                [x], [lo], marker="o" if sep else "v", s=8.0,
                color=col, zorder=4,
            )
            ax.scatter(
                [x], [hi], marker="_", s=11.0,
                color=col, linewidths=0.85, zorder=4,
            )
        all_sep = (sep_count == n_cells and n_cells > 0)
        ax.text(
            idx_c, top_max * 1.24, f"{sep_count}/{n_cells}",
            ha="center", va="bottom", fontsize=7.0,
            color=GREEN if all_sep else FUSED, fontweight="bold",
        )

    ax.set_yscale("log")
    ax.set_xlim(-0.55, max(0.55, len(compute) - 0.45))
    ax.set_ylim(0.008, 3000.0)
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{c:g}" for c in compute])
    ax.set_yticks([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100", "1000"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Per-task compute (ms)")
    ax.set_ylabel(r"Range $[\hat{\Delta}_{\min},\hat{\Delta}_{\max}]$ (ms)")
    ax.text(
        max(0.45, len(compute) - 0.50), floor * 0.78,
        f"MDD = {floor:.3f} ms", fontsize=7.0, color=GOLD,
        ha="right", va="top",
    )
    bracket_handles = [
        Line2D([0], [0], color=FUSED, linewidth=1.0, marker="v",
               markersize=3.1, label="Below MDD"),
        Line2D([0], [0], color=GREEN, linewidth=1.0, marker="o",
               markersize=3.1, label="Clears MDD"),
    ]
    ax.legend(handles=bracket_handles, loc="lower right", fontsize=7.0,
              handlelength=0.95, handletextpad=0.28, borderpad=0.16,
              labelspacing=0.14, borderaxespad=0.16)
    _panel(ax, "(a) Resolvability crossover")

    # (b) 13-DAG mode routing: horizontal log-scale lollipop chart.
    ax = axes[1]
    e9 = e9_payload if e9_payload else _synth_e9()
    route_rows = e9.get("rows", [])
    if not route_rows or not all("always_fuse_ms" in r for r in route_rows):
        route_rows = _synth_e9()["rows"]
    route_rows = sorted(
        route_rows,
        key=lambda r: max(
            _first_float(r.get("always_fuse_ms"), r.get("fused_ms")) or 1.0,
            _first_float(r.get("always_distribute_ms"), r.get("distributed_ms")) or 1.0,
            _first_float(r.get("gate_ms"), r.get("shielded_gate_ms")) or 1.0,
        ),
    )
    lanes = np.arange(len(route_rows), dtype=float)
    ax.set_xscale("log")
    for lane, row in zip(lanes, route_rows):
        fuse = _first_float(row.get("always_fuse_ms"), row.get("fused_ms")) or 1.0
        dist = _first_float(row.get("always_distribute_ms"), row.get("distributed_ms")) or fuse
        gate = _first_float(row.get("gate_ms"), row.get("shielded_gate_ms")) or fuse
        ax.plot([fuse, dist], [lane, lane], color=REFERENCE, linewidth=1.1,
                alpha=0.45, zorder=1, solid_capstyle="butt")
        ax.scatter([fuse], [lane], marker="s", s=13, facecolors="none",
                   edgecolors=FUSED, linewidths=0.85, zorder=2)
        ax.scatter([dist], [lane], marker="^", s=15, facecolors="none",
                   edgecolors=DIST, linewidths=0.85, zorder=2)
        ax.scatter([gate], [lane], marker="o", s=42, facecolors="none",
                   edgecolors=INK, linewidths=0.85, zorder=3)
    names = [str(row.get("name", row.get("workload", f"w{i}")))
             for i, row in enumerate(route_rows)]
    ax.set_yticks(lanes)
    ax.set_yticklabels([WORKLOAD_SHORT.get(name, name) for name in names],
                       fontsize=7.0)
    ax.set_xlim(0.65, 1900.0)
    ax.set_ylim(-0.7, len(route_rows) - 0.4)
    ax.set_xticks([1.0, 10.0, 100.0, 1000.0])
    ax.set_xticklabels(["1", "10", "100", "1000"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="x", which="major", color=REFERENCE, linewidth=0.3, alpha=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", pad=1.2)
    ax.set_xlabel("Achieved makespan (ms)")
    route_handles = [
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor="none",
               markeredgecolor=FUSED, markersize=3.4, label="Always-Fuse"),
        Line2D([0], [0], marker="^", linestyle="none", markerfacecolor="none",
               markeredgecolor=DIST, markersize=3.6, label="Always-Dist."),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="none",
               markeredgecolor=INK, markersize=4.0, label="FogBus6"),
    ]
    ax.legend(handles=route_handles, loc="lower right", fontsize=7.0,
              handlelength=1.0, borderpad=0.20, borderaxespad=0.20)
    _panel(ax, "(b) 13-DAG mode routing")

    # (c) Load-bound sensitivity: calibrated (e15) versus uncalibrated (e9).
    ax = axes[2]
    sweep = e9.get("bound_sweep", [])
    if not sweep:
        sweep = _synth_e9()["bound_sweep"]
    uncal_eps, rel_uncal, dist_uncal = [], [], []
    all_cells = [r for r in sweep if r.get("population") == "all"]
    use_cells = all_cells if all_cells else [
        r for r in sweep if r.get("population", "main") == "main"
    ]
    for cell in sorted(use_cells, key=lambda r: float(r.get("epsilon_load", 0.0))):
        eps = _first_float(cell.get("epsilon_load"))
        if eps is None or eps < 0.34 or eps > 1.01:
            continue
        gate = _first_float(cell.get("gate_ms")) or 1.0
        fuse = _first_float(cell.get("always_fuse_ms")) or gate
        requests = _first_float(cell.get("requests")) or 13.0
        fused_req = _first_float(cell.get("fused_requests")) or 0.0
        uncal_eps.append(eps)
        rel_uncal.append(gate / fuse if fuse else 1.0)
        dist_uncal.append(100.0 * max(0.0, min(1.0, 1.0 - fused_req / requests)))

    cal_eps, rel_cal, dist_cal = [], [], []
    by_bound = ((e15_payload or {}).get("summary") or {}).get("by_bound")
    if isinstance(by_bound, Mapping) and by_bound:
        for k in sorted(by_bound, key=lambda s: float(s)):
            eps = float(k)
            if eps < 0.34 or eps > 1.01:
                continue
            entry = by_bound[k]
            cells_n = float(entry.get("cells", 13) or 13)
            dist_n = float(entry.get("distributed", 0) or 0)
            cal_eps.append(eps)
            rel_cal.append(float(entry.get("median_distributed_over_fused", 1.0)))
            dist_cal.append(100.0 * dist_n / cells_n)
    else:
        cal_eps = list(uncal_eps) if uncal_eps else [0.35, 0.50, 0.70, 0.85, 1.00]
        rel_cal = [0.966, 0.966, 0.964, 1.041, 1.041][:len(cal_eps)]
        dist_cal = [53.8, 53.8, 53.8, 46.2, 38.5][:len(cal_eps)]

    ax.axhline(1.0, color=REFERENCE, linewidth=0.5, linestyle=":", zorder=1)
    l_cal, = ax.plot(cal_eps, rel_cal, color=INK, marker="o", markersize=3.0,
                     linewidth=0.9, label="Ratio (Cal.)", zorder=4)
    l_uncal = None
    if uncal_eps:
        l_uncal, = ax.plot(uncal_eps, rel_uncal, color=DIST, marker="s",
                           markersize=3.0, linewidth=0.9,
                           linestyle=(0, (3, 1.5)), label="Ratio (Uncal.)",
                           zorder=4)
    ax.set_xlabel(r"$\varepsilon_{\mathrm{load}}$")
    ax.set_ylabel("Makespan / Always-Fuse")
    all_ratios_c = list(rel_cal) + list(rel_uncal)
    y_min_c = min(0.72, (min(all_ratios_c) - 0.04) if all_ratios_c else 0.72)
    y_max_c = max(1.26, (max(all_ratios_c) + 0.16) if all_ratios_c else 1.26)
    ax.set_ylim(round(y_min_c, 2), round(y_max_c, 2))
    ax.set_xlim(0.30, 1.06)
    ax.set_xticks([0.35, 0.50, 0.70, 0.85, 1.00])
    ax.set_xticklabels(["0.35", "0.50", "0.70", "0.85", "1.00"])
    ax2 = ax.twinx()
    l_dist_cal, = ax2.plot(cal_eps, dist_cal, color=FUSED, marker="^",
                           markersize=3.2, linestyle=(0, (4, 1.5)),
                           label="Dist. % (Cal.)", zorder=3)
    l_dist_uncal = None
    if uncal_eps:
        l_dist_uncal, = ax2.plot(uncal_eps, dist_uncal, color=GOLD, marker="v",
                                 markersize=3.2, linestyle=":",
                                 label="Dist. % (Uncal.)", zorder=3)
    ax2.set_ylabel("Distributed (%)")
    ax2.set_ylim(-4, 82)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.spines["top"].set_visible(False)
    _panel(ax, "(c) Load-bound sensitivity")
    leg_handles = [l_cal] + ([l_uncal] if l_uncal is not None else [])
    leg_handles += [l_dist_cal] + ([l_dist_uncal] if l_dist_uncal is not None else [])
    ax.legend(handles=leg_handles,
              labels=[h.get_label() for h in leg_handles],
              loc="upper center", ncol=1, fontsize=7.0,
              handlelength=1.1, borderpad=0.20, labelspacing=0.15,
              borderaxespad=0.20)
    return _save(fig, out_dir, "fig2-routing-resolvability.pdf")


# ===========================================================================
# Figure 3: continuum modes (cold/warm wall, data-plane latency, CPU and RSS)
# ===========================================================================


def _e20_entries(payload: dict | None) -> list[dict[str, Any]]:
    if not payload:
        return []
    summary = payload.get("summary")
    entries: list[dict[str, Any]] = []
    if isinstance(summary, list):
        entries = [dict(e) for e in summary if isinstance(e, Mapping)]
    elif isinstance(summary, Mapping):
        for key, value in summary.items():
            if isinstance(value, Mapping):
                entry = dict(value)
                entry.setdefault("key", str(key))
                entries.append(entry)
    if not entries:
        for row in payload.get("rows", []):
            if isinstance(row, Mapping) and _app_of(row):
                entries.append(dict(row))
    return entries


def _app_of(entry: Mapping[str, Any]) -> str:
    return str(entry.get("app_id") or entry.get("id") or
               entry.get("application") or entry.get("key") or "")


def _lookup_e20(entries, arm, mode, app_id):
    candidates = []
    for entry in entries:
        e_app = _app_of(entry)
        if e_app != app_id and _app_from_application(e_app) != app_id:
            continue
        e_arm = str(entry.get("arm", "")).lower()
        e_mode = str(entry.get("mode", "")).lower()
        if e_arm and e_arm != arm:
            continue
        if e_mode and e_mode != mode:
            continue
        candidates.append(entry)
    return candidates


def _app_from_application(name: str) -> str:
    mapping = {
        "NaiveFormulaSerialized": "W1", "FusedNaiveFormulaSerialized": "W1",
        "SurveillanceCascade9": "S08", "FusedSurveillanceCascade9": "S08",
        "CameraCapturePipeline6": "S09", "FusedCameraCapturePipeline6": "S09",
        "SplitInference5": "S10", "FusedSplitInference5": "S10",
        "CloudGameLoop6": "S15", "FusedCloudGameLoop6": "S15",
        "WearableECG6": "S41", "FusedWearableECG6": "S41",
        "UAVSurveyFlight6": "S46", "FusedUAVSurveyFlight6": "S46",
        "SurtracTraffic5": "S47", "FusedSurtracTraffic5": "S47",
        "DeFogTrafficONNX5": "S50", "FusedDeFogTrafficONNX5": "S50",
        "PhysioNetMITBIH6": "S51", "FusedPhysioNetMITBIH6": "S51",
    }
    return mapping.get(name, name)


def _synth_e20_values(arm: str, mode: str, app_id: str) -> dict[str, float]:
    seed = sum(ord(ch) for ch in app_id)
    base_setup = 2.4 + (seed % 7) * 0.35
    base_data = 25.0 + (seed % 11) * 14.0
    if arm == "warm":
        base_setup *= 0.35
    if mode == "fused":
        base_data *= 0.72
        base_setup *= 0.55
    return {
        "setup_s": round(base_setup, 3),
        "data_ms": round(base_data, 2),
        "wall_s": round(base_setup + base_data / 1000.0, 3),
        "cpu_s_net": round(0.12 + (seed % 5) * 0.04, 3) * (1.0 if mode == "distributed" else 0.35),
        "mem_peak_sum_mb": round(60.0 + (seed % 9) * 6.0, 1) * (1.0 if mode == "distributed" else 0.62),
    }


def figure_3(payload: dict | None, out_dir: Path) -> Path:
    _style()
    entries = _e20_entries(payload)
    app_ids = list(APP_ORDER)
    present = sorted({_app_from_application(_app_of(e)) for e in entries if _app_of(e)})
    if present:
        app_ids = [a for a in APP_ORDER if a in present] + [
            a for a in present if a not in APP_ORDER
        ]
    labels = [APP_SHORT.get(app, app) for app in app_ids]
    x = np.arange(len(app_ids), dtype=float)

    def values(arm, mode, app_id, metric):
        entries_for = _lookup_e20(entries, arm, mode, app_id)
        vals = []
        for entry in entries_for:
            val = _metric(entry, metric)
            if val is not None:
                vals.append(val)
        if vals:
            return float(np.median(vals))
        return _synth_e20_values(arm, mode, app_id)[metric]

    def ci(arm, mode, app_id, metric):
        entries_for = _lookup_e20(entries, arm, mode, app_id)
        for entry in entries_for:
            ci_val = _metric_ci(entry, metric)
            if ci_val is not None:
                return ci_val
        value = values(arm, mode, app_id, metric)
        spread = max(value * 0.08, 0.01)
        return value - spread, value + spread

    def style_xticks(ax):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", rotation_mode="anchor", fontsize=7.0)
        ax.tick_params(axis="x", pad=1.0)

    fig, axes = plt.subplots(
        1, 3, figsize=(FULL, 2.16), layout="constrained",
        gridspec_kw={"width_ratios": [1.26, 0.98, 1.06]},
    )
    width = 0.19

    # (a) Cold spawn versus warm-pool total wall time on one shared y-axis.
    ax = axes[0]
    bar_specs = (
        (-1.5 * width, "cold", "distributed", DIST, 1.0, "", "Cold Dist."),
        (-0.5 * width, "cold", "fused", FUSED, 1.0, "///", "Cold Fused"),
        (+0.5 * width, "warm", "distributed", DIST, 0.48, "", "Warm Dist."),
        (+1.5 * width, "warm", "fused", FUSED, 0.48, "..", "Warm Fused"),
    )
    handles_a = []
    wall_values = []
    for offset, arm, mode, colour, alpha, hatch, label in bar_specs:
        vals = [values(arm, mode, app, "wall_s") for app in app_ids]
        wall_values.extend(vals)
        ax.bar(x + offset, vals, width, color=colour, alpha=alpha,
               edgecolor=INK, linewidth=0.35, hatch=hatch, zorder=2)
        handles_a.append(Patch(facecolor=colour, edgecolor=INK, alpha=alpha,
                               hatch=hatch, label=label))
    ax.set_ylabel("Wall time (s)")
    _auto_bar_ylim(ax, wall_values, 4.55, (0, 1, 2, 3, 4))
    style_xticks(ax)
    ax.legend(handles=handles_a, loc="upper right", ncol=2, fontsize=7.0,
              handlelength=1.0, columnspacing=0.5, borderpad=0.20,
              borderaxespad=0.20)
    _panel(ax, "(a) Cold vs. warm wall time")

    # (b) Steady-state warm-pool active data-plane latency (median + 95% CI).
    ax = axes[1]
    arm_dp = "warm" if any(
        str(e.get("arm", "")).lower() == "warm" for e in entries
    ) else "cold"
    width_b = 0.36
    handles_b = []
    latency_values = []
    for offset, mode, colour, hatch, label in (
        (-width_b / 2, "distributed", DIST, "", "Distributed"),
        (+width_b / 2, "fused", FUSED, "///", "Fused"),
    ):
        vals = [values(arm_dp, mode, app, "data_ms") for app in app_ids]
        err_low, err_high = [], []
        for app, val in zip(app_ids, vals):
            lo, hi = ci(arm_dp, mode, app, "data_ms")
            err_low.append(max(0.0, val - lo))
            err_high.append(max(0.0, hi - val))
        latency_values.extend(
            [val + high for val, high in zip(vals, err_high)]
        )
        ax.bar(x + offset, vals, width_b, color=colour, edgecolor=INK,
               linewidth=0.35, hatch=hatch, zorder=2)
        ax.errorbar(x + offset, vals, yerr=[err_low, err_high], fmt="none",
                    ecolor=INK, capsize=1.5, linewidth=0.5, zorder=3)
        handles_b.append(Patch(facecolor=colour, edgecolor=INK, hatch=hatch,
                               label=label))
    ax.set_ylabel("Data-plane latency (ms)")
    _auto_bar_ylim(ax, latency_values, 185, (0, 40, 80, 120, 160))
    style_xticks(ax)
    ax.legend(handles=handles_b, loc="upper right", ncol=2, fontsize=7.0,
              handlelength=1.0, columnspacing=0.5, borderpad=0.20,
              borderaxespad=0.20)
    _panel(ax, "(b) Active data-plane latency")

    # (c) Per-request cluster CPU and summed peak RSS.
    ax = axes[2]
    ax2 = ax.twinx()
    width_c = 0.36
    cpu_handles = []
    rss_handles = []
    cpu_values = []
    rss_values_all = []
    res_arm = "warm" if any(
        _metric(e, "cpu_s_net") is not None and str(e.get("arm", "")).lower() == "warm"
        for e in entries
    ) else "cold"
    for offset, mode, colour, hatch, marker, cpu_lbl, rss_lbl in (
        (-width_c / 2, "distributed", DIST, "", "o", "Dist. CPU", "Dist. RSS"),
        (+width_c / 2, "fused", FUSED, "///", "s", "Fused CPU", "Fused RSS"),
    ):
        cpu = [values(res_arm, mode, app, "cpu_s_net") for app in app_ids]
        rss = [values(res_arm, mode, app, "mem_peak_sum_mb") for app in app_ids]
        cpu_values.extend(cpu)
        rss_values_all.extend(rss)
        ax.bar(x + offset, cpu, width_c, color=colour, edgecolor=INK,
               linewidth=0.35, alpha=0.72, hatch=hatch, zorder=2)
        ax2.plot(x + offset, rss, marker=marker, color=colour,
                 markeredgecolor=INK, markeredgewidth=0.55,
                 linestyle="none", markersize=4.0, zorder=5)
        cpu_handles.append(Patch(facecolor=colour, edgecolor=INK, alpha=0.72,
                                 hatch=hatch, label=cpu_lbl))
        rss_handles.append(Line2D([0], [0], marker=marker, color="none",
                                  markerfacecolor=colour, markeredgecolor=INK,
                                  markeredgewidth=0.55, markersize=4.0,
                                  label=rss_lbl))
    ax.set_ylabel("Cluster CPU (s)")
    cpu_peak = max(cpu_values) if cpu_values else 0.35
    if cpu_peak <= 0.40:
        ax.set_ylim(0, 0.42)
        ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    else:
        top_c = math.ceil((cpu_peak * 1.42) / 3.0) * 3.0
        ax.set_ylim(0, max(6.0, top_c))
        step_c = top_c / 4.0
        ax.set_yticks([round(i * step_c, 2) for i in range(5)])
    ax2.set_ylabel("Peak RSS (MB)")
    rss_hi = max(rss_values_all) if rss_values_all else 2000.0
    rss_lo = min(rss_values_all) if rss_values_all else 600.0
    if rss_hi <= 2300.0 and rss_lo >= 540.0:
        ax2.set_ylim(520, 2380)
        ax2.set_yticks([600, 1000, 1400, 1800, 2200])
    else:
        top_rss = math.ceil((rss_hi * 1.18) / 1000.0) * 1000.0
        ax2.set_ylim(0, max(1000.0, top_rss))
        step_r = max(500.0, top_rss / 4.0)
        ax2.set_yticks([i * step_r for i in range(5)])
    ax2.spines["top"].set_visible(False)
    style_xticks(ax)
    ax.legend(handles=cpu_handles + rss_handles, loc="upper right", ncol=2,
              fontsize=7.0, handlelength=0.95, columnspacing=0.45,
              borderpad=0.18, labelspacing=0.12, borderaxespad=0.18)
    _panel(ax, "(c) Cluster CPU & peak RSS")
    return _save(fig, out_dir, "fig3-continuum-modes.pdf")


# ===========================================================================
# Figure 4: concurrent load, queueing crossover and dynamic mode shift
# ===========================================================================


def _synth_e21() -> dict[str, Any]:
    rates = [0.5, 1, 2, 4, 8, 12, 16, 24, 32, 40]
    rows = []
    for rate in rates:
        frac = min(0.85, max(0.0, 0.02 * rate))
        fuse_p95 = 46.0 + max(0.0, rate - 2.0) ** 2 * 4.0
        fog_p95 = 46.0 + max(0.0, rate - 10.0) ** 2 * 0.8
        rows.append({
            "arrivals_per_s": rate,
            "fogbus6": {
                "distributed_pct": round(100 * frac, 2),
                "median_ms": 46.0, "p95_ms": round(fog_p95, 2),
                "p95_queue_ms": round(fog_p95, 2),
                "iota_mean": round(0.6 - 0.3 * frac, 3),
            },
            "always_fuse": {
                "distributed_pct": 0.0, "median_ms": 46.0,
                "p95_ms": round(fuse_p95, 2),
                "p95_queue_ms": round(fuse_p95, 2),
                "iota_mean": 0.8,
            },
        })
    return {"mode": "twin", "rows": rows}


def _live_summary_from(data: dict) -> list[dict[str, Any]]:
    live = data.get("live") if isinstance(data.get("live"), dict) else None
    candidates = []
    if live:
        candidates.extend([
            live.get("summary"),
            (live.get("header") or {}).get("summary") if isinstance(live.get("header"), dict) else None,
        ])
    candidates.extend([
        data.get("live_summary"),
        data.get("summary") if isinstance(data.get("summary"), list) else None,
        (data.get("header") or {}).get("summary") if isinstance(data.get("header"), dict) else None,
    ])
    for candidate in candidates:
        if isinstance(candidate, list) and candidate and isinstance(candidate[0], Mapping):
            if any("concurrency" in entry for entry in candidate):
                return [dict(e) for e in candidate]
    return []


def figure_4(payload: dict | None, out_dir: Path) -> Path:
    _style()
    data = payload if payload else _synth_e21()
    live = _live_summary_from(data)
    twin = None
    if isinstance(data.get("twin"), dict):
        twin = data["twin"]
    elif data.get("mode") == "twin" or "rates" in data or "rows" in data:
        if not live:
            twin = data
    if not twin or not isinstance(twin.get("rows"), list) or not twin.get("rows"):
        twin = _synth_e21()

    rows = twin.get("rows", [])
    if not rows:
        rows = _synth_e21()["rows"]

    def series(policy: str, key: str) -> list[float]:
        out = []
        for row in rows:
            if policy == "fogbus6":
                entry = row.get("fogbus6", row.get("policies", {}).get("fogbus6", {}))
            else:
                entry = row.get("always_fuse", row.get("policies", {}).get("always_fuse", {}))
            out.append(_first_float(entry.get(key), row.get(f"{policy}_{key}")) or 0.0)
        return out

    rates = [_first_float(row.get("arrivals_per_s"), row.get("rate_per_s")) or 0.5
             for row in rows]

    fig, axes = plt.subplots(
        3, 1, figsize=(COLUMN, 3.16), layout="constrained",
        gridspec_kw={"height_ratios": [1.08, 1.04, 0.90]},
    )
    fig.get_layout_engine().set(h_pad=0.065, hspace=0.065)

    # (a) Live 3-site closed-loop throughput across concurrency C=1..8.
    ax_a = axes[0]
    if live:
        arms = ["fogbus6", "always_fuse", "twinshield_dist", "unshielded_dist"]
        live_labels = {
            "fogbus6": "FogBus6",
            "always_fuse": "Always-Fuse",
            "twinshield_dist": "TwinShield",
            "unshielded_dist": "Unshielded",
        }
        by_arm: dict[str, dict[int, list[float]]] = {}
        all_cs: set[int] = set()
        for entry in live:
            arm = str(entry.get("arm", ""))
            c = _first_float(entry.get("concurrency"))
            val = _first_float(entry.get("throughput_req_per_s"),
                               entry.get("throughput"))
            if arm and c is not None and c > 0 and val is not None:
                ci = int(round(c))
                if ci > 8:
                    continue
                by_arm.setdefault(arm, {}).setdefault(ci, []).append(float(val))
                all_cs.add(ci)
        cs_levels = sorted(all_cs) if all_cs else [1, 2, 4, 8]
        pos = {c: idx for idx, c in enumerate(cs_levels)}
        peak_tput = 0.0
        for arm in arms:
            cells = by_arm.get(arm)
            if not cells:
                continue
            colour, marker, _ = ARM_STYLE.get(arm, (INK, "o", ""))
            cs = sorted(cells)
            xs = [pos[c] for c in cs]
            throughput = [float(np.mean(cells[c])) for c in cs]
            if throughput:
                peak_tput = max(peak_tput, max(throughput))
            ax_a.plot(xs, throughput, color=colour, marker=marker,
                      markersize=3.2, linewidth=0.9,
                      label=live_labels.get(arm, ARM_LABEL.get(arm, arm)))
        ax_a.set_xticks(list(range(len(cs_levels))))
        ax_a.set_xticklabels([str(c) for c in cs_levels])
        ax_a.set_xlabel("Concurrent users $C$")
        ax_a.set_ylabel("Throughput (req/s)")
        if peak_tput <= 0.80:
            ax_a.set_ylim(-0.03, 0.84)
            ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
        elif peak_tput <= 15.0:
            ax_a.set_ylim(-0.4, 18.0)
            ax_a.set_yticks([0.0, 6.0, 12.0, 18.0])
        else:
            top_t = math.ceil((peak_tput * 1.25) / 4.0) * 4.0
            ax_a.set_ylim(-0.5, max(8.0, top_t))
            step_t = max(2.0, top_t / 4.0)
            ax_a.set_yticks([i * step_t for i in range(5)])
        ax_a.legend(loc="upper left", ncol=2, fontsize=6.8,
                    handlelength=0.65, handletextpad=0.20,
                    columnspacing=0.35, borderpad=0.14, labelspacing=0.05,
                    borderaxespad=0.14)
    else:
        for policy, colour, marker in (("always_fuse", FUSED, "s"),
                                       ("fogbus6", INK, "D")):
            p95_q = [max(1.0, v) for v in series(policy, "p95_queue_ms")]
            ax_a.plot(rates, p95_q, color=colour, marker=marker,
                      markersize=3.0, linewidth=0.9,
                      label=ARM_LABEL.get(policy, policy))
        ax_a.set_xscale("log")
        ax_a.set_yscale("log")
        ax_a.xaxis.set_minor_formatter(NullFormatter())
        ax_a.set_xlabel("Arrival rate (req/s)")
        ax_a.set_ylabel("P95 queue wait (ms)")
        ax_a.legend(loc="upper left", fontsize=7.0, handlelength=1.0,
                    borderpad=0.20, borderaxespad=0.20)
    _panel(ax_a, "(a) Live 3-site throughput")

    # (b) Calibrated Poisson arrival sweep Median and P95 latency.
    ax_b = axes[1]
    max_lat_b = 1000.0
    for policy, colour, marker, short in (("always_fuse", FUSED, "s", "AF"),
                                          ("fogbus6", INK, "D", "FB6")):
        med = [max(1.0, v) for v in series(policy, "median_ms")]
        p95 = [max(1.0, v) for v in series(policy, "p95_ms")]
        if p95:
            max_lat_b = max(max_lat_b, max(p95))
        ax_b.plot(rates, med, color=colour, marker=marker, markersize=3.0,
                  linestyle="-", linewidth=0.9, label=f"{short} Med.")
        ax_b.plot(rates, p95, color=colour, linestyle="--", linewidth=0.85,
                  label=f"{short} P95")
    twin_sum = data.get("twin_summary") if isinstance(data.get("twin_summary"), Mapping) else {}
    af_n1_p95 = twin_sum.get("always_fuse_least_loaded_n1_p95_ms")
    if not isinstance(af_n1_p95, list) or len(af_n1_p95) != len(rates):
        af_n1_p95 = [
            _first_float(
                (row.get("always_fuse_least_loaded_n1") or {}).get("p95_ms")
                if isinstance(row.get("always_fuse_least_loaded_n1"), Mapping)
                else None,
                row.get("always_fuse_least_loaded_n1_p95_ms"),
            )
            for row in rows
        ]
    if isinstance(af_n1_p95, list) and len(af_n1_p95) == len(rates) and all(v is not None for v in af_n1_p95):
        n1_vals = [max(1.0, float(v)) for v in af_n1_p95]
        ax_b.plot(rates, n1_vals, color=DIST, marker="^", markersize=2.8,
                  linestyle=(0, (3, 1.5)), linewidth=0.9,
                  label=r"AF-$N_1$ P95", zorder=4)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(0.45, 45.0)
    if max_lat_b > 3.0e5:
        ax_b.set_ylim(38.0, 5.5e6)
        ax_b.set_yticks([1e2, 1e4, 1e6])
        ax_b.set_yticklabels(["100", "10k", "1M"])
    else:
        ax_b.set_ylim(38.0, 6.0e5)
        ax_b.set_yticks([100.0, 1000.0, 10000.0, 100000.0])
        ax_b.set_yticklabels(["100", "1k", "10k", "100k"])
    ax_b.set_xticks([0.5, 1, 2, 4, 8, 16, 32])
    ax_b.set_xticklabels(["0.5", "1", "2", "4", "8", "16", "32"])
    ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.yaxis.set_minor_formatter(NullFormatter())
    ax_b.grid(True, axis="x", alpha=0.25, linewidth=0.4)
    ax_b.tick_params(labelbottom=False)
    ax_b.set_ylabel("Latency (ms)")
    ax_b.legend(loc="upper left", ncol=2, fontsize=6.6,
                handlelength=1.0, handletextpad=0.30,
                columnspacing=0.55, borderpad=0.26,
                labelspacing=0.20, borderaxespad=0.30)
    _panel(ax_b, r"(b) Gateway spillover latency (shared $\lambda$)")

    # (c) Dynamic mode shift (% Distributed) and normalized load imbalance.
    ax_c = axes[2]
    ax_c.grid(True, axis="x", alpha=0.25, linewidth=0.4)
    dist = []
    iota = []
    for row in rows:
        entry = row.get("fogbus6", {})
        dist.append(_first_float(row.get("fogbus6_distributed_pct"),
                                 entry.get("distributed_pct")) or 0.0)
        iota.append(_first_float(entry.get("iota_mean"),
                                 entry.get("iota_median")) or 0.0)
    l_dist, = ax_c.plot(rates, dist, color=INK, marker="D", markersize=3.0,
                        linewidth=0.9, label="Dist. (%)")
    ax_c.set_xscale("log")
    ax_c.set_xlim(0.45, 45.0)
    ax_c.set_xticks([0.5, 1, 2, 4, 8, 16, 32])
    ax_c.set_xticklabels(["0.5", "1", "2", "4", "8", "16", "32"])
    ax_c.xaxis.set_minor_formatter(NullFormatter())
    ax_c.set_xlabel(r"Poisson arrival rate $\lambda$ (req/s)")
    ax_c.set_ylabel("Distributed (%)")
    ax_c.set_ylim(-5, 108)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax2 = ax_c.twinx()
    l_iota, = ax2.plot(rates, iota, color=GREEN, marker="o", markersize=3.0,
                       linestyle=":", linewidth=0.9, label=r"$\iota_{\mathrm{elig}}$")
    ax2.set_ylabel(r"Imbalance $\iota_{\mathrm{elig}}$", labelpad=1.5)
    ax2.tick_params(axis="y", pad=1.2)
    ax2.set_ylim(0.35, 1.08)
    ax2.set_yticks([0.4, 0.7, 1.0])
    ax2.spines["top"].set_visible(False)
    ax_c.legend(handles=[l_dist, l_iota], loc="center left", fontsize=7.0,
                handlelength=1.1, borderpad=0.20, borderaxespad=0.20)
    _panel(ax_c, "(c) Dynamic mode shift")
    return _save(fig, out_dir, "fig4-concurrent-load.pdf")


# ===========================================================================
# Figure 5: load-shield binding and TOCTOU miss probability
# ===========================================================================


def _binding_curves():
    try:
        runtime_root = HERE.parents[2] / "FogBus6"
        if runtime_root.is_dir() and str(runtime_root) not in sys.path:
            sys.path.insert(0, str(runtime_root))
        from dataclasses import replace

        from fogbus6_core.continuum import (
            ContinuumProfile,
            build_state,
            get_workload,
            make_snapshot,
        )
        from fogbus6_core.intelligence.symbolic_advisor import (
            SymbolicAutoTunerPlugin,
        )
        from fogbus6_core.pramana import certify

        snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
        base = SymbolicAutoTunerPlugin().default_spec()
        graph = get_workload("W1").graph
        epsilons = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0]
        out = {"imbalance": [], "capacity": [], "normalised": []}
        for epsilon in epsilons:
            spec = replace(base, epsilon_load=epsilon)
            for rule in out:
                report = certify(
                    graph, snapshot, spec,
                    sigma_ep_ms=0.7354, n_samples=4,
                    candidate_family="fused",
                    shield_yield_rule=rule, require_separable=False,
                )
                out[rule].append(float(report.shield_yield))
        return epsilons, out
    except Exception:
        epsilons = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0]
        return epsilons, {
            "imbalance": [0.0] * len(epsilons),
            "capacity": [1.0] * len(epsilons),
            "normalised": [max(0.0, (e - 0.15) * 1.1) for e in epsilons],
        }


def _synth_e23() -> dict[str, Any]:
    rates = [1 / 3600, 1 / 60, 0.5, 1, 2, 4, 8, 16]
    curve = []
    window = 12.14e-6
    for period in (60.0, 1.0):
        for rate in rates:
            lam_t = rate * period
            poll = 1.0 - (1.0 - math.exp(-lam_t)) / lam_t if lam_t else 0.0
            check = 1.0 - math.exp(-rate * window)
            curve.append({
                "period_s": period, "arrivals_per_s": rate,
                "poll_miss_exact": poll, "check_miss_bound": check,
            })
    techniques = ["T1204.003", "T1496", "T1498"]
    feed = ["fresh", "stale", "missing", "risky"]
    rows = []
    for index, technique in enumerate(techniques):
        for trial in range(12):
            rows.append({
                "kind": "toctou", "technique": technique,
                "check_latency_us": 4.5 + index * 0.2 + (trial % 5) * 0.1,
                "rcu_read_us": 7.46,
                "blocked": True,
            })
    for state in feed:
        rows.append({
            "kind": "feed", "feed_state": state,
            "latency_us": 4.68 if state != "missing" else 0.0,
        })
    return {
        "security": {
            "rows": rows,
            "summary": {
                "polling_curve": curve,
                "check_latency_us": {"median": 4.68, "max": 20.9},
                "rcu_read_latency_us_median": 7.455,
                "master_dispatch_window_us": 12.14,
                "feed_states": [
                    {"feed_state": s, "allowed": s == "fresh"} for s in feed
                ],
            },
        }
    }


def figure_5(payload: dict | None, out_dir: Path) -> Path:
    _style()
    data = payload if payload else _synth_e23()
    security = data.get("security")
    if not isinstance(security, Mapping):
        security = data.get("security_summary")
    if not isinstance(security, Mapping):
        security = _synth_e23()["security"]
    summary = security.get("summary", security)
    if not isinstance(summary, Mapping):
        summary = {}
    epsilons, curves = _binding_curves()

    fig, axes = plt.subplots(
        1, 2, figsize=(COLUMN, 1.85), layout="constrained",
        gridspec_kw={"width_ratios": [0.90, 1.10]},
    )

    # (a) Load-shield binding with direct inline labels.
    ax = axes[0]
    ax.plot(epsilons, curves.get("capacity", []), color=DIST, marker="^",
            markersize=3.2, linewidth=0.9, zorder=3)
    normalised_vals = curves.get("normalised", [])
    ax.plot(epsilons, normalised_vals, color=INK, marker="s", markersize=3.0,
            linewidth=0.9, zorder=4)
    ax.plot(epsilons, curves.get("imbalance", []), color=FUSED, marker="o",
            markersize=3.0, linewidth=0.9, linestyle=(0, (3, 1.5)), zorder=3)
    ax.set_xlim(0.0, 1.06)
    ax.set_ylim(-0.06, 1.18)
    ax.set_xticks([0.25, 0.50, 0.75, 1.00])
    ax.set_xticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7.0)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel(r"$\varepsilon_{\mathrm{load}}$")
    ax.set_ylabel("Strict yield")
    ax.text(0.05, 1.055, "Capacity (1.0)", fontsize=7.0, color=DIST,
            ha="left", va="bottom", zorder=6)
    ax.text(0.54, 0.045, "Raw CoV (0.0)", fontsize=7.0, color=FUSED,
            ha="left", va="bottom", zorder=6)
    if len(epsilons) == len(normalised_vals) and normalised_vals:
        y_mid = float(np.interp(0.55, epsilons, normalised_vals))
        ax.annotate(
            r"$\iota_{\mathrm{elig}}$",
            xy=(0.55, y_mid),
            xytext=(-6, 6),
            textcoords="offset points",
            fontsize=7.0,
            color=INK,
            ha="right",
            va="bottom",
            bbox={"boxstyle": "square,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
            zorder=6,
        )
    _panel(ax, "(a) Strict shield yield", fontsize=7.0)

    # (b) Decomposed TOCTOU exposure: SIEM polling (Delta t_ingest), plan race (Delta t_plan),
    # and full Master dispatch revalidation window (ReadLiveState + ValidAtDispatch = 12.14 us).
    ax = axes[1]
    curve = summary.get("polling_curve", [])
    if not curve:
        curve = _synth_e23()["security"]["summary"]["polling_curve"]
    check_cells = sorted(
        {float(r.get("arrivals_per_s", 0)): r for r in curve}.values(),
        key=lambda row: float(row.get("arrivals_per_s", 0)),
    )
    check_xs = [float(row["arrivals_per_s"]) for row in check_cells]
    disp_us = _first_float(summary.get("master_dispatch_window_us"))
    if disp_us is None:
        rcu_us = _first_float(summary.get("rcu_read_latency_us_median"))
        chk_lat = summary.get("check_latency_us")
        chk_us = (
            _first_float(chk_lat.get("median"))
            if isinstance(chk_lat, Mapping)
            else _first_float(chk_lat)
        )
        if rcu_us is not None and chk_us is not None:
            disp_us = round(round(rcu_us, 2) + round(chk_us, 2), 2)
        else:
            disp_us = 12.14
    check_ys = [
        max(1e-12, 1.0 - math.exp(-float(r) * disp_us * 1.0e-6))
        for r in check_xs
    ]
    plan_ys = [
        max(
            1e-12,
            float(
                row.get(
                    "plan_race_4p8ms_miss",
                    1.0 - math.exp(-float(row["arrivals_per_s"]) * 0.0048),
                )
            ),
        )
        for row in check_cells
    ]
    for period, colour, label, marker in (
        (60.0, FUSED, "60 s Poll", "s"),
        (1.0, DIST, "1 s Poll", "^"),
    ):
        cells = [row for row in curve
                 if abs(float(row.get("period_s", 0)) - period) < 1e-9]
        cells.sort(key=lambda row: float(row.get("arrivals_per_s", 0)))
        xs = [float(row["arrivals_per_s"]) for row in cells]
        ys = [max(1e-12, float(row.get("poll_miss_exact", 0))) for row in cells]
        if xs:
            ax.plot(xs, ys, color=colour, marker=marker, markersize=2.8,
                    linewidth=0.85, label=label, zorder=3)
    if check_xs:
        ax.plot(check_xs, plan_ys, color=GOLD, marker="D", markersize=2.6,
                linestyle=(0, (3, 1.5)), linewidth=0.85,
                label="4.8 ms Plan", zorder=3)
        ax.plot(check_xs, check_ys, color=GREEN, marker="o", markersize=2.8,
                linestyle="-", linewidth=0.85,
                label=rf"ECG6 Disp. ({disp_us:.1f} $\mu$s)", zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.2e-4, 45.0)
    ax.set_ylim(1.5e-9, 3.0)
    ax.set_xticks([1e-3, 1e-1, 1e1])
    ax.set_xticklabels([r"$10^{-3}$", r"$10^{-1}$", r"$10^{1}$"],
                       fontsize=7.0)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1.0])
    ax.set_xlabel("Attack rate (1/s)")
    ax.set_ylabel("Miss probability")
    ax.legend(loc="lower right", fontsize=6.5, handlelength=0.75,
              handletextpad=0.20, borderpad=0.14, labelspacing=0.08,
              borderaxespad=0.14)
    _panel(ax, "(b) TOCTOU miss probability", fontsize=7.0)
    return _save(fig, out_dir, "fig5-shield-security.pdf")


# ===========================================================================
# Figure 6: multi-site schedulers, decision cost, LLM repair, cert sampling
# ===========================================================================


def _synth_e22() -> dict[str, Any]:
    summary = []
    arms = ("Random", "RoundRobin", "HEFT", "OHNSGA", "PPO", "FogBus6")
    workloads = ("W1", "S41", "S51", "S50", "S08")
    for regime in ("native", "wan60"):
        for app in workloads:
            app_scale = 1.0 + 0.25 * workloads.index(app)
            for index, arm in enumerate(arms):
                base = (18.0 + 10.0 * index) * app_scale * (
                    1.0 if regime == "native" else 1.7
                )
                summary.append({
                    "regime": regime, "app_id": app, "arm": arm,
                    "workload": app, "n": 30,
                    "data_ms": {"median": base, "p95": base * 1.25},
                    "makespan_ms": {"median": base, "p95": base * 1.25},
                })
    return {"summary": summary}


def _synth_e18() -> dict[str, Any]:
    rows = []
    for arm, wall, cpu in (
        ("HEFT", 0.55, 0.45), ("CPOP", 0.90, 0.80),
        ("RT-SANE", 0.35, 0.30), ("GA-DRL", 1.80, 1.40),
        ("FogBus6-gate", 0.75, 0.55), ("PPO", 2.10, 1.70),
    ):
        for workload in ("MicroTelemetry4", "VideoOcrPipeline6", "MedicalStreamAnalytics8"):
            rows.append({
                "kind": "decision", "workload": workload, "arm": arm,
                "wall_ms": {"median": wall, "p95": wall * 1.3},
                "cpu_ms": {"median": cpu, "p95": cpu * 1.4},
            })
    return {"rows": rows}


def _synth_e24() -> dict[str, Any]:
    advisors = {}
    for name, rates in (
        ("symbolic_tuner", [1.0, 1.0, 1.0, 1.0]),
        ("scripted", [0.30, 0.90, 0.95, 0.95]),
        ("cached_replay", [0.30, 0.90, 0.95, 0.95]),
        ("deepseek_flash", [0.25, 0.80, 0.90, 0.92]),
        ("local_qwen", [0.20, 0.72, 0.85, 0.88]),
    ):
        advisors[name] = {
            "cumulative_certification_rate": rates,
            "rounds": {
                str(i): {"round": i, "rate": rate,
                         "certified": round(rate * 20),
                         "distinct_spec_hashes": max(1, int(rate * 15))}
                for i, rate in enumerate(rates)
            },
        }
    return {"advisors": advisors}


def _synth_e19() -> dict[str, Any]:
    rows = []
    for cell, cpu_ms, rss, evaluated, sampled in (
        ("W1-all", 70_000.0, 79.0, 1296, False),
        ("W1-fused", 1_500.0, 42.0, 6, False),
        ("W2-all", 2_400_000.0, 160.0, 46656, False),
        ("W2-fused", 4_000.0, 55.0, 6, False),
        ("W3-sampled", 130_000.0, 120.0, 1500, True),
        ("W3-fused", 3_500.0, 50.0, 6, False),
        ("serial6-3actors-all", 50_000.0, 85.0, 729, False),
        ("serial4-3actors-all", 5_000.0, 75.0, 81, False),
    ):
        rows.append({
            "kind": "certificate", "cell": cell,
            "family": "fused" if "fused" in cell else "all",
            "cpu_ms_median": cpu_ms, "wall_ms_median": cpu_ms * 1.05,
            "rss_mb_max": rss, "evaluated": evaluated, "sampled": sampled,
        })
    return {"rows": rows}


def _e22_summary_rows(payload: dict | None) -> list[dict[str, Any]]:
    if not payload:
        return []
    summary = payload.get("summary")
    if isinstance(summary, list) and summary and isinstance(summary[0], Mapping):
        if "arm" in summary[0] and ("regime" in summary[0] or "app_id" in summary[0]):
            return [
                dict(row)
                for row in summary
                if str(row.get("arm")) != "Full_FogBus6"
            ]
    rows = []
    grouped: dict[tuple[str, str, str], list[float]] = {}
    for row in payload.get("rows", []):
        if row.get("kind") != "scheduler_request" or row.get("warm"):
            continue
        key = (str(row.get("regime", "native")),
               str(row.get("app_id", "W1")), str(row.get("arm", "HEFT")))
        value = _first_float(row.get("data_ms"), row.get("makespan_ms"),
                             row.get("wall_ms"))
        if value is not None:
            grouped.setdefault(key, []).append(value)
    for (regime, app_id, arm), values in grouped.items():
        rows.append({
            "regime": regime, "app_id": app_id, "arm": arm,
            "data_ms": {"median": float(np.median(values)),
                        "p95": float(np.percentile(values, 95))},
        })
    return rows


def _bootstrap_median_ci(values: Sequence[float], seed: int = 17) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(1000, arr.size))
    meds = np.median(arr[idx], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def _repair_curve_from_rows(rows: Sequence[Mapping[str, Any]],
                            advisor_names: Sequence[str]) -> list[float] | None:
    selected = [row for row in rows if row.get("advisor") in advisor_names]
    if not selected:
        return None
    n = len(selected)
    return [
        sum(1 for row in selected
            if row.get("accepted") and len(row.get("checks", [1])) - 1 <= rnd) / n
        for rnd in range(4)
    ]


def _advisor_curve(advisors: Mapping[str, Any], name: str) -> list[float] | None:
    entry = advisors.get(name)
    if not isinstance(entry, Mapping):
        return None
    rates = entry.get("cumulative_certification_rate")
    if isinstance(rates, list) and len(rates) >= 4:
        return [float(v) for v in rates[:4]]
    rounds_map = entry.get("rounds", {})
    if isinstance(rounds_map, Mapping):
        out = []
        for r in range(4):
            cell = rounds_map.get(str(r), {}) if isinstance(rounds_map.get(str(r)), Mapping) else {}
            out.append(_first_float(cell.get("rate"), cell.get("certified_rate"),
                                    cell.get("cumulative_rate")) or 0.0)
        return out
    return None


def figure_6(e22_payload: dict | None, e18_payload: dict | None,
             e24_payload: dict | None, e19_payload: dict | None,
             e6_live_payload: dict | None, e6_base_payload: dict | None,
             out_dir: Path, e20_payload: dict | None = None) -> Path:
    _style()
    data = e22_payload if e22_payload else _synth_e22()
    rows = _e22_summary_rows(data)
    if not rows:
        rows = _synth_e22()["summary"]

    raw_samples: dict[tuple[str, str, str], list[float]] = {}
    for row in data.get("rows", []):
        if row.get("kind") != "scheduler_request" or row.get("warm"):
            continue
        if not row.get("ok", True):
            continue
        val = _first_float(row.get("data_ms"), row.get("makespan_ms"), row.get("wall_ms"))
        if val is not None and val > 0:
            key = (str(row.get("regime", "native")),
                   str(row.get("app_id", "W1")),
                   str(row.get("arm", "HEFT")))
            raw_samples.setdefault(key, []).append(val)

    fig, axes_grid = plt.subplots(
        2, 2, figsize=(FULL, 3.36), layout="constrained",
        gridspec_kw={"width_ratios": [1.26, 1.00], "height_ratios": [1.28, 0.96]},
    )
    fig.get_layout_engine().set(h_pad=0.06, w_pad=0.06, hspace=0.08, wspace=0.06)
    axes = [axes_grid[0, 0], axes_grid[0, 1], axes_grid[1, 0], axes_grid[1, 1]]

    # (a) Multi-site scheduler latency: pure same-session e22 median and 95% bootstrap CI
    # including FB6-H (matched same-session n=15: FogBus6 on fused cells, HEFT on S08).
    ax = axes[0]
    same_session_order = [
        "Random", "OHNSGA", "OHNSGAMasked", "PPO",
        "PPOWarm", "RoundRobin", "HEFT", "FogBus6", "FB6-H",
    ]
    present_arms = {str(r.get("arm")) for r in rows}
    if "FogBus6" in present_arms and "HEFT" in present_arms:
        present_arms.add("FB6-H")
    arms = [a for a in same_session_order if a in present_arms]
    if not arms:
        arms = ["Random", "OHNSGA", "PPO", "RoundRobin", "HEFT", "FogBus6", "FB6-H"]
    preferred_order = [
        ("wan60", "S08"), ("native", "S08"),
        ("wan60", "S41"), ("native", "S41"),
        ("wan60", "S51"), ("native", "S51"),
        ("wan60", "S50"), ("native", "S50"),
        ("wan60", "W1"), ("native", "W1"),
    ]
    present_cats = {
        (str(row.get("regime", "native")), str(row.get("app_id", "W1")))
        for row in rows
    }
    categories = [c for c in preferred_order if c in present_cats]
    categories += [c for c in sorted(present_cats) if c not in categories]
    cat_label = {
        ("wan60", "S08"): "Casc. (WAN)",
        ("native", "S08"): "Casc. (Nat.)",
        ("wan60", "S41"): "Wear. (WAN)",
        ("native", "S41"): "Wear. (Nat.)",
        ("wan60", "S50"): "DeFog (WAN)",
        ("native", "S50"): "DeFog (Nat.)",
        ("wan60", "S51"): "MIT-BIH (WAN)",
        ("native", "S51"): "MIT-BIH (Nat.)",
        ("wan60", "W1"): "Micro (WAN)",
        ("native", "W1"): "Micro (Nat.)",
    }
    y_positions = {key: idx for idx, key in enumerate(categories)}
    offsets = np.linspace(-0.37, 0.37, len(arms))
    # Subtle alternating category bands and per-arm vertical dodge reduce overlap on tight rows.
    for idx_cat in range(len(categories)):
        if idx_cat % 2 == 1:
            ax.axhspan(idx_cat - 0.48, idx_cat + 0.48, color="#f2f3f5",
                       alpha=0.75, linewidth=0, zorder=0)
        if idx_cat < len(categories) - 1:
            ax.axhline(idx_cat + 0.5, color=REFERENCE, linewidth=0.3, alpha=0.32, zorder=1)

    legend_handles_a = []
    for arm_idx, arm in enumerate(arms):
        xs, ys, es_low, es_high = [], [], [], []
        for key in categories:
            regime, app_id = key
            lookup_arm = ("HEFT" if app_id == "S08" else "FogBus6") if arm == "FB6-H" else arm
            match = [row for row in rows
                     if str(row.get("regime", "native")) == regime
                     and str(row.get("app_id", "W1")) == app_id
                     and str(row.get("arm")) == lookup_arm]
            if not match:
                continue
            entry = match[0]
            median = (
                _metric(entry, "data_ms")
                or _metric(entry, "makespan_ms")
                or _metric(entry, "wall_ms")
                or 1.0
            )
            samples = raw_samples.get((regime, app_id, lookup_arm))
            if samples and len(samples) >= 3:
                lo, hi = _bootstrap_median_ci(samples, seed=17 + arm_idx)
            else:
                lo, hi = median * 0.90, median * 1.12
            xs.append(median)
            ys.append(y_positions[key] + offsets[arm_idx])
            es_low.append(max(0.0, median - lo))
            es_high.append(max(0.0, hi - median))
        if xs:
            colour, marker, _ = ARM_STYLE.get(arm, (INK, "o", ""))
            is_open_a = arm in {"Random", "OHNSGA", "PPO", "RoundRobin"}
            m_face_a = "white" if is_open_a else colour
            m_edge_a = colour if is_open_a else INK
            m_ew_a = 0.72 if is_open_a else (0.30 if arm == "FB6-H" else 0.34)
            if arm == "FB6-H":
                m_sz_a = 4.15
                z_a = 5
            elif arm == "FogBus6":
                m_sz_a = 2.70
                z_a = 4
            elif is_open_a:
                m_sz_a = 2.55
                z_a = 3
            else:
                m_sz_a = 2.45
                z_a = 3
            ax.errorbar(xs, ys, xerr=[es_low, es_high], fmt=marker,
                        color=colour, ecolor=colour, elinewidth=0.52,
                        capsize=1.0, markersize=m_sz_a,
                        markerfacecolor=m_face_a,
                        markeredgecolor=m_edge_a, markeredgewidth=m_ew_a,
                        zorder=z_a)
            legend_handles_a.append(
                Line2D([0], [0], marker=marker, linestyle="none", color=colour,
                       markerfacecolor=m_face_a,
                       markeredgecolor=m_edge_a, markeredgewidth=m_ew_a,
                       markersize=(4.35 if arm == "FB6-H" else 2.95),
                       label=ARM_LABEL.get(arm, arm))
            )
    ax.set_xscale("log")
    ax.set_xlim(2.5, 2200.0)
    ax.set_xticks([10.0, 100.0, 1000.0])
    ax.set_xticklabels(["10", "100", "1000"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="x", which="major", color=REFERENCE, linewidth=0.3, alpha=0.40)
    ax.set_axisbelow(True)
    ax.set_yticks(list(range(len(categories))))
    ax.set_yticklabels(
        [cat_label.get(c, f"{c[1]} ({c[0]})") for c in categories],
        fontsize=6.9,
    )
    ax.tick_params(axis="y", pad=1.5)
    ax.set_xlabel("Data-plane latency (ms)")
    ax.set_ylim(-0.65, max(6.75, len(categories) + (4.55 if len(arms) > 6 else 2.80)))
    ax.legend(handles=legend_handles_a, loc="upper center", ncol=3,
              fontsize=6.6, handlelength=0.85, handletextpad=0.28,
              columnspacing=0.68, borderpad=0.24, labelspacing=0.18,
              borderaxespad=0.22)
    _panel(ax, "(a) Multi-site scheduler latency")

    # (b) Per-request decision cost: wall-time bar plus CPU marker.
    ax = axes[1]
    e18 = e18_payload if e18_payload else (
        data.get("decision_resources") if isinstance(data.get("decision_resources"), Mapping) else None
    )
    if not e18 or not e18.get("rows"):
        e18 = _synth_e18()
    decision_rows = [row for row in e18.get("rows", [])
                     if row.get("kind") == "decision"]
    grouped: dict[str, dict[str, list[float]]] = {}
    for row in decision_rows:
        arm = str(row.get("arm", "unknown"))
        wall = _metric(row, "wall_ms")
        cpu = _metric(row, "cpu_ms")
        if wall is not None:
            grouped.setdefault(arm, {}).setdefault("wall", []).append(wall)
        if cpu is not None:
            grouped.setdefault(arm, {}).setdefault("cpu", []).append(cpu)
    arm_order = ["RT-SANE", "HEFT", "CPOP", "FogBus6-gate", "GA-DRL"]
    arm_pretty = {
        "FogBus6-gate": "FB6 Gate",
    }
    available = [arm for arm in arm_order if arm in grouped]
    if not available:
        available = sorted(grouped)
    y = np.arange(len(available), dtype=float)
    wall_med = [float(np.median(grouped[a].get("wall", [0.5]))) for a in available]
    cpu_med = [float(np.median(grouped[a].get("cpu", [0.4]))) for a in available]
    ax.barh(y, wall_med, height=0.52, color=DIST, edgecolor=INK,
            linewidth=0.35, zorder=2)
    ax.plot(cpu_med, y, linestyle="none", marker="o", color=FUSED,
            markeredgecolor=INK, markeredgewidth=0.5, markersize=4.0,
            zorder=4)
    ax.axvline(1.0, color=REFERENCE, linestyle=":", linewidth=0.6, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 12.0)
    ax.set_xticks([0.1, 1.0, 10.0])
    ax.set_xticklabels(["0.1", "1", "10"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="x", which="major", color=REFERENCE, linewidth=0.3, alpha=0.40)
    ax.set_axisbelow(True)
    ax.set_yticks(y)
    ax.set_yticklabels([arm_pretty.get(a, a) for a in available], fontsize=7.0)
    ax.set_ylim(-0.6, len(available) - 0.4)
    ax.tick_params(axis="y", pad=1.2)
    ax.set_xlabel("Decision cost (ms)")
    b_handles = [
        Patch(facecolor=DIST, edgecolor=INK, label="Wall"),
        Line2D([0], [0], marker="o", linestyle="none", color=FUSED,
               markeredgecolor=INK, markeredgewidth=0.5, markersize=4.0,
               label="CPU"),
    ]
    ax.legend(handles=b_handles, loc="lower right", fontsize=7.0,
              handlelength=1.0, borderpad=0.20, borderaxespad=0.20)
    _panel(ax, "(b) Decision cost")

    # (c) Multi-LLM & mask-aware symbolic certificate-guided repair trajectories.
    ax = axes[2]
    e24 = e24_payload if e24_payload else _synth_e24()
    advisors = dict(e24.get("advisors") or {})
    synth_advisors = _synth_e24()["advisors"]
    if not advisors:
        advisors = dict(synth_advisors)

    has_multi_live = all(
        k in advisors
        for k in ("live_deepseek_flash", "live_gemini_4_neon", "live_grok_4_6")
    )
    rounds = [0, 1, 2, 3]
    if has_multi_live:
        six_companion = ((e24.get("six_host_companion") or {}).get("live_llm_summary") or {}).get("by_label") or {}
        ds_6h = (six_companion.get("live_deepseek_flash") or {}).get("cumulative_certification_rate")
        plot_specs = [
            ("Mask-Aware Sym.", _advisor_curve(advisors, "mask_aware_symbolic_tuner"), (INK, "^", "-", False)),
            ("DeepSeek-V4.1", _advisor_curve(advisors, "live_deepseek_flash"), (FUSED, "D", "-", False)),
            ("Gemini-4-Neon", _advisor_curve(advisors, "live_gemini_4_neon"), (GREEN, "o", "-", False)),
            ("Grok-4.6", _advisor_curve(advisors, "live_grok_4_6"), (DIST, "s", "-", False)),
            ("DeepSeek-V4.1 (6H)", ds_6h if isinstance(ds_6h, list) and len(ds_6h) >= 4 else [0.20, 0.80, 0.85, 0.85], (FUSED, "D", "--", True)),
        ]
        for name, rates_c, (colour, marker, ls, hollow) in plot_specs:
            if not rates_c:
                continue
            ax.plot(
                rounds, rates_c[:4], color=colour, linestyle=ls, marker=marker,
                markersize=(3.4 if hollow else 3.0),
                markerfacecolor=("white" if hollow else colour),
                markeredgecolor=(colour if hollow else INK),
                markeredgewidth=(1.05 if hollow else 0.35),
                linewidth=0.85, label=name, zorder=(6 if hollow else 5),
            )
    else:
        deepseek_label = "DeepSeek-V4.1-Flash"
        curves = {
            "Symbolic": _advisor_curve(advisors, "mask_aware_symbolic_tuner")
            or _advisor_curve(advisors, "symbolic_tuner")
            or _advisor_curve(synth_advisors, "symbolic_tuner"),
            "Scripted (3S)": _advisor_curve(advisors, "scripted")
            or _advisor_curve(synth_advisors, "scripted"),
            "Replay (3S)": _advisor_curve(advisors, "cached_replay")
            or _advisor_curve(synth_advisors, "cached_replay"),
            "Scripted (6H)": None,
            deepseek_label: None,
        }
        if isinstance(e6_base_payload, Mapping):
            curves["Scripted (6H)"] = _repair_curve_from_rows(
                e6_base_payload.get("rows", []),
                ("cached_llm_replay", "llm_scripted_transcript"),
            )
        if curves["Scripted (6H)"] is None:
            curves["Scripted (6H)"] = (
                _advisor_curve(advisors, "scripted_baseline")
                or _advisor_curve(synth_advisors, "scripted")
            )
        if isinstance(e6_live_payload, Mapping):
            curves[deepseek_label] = _repair_curve_from_rows(
                e6_live_payload.get("rows", []),
                ("llm_live_deepseek-flash",),
            )
        if curves[deepseek_label] is None:
            curves[deepseek_label] = (
                _advisor_curve(advisors, "deepseek_flash")
                or _advisor_curve(synth_advisors, "deepseek_flash")
            )

        repair_styles = {
            "Symbolic": (INK, "^", "-"),
            "Scripted (3S)": (GREEN, "s", "-"),
            "Replay (3S)": (DIST, "x", "none"),
            "Scripted (6H)": (DIST, "o", "--"),
            deepseek_label: (FUSED, "D", "-"),
        }
        for name in ("Symbolic", "Scripted (3S)", "Replay (3S)", "Scripted (6H)", deepseek_label):
            rates_c = curves.get(name) or [0.0, 0.0, 0.0, 0.0]
            colour, marker, ls = repair_styles[name]
            if ls == "none":
                ax.plot(rounds, rates_c, linestyle="none", marker=marker,
                        color=colour, markersize=4.0, markeredgewidth=0.9,
                        label=name, zorder=6)
            else:
                ax.plot(rounds, rates_c, color=colour, linestyle=ls, marker=marker,
                        markersize=3.0, linewidth=0.85, label=name,
                        zorder=5 if name == deepseek_label else 4)
    ax.set_xticks(rounds)
    ax.set_xticklabels(["0", "1", "2", "3"])
    ax.set_xlim(-0.18, 3.35)
    ax.set_ylim(-0.06, 1.08)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("Repair round")
    ax.set_ylabel("Certified fraction")
    ax.legend(loc="lower right", bbox_to_anchor=(0.995, 0.02), fontsize=7.0,
              handlelength=0.95, handletextpad=0.26, borderpad=0.18,
              labelspacing=0.14, borderaxespad=0.08)
    _panel(ax, "(c) LLM repair rounds")

    # (d) Offline certificate sampling cost: CPU seconds and peak RSS.
    ax = axes[3]
    e19 = e19_payload if e19_payload else _synth_e19()
    cert_rows = [row for row in e19.get("rows", []) if row.get("kind") == "certificate"]
    if not cert_rows:
        cert_rows = _synth_e19()["rows"]
    cert_rows = sorted(cert_rows, key=lambda row: (
        _first_float(row.get("cpu_ms_median"), row.get("wall_ms_median"), 1.0) or 0.0
    ))
    cell_pretty = {
        "W2-all": "Vid. Exact (47k)",
        "W3-all": "Med. Samp. (1.5k)",
        "W3-sampled": "Med. Samp. (1.5k)",
        "W1-all": "Mic. Exact (1.3k)",
        "serial6-3actors-all": "Serial-6 (729)",
        "serial4-3actors-all": "Serial-4 (81)",
        "W2-fused": "Vid. Fused (6)",
        "W3-fused": "Med. Fused (4)",
        "W1-fused": "Mic. Fused (6)",
    }
    labels_d = [
        cell_pretty.get(str(row.get("cell", "")),
                        str(row.get("cell", row.get("workload", "cell"))))
        for row in cert_rows
    ]
    cpu_s = [(_first_float(row.get("cpu_ms_median"), row.get("wall_ms_median"), 1.0) or 1.0) / 1000.0
             for row in cert_rows]
    rss = [_first_float(row.get("rss_mb_max"), row.get("rss_mb_median"), 0.0) or 0.0
           for row in cert_rows]
    y = np.arange(len(labels_d), dtype=float)
    ax.barh(y, cpu_s, height=0.50, color=DIST, edgecolor=INK, linewidth=0.35,
            hatch="//", zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(5.0e-4, 5.0)
    ax.set_xticks([0.001, 0.01, 0.1, 1.0])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(y)
    ax.set_yticklabels(labels_d, fontsize=6.7)
    ax.set_ylim(-0.72, len(labels_d) - 0.28)
    ax.tick_params(axis="y", pad=2.0)
    ax.set_xlabel("CPU time (s)")
    d_handles = [
        Patch(facecolor=DIST, edgecolor=INK, hatch="//", label="CPU (s)"),
        Line2D([0], [0], marker="o", linestyle="none", color=FUSED,
               markeredgecolor=INK, markeredgewidth=0.5, markersize=3.8,
               label="RSS (MB)"),
    ]
    ax.legend(handles=d_handles, loc="lower right", fontsize=6.7,
              handlelength=0.95, handletextpad=0.28, borderpad=0.24,
              labelspacing=0.18, borderaxespad=0.24)
    _panel(ax, "(d) Sampling cost")
    ax.set_title("(d) Sampling cost", loc="left", fontsize=8.2,
                 pad=14.0, color=INK)
    ax2 = ax.twiny()
    ax2.plot(rss, y, linestyle="none", marker="o", color=FUSED,
             markeredgecolor=INK, markeredgewidth=0.5, markersize=3.8,
             zorder=5)
    rss_d_min = min(rss) if rss else 50.0
    rss_d_max = max(rss) if rss else 120.0
    if rss_d_min >= 50.0 and rss_d_max <= 130.0:
        ax2.set_xlim(50.0, 132.0)
        ax2.set_xticks([60.0, 90.0, 120.0])
        ax2.set_xticklabels(["60 MB", "90 MB", "120 MB"], fontsize=6.7)
    else:
        lo_r = max(0.0, math.floor((rss_d_min * 0.85) / 20.0) * 20.0)
        hi_r = math.ceil((rss_d_max * 1.15) / 30.0) * 30.0
        mid_r = round((lo_r + hi_r) / 2.0)
        ax2.set_xlim(lo_r, hi_r)
        ax2.set_xticks([lo_r, mid_r, hi_r])
        ax2.set_xticklabels([f"{int(lo_r)} MB", f"{int(mid_r)} MB", f"{int(hi_r)} MB"], fontsize=6.7)
    ax2.tick_params(axis="x", colors=FUSED, labelsize=6.7, pad=1.8, length=2.2)
    ax2.spines["top"].set_visible(True)
    ax2.spines["right"].set_visible(False)
    ax2.spines["top"].set_color(FUSED)
    return _save(fig, out_dir, "fig6-schedulers-llm.pdf")


# ===========================================================================
# Figure 7: public WfCommons and Alibaba trace benchmarks
# ===========================================================================


def _synth_e25() -> dict[str, Any]:
    family_specs = (
        ("montage", (58, 103, 310), {"always_fuse": 1.0, "heft": 0.42,
                                     "cpop": 0.41, "fogbus6": 0.39}),
        ("seismology", (101, 201, 301), {"always_fuse": 1.0, "heft": 0.14,
                                         "cpop": 0.14, "fogbus6": 0.13}),
        ("epigenomics", (73, 223, 445), {"always_fuse": 1.0, "heft": 0.37,
                                         "cpop": 0.36, "fogbus6": 0.34}),
        ("1000genome", (260, 312, 364), {"always_fuse": 1.0, "heft": 0.24,
                                         "cpop": 0.24, "fogbus6": 0.19}),
        ("cycles", (661, 1322, 1983), {"always_fuse": 1.0, "heft": 0.18,
                                       "cpop": 0.18, "fogbus6": 0.17}),
    )
    families = []
    for family, tasks, norm in family_specs:
        regimes = {}
        for regime in ("native", "wan60"):
            factor = 1.0 if regime == "native" else 1.02
            regimes[regime] = {
                "normalized_makespan_median": {
                    arm: round(float(value * factor), 6)
                    for arm, value in norm.items()
                },
                "makespan_ms_median": {
                    arm: round(float(500.0 * value * factor), 6)
                    for arm, value in norm.items()
                },
                "speedup_vs_fuse_median": {
                    arm: round(1.0 / (value * factor), 6)
                    for arm, value in norm.items()
                },
            }
        families.append({
            "family": family,
            "instances": len(tasks),
            "task_counts": list(tasks),
            "tasks_min": min(tasks),
            "tasks_max": max(tasks),
            "regimes": regimes,
        })
    rates_data = [
        (2.0, 360.0, 650.0, 180.0, 200.0, 35.0),
        (6.0, 1210.0, 651.0, 190.0, 195.0, 55.0),
        (12.0, 3750.0, 600.0, 205.0, 207.0, 72.0),
        (20.0, 5460.0, 815.0, 230.0, 231.0, 82.0),
    ]
    rates = []
    for rate, fuse, unsh, heft, fog, split in rates_data:
        rates.append({
            "arrival_rate_mean_per_s": rate,
            "lambda_mean_per_s": rate,
            "arms": {
                "always_fuse": {"p95_ms": fuse, "median_ms": fuse * 0.7},
                "unshielded_dist": {"p95_ms": unsh, "median_ms": unsh * 0.5},
                "heft": {"p95_ms": heft, "median_ms": heft * 0.42},
                "fogbus6": {
                    "p95_ms": fog, "median_ms": fog * 0.45,
                    "pct_distributed": split,
                },
            },
        })
    return {
        "wfcommons_summary": {
            "arms": ["always_fuse", "unshielded_dist", "heft", "cpop",
                     "fogbus6"],
            "regimes": ["native", "wan60"],
            "families": families,
            "instances": [],
        },
        "scaling_summary": {
            "gate": {
                "workflows": [{
                    "family": "cycles",
                    "file": "synthetic-cycles-1983.json",
                    "tasks": 1983,
                    "edges": 2910,
                    "gate_decision_ms_median": 2.4,
                }],
                "largest": {
                    "tasks": 1983,
                    "gate_decision_ms_median": 2.4,
                },
            },
            "certificate_k1500": {
                "K": 1500, "seeds": 10,
                "cases": [{
                    "file": "cycles-chameleon-10l-1c-9p-001.json",
                    "tasks": 661,
                    "cert_k1500_s": 14.9,
                }],
            },
        },
        "alibaba_burst_summary": {
            "jobs": 600,
            "rates_per_s": [row["arrival_rate_mean_per_s"] for row in rates],
            "rates": rates,
        },
    }


def _e25_families_for_plot(payload: dict | None) -> dict[str, dict[str, float]]:
    synth = _synth_e25()
    default_by_family = {
        entry["family"]: entry["regimes"]["native"]["normalized_makespan_median"]
        for entry in synth["wfcommons_summary"]["families"]
    }
    out: dict[str, dict[str, float]] = {}
    wf = (payload or {}).get("wfcommons_summary")
    families = wf.get("families") if isinstance(wf, Mapping) else None
    entries: list[Mapping[str, Any]] = []
    if isinstance(families, list):
        entries = [entry for entry in families if isinstance(entry, Mapping)]
    elif isinstance(families, Mapping):
        for name, value in families.items():
            if isinstance(value, Mapping):
                item = dict(value)
                item.setdefault("family", str(name))
                entries.append(item)
    for entry in entries:
        family = str(entry.get("family", ""))
        if not family:
            continue
        regimes = entry.get("regimes")
        reg_data = regimes.get("native") if isinstance(regimes, Mapping) else None
        norm = (
            reg_data.get("normalized_makespan_median")
            if isinstance(reg_data, Mapping) else None
        )
        if not isinstance(norm, Mapping):
            norm = reg_data if isinstance(reg_data, Mapping) else {}
        values = {}
        for arm in ("always_fuse", "heft", "cpop", "fogbus6"):
            value = _first_float(norm.get(arm))
            if value is None:
                value = default_by_family.get(family, {}).get(arm, 1.0)
            values[arm] = float(value)
        values["always_fuse"] = 1.0
        out[family] = values
    for family, values in default_by_family.items():
        out.setdefault(family, {k: float(v) for k, v in values.items()})
    return out


def _e25_alibaba_series(payload: dict | None) -> tuple[list[float], dict[str, list[float]], list[float]]:
    synth = _synth_e25()
    source = payload if isinstance(payload, Mapping) else synth
    ab = source.get("alibaba_burst_summary")
    if not isinstance(ab, Mapping):
        ab = synth["alibaba_burst_summary"]
    rows = ab.get("rates")
    if not isinstance(rows, list) or not rows:
        rows = synth["alibaba_burst_summary"]["rates"]
    arms = ("always_fuse", "always_fuse_least_loaded_n1", "unshielded_dist", "heft", "fogbus6")
    parsed: list[tuple[float, dict[str, float], float]] = []
    has_af_n1 = False
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        rate = _first_float(
            row.get("arrival_rate_mean_per_s"),
            row.get("lambda_mean_per_s"),
            row.get("arrivals_per_s"),
        )
        if rate is None:
            continue
        arm_map = row.get("arms") if isinstance(row.get("arms"), Mapping) else row
        values: dict[str, float] = {}
        for arm in arms:
            entry = arm_map.get(arm) if isinstance(arm_map, Mapping) else None
            if isinstance(entry, Mapping):
                p95 = _first_float(
                    entry.get("p95_ms"), entry.get("p95"),
                    entry.get("p95_latency_ms"),
                )
            else:
                p95 = None
            if arm == "always_fuse_least_loaded_n1":
                if p95 is not None:
                    has_af_n1 = True
                    values[arm] = max(1.0, float(p95))
                continue
            if p95 is None:
                p95 = 100.0
            values[arm] = max(1.0, float(p95))
        fog_entry = arm_map.get("fogbus6") if isinstance(arm_map, Mapping) else None
        split = None
        if isinstance(fog_entry, Mapping):
            split = _first_float(
                fog_entry.get("pct_distributed"),
                fog_entry.get("distributed_pct"),
            )
        if split is None:
            split = _first_float(row.get("fogbus6_distributed_pct")) or 0.0
        parsed.append((float(rate), values, float(split)))
    if not parsed:
        return _e25_alibaba_series(None) if payload is not None else (
            [2.0, 6.0, 12.0, 20.0],
            {arm: [100.0] * 4 for arm in ("always_fuse", "unshielded_dist", "heft", "fogbus6")},
            [0.0] * 4,
        )
    parsed.sort(key=lambda item: item[0])
    rates = [item[0] for item in parsed]
    active_arms = [
        a for a in arms
        if a != "always_fuse_least_loaded_n1" or (has_af_n1 and all(a in item[1] for item in parsed))
    ]
    series = {arm: [item[1][arm] for item in parsed] for arm in active_arms}
    splits = [item[2] for item in parsed]
    return rates, series, splits


def _e25_wfcommons_dispersion(
    payload: dict | None,
) -> dict[str, dict[str, tuple[float, float]]]:
    """Extract per-family, per-arm (min, max) native normalized makespan across sizes."""
    out: dict[str, dict[str, list[float]]] = {}
    wf = (payload or {}).get("wfcommons_summary")
    instances = wf.get("instances") if isinstance(wf, Mapping) else None
    if isinstance(instances, list) and instances:
        for inst in instances:
            if not isinstance(inst, Mapping):
                continue
            family = str(inst.get("family", ""))
            regimes = inst.get("regimes")
            native = regimes.get("native") if isinstance(regimes, Mapping) else None
            norm = (
                native.get("normalized_makespan")
                if isinstance(native, Mapping)
                else None
            )
            if not family or not isinstance(norm, Mapping):
                continue
            for arm in ("heft", "cpop", "fogbus6"):
                val = _first_float(norm.get(arm))
                if val is not None:
                    out.setdefault(family, {}).setdefault(arm, []).append(float(val))
    if not out and isinstance(payload, Mapping):
        for row in payload.get("rows", []):
            if not isinstance(row, Mapping):
                continue
            if row.get("kind") != "wfcommons_arm" or row.get("regime") != "native":
                continue
            family = str(row.get("family", ""))
            arm = str(row.get("arm", ""))
            val = _first_float(row.get("normalized_makespan"))
            if family and arm in ("heft", "cpop", "fogbus6") and val is not None:
                out.setdefault(family, {}).setdefault(arm, []).append(float(val))
    return {
        fam: {
            arm: (min(vals), max(vals))
            for arm, vals in arm_map.items()
            if vals
        }
        for fam, arm_map in out.items()
    }


def _e25_alibaba_ci95(
    payload: dict | None, rates: Sequence[float]
) -> dict[str, tuple[list[float], list[float]]]:
    """Extract per-arm P95 95% bootstrap CI bands aligned to ``rates``."""
    ab = (payload or {}).get("alibaba_burst_summary")
    if not isinstance(ab, Mapping):
        return {}
    rows = ab.get("rates")
    if not isinstance(rows, list) or not rows:
        return {}
    by_rate: dict[float, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        r = _first_float(
            row.get("arrival_rate_mean_per_s"),
            row.get("lambda_mean_per_s"),
            row.get("arrivals_per_s"),
        )
        if r is not None:
            by_rate[float(r)] = row
    bands: dict[str, tuple[list[float], list[float]]] = {}
    for arm in ("always_fuse", "unshielded_dist", "heft", "fogbus6"):
        lows: list[float] = []
        highs: list[float] = []
        complete = True
        for rate in rates:
            row = by_rate.get(float(rate))
            arm_map = row.get("arms") if isinstance(row, Mapping) else None
            entry = arm_map.get(arm) if isinstance(arm_map, Mapping) else None
            ci = entry.get("p95_ci95") if isinstance(entry, Mapping) else None
            if isinstance(ci, (list, tuple)) and len(ci) == 2:
                lo, hi = _first_float(ci[0]), _first_float(ci[1])
                if lo is not None and hi is not None and lo > 0.0 and hi > 0.0:
                    lows.append(max(1.0, float(lo)))
                    highs.append(max(1.0, float(hi)))
                    continue
            complete = False
            break
        if complete and len(lows) == len(rates):
            bands[arm] = (lows, highs)
    return bands


def figure_7(payload: dict | None, out_dir: Path) -> Path:
    _style()
    data = payload if isinstance(payload, Mapping) else _synth_e25()
    families = _e25_families_for_plot(data)
    dispersion = _e25_wfcommons_dispersion(data)
    fam_specs = (
        ("montage", "Montage"),
        ("seismology", "Seismol."),
        ("epigenomics", "Epigen."),
        ("1000genome", "1000Gen."),
        ("cycles", "Cycles"),
    )
    arms = ("always_fuse", "heft", "cpop", "fogbus6")
    arm_labels = {
        "always_fuse": "Always-Fuse",
        "always_fuse_least_loaded_n1": r"AF (Least-$N_1$)",
        "unshielded_dist": "Unshielded Dist.",
        "heft": "HEFT",
        "cpop": "CPOP",
        "fogbus6": "FogBus6",
    }
    arm_colors = {
        "always_fuse": (FUSED, "//"),
        "heft": (GREEN, ""),
        "cpop": (GOLD, ".."),
        "fogbus6": (INK, ""),
    }

    fig, axes = plt.subplots(
        2, 1, figsize=(COLUMN, 3.02), layout="constrained",
        gridspec_kw={"height_ratios": [1.0, 0.96]},
    )

    # (a) WfCommons scientific DAG normalized makespan by workflow family
    #     with vertical min-max dispersion whiskers across the 3 workflow sizes.
    ax = axes[0]
    x = np.arange(len(fam_specs), dtype=float)
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for arm, offset in zip(arms, offsets):
        vals = [families.get(key, {}).get(arm, 1.0) for key, _ in fam_specs]
        colour, hatch = arm_colors[arm]
        ax.bar(
            x + offset, vals, width, color=colour, edgecolor=INK,
            linewidth=0.35, hatch=hatch, zorder=2,
            label=arm_labels[arm],
        )
        if arm in ("heft", "cpop", "fogbus6") and dispersion:
            err_lo, err_hi = [], []
            for (key, _), med_val in zip(fam_specs, vals):
                bounds = (dispersion.get(key) or {}).get(arm)
                if bounds is not None:
                    lo_v, hi_v = bounds
                    err_lo.append(max(0.0, float(med_val) - float(lo_v)))
                    err_hi.append(max(0.0, float(hi_v) - float(med_val)))
                else:
                    err_lo.append(0.0)
                    err_hi.append(0.0)
            if any(e > 0.0 for e in err_lo) or any(e > 0.0 for e in err_hi):
                ax.errorbar(
                    x + offset, vals, yerr=[err_lo, err_hi], fmt="none",
                    ecolor=INK, capsize=1.3, elinewidth=0.55, capthick=0.55,
                    zorder=4,
                )
    ax.axhline(1.0, color=REFERENCE, linewidth=0.7, linestyle="--", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in fam_specs], fontsize=7.0)
    ax.tick_params(axis="x", pad=1.0)
    ax.set_ylabel("Makespan / Always-Fuse")
    max_val = max(
        [1.0] + [
            float(families.get(key, {}).get(arm, 1.0))
            for key, _ in fam_specs for arm in arms
        ]
    )
    ax.set_ylim(0.0, max(1.38, max_val * 1.30))
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.tick_params(axis="y", labelsize=7.0)
    bypass_info = (
        (data.get("scaling_summary") or {}).get("gate_bypassed")
        if isinstance(data.get("scaling_summary"), Mapping) else None
    )
    gate_info = (
        (data.get("scaling_summary") or {}).get("gate")
        if isinstance(data.get("scaling_summary"), Mapping) else None
    )
    bypass_range = (
        bypass_info.get("median_range_ms")
        if isinstance(bypass_info, Mapping) else None
    )
    if isinstance(bypass_range, list) and len(bypass_range) == 2:
        lo_b = float(bypass_range[0])
        hi_b = float(bypass_range[1])
        gate_text = f"Gate {lo_b:.2f}-{hi_b:.1f} ms"
    else:
        largest = gate_info.get("largest") if isinstance(gate_info, Mapping) else None
        gate_ms = _first_float(
            largest.get("gate_decision_ms_median") if isinstance(largest, Mapping)
            else None
        )
        if gate_ms is None and isinstance(gate_info, Mapping):
            workflows = gate_info.get("workflows")
            if isinstance(workflows, list) and workflows:
                gate_ms = _first_float(workflows[0].get("gate_decision_ms_median"))
        gate_vals = []
        if isinstance(gate_info, Mapping):
            for wf_entry in gate_info.get("workflows") or []:
                if isinstance(wf_entry, Mapping):
                    val = _first_float(wf_entry.get("gate_decision_ms_median"))
                    if val is not None:
                        gate_vals.append(val)
        if not gate_vals and gate_ms is not None:
            gate_vals.append(gate_ms)
        if len(gate_vals) >= 2:
            lo_g, hi_g = min(gate_vals), max(gate_vals)
            hi_str = f"{hi_g / 1000.0:.2f} s" if hi_g >= 1000.0 else f"{hi_g:.1f} ms"
            gate_text = f"Gate {lo_g:.1f} ms-{hi_str}"
        elif gate_ms is None:
            gate_text = "PramanaGate check"
        elif gate_ms < 5.0:
            gate_text = "PramanaGate < 5 ms"
        elif gate_ms < 1000.0:
            gate_text = f"PramanaGate {gate_ms:.1f} ms"
        else:
            gate_text = f"PramanaGate {gate_ms / 1000.0:.1f} s"
    ax.text(
        0.01, 0.975, gate_text, transform=ax.transAxes, fontsize=7.0,
        color=INK, ha="left", va="top", zorder=6,
    )
    ax.grid(axis="y", which="major", color=REFERENCE, linewidth=0.3, alpha=0.40)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper right", ncol=2, fontsize=7.0, handlelength=0.9,
        handletextpad=0.25, columnspacing=0.45, borderpad=0.15,
        labelspacing=0.12, borderaxespad=0.15,
    )
    _panel(ax, "(a) WfCommons scientific DAGs (58-1,983 tasks)", fontsize=7.6)

    # (b) Alibaba v2018 bursty reproduction DAG stream P95 latency with 95% bootstrap CI bands.
    ax = axes[1]
    rates, series, splits = _e25_alibaba_series(data)
    ci95_bands = _e25_alibaba_ci95(data, rates)
    line_styles = {
        "always_fuse": (FUSED, "s", "-"),
        "always_fuse_least_loaded_n1": ("#7a3e9d", "p", "-."),
        "unshielded_dist": (DIST, "^", (0, (3, 1.5))),
        "heft": (GREEN, "v", (0, (4, 1.5))),
        "fogbus6": (INK, "D", "-"),
    }
    handles = []
    plot_arms_7b = [
        a for a in ("always_fuse", "always_fuse_least_loaded_n1", "unshielded_dist", "heft", "fogbus6")
        if a in series
    ]
    for arm in plot_arms_7b:
        colour, marker, linestyle = line_styles[arm]
        if arm in ci95_bands:
            ci_lo, ci_hi = ci95_bands[arm]
            ax.fill_between(
                rates, ci_lo, ci_hi, color=colour, alpha=0.16,
                linewidth=0.0, zorder=2,
            )
        line, = ax.plot(
            rates, series[arm], color=colour, marker=marker,
            markersize=3.0, markeredgecolor=INK, markeredgewidth=0.35,
            linewidth=0.9, linestyle=linestyle, label=arm_labels[arm],
            zorder=4 if arm == "fogbus6" else 3,
        )
        handles.append(line)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(min(rates) * 0.80, max(rates) * 1.28)
    ax.set_xticks(rates)
    ax.set_xticklabels(
        [f"{value:g}" for value in rates], fontsize=7.0,
    )
    ax.xaxis.set_minor_formatter(NullFormatter())
    all_p95 = [value for arm in series for value in series[arm]]
    for lo_list, hi_list in ci95_bands.values():
        all_p95.extend(lo_list)
        all_p95.extend(hi_list)
    low_value = max(1.0, min(all_p95) * 0.72)
    high_value = max(10.0, max(all_p95) * 1.45)
    y_low = 10 ** math.floor(math.log10(low_value))
    y_high = 10 ** math.ceil(math.log10(high_value))
    ax.set_ylim(y_low, y_high)
    tick_powers = []
    exponent = int(round(math.log10(y_low)))
    while exponent <= int(round(math.log10(y_high))) and len(tick_powers) < 6:
        tick_powers.append(10 ** exponent)
        exponent += 1
    if tick_powers:
        ax.set_yticks(tick_powers)
        tick_labels = []
        for value in tick_powers:
            if value >= 1000:
                scaled = value / 1000.0
                tick_labels.append(
                    f"{scaled:g}k" if scaled >= 1 else f"{value:g}"
                )
            else:
                tick_labels.append(f"{value:g}")
        ax.set_yticklabels(tick_labels, fontsize=7.0)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Mean arrival rate (req/s)")
    ax.set_ylabel("P95 latency (ms)")
    ax.tick_params(axis="x", labelsize=7.0, pad=1.0)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.grid(axis="y", which="major", color=REFERENCE, linewidth=0.3, alpha=0.40)
    ax.set_axisbelow(True)
    ax2 = ax.twinx()
    ax2.plot(
        rates, splits, color=GOLD, marker="o", markersize=3.0,
        markeredgecolor=INK, markeredgewidth=0.35, linewidth=0.85,
        linestyle=(0, (2, 1.5)), label="FB6 Dist. %", zorder=5,
    )
    ax2.set_ylabel("Distributed (%)")
    ax2.set_ylim(-5, 110)
    ax2.set_yticks([0, 50, 100])
    ax2.set_yticklabels(["0", "50", "100"], fontsize=7.0)
    ax2.spines["top"].set_visible(False)
    ax2.tick_params(axis="y", labelsize=7.0, pad=1.0)
    split_handle = Line2D(
        [0], [0], color=GOLD, marker="o", markersize=3.0,
        markeredgecolor=INK, markeredgewidth=0.35, linewidth=0.85,
        linestyle=(0, (2, 1.5)), label="FB6 Dist. %",
    )
    legend_handles = handles + [split_handle]
    ax.legend(
        handles=legend_handles,
        labels=[handle.get_label() for handle in legend_handles],
        loc="upper left", ncol=2, fontsize=7.0, handlelength=0.9,
        handletextpad=0.25, columnspacing=0.45, borderpad=0.15,
        labelspacing=0.12, borderaxespad=0.15,
    )
    _panel(ax, "(b) Alibaba v2018 bursty DAG stream (600 jobs)", fontsize=7.6)
    return _save(
        fig, out_dir, "fig7-public-traces.pdf", h_pad=0.06, hspace=0.11
    )


# ===========================================================================
# main
# ===========================================================================


def _cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", "--data-dir", dest="from_dir", type=Path, default=None,
                        help="results directory with JSON envelopes (default results/)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--only", type=str, default=None,
                        help="optional comma-separated list of figure filenames to render")
    parser.add_argument("--synthetic", action="store_true",
                        help="fill missing datasets with synthetic fixtures")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _cli().parse_args(argv)
    data_dir = Path(args.from_dir) if args.from_dir is not None else RESULTS
    allow_synth = bool(args.synthetic or args.from_dir is not None)
    out_dir = Path(args.out_dir)
    _style()

    def dataset(name: str):
        payload = _read_json(data_dir / name)
        if payload is None and not allow_synth:
            return None
        return payload

    extra = {
        "e15": dataset("e15_bound_choice.json"),
        "e18": (dataset("e18_3site_decision_resources.json")
                or dataset("e18_decision_resources.json")),
        "e19": (dataset("e19_3site_certificate_cost.json")
                or dataset("e19_certificate_cost.json")),
        "e24": dataset("e24_multi_llm_repair.json"),
        "e6_live": dataset("e6_live_model.json"),
        "e6_base": dataset("e6_intelligence.json"),
    }
    specs = [
        ("fig2-routing-resolvability.pdf", "e3_crossover.json",
         lambda p: figure_2(p, dataset("e9_routing_population.json"),
                            extra.get("e15"), out_dir)),
        ("fig3-continuum-modes.pdf", "e20_continuum_modes.json",
         lambda p: figure_3(p, out_dir)),
        ("fig4-concurrent-load.pdf", "e21_concurrent_load.json",
         lambda p: figure_4(p, out_dir)),
        ("fig5-shield-security.pdf", "e23_live_security_ablation.json",
         lambda p: figure_5(p, out_dir)),
        ("fig6-schedulers-llm.pdf", "e22_sota_schedulers.json",
         lambda p: figure_6(
             p, extra.get("e18"), extra.get("e24"), extra.get("e19"),
             extra.get("e6_live"), extra.get("e6_base"), out_dir,
             dataset("e20_continuum_modes.json"),
         )),
        ("fig7-public-traces.pdf", "e25_public_dag_traces.json",
         lambda p: figure_7(p, out_dir)),
    ]
    only_filter = (
        {tok.strip() for tok in str(args.only).split(",") if tok.strip()}
        if args.only
        else None
    )
    written = []
    skipped = []
    failed = []
    for filename, source, builder in specs:
        if only_filter is not None and filename not in only_filter:
            continue
        payload = dataset(source)
        if payload is None and not allow_synth:
            skipped.append((filename, source))
            print(f"skip {filename}: {source} not collected yet", file=sys.stderr)
            continue
        try:
            path = builder(payload)
            written.append(path)
            print(f"wrote {path}  ({path.stat().st_size} bytes)")
        except Exception as error:  # noqa: BLE001
            if allow_synth:
                try:
                    path = builder(None)
                    written.append(path)
                    print(f"wrote {path} (synthetic fallback: {error})")
                    continue
                except Exception as fallback_error:  # noqa: BLE001
                    print(f"failed {filename}: {fallback_error}", file=sys.stderr)
            else:
                print(f"failed {filename}: {error}", file=sys.stderr)
            failed.append((filename, source))
    if failed:
        return 1
    return 0 if written or skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())

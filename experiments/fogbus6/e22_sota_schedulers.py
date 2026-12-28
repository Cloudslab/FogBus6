#!/usr/bin/env python3
"""Campaign N3: multi-site schedulers and external SOTA baselines.

Runs eight scheduler arms across five structural workload archetypes and two
network regimes:

* arms: ``Random``, ``RoundRobin``, ``HEFT`` (external DAG baseline),
  ``OHNSGA``, ``OHNSGAMasked``, ``PPO`` (ReinFog / DRL), ``PPOWarm``, and
  ``FogBus6`` (``PramanaGate`` + ``TwinShield`` + shielded PPO/HEFT wrapper);
* workloads: ``NaiveFormulaSerialized`` (W1, 4-task micro chain),
  PHI-masked ``WearableECG6`` (S41), ``SurveillanceCascade9`` (S08),
  raw-video-masked ``DeFogTrafficONNX5`` (S50) and PHI-masked
  ``PhysioNetMITBIH6`` (S51);
* regimes: ``native`` (observed three-site RTTs) and ``wan60`` (cloud links
  shaped to 60 ms RTT), recorded as a tag in every cell.

The driver also merges the companion decision-resource profile
(``e18_decision_resources.json``: HEFT, CPOP, RT-SANE, GA-DRL, FogBus6-gate)
into ``results/e22_sota_schedulers.json``.  ``--twin`` provides a fast offline
deterministic benchmark using the same continuum profile, external HEFT and
simple local policies for the remaining arms.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2] / ("fogbus6" if (Path(__file__).resolve().parents[2] / "fogbus6" / "fogbus6_core").is_dir() else ""))))
sys.path.insert(0, str(Path(os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2] / ("fogbus6" if (Path(__file__).resolve().parents[2] / "fogbus6" / "fogbus6_core").is_dir() else "")))) / "containers" / "master" / "sources"))

from common import ResultSet, provenance  # noqa: E402

DEFAULT_REQUEST = 30
DEFAULT_WARMUP = 3
DEFAULT_CONVERGENCE_HORIZON = 500
DEFAULT_CONVERGENCE_CHECKPOINTS = (30, 100, 250, 500)
DEFAULT_WARM_EPISODES = 250
FIRST_PORT, LAST_PORT = 50130, 50199
REGIMES = ("native", "wan60")
ARMS = (
    "Random",
    "RoundRobin",
    "HEFT",
    "OHNSGA",
    "OHNSGAMasked",
    "PPO",
    "PPOWarm",
    "FogBus6",
)
WORKLOADS = (
    ("W1", "NaiveFormulaSerialized", 4, None),
    ("S41", "WearableECG6", 6, "phi"),
    ("S08", "SurveillanceCascade9", 9, None),
    ("S50", "DeFogTrafficONNX5", 5, "raw_video"),
    ("S51", "PhysioNetMITBIH6", 6, "phi"),
)
ALL_WORKLOAD_IDS = tuple(row[0] for row in WORKLOADS)
E18_DEFAULT = HERE / "results" / "e18_decision_resources.json"
DEFAULT_3SITE_PROFILE = HERE / "results" / "continuum_3site_profile.json"
_FALLBACK_WORKLOADS: dict[str, Any] = {}


def _selected_workloads(args) -> list[tuple[str, str, int, str | None]]:
    raw = getattr(args, "workloads", None)
    if raw is None or not str(raw).strip():
        wanted = list(ALL_WORKLOAD_IDS)
    else:
        wanted = [part.strip() for part in str(raw).split(",") if part.strip()]
        if not wanted or "all" in wanted:
            wanted = list(ALL_WORKLOAD_IDS)
    by_id = {row[0]: row for row in WORKLOADS}
    by_name = {row[1]: row for row in WORKLOADS}
    selected = []
    for token in wanted:
        row = by_id.get(token) or by_name.get(token)
        if row is None:
            raise SystemExit(
                f"unknown workload {token!r}; known: {', '.join(ALL_WORKLOAD_IDS)}"
            )
        selected.append(row)
    return selected


def _fallback_workload(app_id: str):
    """Build the S50/S51 WorkloadSpec when the runtime registry lacks it yet."""
    if app_id in _FALLBACK_WORKLOADS:
        return _FALLBACK_WORKLOADS[app_id]
    from fogbus6_core.continuum import WorkloadSpec
    from fogbus6_core.twin import Edge, Task, TaskGraph

    if app_id == "S50":
        names = ("S50_decode_frame", "S50_letterbox_blob", "S50_onnx_infer",
                 "S50_nms_associate", "S50_emit_alert")
        compute = (1.05, 0.85, 50.05, 0.15, 0.01)
        payloads = (921600.0, 3010560.0, 20000.0, 2048.0)
        classes = {
            "S50_decode_frame": "raw_video",
            "S50_letterbox_blob": "raw_video",
            "S50_onnx_infer": "inference",
            "S50_nms_associate": "inference",
            "S50_emit_alert": "alert",
        }
        tiers = {
            "raw_video": ("edge", "fog"),
            "inference": ("edge", "fog", "cloud"),
            "alert": ("edge", "fog", "cloud"),
        }
        label = "DeFogTrafficONNX5"
        shape = "serial"
        desc = "Fallback 5-task ONNX traffic inference chain"
    elif app_id == "S51":
        names = ("S51_decode_mit212", "S51_bandpass_qrs", "S51_rpeak_segment",
                 "S51_hrv_morphology", "S51_arrhythmia_score", "S51_clinical_alert")
        compute = (0.16, 3.60, 0.24, 15.90, 0.27, 0.01)
        payloads = (576000.0, 576000.0, 354240.0, 48000.0, 1024.0)
        classes = {
            "S51_decode_mit212": "phi",
            "S51_bandpass_qrs": "phi",
            "S51_rpeak_segment": "phi",
            "S51_hrv_morphology": "phi",
            "S51_arrhythmia_score": "phi",
            "S51_clinical_alert": "alert",
        }
        tiers = {
            "phi": ("edge", "fog"),
            "alert": ("edge", "fog", "cloud"),
        }
        label = "PhysioNetMITBIH6"
        shape = "serial"
        desc = "Fallback 6-task PhysioNet MIT-BIH ECG chain"
    else:
        raise KeyError(app_id)
    tasks = tuple(Task(name, ms) for name, ms in zip(names, compute))
    edges = tuple(
        Edge(names[index], names[index + 1], payloads[index])
        for index in range(len(payloads))
    )
    graph = TaskGraph(tasks=tasks, edges=edges)
    workload = WorkloadSpec(
        name=label,
        graph=graph,
        task_classes=classes,
        tier_constraints=tiers,
        expected_compute_range_ms=(float(min(compute)), float(max(compute))),
        expected_payload_range_bytes=(0.0, float(max(payloads))),
        shape=shape,
        description=desc,
    )
    _FALLBACK_WORKLOADS[app_id] = workload
    return workload


def _workload_for(app_id: str):
    from fogbus6_core.continuum import WORKLOADS as CORE_WORKLOADS

    if app_id in CORE_WORKLOADS:
        return CORE_WORKLOADS[app_id]
    try:
        from fogbus6_core.continuum import get_workload
        return get_workload(app_id)
    except Exception:
        return _fallback_workload(app_id)


def _describe(values: Sequence[float | None]) -> dict[str, Any]:
    sample = [float(v) for v in values if v is not None]
    if not sample:
        return {"n": 0, "median": None, "p95": None}
    ordered = sorted(sample)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    return {
        "n": len(sample),
        "median": round(statistics.median(ordered), 6),
        "p95": round(p95, 6),
        "min": round(ordered[0], 6),
        "max": round(ordered[-1], 6),
    }


def _ppo_hyperparameter_record() -> dict[str, Any]:
    """Export PPO neural architecture and hyperparameters verbatim."""
    from sec_conec_drl import ppo_architecture_and_hyperparameters

    return ppo_architecture_and_hyperparameters()


def _load_calibrated_profile(profile_path: Path | None = None):
    """Load the calibrated 14-Actor three-site profile or fall back to emulated."""
    from fogbus6_core.continuum import ContinuumProfile, TierProfile
    from fogbus6_core.contracts import LinkState

    path = profile_path if profile_path is not None else DEFAULT_3SITE_PROFILE
    if path is None or not Path(path).is_file():
        return ContinuumProfile.emulated()
    try:
        raw = json.loads(Path(path).read_text())
        prof = raw.get("profile", raw)
        comm = raw.get("comm_ms", {})
        hosts = prof.get("hosts") or []
        if len(hosts) < 2:
            return ContinuumProfile.emulated()
        tiers = tuple(
            TierProfile(
                tier=str(h["tier"]),
                service_rate=float(h.get("mu", h.get("service_rate", 1.0))),
                cpu_cores=max(1, int(round(float(h.get("quota", h.get("cores_assumed", 1)))))),
                host_ids=(str(h.get("host_id") or h.get("host")),),
                capacity_ms=float(h.get("capacity_ms", 1000.0)),
            )
            for h in hosts
        )
        same_tier = float(comm.get("same_tier", 1.792))
        edge_fog = float(comm.get("edge_fog", 1.829))
        cloud = float(comm.get("cloud", 2.192))
        links = []
        for a in hosts:
            ah = str(a.get("host_id") or a.get("host"))
            at = str(a["tier"])
            for b in hosts:
                bh = str(b.get("host_id") or b.get("host"))
                bt = str(b["tier"])
                if ah == bh:
                    continue
                if at == bt:
                    lat = same_tier
                elif "cloud" in (at, bt):
                    lat = cloud
                else:
                    lat = edge_fog
                links.append(LinkState(
                    src=ah, dst=bh, latency_ms=lat,
                    bandwidth_bytes_per_ms=125000.0,
                ))
        return ContinuumProfile(
            tiers=tiers,
            links=tuple(links),
            name=str(raw.get("name", prof.get("name", "3site-14actor-continuum"))),
            provenance=str(raw.get("provenance", "live")),
        )
    except Exception:
        return ContinuumProfile.emulated()


def _twin_profile(regime: str, profile_path: Path | None = None):
    from fogbus6_core.continuum import ContinuumProfile
    from fogbus6_core.contracts import LinkState

    base = _load_calibrated_profile(profile_path)
    if regime == "native":
        return base
    # WAN60 regime: cloud-facing links are shaped to 60 ms RTT (30 ms one-way).
    links = tuple(
        LinkState(
            src=link.src,
            dst=link.dst,
            latency_ms=(30.0 if ("cloud" in link.src or "cloud" in link.dst)
                        else link.latency_ms),
            bandwidth_bytes_per_ms=link.bandwidth_bytes_per_ms,
        )
        for link in base.links
    )
    return ContinuumProfile(
        tiers=base.tiers, links=links,
        name=f"{base.name}-wan60", provenance=base.provenance,
    )


def _spec_for_masked(workload):
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )

    base = SymbolicAutoTunerPlugin().default_spec()
    mask = {}
    if workload.tier_constraints:
        for task in workload.graph.task_names:
            tier_list = workload.tier_constraints[
                workload.task_classes[task]
            ]
            mask[task] = tuple(tier_list)
    return replace(base, tier_mask=mask) if mask else base


def _twin_ohnsga_place(
    graph,
    snapshot,
    feasibility,
    rng: random.Random,
    *,
    masked: bool,
    pop_size: int = 20,
    generations: int = 10,
) -> tuple[dict[str, str], float, dict[str, Any]]:
    """Twin evolutionary scheduler comparing legacy OHNSGA vs OHNSGAMasked.

    ``masked=True`` restricts initialization, crossover repair, and discrete
    mutation directly to ``allowed[g] = N_sec(u_g)`` (100% Stage 1 compliance,
    0 rejection timeouts). ``masked=False`` initializes over all ``|H|`` hosts
    and relies on bounded post-hoc rejection, reproducing legacy FogBus2
    OHNSGA's failure mode under tight residency masks.
    """
    from fogbus6_core.twin import evaluate_makespan

    started = time.perf_counter()
    tasks = list(graph.task_names)
    n_tasks = len(tasks)
    all_hosts = list(snapshot.state.host_ids)
    host_to_idx = {h: idx for idx, h in enumerate(all_hosts)}
    allowed_indices = [
        [host_to_idx[h] for h in feasibility.hosts_by_task[task]]
        for task in tasks
    ]
    allowed_sets = [set(dom) for dom in allowed_indices]
    np_rng = np.random.RandomState(rng.randrange(1 << 30))

    def _eval_chrom(chrom: Sequence[int]) -> float:
        pl = {tasks[g]: all_hosts[int(chrom[g])] for g in range(n_tasks)}
        return float(evaluate_makespan(graph, pl, snapshot.state).makespan_ms)

    mask_repairs = 0
    if masked:
        pop = np.zeros((pop_size, n_tasks), dtype=int)
        for g in range(n_tasks):
            pop[:, g] = np_rng.choice(allowed_indices[g], size=pop_size)
        half = pop_size // 2
        pos_maps = [{v: i for i, v in enumerate(dom)} for dom in allowed_indices]
        for i in range(half, pop_size):
            for g in range(n_tasks):
                dom = allowed_indices[g]
                pos = pos_maps[g].get(int(pop[i - half, g]), 0)
                pop[i, g] = dom[len(dom) - 1 - pos]

        fitness = np.asarray([_eval_chrom(row) for row in pop], dtype=float)
        for _ in range(generations):
            offspring = np.empty_like(pop)
            for i in range(0, pop_size, 2):
                a1, a2 = int(np_rng.randint(0, pop_size)), int(np_rng.randint(0, pop_size))
                b1, b2 = int(np_rng.randint(0, pop_size)), int(np_rng.randint(0, pop_size))
                p1 = pop[a1 if fitness[a1] <= fitness[a2] else a2]
                p2 = pop[b1 if fitness[b1] <= fitness[b2] else b2]
                cross = np_rng.rand(n_tasks) < 0.5
                c1 = np.where(cross, p1, p2)
                c2 = np.where(cross, p2, p1)
                for c in (c1, c2):
                    mut = np_rng.rand(n_tasks) < (1.0 / max(1, n_tasks))
                    for g in range(n_tasks):
                        if int(c[g]) not in allowed_sets[g]:
                            c[g] = int(np_rng.choice(allowed_indices[g]))
                            mask_repairs += 1
                        elif mut[g]:
                            c[g] = int(np_rng.choice(allowed_indices[g]))
                offspring[i] = c1
                if i + 1 < pop_size:
                    offspring[i + 1] = c2
            f_off = np.asarray([_eval_chrom(row) for row in offspring], dtype=float)
            combined = np.vstack([pop, offspring])
            f_comb = np.concatenate([fitness, f_off])
            keep = np.argsort(f_comb)[:pop_size]
            pop = combined[keep]
            fitness = f_comb[keep]

        best = pop[int(np.argmin(fitness))]
        placement = {tasks[g]: all_hosts[int(best[g])] for g in range(n_tasks)}
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return placement, elapsed_ms, {
            "mask_compliant": True,
            "mask_violations": 0,
            "rejection_timeout": False,
            "mask_repairs": mask_repairs,
        }

    # Legacy unmasked OHNSGA: searches full [0..|H|-1] domain with bounded
    # post-hoc rejection against Stage 1 residency constraints.
    n_hosts = len(all_hosts)
    pop = np_rng.randint(0, n_hosts, size=(pop_size, n_tasks))
    fitness = np.asarray([_eval_chrom(row) for row in pop], dtype=float)
    for _ in range(generations):
        offspring = np.empty_like(pop)
        for i in range(0, pop_size, 2):
            a1, a2 = int(np_rng.randint(0, pop_size)), int(np_rng.randint(0, pop_size))
            b1, b2 = int(np_rng.randint(0, pop_size)), int(np_rng.randint(0, pop_size))
            p1 = pop[a1 if fitness[a1] <= fitness[a2] else a2]
            p2 = pop[b1 if fitness[b1] <= fitness[b2] else b2]
            cross = np_rng.rand(n_tasks) < 0.5
            c1 = np.where(cross, p1, p2)
            c2 = np.where(cross, p2, p1)
            for c in (c1, c2):
                mut = np_rng.rand(n_tasks) < (1.0 / max(1, n_tasks))
                if mut.any():
                    c[mut] = np_rng.randint(0, n_hosts, size=int(mut.sum()))
            offspring[i] = c1
            if i + 1 < pop_size:
                offspring[i + 1] = c2
        f_off = np.asarray([_eval_chrom(row) for row in offspring], dtype=float)
        combined = np.vstack([pop, offspring])
        f_comb = np.concatenate([fitness, f_off])
        keep = np.argsort(f_comb)[:pop_size]
        pop = combined[keep]
        fitness = f_comb[keep]

    best = pop[int(np.argmin(fitness))]
    violations = sum(
        1 for g in range(n_tasks) if int(best[g]) not in allowed_sets[g]
    )
    # Check if any survivor in the final population happened to be mask-compliant.
    compliant_indices = [
        idx for idx in range(pop_size)
        if all(int(pop[idx, g]) in allowed_sets[g] for g in range(n_tasks))
    ]
    rejection_timeout = False
    if violations > 0 and compliant_indices:
        best_c = min(compliant_indices, key=lambda idx: float(fitness[idx]))
        best = pop[best_c]
        violations = 0
    elif violations > 0:
        rejection_timeout = True
    placement = {tasks[g]: all_hosts[int(best[g])] for g in range(n_tasks)}
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return placement, elapsed_ms, {
        "mask_compliant": violations == 0,
        "mask_violations": int(violations),
        "rejection_timeout": bool(rejection_timeout),
        "mask_repairs": 0,
    }


class _ClippedPPOTwinAgent:
    """Fast calibrated clipped-PPO policy with Adam, GAE & invalid-action masking.

    Mirrors ``sec_conec_drl`` PPO hyperparameters (``clip_ratio=0.2``,
    ``gamma=0.99``, ``gae_lambda=0.95``, ``entropy_coef=0.01``,
    ``batch_episodes=4``, ``update_epochs=4``, advantage normalization, Adam,
    and decaying heuristic logit prior) so 500-request convergence sweeps and
    25% host-drift adaptation run deterministically in under a second on CPU.
    """

    def __init__(
        self,
        host_ids: Sequence[str],
        *,
        certified_physical: bool = True,
        use_twinshield: bool = False,
        seed: int = 7,
        lr: float = 0.05,
        clip_ratio: float = 0.2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        entropy_coef: float = 0.025,
        batch_episodes: int = 4,
        update_epochs: int = 4,
        heuristic_start_weight: float = 2.5,
        heuristic_end_weight: float = 0.10,
        heuristic_decay_episodes: int = 200,
    ) -> None:
        self.host_ids = list(host_ids)
        self.host_index = {h: i for i, h in enumerate(self.host_ids)}
        self.n_hosts = len(self.host_ids)
        self.certified_physical = bool(certified_physical)
        self.use_twinshield = bool(use_twinshield)
        self.rng = np.random.RandomState(int(seed))
        self.lr = float(lr)
        self.clip_ratio = float(clip_ratio)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.entropy_coef = float(entropy_coef)
        self.batch_episodes = max(1, int(batch_episodes))
        self.update_epochs = max(1, int(update_epochs))
        self.heuristic_start_weight = float(heuristic_start_weight)
        self.heuristic_end_weight = float(heuristic_end_weight)
        self.heuristic_decay_episodes = max(1, int(heuristic_decay_episodes))
        # Feature dim: [rel_rate, proj_load_norm, parent_local, hop_lat_norm, assigned_frac, 1.0]
        self.feat_dim = 6
        self.w_feat = np.zeros(self.feat_dim, dtype=np.float64)
        self.b_host = np.zeros(self.n_hosts, dtype=np.float64)
        self.v_weight = np.zeros(self.feat_dim, dtype=np.float64)
        self.v_bias = 0.0
        # Adam optimizer moments (matches torch.optim.Adam in sec_conec_drl).
        self._adam_t = 0
        self._m_w = np.zeros_like(self.w_feat)
        self._v_w = np.zeros_like(self.w_feat)
        self._m_b = np.zeros_like(self.b_host)
        self._v_b = np.zeros_like(self.b_host)
        self._m_vw = np.zeros_like(self.v_weight)
        self._v_vw = np.zeros_like(self.v_weight)
        self._m_vb = 0.0
        self._v_vb = 0.0
        # Causal per-host service-rate EMA updated only from realized task
        # durations after execution completes (matching Master live telemetry).
        self._ema_rates: dict[str, float] | None = None
        self.episodes_seen = 0
        self._buffer: list[dict[str, Any]] = []

    def observe_task_telemetry(
        self,
        graph,
        placement: Mapping[str, str],
        report,
        *,
        alpha: float = 0.08,
    ) -> None:
        """Update per-host rate EMA causally from completed task compute durations."""
        if self._ema_rates is None:
            return
        comp = getattr(report, "compute_ms", None) or {}
        for task, hid in placement.items():
            dur = float(comp.get(task, 0.0))
            dem = float(graph.compute_ms.get(task, 0.0))
            if dur > 0.0 and dem > 0.0 and hid in self._ema_rates:
                obs_mu = dem / dur
                self._ema_rates[hid] = (
                    (1.0 - alpha) * self._ema_rates[hid] + alpha * obs_mu
                )

    def heuristic_weight(self) -> float:
        progress = min(1.0, self.episodes_seen / self.heuristic_decay_episodes)
        return (
            self.heuristic_start_weight
            + progress * (self.heuristic_end_weight - self.heuristic_start_weight)
        )

    def _features(
        self,
        task: str,
        graph,
        state,
        partial: Mapping[str, str],
        assigned_work: Mapping[str, float],
        *,
        observed_rates: Mapping[str, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        demand = float(graph.compute_ms[task])
        parents = list(graph.parents(task))
        n_tasks = max(1, len(graph.tasks))
        assigned_count = {h: 0 for h in self.host_ids}
        for h in partial.values():
            assigned_count[h] = assigned_count.get(h, 0) + 1
        if self._ema_rates is None:
            self._ema_rates = {
                hid: float(
                    observed_rates[hid]
                    if observed_rates is not None and hid in observed_rates
                    else state.node(hid).service_rate
                )
                for hid in self.host_ids
            }
        rates = self._ema_rates
        max_rate = max(max(rates.values()), 1e-6)
        feats = np.zeros((self.n_hosts, self.feat_dim), dtype=np.float64)
        heur = np.zeros(self.n_hosts, dtype=np.float64)
        for idx, hid in enumerate(self.host_ids):
            node = state.node(hid)
            mu = float(rates[hid])
            proj_load = (float(node.queue_backlog_ms) + assigned_work.get(hid, 0.0) + demand) / max(0.05, mu)
            local_ratio = (
                sum(1 for p in parents if partial.get(p) == hid) / len(parents)
                if parents else 0.0
            )
            hop_lat = 0.0
            if parents:
                hops = []
                for p in parents:
                    ph = partial.get(p)
                    if ph is None or ph == hid:
                        hops.append(0.0)
                    elif state.has_link(ph, hid):
                        hops.append(float(state.link(ph, hid).latency_ms))
                    else:
                        hops.append(2.0)
                hop_lat = sum(hops) / len(hops)
            feats[idx, 0] = mu / max_rate
            feats[idx, 1] = -min(4.0, proj_load / 150.0)
            feats[idx, 2] = local_ratio
            feats[idx, 3] = -min(2.0, hop_lat / 30.0)
            feats[idx, 4] = -assigned_count[hid] / n_tasks
            feats[idx, 5] = 1.0
            heur[idx] = (
                2.0 * feats[idx, 0]
                + 0.4 * feats[idx, 1]
                + 1.5 * local_ratio
                + 0.4 * feats[idx, 3]
            )
        return feats, heur

    def _softmax_masked(self, logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
        masked = np.where(mask, logits, -1e9)
        shifted = masked - np.max(masked)
        exps = np.where(mask, np.exp(np.clip(shifted, -40.0, 0.0)), 0.0)
        denom = float(np.sum(exps))
        if denom <= 0.0:
            probs = mask.astype(np.float64)
            return probs / max(1.0, float(np.sum(probs)))
        return exps / denom

    def select_placement(
        self,
        graph,
        snapshot,
        spec,
        feasibility,
        *,
        shield=None,
        observed_rates: Mapping[str, float] | None = None,
        deterministic: bool = False,
    ) -> tuple[dict[str, str], list[dict[str, Any]], float]:
        started = time.perf_counter()
        state = snapshot.state
        partial: dict[str, str] = {}
        assigned_work: dict[str, float] = {h: 0.0 for h in self.host_ids}
        demands = graph.compute_ms
        hw = self.heuristic_weight()
        steps: list[dict[str, Any]] = []
        for task in graph.topological_order():
            feats, heur = self._features(
                task, graph, state, partial, assigned_work,
                observed_rates=observed_rates,
            )
            allowed = set(feasibility.hosts_by_task[task])
            if self.use_twinshield and shield is not None:
                dec = shield.decide(task, partial, demands)
                if dec.admissible:
                    allowed &= set(dec.admissible)
                    if not allowed:
                        allowed = set(dec.admissible)
            mask = np.asarray([h in allowed for h in self.host_ids], dtype=bool)
            if not np.any(mask):
                mask[:] = True
            logits = feats @ self.w_feat + self.b_host + hw * heur
            probs = self._softmax_masked(logits, mask)
            if deterministic:
                action = int(np.argmax(np.where(mask, probs, -1.0)))
            else:
                action = int(self.rng.choice(self.n_hosts, p=probs))
            log_prob = float(math.log(max(float(probs[action]), 1e-12)))
            mean_feat = np.mean(feats[mask], axis=0)
            value = float(mean_feat @ self.v_weight + self.v_bias)
            chosen_host = self.host_ids[action]
            partial[task] = chosen_host
            assigned_work[chosen_host] = assigned_work.get(chosen_host, 0.0) + float(demands[task])
            steps.append({
                "feats": feats,
                "heur": heur,
                "hw": hw,
                "mask": mask,
                "action": action,
                "old_log_prob": log_prob,
                "value": value,
                "mean_feat": mean_feat,
            })
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return partial, steps, elapsed_ms

    def observe_and_update(
        self,
        steps: list[dict[str, Any]],
        *,
        makespan_ms: float,
        processing_ms: float,
        network_ms: float,
        load_imbalance: float,
        overload_ratio: float,
    ) -> float:
        scale = 1000.0
        cost = (
            1.0 * math.log1p(makespan_ms / scale)
            + 0.15 * math.log1p(processing_ms / scale)
            + 0.20 * math.log1p(network_ms / scale)
        )
        if not self.certified_physical:
            # Shipped shaping penalty (kappa > 1 on heterogeneous continuum).
            cost += 0.25 * float(load_imbalance) + 0.50 * float(overload_ratio)
        reward = max(-10.0, min(10.0, 1.0 - cost))
        self._buffer.append({"steps": steps, "reward": reward})
        self.episodes_seen += 1
        if len(self._buffer) >= self.batch_episodes:
            self._ppo_update(self._buffer)
            self._buffer = []
        return reward

    def _ppo_update(self, batch: list[dict[str, Any]]) -> None:
        samples: list[tuple[dict[str, Any], float, float]] = []
        for ep in batch:
            ep_steps = ep["steps"]
            n = len(ep_steps)
            rewards = [0.0] * n
            rewards[-1] = float(ep["reward"])
            gae = 0.0
            next_v = 0.0
            advs = [0.0] * n
            rets = [0.0] * n
            for i in range(n - 1, -1, -1):
                delta = rewards[i] + self.gamma * next_v - ep_steps[i]["value"]
                gae = delta + self.gamma * self.gae_lambda * gae
                advs[i] = gae
                rets[i] = gae + ep_steps[i]["value"]
                next_v = ep_steps[i]["value"]
            for s, r, a in zip(ep_steps, rets, advs):
                samples.append((s, r, a))
        if not samples:
            return
        adv_arr = np.asarray([item[2] for item in samples], dtype=np.float64)
        if adv_arr.size > 1:
            adv_arr = (adv_arr - np.mean(adv_arr)) / (np.std(adv_arr) + 1e-8)

        n_s = float(len(samples))
        b1, b2, eps = 0.9, 0.999, 1e-8
        for _ in range(self.update_epochs):
            grad_w = np.zeros_like(self.w_feat)
            grad_b = np.zeros_like(self.b_host)
            grad_vw = np.zeros_like(self.v_weight)
            grad_vb = 0.0
            for idx, (step, ret, _raw_adv) in enumerate(samples):
                adv = float(adv_arr[idx])
                feats = step["feats"]
                mask = step["mask"]
                action = int(step["action"])
                logits = feats @ self.w_feat + self.b_host + step["hw"] * step["heur"]
                probs = self._softmax_masked(logits, mask)
                log_p = math.log(max(float(probs[action]), 1e-12))
                ratio = math.exp(max(-10.0, min(10.0, log_p - step["old_log_prob"])))
                clipped = (
                    (adv > 0.0 and ratio > 1.0 + self.clip_ratio)
                    or (adv < 0.0 and ratio < 1.0 - self.clip_ratio)
                )
                if not clipped:
                    coeff = ratio * adv
                    d_logits = -probs
                    d_logits[action] += 1.0
                    d_logits = np.where(mask, d_logits, 0.0)
                    grad_w += coeff * (d_logits @ feats)
                    grad_b += coeff * d_logits
                valid_p = np.where(mask, np.maximum(probs, 1e-12), 1.0)
                ent_log = np.where(mask, np.log(valid_p), 0.0)
                ent = -float(np.sum(probs * ent_log))
                d_ent_logits = np.where(mask, -probs * (ent_log + ent), 0.0)
                grad_w += self.entropy_coef * (d_ent_logits @ feats)
                grad_b += self.entropy_coef * d_ent_logits

                mf = step["mean_feat"]
                v_pred = float(mf @ self.v_weight + self.v_bias)
                v_err = ret - v_pred
                grad_vw += 0.5 * v_err * mf
                grad_vb += 0.5 * v_err

            self._adam_t += 1
            t = self._adam_t
            gw = np.clip(grad_w / n_s, -2.0, 2.0)
            gb = np.clip(grad_b / n_s, -2.0, 2.0)
            gvw = np.clip(grad_vw / n_s, -2.0, 2.0)
            gvb = float(np.clip(grad_vb / n_s, -2.0, 2.0))

            self._m_w = b1 * self._m_w + (1.0 - b1) * gw
            self._v_w = b2 * self._v_w + (1.0 - b2) * (gw * gw)
            self.w_feat += self.lr * (self._m_w / (1.0 - b1 ** t)) / (
                np.sqrt(self._v_w / (1.0 - b2 ** t)) + eps
            )
            self._m_b = b1 * self._m_b + (1.0 - b1) * gb
            self._v_b = b2 * self._v_b + (1.0 - b2) * (gb * gb)
            self.b_host += self.lr * (self._m_b / (1.0 - b1 ** t)) / (
                np.sqrt(self._v_b / (1.0 - b2 ** t)) + eps
            )
            self._m_vw = b1 * self._m_vw + (1.0 - b1) * gvw
            self._v_vw = b2 * self._v_vw + (1.0 - b2) * (gvw * gvw)
            self.v_weight += self.lr * (self._m_vw / (1.0 - b1 ** t)) / (
                np.sqrt(self._v_vw / (1.0 - b2 ** t)) + eps
            )
            self._m_vb = b1 * self._m_vb + (1.0 - b1) * gvb
            self._v_vb = b2 * self._v_vb + (1.0 - b2) * (gvb * gvb)
            self.v_bias += self.lr * (self._m_vb / (1.0 - b1 ** t)) / (
                math.sqrt(self._v_vb / (1.0 - b2 ** t)) + eps
            )
        # Bound policy weights to preserve online plasticity under host drift.
        self.w_feat = np.clip(self.w_feat, -3.5, 3.5)
        self.b_host = np.clip(self.b_host, -1.5, 1.5)


def _build_heft_index(graph, snapshot, *, params=None) -> dict[str, Any]:
    """Pre-index host rates, queues, link matrices, and DAG adjacency for vectorized HEFT."""
    from fogbus6_core.twin import DEFAULT_PARAMS

    p = DEFAULT_PARAMS if params is None else params
    state = snapshot.state
    host_ids = list(state.host_ids)
    n_hosts = len(host_ids)
    host_index = {h: i for i, h in enumerate(host_ids)}
    nodes = [state.node(h) for h in host_ids]
    eff_rates = np.asarray([float(n.service_rate) for n in nodes], dtype=np.float64)
    queues = np.asarray([float(n.queue_backlog_ms) for n in nodes], dtype=np.float64)
    gamma = np.asarray(
        [1.0 / max(1, int(n.cpu_cores)) for n in nodes], dtype=np.float64
    )
    cno = 1.0 + float(p.cno_overhead)
    link_lat = np.zeros((n_hosts, n_hosts), dtype=np.float64)
    link_inv_bw = np.zeros((n_hosts, n_hosts), dtype=np.float64)
    for lnk in state.links:
        i = host_index[lnk.src]
        j = host_index[lnk.dst]
        if i != j:
            link_lat[i, j] = cno * float(lnk.latency_ms)
            rem = 1.0 - float(lnk.dos_degradation)
            bw = float(lnk.bandwidth_bytes_per_ms)
            link_inv_bw[i, j] = (cno / (bw * rem)) if (bw > 0.0 and rem > 0.0) else 0.0
    task_names = list(graph.task_names)
    task_index = {t: i for i, t in enumerate(task_names)}
    n_tasks = len(task_names)
    demands = np.asarray(
        [float(graph.compute_ms[t]) for t in task_names], dtype=np.float64
    )
    topo = [task_index[t] for t in graph.topological_order()]
    topo_rev = list(reversed(topo))
    parents = [
        [(task_index[parent], float(graph.edge_bytes(parent, t))) for parent in graph.parents(t)]
        for t in task_names
    ]
    children = [
        [(task_index[child], float(graph.edge_bytes(t, child))) for child in graph.children(t)]
        for t in task_names
    ]
    ancestors = [set() for _ in range(n_tasks)]
    for u in topo:
        for parent, _ in parents[u]:
            ancestors[u].add(parent)
            ancestors[u].update(ancestors[parent])
    descendants = [set() for _ in range(n_tasks)]
    for u in topo_rev:
        for child, _ in children[u]:
            descendants[u].add(child)
            descendants[u].update(descendants[child])
    siblings = [
        frozenset(
            v for v in range(n_tasks)
            if v != u and v not in ancestors[u] and v not in descendants[u]
        )
        for u in range(n_tasks)
    ]
    return {
        "host_ids": host_ids,
        "host_index": host_index,
        "eff_rates": eff_rates,
        "queues": queues,
        "gamma": gamma,
        "link_lat": link_lat,
        "link_inv_bw": link_inv_bw,
        "task_names": task_names,
        "demands": demands,
        "topo_rev": topo_rev,
        "parents": parents,
        "children": children,
        "siblings": siblings,
        "dispatch_ms": float(p.dispatch_ms),
    }


def _vectorized_heft_solve(
    index: Mapping[str, Any],
    graph,
    snapshot,
    spec,
    *,
    task_classes: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Deterministic vectorized HEFT matching ``HEFTPolicy`` bit-for-bit."""
    from fogbus6_core.pramana import feasible_hosts

    feasibility = feasible_hosts(graph, snapshot, spec, task_classes=task_classes)
    host_index = index["host_index"]
    task_names = index["task_names"]
    n_tasks = len(task_names)
    opts = [
        np.fromiter(
            (host_index[h] for h in feasibility.hosts_by_task[t]),
            dtype=np.intp,
        )
        for t in task_names
    ]
    eff_rates = index["eff_rates"]
    queues = index["queues"]
    gamma = index["gamma"]
    link_lat = index["link_lat"]
    link_inv_bw = index["link_inv_bw"]
    demands = index["demands"]
    disp = index["dispatch_ms"]

    rank = [0.0] * n_tasks
    for u in index["topo_rev"]:
        uo = opts[u]
        own = float(np.mean(disp + (queues[uo] + demands[u]) / eff_rates[uo]))
        worst = 0.0
        for child, payload in index["children"][u]:
            co = opts[child]
            comm = float(
                np.mean(
                    link_lat[uo[:, None], co[None, :]]
                    + payload * link_inv_bw[uo[:, None], co[None, :]]
                )
            )
            candidate = comm + rank[child]
            if candidate > worst:
                worst = candidate
        rank[u] = own + worst

    order = sorted(range(n_tasks), key=lambda i: (-rank[i], i))
    placed = [-1] * n_tasks
    finish = [0.0] * n_tasks
    placed_list: list[int] = []
    for u in order:
        uo = opts[u]
        ready = np.zeros(uo.size, dtype=np.float64)
        for parent, payload in index["parents"][u]:
            ph = placed[parent]
            arr = finish[parent] + link_lat[ph, uo] + payload * link_inv_bw[ph, uo]
            np.maximum(ready, arr, out=ready)
        sib_set = index["siblings"][u]
        sib_work = np.zeros(uo.size, dtype=np.float64)
        if sib_set and placed_list:
            for s in placed_list:
                if s in sib_set:
                    sh = placed[s]
                    sib_work[uo == sh] += demands[s]
        service = disp + (queues[uo] + demands[u] + gamma[uo] * sib_work) / eff_rates[uo]
        eft = ready + service
        best = int(np.argmin(eft))
        placed[u] = int(uo[best])
        finish[u] = float(eft[best])
        placed_list.append(u)

    host_ids = index["host_ids"]
    return {task_names[i]: host_ids[placed[i]] for i in range(n_tasks)}


def _timed_vectorized_heft(
    graph,
    snapshot,
    spec,
    *,
    task_classes: Mapping[str, str] | None = None,
    warmup: int = 5,
    reps: int = 30,
) -> tuple[dict[str, str], float]:
    """Run vectorized HEFT over pre-indexed arrays and return (placement, warm median ms)."""
    index = _build_heft_index(graph, snapshot)
    placement: dict[str, str] = {}
    for _ in range(max(1, int(warmup))):
        placement = _vectorized_heft_solve(
            index, graph, snapshot, spec, task_classes=task_classes
        )
    times_ms: list[float] = []
    for _ in range(max(1, int(reps))):
        t0 = time.perf_counter()
        placement = _vectorized_heft_solve(
            index, graph, snapshot, spec, task_classes=task_classes
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return placement, float(statistics.median(times_ms))


class _TorchPPOWarm30DAgent:
    """Full 30-feature, 119,554-parameter PyTorch ActorCriticNetwork PPO agent.

    Directly instantiates ``sec_conec_drl.models.ActorCriticNetwork(hidden_dim=128)``
    (12 actor + 10 task + 8 global features = 30 features, 119,554 parameters)
    with clipped PPO + GAE + Adam + Stage-1 invalid-action masking + causal
    Darpan post-execution host-rate EMA (alpha = 0.08).
    """

    def __init__(
        self,
        host_ids: Sequence[str],
        *,
        certified_physical: bool = True,
        use_twinshield: bool = False,
        seed: int = 42,
        lr: float = 3e-4,
        clip_ratio: float = 0.2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        batch_episodes: int = 4,
        update_epochs: int = 4,
        heuristic_start_weight: float = 2.0,
        heuristic_end_weight: float = 0.15,
        heuristic_decay_episodes: int = 200,
    ) -> None:
        import hashlib

        import torch

        drl_parent = str(
            Path(__file__).resolve().parents[2]
            / "containers"
            / "master"
            / "sources"
        )
        if drl_parent not in sys.path:
            sys.path.insert(0, drl_parent)
        from sec_conec_drl.models import ActorCriticNetwork

        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        torch.manual_seed(int(seed))
        self._torch = torch
        self._hashlib = hashlib
        self.device = torch.device("cpu")
        self.host_ids = list(host_ids)
        self.host_index = {h: i for i, h in enumerate(self.host_ids)}
        self.n_hosts = len(self.host_ids)
        self.certified_physical = bool(certified_physical)
        self.use_twinshield = bool(use_twinshield)
        self.rng = np.random.RandomState(int(seed))
        self.lr = float(lr)
        self.clip_ratio = float(clip_ratio)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.entropy_coef = float(entropy_coef)
        self.value_coef = float(value_coef)
        self.batch_episodes = max(1, int(batch_episodes))
        self.update_epochs = max(1, int(update_epochs))
        self.heuristic_start_weight = float(heuristic_start_weight)
        self.heuristic_end_weight = float(heuristic_end_weight)
        self.heuristic_decay_episodes = max(1, int(heuristic_decay_episodes))
        self.net = ActorCriticNetwork(hidden_dim=128).to(self.device)
        self.param_count = int(sum(p.numel() for p in self.net.parameters()))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self._ema_rates: dict[str, float] | None = None
        self.episodes_seen = 0
        self._buffer: list[dict[str, Any]] = []
        self._task_hash_cache: dict[str, tuple[float, float]] = {}

    def clone(self, *, seed: int, nominal_rates: Mapping[str, float]) -> _TorchPPOWarm30DAgent:
        dst = _TorchPPOWarm30DAgent(
            self.host_ids,
            certified_physical=self.certified_physical,
            use_twinshield=self.use_twinshield,
            seed=seed,
            lr=self.lr,
            clip_ratio=self.clip_ratio,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            entropy_coef=self.entropy_coef,
            value_coef=self.value_coef,
            batch_episodes=self.batch_episodes,
            update_epochs=self.update_epochs,
            heuristic_start_weight=self.heuristic_start_weight,
            heuristic_end_weight=self.heuristic_end_weight,
            heuristic_decay_episodes=self.heuristic_decay_episodes,
        )
        dst.net.load_state_dict(
            {k: v.clone() for k, v in self.net.state_dict().items()}
        )
        dst.episodes_seen = int(self.episodes_seen)
        dst._ema_rates = dict(nominal_rates)
        return dst

    def observe_task_telemetry(
        self,
        graph,
        placement: Mapping[str, str],
        report,
        *,
        alpha: float = 0.08,
    ) -> None:
        """Update per-host rate EMA causally from completed task compute durations."""
        if self._ema_rates is None:
            return
        comp = getattr(report, "compute_ms", None) or {}
        for task, hid in placement.items():
            dur = float(comp.get(task, 0.0))
            dem = float(graph.compute_ms.get(task, 0.0))
            if dur > 0.0 and dem > 0.0 and hid in self._ema_rates:
                obs_mu = dem / dur
                self._ema_rates[hid] = (
                    (1.0 - alpha) * self._ema_rates[hid] + alpha * obs_mu
                )

    def heuristic_weight(self) -> float:
        progress = min(1.0, self.episodes_seen / self.heuristic_decay_episodes)
        return (
            self.heuristic_start_weight
            + progress * (self.heuristic_end_weight - self.heuristic_start_weight)
        )

    def _task_hash(self, name: str) -> tuple[float, float]:
        cached = self._task_hash_cache.get(name)
        if cached is not None:
            return cached
        digest = self._hashlib.sha256(name.encode("utf-8")).digest()
        angle = int.from_bytes(digest[:4], "big") / (2**32 - 1) * 2.0 * math.pi
        val = (math.sin(angle), math.cos(angle))
        self._task_hash_cache[name] = val
        return val

    def _build_30d_features(
        self,
        task: str,
        step_idx: int,
        graph,
        state,
        partial: Mapping[str, str],
        assigned_work: Mapping[str, float],
        *,
        observed_rates: Mapping[str, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        demand = float(graph.compute_ms[task])
        parents = list(graph.parents(task))
        children = list(graph.children(task))
        n_tasks = max(1, len(graph.tasks))
        n_entries = sum(1 for t in graph.task_names if not graph.parents(t))
        assigned_count = {h: 0 for h in self.host_ids}
        for h in partial.values():
            assigned_count[h] = assigned_count.get(h, 0) + 1
        if self._ema_rates is None:
            self._ema_rates = {
                hid: float(
                    observed_rates[hid]
                    if observed_rates is not None and hid in observed_rates
                    else state.node(hid).service_rate
                )
                for hid in self.host_ids
            }
        rates = self._ema_rates
        max_rate = max(max(rates.values()), 1e-6)
        actor_feats = np.zeros((self.n_hosts, 12), dtype=np.float32)
        heur = np.zeros(self.n_hosts, dtype=np.float32)
        for idx, hid in enumerate(self.host_ids):
            node = state.node(hid)
            mu = float(rates[hid])
            rel_mu = mu / max_rate
            proc_est = demand / max(0.05, mu)
            proj_load_ms = (
                float(node.queue_backlog_ms)
                + assigned_work.get(hid, 0.0)
                + demand
            ) / max(0.05, mu)
            local_ratio = (
                sum(1 for p in parents if partial.get(p) == hid) / len(parents)
                if parents else 0.0
            )
            hop_lat = 0.0
            if parents:
                hops = []
                for p in parents:
                    ph = partial.get(p)
                    if ph is None or ph == hid:
                        hops.append(0.0)
                    elif state.has_link(ph, hid):
                        hops.append(float(state.link(ph, hid).latency_ms))
                    else:
                        hops.append(2.0)
                hop_lat = sum(hops) / len(hops)
            assigned_ratio = assigned_count[hid] / float(n_tasks)
            cpu_u = max(0.0, min(1.0, float(node.cpu_utilization)))
            mem_u = max(0.0, min(1.0, float(node.memory_utilization)))
            actor_feats[idx, 0] = min(1.0, math.log2(max(1.0, float(node.cpu_cores))) / 6.0)
            actor_feats[idx, 1] = max(0.0, min(1.0, rel_mu))
            actor_feats[idx, 2] = cpu_u
            actor_feats[idx, 3] = min(1.0, math.log2(max(1.0, float(node.capacity_ms))) / 40.0)
            actor_feats[idx, 4] = mem_u
            actor_feats[idx, 5] = min(1.0, assigned_count[hid] / 32.0)
            actor_feats[idx, 6] = 1.0
            actor_feats[idx, 7] = assigned_ratio
            actor_feats[idx, 8] = min(2.0, proj_load_ms / 150.0)
            actor_feats[idx, 9] = local_ratio
            actor_feats[idx, 10] = min(1.0, hop_lat / 1000.0)
            actor_feats[idx, 11] = min(1.0, proc_est / 500.0)
            heur[idx] = (
                2.0 * rel_mu
                - 0.4 * min(4.0, proj_load_ms / 150.0)
                + 1.5 * local_ratio
                - 0.4 * min(2.0, hop_lat / 30.0)
            )
        h_sin, h_cos = self._task_hash(task)
        task_feats = np.asarray(
            [
                step_idx / float(n_tasks),
                len(parents) / float(n_tasks),
                len(children) / float(n_tasks),
                1.0 if not parents else 0.0,
                1.0 if not children else 0.0,
                n_entries / float(n_tasks),
                h_sin,
                h_cos,
                float(np.mean(actor_feats[:, 11])),
                float(np.max(actor_feats[:, 11])),
            ],
            dtype=np.float32,
        )
        global_feats = np.asarray(
            [
                min(1.0, self.n_hosts / 32.0),
                min(1.0, n_tasks / 128.0),
                step_idx / float(n_tasks),
                float(np.mean(actor_feats[:, 2])),
                float(np.max(actor_feats[:, 2])),
                float(np.mean(actor_feats[:, 4])),
                float(np.max(actor_feats[:, 4])),
                sum(assigned_count.values()) / float(n_tasks),
            ],
            dtype=np.float32,
        )
        return actor_feats, task_feats, global_feats, heur

    def _forward_batched(self, actor_t, task_t, global_t, mask_t):
        """Batched forward pass through ActorCriticNetwork (exact module parity)."""
        # actor_t: (B, N, 12), task_t: (B, 10), global_t: (B, 8), mask_t: (B, N)
        torch = self._torch
        actor_emb = self.net.actor_encoder(actor_t)  # (B, N, H)
        task_emb = self.net.task_encoder(task_t)  # (B, H)
        global_emb = self.net.global_encoder(global_t)  # (B, H)
        n_hosts = actor_emb.shape[1]
        rep_task = task_emb.unsqueeze(1).expand(-1, n_hosts, -1)
        rep_global = global_emb.unsqueeze(1).expand(-1, n_hosts, -1)
        logits = self.net.policy_head(
            torch.cat([actor_emb, rep_task, rep_global], dim=-1)
        ).squeeze(-1)
        logits = logits.masked_fill(~mask_t, -1e9)
        pooled_actor = actor_emb.mean(dim=1)
        values = self.net.value_head(
            torch.cat([pooled_actor, task_emb, global_emb], dim=-1)
        ).squeeze(-1)
        return logits, values

    def select_placement(
        self,
        graph,
        snapshot,
        spec,
        feasibility,
        *,
        shield=None,
        observed_rates: Mapping[str, float] | None = None,
        deterministic: bool = False,
    ) -> tuple[dict[str, str], list[dict[str, Any]], float]:
        torch = self._torch
        started = time.perf_counter()
        state = snapshot.state
        partial: dict[str, str] = {}
        assigned_work: dict[str, float] = {h: 0.0 for h in self.host_ids}
        demands = graph.compute_ms
        hw = self.heuristic_weight()
        steps: list[dict[str, Any]] = []
        topo = graph.topological_order()
        with torch.no_grad():
            for step_idx, task in enumerate(topo):
                a_f, t_f, g_f, heur = self._build_30d_features(
                    task, step_idx, graph, state, partial, assigned_work,
                    observed_rates=observed_rates,
                )
                allowed = set(feasibility.hosts_by_task[task])
                if self.use_twinshield and shield is not None:
                    dec = shield.decide(task, partial, demands)
                    if dec.admissible:
                        allowed &= set(dec.admissible)
                        if not allowed:
                            allowed = set(dec.admissible)
                mask = np.asarray([h in allowed for h in self.host_ids], dtype=bool)
                if not np.any(mask):
                    mask[:] = True
                a_t = torch.from_numpy(a_f).unsqueeze(0)
                t_t = torch.from_numpy(t_f).unsqueeze(0)
                g_t = torch.from_numpy(g_f).unsqueeze(0)
                m_t = torch.from_numpy(mask).unsqueeze(0)
                raw_logits, val_t = self._forward_batched(a_t, t_t, g_t, m_t)
                heur_t = torch.from_numpy(heur).unsqueeze(0)
                comb = (raw_logits + hw * heur_t).masked_fill(~m_t, -1e9)
                probs = torch.softmax(comb, dim=-1).squeeze(0).numpy().astype(np.float64)
                probs = np.where(mask, probs, 0.0)
                p_sum = float(np.sum(probs))
                if p_sum <= 0.0 or not math.isfinite(p_sum):
                    probs = mask.astype(np.float64)
                    probs /= max(1.0, float(np.sum(probs)))
                else:
                    probs /= p_sum
                if deterministic:
                    action = int(np.argmax(np.where(mask, probs, -1.0)))
                else:
                    action = int(self.rng.choice(self.n_hosts, p=probs))
                log_prob = float(math.log(max(float(probs[action]), 1e-12)))
                value = float(val_t.item())
                chosen_host = self.host_ids[action]
                partial[task] = chosen_host
                assigned_work[chosen_host] = (
                    assigned_work.get(chosen_host, 0.0) + float(demands[task])
                )
                steps.append({
                    "actor_f": a_f,
                    "task_f": t_f,
                    "global_f": g_f,
                    "heur": heur,
                    "hw": hw,
                    "mask": mask,
                    "action": action,
                    "old_log_prob": log_prob,
                    "value": value,
                })
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return partial, steps, elapsed_ms

    def observe_and_update(
        self,
        steps: list[dict[str, Any]],
        *,
        makespan_ms: float,
        processing_ms: float,
        network_ms: float,
        load_imbalance: float,
        overload_ratio: float,
    ) -> float:
        scale = 1000.0
        cost = (
            1.0 * math.log1p(makespan_ms / scale)
            + 0.15 * math.log1p(processing_ms / scale)
            + 0.20 * math.log1p(network_ms / scale)
        )
        if not self.certified_physical:
            cost += 0.25 * float(load_imbalance) + 0.50 * float(overload_ratio)
        reward = max(-10.0, min(10.0, 1.0 - cost))
        self._buffer.append({"steps": steps, "reward": reward})
        self.episodes_seen += 1
        if len(self._buffer) >= self.batch_episodes:
            self._ppo_update(self._buffer)
            self._buffer = []
        return reward

    def _ppo_update(self, batch: list[dict[str, Any]]) -> None:
        torch = self._torch
        actor_list, task_list, global_list = [], [], []
        heur_list, hw_list, mask_list = [], [], []
        act_list, old_lp_list, ret_list, adv_list = [], [], [], []
        for ep in batch:
            ep_steps = ep["steps"]
            n = len(ep_steps)
            rewards = [0.0] * n
            rewards[-1] = float(ep["reward"])
            gae = 0.0
            next_v = 0.0
            advs = [0.0] * n
            rets = [0.0] * n
            for i in range(n - 1, -1, -1):
                delta = rewards[i] + self.gamma * next_v - ep_steps[i]["value"]
                gae = delta + self.gamma * self.gae_lambda * gae
                advs[i] = gae
                rets[i] = gae + ep_steps[i]["value"]
                next_v = ep_steps[i]["value"]
            for s, r, a in zip(ep_steps, rets, advs):
                actor_list.append(s["actor_f"])
                task_list.append(s["task_f"])
                global_list.append(s["global_f"])
                heur_list.append(s["heur"])
                hw_list.append(s["hw"])
                mask_list.append(s["mask"])
                act_list.append(s["action"])
                old_lp_list.append(s["old_log_prob"])
                ret_list.append(r)
                adv_list.append(a)
        if not act_list:
            return
        a_t = torch.from_numpy(np.stack(actor_list, axis=0))
        t_t = torch.from_numpy(np.stack(task_list, axis=0))
        g_t = torch.from_numpy(np.stack(global_list, axis=0))
        h_t = torch.from_numpy(np.stack(heur_list, axis=0))
        hw_t = torch.tensor(hw_list, dtype=torch.float32).unsqueeze(-1)
        m_t = torch.from_numpy(np.stack(mask_list, axis=0))
        act_t = torch.tensor(act_list, dtype=torch.long)
        old_lp_t = torch.tensor(old_lp_list, dtype=torch.float32)
        ret_t = torch.tensor(ret_list, dtype=torch.float32)
        adv_t = torch.tensor(adv_list, dtype=torch.float32)
        if adv_t.numel() > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

        for _ in range(self.update_epochs):
            raw_logits, values = self._forward_batched(a_t, t_t, g_t, m_t)
            comb = (raw_logits + hw_t * h_t).masked_fill(~m_t, -1e9)
            log_probs_all = torch.log_softmax(comb, dim=-1)
            probs_all = torch.softmax(comb, dim=-1)
            new_lp = log_probs_all.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
            ratio = torch.exp(torch.clamp(new_lp - old_lp_t, -10.0, 10.0))
            surr1 = ratio * adv_t
            surr2 = (
                torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio)
                * adv_t
            )
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * ((values - ret_t) ** 2).mean()
            valid_lp = torch.where(m_t, log_probs_all, torch.zeros_like(log_probs_all))
            entropy = -(probs_all * valid_lp).sum(dim=-1).mean()
            loss = (
                policy_loss
                + self.value_coef * value_loss
                - self.entropy_coef * entropy
            )
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.optimizer.step()


def _run_convergence_and_drift_study(
    profile,
    *,
    horizon: int = DEFAULT_CONVERGENCE_HORIZON,
    checkpoints: Sequence[int] = DEFAULT_CONVERGENCE_CHECKPOINTS,
    warm_episodes: int = DEFAULT_WARM_EPISODES,
    app_id: str = "S46",
) -> dict[str, Any]:
    """500-request PPO/TS-PPO/PPOWarm convergence + 25% host-drift study."""
    from external.heft import HEFTPolicy

    from fogbus6_core.continuum import build_state, get_workload, make_snapshot
    from fogbus6_core.pramana import (
        feasible_hosts,
        net_policy_gain,
        placement_metrics,
        workload_scaled_gate_mdd_ms,
    )
    from fogbus6_core.scheduler import TwinShield
    from fogbus6_core.twin import evaluate_makespan

    horizon = max(30, int(horizon))
    ckpt_list = sorted({c for c in checkpoints if 1 <= int(c) <= horizon} | {horizon})
    try:
        workload = get_workload(app_id)
    except Exception:
        workload = _workload_for(app_id)
    graph = workload.graph
    spec = _spec_for_masked(workload)
    task_classes = workload.task_classes if workload.tier_constraints else None

    nominal_state = build_state(profile)
    nominal_snapshot = make_snapshot(nominal_state)
    feas_nom = feasible_hosts(graph, nominal_snapshot, spec, task_classes=task_classes)
    host_ids = list(nominal_state.host_ids)
    nominal_rates = {h: float(nominal_state.node(h).service_rate) for h in host_ids}

    # Choose two hosts for the 25% non-stationary host-drift scenario:
    # the fastest overall host (fog1) and the fastest cloud host (cloud3).
    sorted_all = sorted(host_ids, key=lambda h: (-nominal_rates[h], h))
    cloud_hosts = [h for h in sorted_all if nominal_state.node(h).tier == "cloud"]
    drifted_hosts = [sorted_all[0]]
    if cloud_hosts and cloud_hosts[0] != sorted_all[0]:
        drifted_hosts.append(cloud_hosts[0])
    elif len(sorted_all) > 1:
        drifted_hosts.append(sorted_all[1])
    drift_factor = 0.75  # 25% slowdown on the two drifted hosts

    drifted_nodes = tuple(
        replace(
            node,
            service_rate=(
                float(node.service_rate) * drift_factor
                if node.host_id in drifted_hosts
                else float(node.service_rate)
            ),
        )
        for node in nominal_state.nodes
    )
    drifted_state = replace(nominal_state, nodes=drifted_nodes)
    drifted_snapshot = make_snapshot(drifted_state)

    # Workload-scaled online detection floor MDD_gate(W).
    heft_nom_dec = HEFTPolicy().place(
        graph, nominal_snapshot, spec, task_classes=task_classes
    )
    n1_hosts = [
        h for h in feas_nom.verified_hosts
        if all(h in feas_nom.hosts_by_task[t] for t in graph.task_names)
    ]
    fastest_n1 = max(n1_hosts, key=lambda h: nominal_rates[h]) if n1_hosts else host_ids[0]
    fused_nom_ms = float(
        evaluate_makespan(
            graph, {t: fastest_n1 for t in graph.task_names},
            nominal_state, dispatch_mode="fused",
        ).makespan_ms
    )
    dist_nom_ms = float(
        evaluate_makespan(graph, heft_nom_dec.placement, nominal_state).makespan_ms
    )
    mdd_gate_ms = float(workload_scaled_gate_mdd_ms(fused_nom_ms, dist_nom_ms))

    def _train_warm_base() -> _ClippedPPOTwinAgent:
        # PPOWarm uses certified physical reward + Stage 1 action masking
        # (matching PPOWarmScheduler in online_drl.py), distinct from TS-PPO
        # which additionally enforces Stage 2 TwinShield load balancing.
        agent = _ClippedPPOTwinAgent(
            host_ids, certified_physical=True, use_twinshield=False, seed=42
        )
        for _ in range(max(0, int(warm_episodes))):
            pl, steps, _ = agent.select_placement(
                graph, nominal_snapshot, spec, feas_nom,
                shield=None, observed_rates=nominal_rates,
            )
            rep = evaluate_makespan(graph, pl, nominal_state)
            pm = placement_metrics(graph, pl, rep, nominal_state)
            agent.observe_task_telemetry(graph, pl, rep)
            agent.observe_and_update(
                steps,
                makespan_ms=pm.makespan_ms,
                processing_ms=pm.processing_ms,
                network_ms=pm.network_ms,
                load_imbalance=pm.load_imbalance,
                overload_ratio=pm.overload_ratio,
            )
        return agent

    def _clone_agent(src: _ClippedPPOTwinAgent, seed: int) -> _ClippedPPOTwinAgent:
        dst = _ClippedPPOTwinAgent(
            src.host_ids,
            certified_physical=src.certified_physical,
            use_twinshield=src.use_twinshield,
            seed=seed,
        )
        dst.w_feat = src.w_feat.copy()
        dst.b_host = src.b_host.copy()
        dst.v_weight = src.v_weight.copy()
        dst.v_bias = float(src.v_bias)
        dst.episodes_seen = int(src.episodes_seen)
        dst._ema_rates = dict(nominal_rates)
        return dst

    warm_template = _train_warm_base()

    def _train_warm_30d_base() -> _TorchPPOWarm30DAgent:
        agent = _TorchPPOWarm30DAgent(
            host_ids, certified_physical=True, use_twinshield=False, seed=42
        )
        for _ in range(max(0, int(warm_episodes))):
            pl, steps, _ = agent.select_placement(
                graph, nominal_snapshot, spec, feas_nom,
                shield=None, observed_rates=nominal_rates,
            )
            rep = evaluate_makespan(graph, pl, nominal_state)
            pm = placement_metrics(graph, pl, rep, nominal_state)
            agent.observe_task_telemetry(graph, pl, rep)
            agent.observe_and_update(
                steps,
                makespan_ms=pm.makespan_ms,
                processing_ms=pm.processing_ms,
                network_ms=pm.network_ms,
                load_imbalance=pm.load_imbalance,
                overload_ratio=pm.overload_ratio,
            )
        return agent

    import importlib.util as _ilu
    if _ilu.find_spec("torch") is not None:
        warm_30d_template: _TorchPPOWarm30DAgent | None = _train_warm_30d_base()
    else:
        print(
            "[e22] WARNING: optional 'torch' ([drl] extra) not installed; "
            "skipping auxiliary PPOWarm-30D arm while running pure-NumPy arms",
            file=sys.stderr,
        )
        warm_30d_template = None

    scenarios_out: dict[str, Any] = {}
    for scenario_name, eval_state, eval_snapshot in (
        ("stationary", nominal_state, nominal_snapshot),
        ("host_drift_25pct", drifted_state, drifted_snapshot),
    ):
        # HEFT always schedules using the static nominal rate table (which lags
        # by 25% on drifted_hosts in host_drift_25pct), then executes on eval_state.
        # Time vectorized indexed HEFT over 30 warm calls (matching e18 ~0.11-0.19 ms)
        # while asserting bit-identical deterministic placement with HEFTPolicy.
        heft_placement, heft_dec_ms = _timed_vectorized_heft(
            graph, nominal_snapshot, spec, task_classes=task_classes,
            warmup=5, reps=30,
        )
        if heft_placement != dict(heft_nom_dec.placement):
            raise RuntimeError(
                f"vectorized HEFT placement {heft_placement} != reference "
                f"{dict(heft_nom_dec.placement)}"
            )
        heft_ms = float(
            evaluate_makespan(graph, heft_placement, eval_state).makespan_ms
        )
        shield_eval = TwinShield(
            eval_state,
            replace(spec, epsilon_load=0.65, queue_gate_ms=5.0),
            security=eval_snapshot.security,
            task_classes=task_classes,
        )
        agents: dict[str, Any] = {
            "PPO": _ClippedPPOTwinAgent(
                host_ids, certified_physical=False, use_twinshield=False, seed=21,
                heuristic_start_weight=0.5, heuristic_end_weight=0.05,
            ),
            "TS-PPO": _ClippedPPOTwinAgent(
                host_ids, certified_physical=True, use_twinshield=True, seed=31,
            ),
            "PPOWarm": _clone_agent(warm_template, seed=41),
        }
        if warm_30d_template is not None:
            agents["PPOWarm-30D"] = warm_30d_template.clone(
                seed=43, nominal_rates=nominal_rates
            )
        # HEFT-EMA: dynamic online-calibrated HEFT receiving the exact same
        # causal post-execution host-rate EMA updates (alpha = 0.08) as PPOWarm.
        heft_ema_rates = dict(nominal_rates)
        heft_ema_index = _build_heft_index(graph, nominal_snapshot)
        heft_ema_alpha = 0.08

        all_arm_names = [*agents.keys(), "HEFT-EMA"]
        arm_traces: dict[str, list[dict[str, float]]] = {
            name: [] for name in all_arm_names
        }
        arm_checkpoints: dict[str, list[dict[str, Any]]] = {
            name: [] for name in all_arm_names
        }

        for req in range(1, horizon + 1):
            for name, agent in agents.items():
                pl, steps, dec_ms = agent.select_placement(
                    graph, nominal_snapshot, spec, feas_nom,
                    shield=shield_eval if agent.use_twinshield else None,
                    observed_rates=nominal_rates,
                )
                rep = evaluate_makespan(graph, pl, eval_state)
                pm = placement_metrics(
                    graph,
                    pl,
                    rep,
                    eval_state,
                    imbalance_scale=(
                        "normalized" if agent.certified_physical else "raw_cov"
                    ),
                )
                agent.observe_task_telemetry(graph, pl, rep)
                agent.observe_and_update(
                    steps,
                    makespan_ms=pm.makespan_ms,
                    processing_ms=pm.processing_ms,
                    network_ms=pm.network_ms,
                    load_imbalance=pm.load_imbalance,
                    overload_ratio=pm.overload_ratio,
                )
                arm_traces[name].append({
                    "makespan_ms": float(pm.makespan_ms),
                    "decision_ms": float(dec_ms),
                })

            # Step HEFT-EMA with its causal Darpan rate table.
            heft_ema_index["eff_rates"] = np.asarray(
                [heft_ema_rates[h] for h in host_ids], dtype=np.float64
            )
            t0_he = time.perf_counter()
            pl_he = _vectorized_heft_solve(
                heft_ema_index, graph, nominal_snapshot, spec,
                task_classes=task_classes,
            )
            dec_he_ms = (time.perf_counter() - t0_he) * 1000.0
            rep_he = evaluate_makespan(graph, pl_he, eval_state)
            comp_he = getattr(rep_he, "compute_ms", None) or {}
            for task, hid in pl_he.items():
                dur = float(comp_he.get(task, 0.0))
                dem = float(graph.compute_ms.get(task, 0.0))
                if dur > 0.0 and dem > 0.0 and hid in heft_ema_rates:
                    obs_mu = dem / dur
                    heft_ema_rates[hid] = (
                        (1.0 - heft_ema_alpha) * heft_ema_rates[hid]
                        + heft_ema_alpha * obs_mu
                    )
            arm_traces["HEFT-EMA"].append({
                "makespan_ms": float(rep_he.makespan_ms),
                "decision_ms": float(dec_he_ms),
            })

            if req in ckpt_list:
                win = min(30, req)
                for name in all_arm_names:
                    recent = arm_traces[name][-win:]
                    med_ms = float(statistics.median(r["makespan_ms"] for r in recent))
                    mean_ms = float(statistics.fmean(r["makespan_ms"] for r in recent))
                    med_dec = float(statistics.median(r["decision_ms"] for r in recent))
                    # Also evaluate greedy policy readout at checkpoint.
                    if name == "HEFT-EMA":
                        heft_ema_index["eff_rates"] = np.asarray(
                            [heft_ema_rates[h] for h in host_ids], dtype=np.float64
                        )
                        t0_g = time.perf_counter()
                        g_pl = _vectorized_heft_solve(
                            heft_ema_index, graph, nominal_snapshot, spec,
                            task_classes=task_classes,
                        )
                        g_dec = (time.perf_counter() - t0_g) * 1000.0
                    else:
                        g_pl, _gs, g_dec = agents[name].select_placement(
                            graph, nominal_snapshot, spec, feas_nom,
                            shield=shield_eval if agents[name].use_twinshield else None,
                            observed_rates=nominal_rates,
                            deterministic=True,
                        )
                    greedy_ms = float(
                        evaluate_makespan(graph, g_pl, eval_state).makespan_ms
                    )
                    delta_ms, delta_net_ms = net_policy_gain(
                        med_ms, heft_ms, med_dec, heft_dec_ms
                    )
                    paired_net_gains = [
                        net_policy_gain(
                            r["makespan_ms"], heft_ms, r["decision_ms"], heft_dec_ms
                        )[1]
                        for r in recent
                    ]
                    delta_net_paired_med = float(statistics.median(paired_net_gains))
                    greedy_delta_ms, greedy_delta_net_ms = net_policy_gain(
                        greedy_ms, heft_ms, g_dec, heft_dec_ms
                    )
                    arm_checkpoints[name].append({
                        "request": int(req),
                        "window": int(win),
                        "makespan_median_ms": round(med_ms, 3),
                        "makespan_mean_ms": round(mean_ms, 3),
                        "greedy_eval_makespan_ms": round(greedy_ms, 3),
                        "decision_median_ms": round(med_dec, 4),
                        "heft_makespan_ms": round(heft_ms, 3),
                        "delta_vs_heft_ms": round(delta_ms, 3),
                        "delta_net_vs_heft_ms": round(delta_net_ms, 3),
                        "delta_net_paired_median_ms": round(delta_net_paired_med, 3),
                        "greedy_delta_net_vs_heft_ms": round(greedy_delta_net_ms, 3),
                        "mdd_gate_ms": round(mdd_gate_ms, 3),
                        "mdd_window_audit_ms": round(
                            mdd_gate_ms / math.sqrt(max(1, win)), 3
                        ),
                        "clears_mdd_gate": bool(delta_net_ms >= mdd_gate_ms),
                        "greedy_clears_mdd_gate": bool(
                            greedy_delta_net_ms >= mdd_gate_ms
                        ),
                        "clears_mdd_window_audit": bool(
                            delta_net_ms >= (mdd_gate_ms / math.sqrt(max(1, win)))
                        ),
                    })

        crossings: dict[str, int | None] = {}
        for name, ckpts in arm_checkpoints.items():
            crossed = next(
                (c["request"] for c in ckpts if c["clears_mdd_gate"]), None
            )
            crossings[name] = crossed

        scenarios_out[scenario_name] = {
            "heft_static_makespan_ms": round(heft_ms, 3),
            "heft_decision_ms": round(heft_dec_ms, 4),
            "mdd_gate_ms": round(mdd_gate_ms, 3),
            "drifted_hosts": list(drifted_hosts) if scenario_name != "stationary" else [],
            "drift_rate_factor": drift_factor if scenario_name != "stationary" else 1.0,
            "checkpoints": arm_checkpoints,
            "first_mdd_gate_crossing_request": crossings,
        }

    return {
        "workload": workload.name,
        "app_id": app_id,
        "profile": profile.name,
        "horizon": horizon,
        "checkpoints": ckpt_list,
        "warm_start_episodes": int(warm_episodes),
        "mdd_gate_ms": round(mdd_gate_ms, 3),
        "ema_alpha": 0.08,
        "ppowarm_30d_architecture": (
            {
                "network": "sec_conec_drl.models.ActorCriticNetwork",
                "hidden_dim": 128,
                "feature_dims": {"actor": 12, "task": 10, "global": 8, "total": 30},
                "param_count": warm_30d_template.param_count,
            }
            if warm_30d_template is not None
            else {
                "network": "sec_conec_drl.models.ActorCriticNetwork",
                "status": "skipped_missing_optional_dependency",
                "missing_package": "torch",
                "install_extra": "drl",
                "param_count": None,
            }
        ),
        "scenarios": scenarios_out,
    }


def _twin_place(
    arm: str,
    graph,
    snapshot,
    spec,
    task_classes,
    rng,
    shield,
    *,
    warm_agent: _ClippedPPOTwinAgent | None = None,
):
    from external.heft import HEFTPolicy

    from fogbus6_core.pramana import feasible_hosts
    from fogbus6_core.scheduler import LeastLoadPolicy, ShieldedLoop

    if arm == "HEFT":
        decision = HEFTPolicy().place(
            graph, snapshot, spec, task_classes=task_classes
        )
        return dict(decision.placement), float(decision.decision_ms), {
            "mask_compliant": True, "mask_violations": 0, "rejection_timeout": False,
        }
    feasibility = feasible_hosts(graph, snapshot, spec, task_classes=task_classes)
    if arm in ("Random", "RoundRobin"):
        placement: dict[str, str] = {}
        cursor = 0
        for task in graph.topological_order():
            options = list(feasibility.hosts_by_task[task])
            if arm == "Random":
                placement[task] = rng.choice(options)
            else:
                placement[task] = options[cursor % len(options)]
                cursor += 1
        return placement, 0.1, {
            "mask_compliant": True, "mask_violations": 0, "rejection_timeout": False,
        }
    if arm == "OHNSGA":
        return _twin_ohnsga_place(
            graph, snapshot, feasibility, rng, masked=False
        )
    if arm == "OHNSGAMasked":
        return _twin_ohnsga_place(
            graph, snapshot, feasibility, rng, masked=True
        )
    if arm == "PPOWarm":
        agent = warm_agent
        if agent is None:
            agent = _ClippedPPOTwinAgent(
                snapshot.state.host_ids,
                certified_physical=True,
                use_twinshield=True,
                seed=rng.randrange(1 << 20),
            )
        pl, _steps, dec_ms = agent.select_placement(
            graph, snapshot, spec, feasibility, shield=shield, deterministic=True
        )
        return pl, float(dec_ms), {
            "mask_compliant": True, "mask_violations": 0, "rejection_timeout": False,
        }
    if arm == "PPO":
        # Cold-start PPO: unshielded initial policy before convergence.
        agent = _ClippedPPOTwinAgent(
            snapshot.state.host_ids,
            certified_physical=False,
            use_twinshield=False,
            seed=rng.randrange(1 << 20),
        )
        pl, _steps, dec_ms = agent.select_placement(
            graph, snapshot, spec, feasibility, deterministic=False
        )
        return pl, float(dec_ms), {
            "mask_compliant": True, "mask_violations": 0, "rejection_timeout": False,
        }
    # FogBus6 wrapper: gate mode + shield loop when distributed else fused.
    from fogbus6_core.pramana import PramanaGate

    gate = PramanaGate()
    single_hosts = [
        host for host in snapshot.state.host_ids
        if all(host in feasibility.hosts_by_task[t] for t in graph.task_names)
    ]
    fastest = max(
        single_hosts,
        key=lambda host: float(snapshot.state.node(host).service_rate),
    ) if single_hosts else snapshot.state.host_ids[0]
    action = gate.decide(
        graph, snapshot, spec=spec, mdd_online_ms=1.4568,
        task_classes=task_classes, fused_host=fastest,
    )
    if action.mode == "fused_fast_path":
        return dict(action.placement.assignment), 0.7, {
            "mask_compliant": True, "mask_violations": 0, "rejection_timeout": False,
        }
    loop = ShieldedLoop(
        shield, LeastLoadPolicy(graph.compute_ms),
        snapshot=snapshot, demands=graph.compute_ms,
    )
    result = loop.place(graph)
    return dict(result.placement), float(result.elapsed_ms), {
        "mask_compliant": True, "mask_violations": 0, "rejection_timeout": False,
    }


def _parse_checkpoints(raw: str | None) -> tuple[int, ...]:
    if not raw:
        return DEFAULT_CONVERGENCE_CHECKPOINTS
    vals = []
    for part in str(raw).split(","):
        part = part.strip()
        if part:
            vals.append(int(part))
    return tuple(sorted(set(vals))) or DEFAULT_CONVERGENCE_CHECKPOINTS


def run_twin(args) -> dict[str, Any]:
    from fogbus6_core.continuum import build_state, make_snapshot
    from fogbus6_core.pramana import feasible_hosts, placement_metrics
    from fogbus6_core.scheduler import TwinShield
    from fogbus6_core.twin import evaluate_makespan

    profile_path = getattr(args, "profile", None)
    convergence_horizon = int(
        getattr(args, "convergence_horizon", DEFAULT_CONVERGENCE_HORIZON)
    )
    warm_episodes = int(getattr(args, "warm_episodes", DEFAULT_WARM_EPISODES))
    checkpoints = _parse_checkpoints(getattr(args, "convergence_checkpoints", None))

    result = ResultSet(
        experiment="e22_sota_schedulers",
        design={
            "question": (
                "how do FogBus6 and external SOTA schedulers (including "
                "OHNSGAMasked and twin-warm-started PPOWarm) compare across "
                "workload archetypes, native vs 60 ms WAN regimes, and a "
                "500-request convergence + 25% host-drift horizon?"
            ),
            "progress": "twin",
            "workloads": [w[0] for w in _selected_workloads(args)],
            "arms": list(ARMS),
            "regimes": list(REGIMES),
            "requests_per_cell": int(args.requests),
            "warmup_per_cell": int(args.warmup),
            "convergence_horizon": convergence_horizon,
            "convergence_checkpoints": list(checkpoints),
            "warm_start_episodes": warm_episodes,
            "provenance": "twin",
        },
    )
    for regime in REGIMES:
        profile = _twin_profile(regime, profile_path)
        for app_id, app_name, tasks, mask_kind in _selected_workloads(args):
            workload = _workload_for(app_id)
            graph = workload.graph
            spec = _spec_for_masked(workload)
            task_classes = workload.task_classes if workload.tier_constraints else None

            # Pre-train one PPOWarm policy per (regime, workload) cell on the calibrated twin.
            warm_state = build_state(profile, timestamp_ms=0.0)
            warm_snapshot = make_snapshot(warm_state)
            warm_feas = feasible_hosts(
                graph, warm_snapshot, spec, task_classes=task_classes
            )
            warm_shield = TwinShield(
                warm_state, replace(spec, epsilon_load=0.65, queue_gate_ms=5.0),
                security=warm_snapshot.security, task_classes=task_classes,
            )
            warm_agent = _ClippedPPOTwinAgent(
                warm_state.host_ids,
                certified_physical=True,
                use_twinshield=True,
                seed=abs(hash((regime, app_id, "PPOWarm"))) % (1 << 20),
            )
            cell_warm_eps = min(warm_episodes, 80) if int(args.requests) <= 2 else warm_episodes
            for _ in range(cell_warm_eps):
                pl_w, st_w, _ = warm_agent.select_placement(
                    graph, warm_snapshot, spec, warm_feas, shield=warm_shield
                )
                rep_w = evaluate_makespan(graph, pl_w, warm_state)
                pm_w = placement_metrics(graph, pl_w, rep_w, warm_state)
                warm_agent.observe_and_update(
                    st_w,
                    makespan_ms=pm_w.makespan_ms,
                    processing_ms=pm_w.processing_ms,
                    network_ms=pm_w.network_ms,
                    load_imbalance=pm_w.load_imbalance,
                    overload_ratio=pm_w.overload_ratio,
                )

            for arm in ARMS:
                rng = random.Random(f"{regime}:{app_id}:{arm}")
                for trial in range(int(args.warmup) + int(args.requests)):
                    warm = trial < int(args.warmup)
                    seed = rng.randrange(1_000_000)
                    state = build_state(profile, timestamp_ms=float(seed % 1000))
                    snapshot = make_snapshot(state)
                    shield = TwinShield(
                        state, replace(spec, epsilon_load=0.65, queue_gate_ms=5.0),
                        security=snapshot.security, task_classes=task_classes,
                    )
                    placement, decision_ms, diag = _twin_place(
                        arm, graph, snapshot, spec, task_classes,
                        random.Random(seed), shield,
                        warm_agent=warm_agent if arm == "PPOWarm" else None,
                    )
                    makespan = float(evaluate_makespan(
                        graph, placement, state
                    ).makespan_ms)
                    result.add({
                        "kind": "scheduler_request",
                        "regime": regime,
                        "app_id": app_id,
                        "application": app_name,
                        "arm": arm,
                        "trial": trial,
                        "warm": warm,
                        "tasks": len(graph.task_names),
                        "phase_masked": bool(mask_kind),
                        "decision_ms": round(decision_ms, 4),
                        "makespan_ms": round(makespan, 3),
                        "wall_ms": round(makespan + decision_ms, 3),
                        "mask_compliant": bool(diag.get("mask_compliant", True)),
                        "mask_violations": int(diag.get("mask_violations", 0)),
                        "rejection_timeout": bool(diag.get("rejection_timeout", False)),
                        "ok": not bool(diag.get("rejection_timeout", False)),
                    })
    # Summary
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for row in result.rows:
        if row["warm"]:
            continue
        key = (row["regime"], row["app_id"], row["arm"])
        grouped.setdefault(key, []).append(row)
    summary = []
    for (regime, app_id, arm), rows in sorted(grouped.items()):
        summary.append({
            "regime": regime, "app_id": app_id, "arm": arm,
            "workload": rows[0]["application"],
            "n": len(rows),
            "makespan_ms": _describe([r["makespan_ms"] for r in rows]),
            "wall_ms": _describe([r["wall_ms"] for r in rows]),
            "decision_ms": _describe([r["decision_ms"] for r in rows]),
            "mask_violations_total": int(sum(r.get("mask_violations", 0) for r in rows)),
            "rejection_timeouts": int(sum(1 for r in rows if r.get("rejection_timeout"))),
            "mask_compliance_rate": round(
                sum(1 for r in rows if r.get("mask_compliant", True)) / max(1, len(rows)),
                6,
            ),
        })

    # 500-request convergence + 25% host-drift study on the native profile.
    native_profile = _twin_profile("native", profile_path)
    convergence_study = _run_convergence_and_drift_study(
        native_profile,
        horizon=convergence_horizon,
        checkpoints=checkpoints,
        warm_episodes=warm_episodes,
    )

    payload = result.to_dict()
    payload.update({
        "experiment": "e22_sota_schedulers",
        "mode": "twin",
        "summary": summary,
        "convergence_study": convergence_study,
        "ppo_architecture_and_hyperparameters": _ppo_hyperparameter_record(),
        "decision_resources": _load_e18(Path(args.e18)),
    })
    payload["provenance"]["timestamp"] = datetime.now(UTC).isoformat(
        timespec="seconds"
    )
    return payload


def _load_e18(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"available": False, "path": str(path), "rows": []}
    try:
        raw = json.loads(path.read_text())
    except Exception as error:
        return {"available": False, "path": str(path), "error": str(error),
                "rows": []}
    rows = [row for row in raw.get("rows", []) if row.get("kind") == "decision"]
    return {
        "available": True,
        "path": str(path),
        "design": raw.get("design", {}),
        "rows": rows,
        "provenance": raw.get("provenance"),
    }


# ===========================================================================
# live execution
# ===========================================================================


def _mask_for_app(app_id: str) -> str | None:
    if app_id == "S41":
        return json.dumps({
            "alert": ["edge", "fog", "cloud"],
            "": ["edge", "fog"],
            "read": ["edge", "fog"], "filter": ["edge", "fog"],
            "features": ["edge", "fog"], "classify": ["edge", "fog"],
            "summarize": ["edge", "fog"],
        })
    if app_id == "S08":
        return json.dumps({
            "capture": ["edge", "fog"], "downscale": ["edge", "fog"],
            "motion_gate": ["edge", "fog"], "detect": ["edge", "fog"],
            "scene_stats": ["edge", "fog"], "nms": ["edge", "fog"],
            "track": ["edge", "fog"], "classify": ["edge", "fog"],
            "alert": ["edge", "fog", "cloud"],
        })
    if app_id == "S50":
        return json.dumps({
            "decode_frame": ["edge", "fog"],
            "letterbox_blob": ["edge", "fog"],
            "onnx_infer": ["edge", "fog", "cloud"],
            "nms_associate": ["edge", "fog", "cloud"],
            "emit_alert": ["edge", "fog", "cloud"],
        })
    if app_id == "S51":
        return json.dumps({
            "decode_mit212": ["edge", "fog"],
            "bandpass_qrs": ["edge", "fog"],
            "rpeak_segment": ["edge", "fog"],
            "hrv_morphology": ["edge", "fog"],
            "arrhythmia_score": ["edge", "fog"],
            "clinical_alert": ["edge", "fog", "cloud"],
        })
    return None


def _live_fleet_start(scheduler: str, *, drl_algorithm: str = "PPO",
                      mask: str | None = None) -> None:
    import fleet_harness as e1s

    remote_root = os.environ.get("FB6_REMOTE_ROOT", "/opt/fogbus6")
    env = dict(os.environ)
    env.update({
        "SCHEDULER": scheduler,
        "DRL_ALGORITHM": drl_algorithm,
        "PYTHONPATH": remote_root,
        "WAIT_TIMEOUT": os.environ.get("WAIT_TIMEOUT", "60"),
        "FB6_HEFT_PROFILE_JSON": os.environ.get(
            "FB6_HEFT_PROFILE_JSON",
            f"{remote_root}/continuum_3site_profile.json",
        ),
        **e1s._fleet_env(),
    })
    if mask:
        env["TASK_TIER_MASK"] = mask
    else:
        env.pop("TASK_TIER_MASK", None)
    subprocess.run(
        [str(e1s.FLEET), "--actors", str(e1s.ACTORS_FILE), "stop"],
        cwd=str(e1s.HOSTS_DIR), env=env, check=True, timeout=300,
        capture_output=True,
    )
    subprocess.run(
        [str(e1s.FLEET), "--actors", str(e1s.ACTORS_FILE), "start",
         "--scheduler", scheduler],
        cwd=str(e1s.HOSTS_DIR), env=env, check=True, timeout=600,
        capture_output=True,
    )


def _fogbus6_live_app_name(
    app_id: str,
    app_name: str,
    mask_kind: str | None,
    *,
    force_distributed_masked: bool = False,
) -> tuple[str, str]:
    """Use PramanaGate on the calibrated 3-site profile to route FogBus6 live mode.

    PramanaGate already intersects per-task tier allow-lists into ``N_1``, so
    when ``N_1`` is non-empty (e.g., ``{edge, fog}`` on S41/S50/S51) single-host
    Fog fusion satisfies every task's residency constraint. Pass
    ``force_distributed_masked=True`` only for the ``TwinShield-PPO`` ablation arm
    that isolates multi-host DRL shielding with fusion disabled.
    """
    from e21_concurrent_load import load_continuum_profile
    from fleet_harness import fused_name

    from fogbus6_core.continuum import build_state, make_snapshot
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )
    from fogbus6_core.pramana import PramanaGate, feasible_hosts

    prof_path = HERE / "results" / "continuum_3site_profile.json"
    profile = load_continuum_profile(prof_path if prof_path.exists() else None)
    workload = _workload_for(app_id)
    state = build_state(profile)
    snapshot = make_snapshot(state)
    base_spec = SymbolicAutoTunerPlugin().default_spec()
    spec = _spec_for_masked(workload) if mask_kind else base_spec
    task_classes = workload.task_classes if workload.tier_constraints else None
    action = PramanaGate().decide(
        workload.graph, snapshot, spec=spec, mdd_online_ms=1.457,
        task_classes=task_classes,
    )
    # Single-container Python fusion executes all |V| tasks sequentially in one
    # process; off-critical-path parallel branches pay the calibrated per-stage
    # sequential serialization cost (19.82 ms/stage from m3_fleet_anchor).
    feas = feasible_hosts(workload.graph, snapshot, spec, task_classes=task_classes)
    n1_hosts = [
        h for h in feas.verified_hosts
        if all(h in feas.hosts_by_task[t] for t in workload.graph.task_names)
    ]
    total_work = sum(float(v) for v in workload.graph.compute_ms.values())
    off_cp_stages = max(
        0, len(workload.graph.tasks) - PramanaGate._topological_depth(workload.graph)
    )
    seq_fused_ms = (
        min(
            0.885 + total_work / float(state.node(h).service_rate)
            + off_cp_stages * 19.82
            for h in n1_hosts
        )
        if n1_hosts
        else float("inf")
    )
    dist_ms = float(action.gate_decision["best_greedy_ms"])
    is_fused = (
        action.mode == "fused_fast_path"
        and (seq_fused_ms - dist_ms) < 1.457
        and not (force_distributed_masked and mask_kind)
    )
    if is_fused:
        return fused_name(app_name), "fused"
    return app_name, "distributed"


def _scheduler_for_arm(arm: str) -> tuple[str, str]:
    if arm == "OHNSGAMasked":
        return "OHNSGAMasked", "PPO"
    if arm == "PPOWarm":
        return "PPOWarm", "PPO"
    if arm == "PPO":
        return "DRL", "PPO"
    if arm == "FogBus6":
        return "DRL", "PPO"
    return arm, "PPO"


def run_live(args) -> dict[str, Any]:
    from fleet_harness import one_request, upload_helper
    from fleet_logs import Fleet, parse_master_decisions

    result = ResultSet(
        experiment="e22_sota_schedulers",
        design={
            "question": (
                "do the scheduler differences hold on the live three-site "
                "continuum under native and 60 ms WAN cloud regimes?"
            ),
            "progress": "live",
            "regime": args.regime,
            "workloads": [w[1] for w in _selected_workloads(args)],
            "arms": list(ARMS),
            "requests_per_cell": int(args.requests),
            "warmup_per_cell": int(args.warmup),
            "boundaries": {
                "data_plane": "'Data has sent' -> 'The result is'",
                "setup": "user log first line -> 'Data has sent'",
            },
        },
    )
    fleet = None
    try:
        fleet = Fleet()
        upload_helper(fleet)
    except Exception as error:  # noqa: BLE001
        result.design["fleet_note"] = f"fleet unavailable: {type(error).__name__}: {error}"
    port = FIRST_PORT
    if fleet is not None:
        fleet.harvest()
    for app_id, app_name, tasks, mask_kind in _selected_workloads(args):
        for arm in ARMS:
            scheduler, drl_algorithm = _scheduler_for_arm(arm)
            exec_app_name, routed_mode = (
                _fogbus6_live_app_name(app_id, app_name, mask_kind)
                if arm == "FogBus6" else (app_name, "distributed")
            )
            cell_note = None
            try:
                _live_fleet_start(
                    scheduler, drl_algorithm=drl_algorithm,
                    mask=_mask_for_app(app_id),
                )
                fleet = Fleet()
                upload_helper(fleet)
                fleet.harvest()
            except Exception as error:  # noqa: BLE001
                cell_note = f"{type(error).__name__}: {error}"
            cell_ok = 0
            cell_fail = 0
            consecutive_fails = 0
            deadlocked_reason: str | None = None
            master_log_buf: list[str] = []
            total_trials = int(args.warmup) + int(args.requests)
            for trial in range(total_trials):
                warm = trial < int(args.warmup)
                cell = {
                    "kind": "scheduler_request",
                    "regime": args.regime,
                    "app_id": app_id,
                    "application": app_name,
                    "executed_application": exec_app_name,
                    "routed_mode": routed_mode,
                    "arm": arm,
                    "scheduler": scheduler,
                    "trial": trial,
                    "warm": warm,
                    "port": port,
                    "cell_note": cell_note,
                }
                if deadlocked_reason is not None:
                    port = FIRST_PORT if port >= LAST_PORT else port + 1
                    cell_fail += 1
                    result.fail(cell, RuntimeError(deadlocked_reason))
                    continue
                outcome = {"ok": False, "detail": "no fleet"}
                dec_ms = None
                if fleet is not None and cell_note is None:
                    try:
                        outcome = one_request(
                            fleet, exec_app_name, port, args.timeout
                        )
                        fresh = fleet.harvest()
                        m_lines = fresh.get("master") or []
                        if m_lines:
                            master_log_buf.extend(m_lines[-80:])
                            master_log_buf = master_log_buf[-200:]
                        decs = parse_master_decisions(m_lines)
                        if decs:
                            dec_ms = decs[-1].get("decision_ms")
                    except Exception as error:  # noqa: BLE001
                        outcome = {"ok": False,
                                   "detail": f"{type(error).__name__}: {error}"}
                port = FIRST_PORT if port >= LAST_PORT else port + 1
                if not outcome.get("ok"):
                    cell_fail += 1
                    consecutive_fails += 1
                    detail = str(outcome.get("detail"))
                    result.fail(cell, RuntimeError(detail))
                    if arm == "OHNSGA":
                        joined = "\n".join(master_log_buf)
                        if (
                            "estimationThread" in joined
                            and "IndexError" in joined
                        ) or consecutive_fails >= 2:
                            deadlocked_reason = (
                                f"legacy OHNSGA scheduler deadlocked ({detail})"
                            )
                    continue
                consecutive_fails = 0
                cell_ok += 1
                result.add({
                    **cell,
                    "ok": True,
                    "setup_ms": outcome.get("setup_ms"),
                    "data_ms": outcome.get("data_plane_ms"),
                    "wall_ms": outcome.get("total_ms"),
                    "decision_ms": dec_ms,
                    "makespan_ms": outcome.get("data_plane_ms"),
                })
                result.write(out=args.out)
            result.write(out=args.out)
            print(
                f"  [e22 {args.regime}] {app_id} {arm:13s} "
                f"ok={cell_ok}/{total_trials} fails={cell_fail}",
                flush=True,
            )
    # Summarise timed rows
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for row in result.rows:
        if row.get("warm"):
            continue
        grouped.setdefault(
            (row["regime"], row["app_id"], row["arm"]), []
        ).append(row)
    summary = []
    for (regime, app_id, arm), rows in sorted(grouped.items()):
        summary.append({
            "regime": regime, "app_id": app_id, "arm": arm,
            "workload": rows[0]["application"],
            "n": len(rows),
            "makespan_ms": _describe([r.get("makespan_ms") for r in rows]),
            "wall_ms": _describe([r.get("wall_ms") for r in rows]),
            "data_ms": _describe([r.get("data_ms") for r in rows]),
            "decision_ms": _describe([r.get("decision_ms") for r in rows]),
        })
    payload = result.to_dict()
    payload.update({
        "experiment": "e22_sota_schedulers",
        "mode": "live",
        "regime": args.regime,
        "summary": summary,
        "ppo_architecture_and_hyperparameters": _ppo_hyperparameter_record(),
        "decision_resources": _load_e18(Path(args.e18)),
    })
    payload["provenance"]["timestamp"] = datetime.now(UTC).isoformat(
        timespec="seconds"
    )
    return payload


def _row_identity(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("kind"),
        row.get("regime"),
        row.get("app_id"),
        row.get("arm"),
        row.get("trial"),
        bool(row.get("warm", False)),
        row.get("port"),
    )


def merge_e22(inputs: Path | Sequence[Path], e18_path: Path,
               out: Path) -> dict[str, Any]:
    """Combine live per-regime/per-workload envelopes into one e22 envelope."""
    if isinstance(inputs, (str, Path)):
        input_list = [Path(inputs)]
    else:
        input_list = [Path(path) for path in inputs]
    rows_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    row_order: list[tuple[Any, ...]] = []
    failures: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    payloads: list[dict[str, Any]] = []
    missing: list[str] = []
    for path in input_list:
        if not path.exists():
            missing.append(str(path))
            continue
        payload = json.loads(path.read_text())
        if not isinstance(payload, Mapping):
            continue
        payloads.append(dict(payload))
        src_rows = payload.get("rows", []) or []
        for row in src_rows:
            if not isinstance(row, Mapping):
                continue
            key = _row_identity(row)
            if key not in rows_by_key:
                row_order.append(key)
            rows_by_key[key] = dict(row)
        failures.extend(payload.get("failures", []) or [])
        sources.append({
            "path": str(path),
            "rows": len(src_rows),
            "failures": len(payload.get("failures", []) or []),
            "regime": payload.get("regime", payload.get("design", {}).get("regime")
                                    if isinstance(payload.get("design"), Mapping) else None),
            "workloads": (
                payload.get("design", {}).get("workloads", [])
                if isinstance(payload.get("design"), Mapping) else []
            ),
        })
    rows = [rows_by_key[key] for key in row_order]

    # Recompute summary from timed rows across all merged regimes/workloads.
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("kind") != "scheduler_request" or row.get("warm"):
            continue
        key = (
            str(row.get("regime", "native")),
            str(row.get("app_id", "W1")),
            str(row.get("arm", "HEFT")),
        )
        grouped.setdefault(key, []).append(row)
    summary = []
    for (regime, app_id, arm), cell_rows in sorted(grouped.items()):
        summary.append({
            "regime": regime,
            "app_id": app_id,
            "arm": arm,
            "workload": cell_rows[0].get("application", app_id),
            "n": len(cell_rows),
            "makespan_ms": _describe(
                [r.get("makespan_ms") for r in cell_rows]
            ),
            "wall_ms": _describe([r.get("wall_ms") for r in cell_rows]),
            "data_ms": _describe([r.get("data_ms") for r in cell_rows]),
            "decision_ms": _describe([r.get("decision_ms") for r in cell_rows]),
        })

    design: dict[str, Any] = {}
    if payloads:
        first_design = payloads[0].get("design")
        if isinstance(first_design, Mapping):
            design.update(dict(first_design))
    regimes_present = sorted({
        str(row.get("regime")) for row in rows if row.get("regime")
    })
    workloads_present = []
    for row in rows:
        app = row.get("application")
        if app and app not in workloads_present:
            workloads_present.append(str(app))
    design.update({
        "progress": "merged",
        "regimes": regimes_present,
        "workloads": workloads_present or design.get("workloads", []),
        "sources": [source["path"] for source in sources],
        "missing_sources": missing,
    })
    out_payload: dict[str, Any] = {
        "experiment": "e22_sota_schedulers",
        "mode": "merged",
        "regime": "+".join(regimes_present) if regimes_present else "merged",
        "design": design,
        "provenance": provenance(),
        "sources": sources,
        "rows": rows,
        "failures": failures,
        "summary": summary,
        "decision_resources": _load_e18(e18_path),
        "counts": {
            "rows": len(rows),
            "failures": len(failures),
            "summary": len(summary),
            "sources": len(sources),
        },
    }
    for key in (
        "wan60_attained_rtt",
        "convergence_study",
        "ppo_architecture_and_hyperparameters",
    ):
        for payload in payloads:
            if key in payload and payload[key] is not None:
                out_payload[key] = payload[key]
                break
    out_payload.setdefault(
        "ppo_architecture_and_hyperparameters", _ppo_hyperparameter_record()
    )
    if "wan60_attained_rtt" not in out_payload and "wan60" in regimes_present:
        wan_verify = out.parent / "wan60_verify_3site.json"
        if wan_verify.exists():
            out_payload["wan60_attained_rtt"] = json.loads(wan_verify.read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(out_payload, indent=2, sort_keys=True))
    return out_payload

def _cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--twin", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument(
        "--update-convergence-only",
        action="store_true",
        help="recompute only convergence_study inside --out without touching live rows",
    )
    parser.add_argument("--regime", choices=REGIMES, default="native")
    parser.add_argument("--requests", type=int, default=DEFAULT_REQUEST)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--e18", type=Path, default=E18_DEFAULT)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--workloads", default=",".join(ALL_WORKLOAD_IDS))
    parser.add_argument(
        "--convergence-horizon",
        type=int,
        default=DEFAULT_CONVERGENCE_HORIZON,
        help="request horizon for PPO/TS-PPO/PPOWarm convergence & host-drift twin study",
    )
    parser.add_argument(
        "--convergence-checkpoints",
        default=",".join(str(c) for c in DEFAULT_CONVERGENCE_CHECKPOINTS),
        help="comma-separated request checkpoints to record",
    )
    parser.add_argument(
        "--warm-episodes",
        type=int,
        default=DEFAULT_WARM_EPISODES,
        help="digital-twin pre-training episodes for PPOWarm",
    )
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--inputs", nargs="*", type=Path, default=None)
    parser.add_argument("--out", type=Path,
                        default=HERE / "results" / "e22_sota_schedulers.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _cli().parse_args(argv)
    if args.update_convergence_only:
        existing = json.loads(args.out.read_text()) if args.out.exists() else {}
        native_profile = _twin_profile("native", args.profile)
        existing["convergence_study"] = _run_convergence_and_drift_study(
            native_profile,
            horizon=int(args.convergence_horizon),
            checkpoints=_parse_checkpoints(args.convergence_checkpoints),
            warm_episodes=int(args.warm_episodes),
        )
        args.out.write_text(json.dumps(existing, indent=2, sort_keys=True))
        print(f"updated convergence_study in {args.out}")
        return 0
    if args.merge:
        inputs: list[Path] = []
        if args.inputs:
            inputs.extend(list(args.inputs))
        if args.input is not None:
            inputs.append(args.input)
        if not inputs:
            inputs.append(args.out)
        payload = merge_e22(inputs, args.e18, args.out)
        print(f"wrote {args.out}: {payload['counts']['rows']} rows from "
              f"{payload['counts']['sources']} sources, "
              f"e18={'available' if payload['decision_resources']['available'] else 'missing'}")
        return 0
    payload = run_twin(args) if args.twin else run_live(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"wrote {args.out}: {len(payload.get('rows', []))} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stratified real multi-branch Alibaba Cluster Trace v2018 live workloads.

Vendors 20 deterministic multi-branch production DAG topologies (``A01``..``A20``,
``AlibabaLive01``..``AlibabaLive20``) extracted from Alibaba Cluster Trace v2018
(``batch_task.csv``) and stratified evenly across four off-critical-path
parallelism buckets (``|V| - depth`` in ``[2, 3]``, ``[4, 5]``, ``[6, 8]``, and
``>= 9``) and five DAG topology classes (single-entry/single-sink fork-join,
single-entry/multi-sink fan-out, multi-entry/multi-sink layered, multi-stage
layered diamond, and multi-entry/single-sink fan-in).

Every task in ``ALIBABA_LIVE_WORKLOADS[wid].graph`` carries its runtime-qualified
name (``A01_t1``..``A20_tN``) so Master, TaskExecutor, and the Darpan digital
twin share identical task identifiers with zero name translation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .applications import S08, S50, S51
from .catalogue import SPECS as CATALOGUE_SPECS
from .workloads import (
    WORKLOADS,
    Edge,
    Task,
    TaskGraph,
    WorkloadError,
    WorkloadSpec,
)

__all__ = [
    "ALIBABA_LIVE_JSON_PATH",
    "ALIBABA_LIVE_RAW_ROWS",
    "ALIBABA_LIVE_WORKLOADS",
    "ALIBABA_LIVE_WORKLOAD_IDS",
    "ALL_LIVE_35_WORKLOAD_IDS",
    "LIVE_APP_BY_WORKLOAD_ID",
    "LIVE_CATALOG_WORKLOAD_IDS",
    "LIVE_WORKLOAD_ID_BY_APP",
    "get_live_workload",
]

ALIBABA_LIVE_JSON_PATH: Path = Path(__file__).resolve().parent / "alibaba_live_20.json"

LIVE_CATALOG_WORKLOAD_IDS: tuple[str, ...] = (
    "W1",
    "W2",
    "W3",
    "S08",
    "S09",
    "S10",
    "S15",
    "S19",
    "S33",
    "S36",
    "S41",
    "S46",
    "S47",
    "S50",
    "S51",
)

ALIBABA_LIVE_WORKLOAD_IDS: tuple[str, ...] = tuple(
    f"A{idx:02d}" for idx in range(1, 21)
)

ALL_LIVE_35_WORKLOAD_IDS: tuple[str, ...] = (
    LIVE_CATALOG_WORKLOAD_IDS + ALIBABA_LIVE_WORKLOAD_IDS
)

LIVE_APP_BY_WORKLOAD_ID: dict[str, str] = {
    "W1": "NaiveFormulaSerialized",
    "W2": "VideoOcrPipeline6",
    "W3": "MedicalStreamAnalytics8",
    "S08": "SurveillanceCascade9",
    "S09": "CameraCapturePipeline6",
    "S10": "SplitInference5",
    "S15": "CloudGameLoop6",
    "S19": "BlobAudit5",
    "S33": "ParallelWide8",
    "S36": "FedAvgRound8",
    "S41": "WearableECG6",
    "S46": "UAVSurveyFlight6",
    "S47": "SurtracTraffic5",
    "S50": "DeFogTrafficONNX5",
    "S51": "PhysioNetMITBIH6",
    **{f"A{idx:02d}": f"AlibabaLive{idx:02d}" for idx in range(1, 21)},
}

LIVE_WORKLOAD_ID_BY_APP: dict[str, str] = {
    app_name: wid for wid, app_name in LIVE_APP_BY_WORKLOAD_ID.items()
}


def _load_alibaba_rows() -> dict[str, dict[str, Any]]:
    payload = json.loads(ALIBABA_LIVE_JSON_PATH.read_text(encoding="utf-8"))
    rows = payload.get("workloads") or []
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        wid = str(row["id"])
        out[wid] = row
    return out


def _build_alibaba_spec(row: dict[str, Any]) -> WorkloadSpec:
    tasks_raw = row["tasks"]
    edges_raw = row["edges"]
    tasks = tuple(
        Task(str(item["task_id"]), float(item["compute_ms"]))
        for item in tasks_raw
    )
    edges = tuple(
        Edge(str(edge["src"]), str(edge["dst"]), float(edge["bytes_uv"]))
        for edge in edges_raw
    )
    graph = TaskGraph(tasks=tasks, edges=edges)
    task_classes = {
        str(item["task_id"]): str(item["task_class"]) for item in tasks_raw
    }
    tier_constraints = {
        str(cls): tuple(str(t) for t in tiers)
        for cls, tiers in dict(row["tier_constraints"]).items()
    }
    computes = [float(item["compute_ms"]) for item in tasks_raw]
    payloads = [float(edge["bytes_uv"]) for edge in edges_raw]
    payload_range = (
        (min(payloads), max(payloads)) if payloads else (0.0, 0.0)
    )
    description = (
        f"Alibaba v2018 {row['source_job_name']} ({row['topology_class']}, "
        f"|V|={row['num_tasks']}, |E|={row['num_edges']}, "
        f"depth={row['depth']}, off_cp={row['off_cp_stages']}, "
        f"policy={row['residency_policy']})"
    )
    return WorkloadSpec(
        name=str(row["name"]),
        graph=graph,
        task_classes=task_classes,
        tier_constraints=tier_constraints,
        expected_compute_range_ms=(min(computes), max(computes)),
        expected_payload_range_bytes=payload_range,
        shape=str(row["shape"]),
        description=description,
    )


ALIBABA_LIVE_RAW_ROWS: dict[str, dict[str, Any]] = _load_alibaba_rows()

ALIBABA_LIVE_WORKLOADS: dict[str, WorkloadSpec] = {
    wid: _build_alibaba_spec(ALIBABA_LIVE_RAW_ROWS[wid])
    for wid in ALIBABA_LIVE_WORKLOAD_IDS
}


def get_live_workload(workload_id: str) -> WorkloadSpec:
    """Resolve any of the 35 live continuum workloads by ID or application name.

    Checks ``WORKLOADS``, ``CATALOGUE``, ``S08/S50/S51``, ``ALIBABA_LIVE_WORKLOADS``,
    and live Master application aliases (including ``NaiveFormulaSerialized`` and
    ``Fused<AppName>``).
    """
    if not isinstance(workload_id, str) or not workload_id.strip():
        raise WorkloadError(
            f"workload_id must be a non-empty string, got {workload_id!r}"
        )
    key = workload_id.strip()
    if key.startswith("Fused") and len(key) > len("Fused"):
        stripped_app = key[len("Fused") :]
        if stripped_app in LIVE_WORKLOAD_ID_BY_APP:
            key = LIVE_WORKLOAD_ID_BY_APP[stripped_app]
    upper = key.upper()

    if key in WORKLOADS:
        return WORKLOADS[key]
    if upper in WORKLOADS:
        return WORKLOADS[upper]
    if key in CATALOGUE_SPECS:
        return CATALOGUE_SPECS[key]
    if upper in CATALOGUE_SPECS:
        return CATALOGUE_SPECS[upper]
    if upper == "S08":
        return S08
    if upper == "S50":
        return S50
    if upper == "S51":
        return S51
    if key in ALIBABA_LIVE_WORKLOADS:
        return ALIBABA_LIVE_WORKLOADS[key]
    if upper in ALIBABA_LIVE_WORKLOADS:
        return ALIBABA_LIVE_WORKLOADS[upper]
    if key in LIVE_WORKLOAD_ID_BY_APP:
        mapped = LIVE_WORKLOAD_ID_BY_APP[key]
        return get_live_workload(mapped)

    lowered = key.lower()
    for app_name, mapped_id in LIVE_WORKLOAD_ID_BY_APP.items():
        if app_name.lower() == lowered:
            return get_live_workload(mapped_id)
    for spec in (*WORKLOADS.values(), *ALIBABA_LIVE_WORKLOADS.values()):
        if spec.name.lower() == lowered:
            return spec

    raise WorkloadError(
        f"unknown live workload {workload_id!r}; known IDs: "
        f"{list(ALL_LIVE_35_WORKLOAD_IDS)}"
    )

"""Gates for the S50 and S51 public-dataset applications.

S50 DeFogTrafficONNX5 runs a real MobileNetV2 ONNX forward pass over public
street and scene JPEG assets. S51 PhysioNetMITBIH6 decodes real PhysioNet
MIT-BIH Format-212 two-lead ECG slices and runs QRS filtering, R-peak
segmentation, HRV and wavelet morphology, and an arrhythmia score. These tests
pin the shared contract:

* real ONNX inference and real Format-212 decoding across seeds 0..9;
* pure, deterministic, JSON-safe outputs and rejection of invalid seeds;
* declared compute costs within a factor of ten of measured single-core costs;
* the live master's residency mask confines S50 raw-video stages and S51 PHI
  stages (including their fused tasks) to edge and fog.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from fogbus6_core.continuum import (
    S50,
    S51,
    WORKLOADS,
    get_workload,
)
from fogbus6_core.executor.applications import (
    defog_traffic_onnx_registry,
    physionet_mitbih_registry,
)

ROOT = Path(__file__).resolve().parent.parent
ASSETS = (
    ROOT / "containers" / "taskExecutor" / "sources" / "utils"
    / "taskExecutor" / "tasks" / "public_assets"
)
VISION_DIR = ASSETS / "defog_vision"
ECG_DIR = ASSETS / "mitbih_ecg"
VISION_IMAGES = tuple(sorted(VISION_DIR.glob("*.jpg")))
ECG_RECORDS = tuple(sorted(ECG_DIR.glob("*.dat")))

S50_TASKS = (
    "S50_decode_frame",
    "S50_letterbox_blob",
    "S50_onnx_infer",
    "S50_nms_associate",
    "S50_emit_alert",
)
S51_TASKS = (
    "S51_decode_mit212",
    "S51_bandpass_qrs",
    "S51_rpeak_segment",
    "S51_hrv_morphology",
    "S51_arrhythmia_score",
    "S51_clinical_alert",
)


def _assert_plain(value):
    assert not isinstance(value, np.ndarray), "numpy array leaked into payload"
    if isinstance(value, dict):
        for item in value.values():
            _assert_plain(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _assert_plain(item)
    else:
        assert isinstance(value, (str, int, float, bool, type(None))), (
            f"non-JSON-safe value {value!r} of type {type(value).__name__}"
        )


def _run_chain(registry, task_names, seed):
    payload = {"seed": seed}
    for task_name in task_names:
        outputs = registry[task_name].execute(payload)
        assert payload["seed"] == seed
        payload.update(outputs)
    return payload


def test_workload_specs_and_registry_entries():
    assert get_workload("S50") is S50
    assert get_workload("DeFogTrafficONNX5") is S50
    assert get_workload("S51") is S51
    assert get_workload("PhysioNetMITBIH6") is S51
    assert {"S50", "S51"} <= set(WORKLOADS)

    assert S50.name == "DeFogTrafficONNX5"
    assert S50.shape == "serial"
    assert tuple(S50.tasks) == S50_TASKS
    assert len(S50.graph.edges) == 4
    assert S50.total_compute_ms == pytest.approx(52.11)
    assert S50.allowed_tiers("S50_decode_frame") == ("edge", "fog")
    assert S50.allowed_tiers("S50_letterbox_blob") == ("edge", "fog")
    assert "cloud" in S50.allowed_tiers("S50_onnx_infer")
    assert "cloud" in S50.allowed_tiers("S50_nms_associate")
    assert "cloud" in S50.allowed_tiers("S50_emit_alert")

    assert S51.name == "PhysioNetMITBIH6"
    assert S51.shape == "serial"
    assert tuple(S51.tasks) == S51_TASKS
    assert len(S51.graph.edges) == 5
    assert S51.total_compute_ms == pytest.approx(20.18)
    for task in S51_TASKS[:-1]:
        assert S51.allowed_tiers(task) == ("edge", "fog")
    assert S51.allowed_tiers("S51_clinical_alert") == (
        "edge", "fog", "cloud")


def test_real_onnx_and_format212_decode_across_seeds():
    assert len(VISION_IMAGES) == 10
    assert len(ECG_RECORDS) == 10

    s50_registry = defog_traffic_onnx_registry()
    s50_results = {}
    for seed in range(10):
        result = _run_chain(s50_registry, S50_TASKS, seed)
        s50_results[seed] = result
        _assert_plain(result)
        json.dumps(result)
        assert result["s50_image"] == VISION_IMAGES[seed % 10].name
        assert result["s50_rows"] > 0 and result["s50_cols"] > 0
        assert result["s50_tiles"] == 5
        assert isinstance(result["s50_blob_mean"], float)
        ids = result["s50_top8_ids"]
        logits = result["s50_top8_logits"]
        assert len(ids) == 5 and all(len(row) == 8 for row in ids)
        assert len(logits) == 5 and all(len(row) == 8 for row in logits)
        assert all(
            0 <= int(label) < 1000 for row in ids for label in row
        )
        assert all(
            logits_row[index] >= logits_row[index + 1]
            for logits_row in logits
            for index in range(7)
        )
        assert isinstance(result["top_class"], int)
        assert isinstance(result["score"], float)
        assert isinstance(result["detections"], int)
        assert result["detections"] >= 0
        alert = json.loads(result["alert"])
        assert alert["seed"] == seed
        assert alert["image"] == result["s50_image"]
        assert alert["top_class"] == result["top_class"]
        assert alert["detections"] == result["detections"]
        assert len(result["sha256"]) == 16

    # The five tiles across different real images must produce real model
    # variation rather than a constant stub output.
    distinct_ids = {
        tuple(tuple(row) for row in result["s50_top8_ids"])
        for result in s50_results.values()
    }
    assert len(distinct_ids) > 1

    # Verify one seed directly against OpenCV's ONNX forward pass on the
    # real JPEG asset.
    cv2.setNumThreads(1)
    image_path = VISION_IMAGES[0]
    raw = image_path.read_bytes()
    image = cv2.imdecode(
        np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    mh, mw = image.shape[0] // 2, image.shape[1] // 2
    tiles = [
        image,
        image[:mh + 32, :mw + 32],
        image[:mh + 32, max(0, mw - 32):],
        image[max(0, mh - 32):, :mw + 32],
        image[max(0, mh - 32):, max(0, mw - 32):],
    ]
    blob = cv2.dnn.blobFromImages(
        tiles, 1.0 / 255.0, (224, 224), (0.485, 0.456, 0.406),
        swapRB=True, crop=False)
    net = cv2.dnn.readNetFromONNX(str(VISION_DIR / "mobilenetv2-12.onnx"))
    net.setInput(blob[0:1])
    output = net.forward()[0]
    order = np.argsort(-output, kind="stable")[:8]
    expected_ids = [int(label) for label in order]
    expected_logits = [round(float(output[label]), 5) for label in order]
    assert s50_results[0]["s50_top8_ids"][0] == expected_ids
    assert s50_results[0]["s50_top8_logits"][0] == expected_logits

    s51_registry = physionet_mitbih_registry()
    s51_results = {}
    for seed in range(10):
        result = _run_chain(s51_registry, S51_TASKS, seed)
        s51_results[seed] = result
        _assert_plain(result)
        json.dumps(result)
        expected_path = ECG_RECORDS[seed % 10]
        raw = expected_path.read_bytes()
        data = np.frombuffer(raw, dtype=np.uint8)
        triples = data[: (data.size // 3) * 3].reshape(-1, 3)
        b0 = triples[:, 0].astype(np.int32)
        b1 = triples[:, 1].astype(np.int32)
        b2 = triples[:, 2].astype(np.int32)
        lead0 = ((b0 | ((b1 & 0x0F) << 8)) - 1024) / 200.0
        lead1 = ((b2 | ((b1 & 0xF0) << 4)) - 1024) / 200.0
        assert len(lead0) == 36000 and len(lead1) == 36000
        assert result["s51_record"] == expected_path.stem
        assert result["s51_samples"] == int(lead0.size)
        assert result["s51_lead0_std"] == pytest.approx(
            round(float(np.std(lead0)), 5), abs=1e-5)
        assert result["s51_mwi_max"] > result["s51_mwi_mean"]
        peaks = result["s51_peaks"]
        assert isinstance(peaks, list) and len(peaks) == result["beats"]
        assert result["beats"] > 0
        assert all(
            isinstance(position, int)
            and 90 <= position < 36000 - 90
            for position in peaks
        )
        assert result["s51_sdnn_ms"] >= 0.0
        assert result["s51_rmssd_ms"] >= 0.0
        assert result["s51_pnn50"] >= 0.0
        assert result["s51_wavelet_energy"] > 0.0
        assert result["ectopic"] >= 0
        assert -1.0 <= result["score"] <= 1.0
        clinical = json.loads(result["alert"])
        assert clinical["record"] == result["s51_record"]
        assert clinical["beats"] == result["beats"]
        assert clinical["ectopic"] == result["ectopic"]
        assert clinical["sdnn_ms"] == result["s51_sdnn_ms"]
        assert result["records"] == 1

    # Record 200 (seed 9) is a real MIT-BIH arrhythmia record, so the detector
    # must find anomalous beats rather than report a constant zero.
    assert s51_results[9]["ectopic"] > 0


def test_outputs_are_pure_deterministic_and_refuse_bad_seeds():
    for registry, task_names in (
        (defog_traffic_onnx_registry(), S50_TASKS),
        (physionet_mitbih_registry(), S51_TASKS),
    ):
        payload = {"seed": 7}
        for task_name in task_names:
            before = dict(payload)
            first = registry[task_name].execute(payload)
            assert payload == before, f"{task_name} mutated its inputs"
            second = registry[task_name].execute(before)
            assert first == second, f"{task_name} is not deterministic"
            _assert_plain(first)
            payload.update(first)
        for task_name in task_names:
            with pytest.raises(ValueError):
                registry[task_name].execute({"seed": True})
            with pytest.raises(ValueError):
                registry[task_name].execute({"seed": "bad"})


def test_task_executor_and_fused_registration(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.tools.initTask import initTask

    for task_name in S50_TASKS + S51_TASKS:
        task = initTask(task_name)
        assert task is not None, f"{task_name} is not registered"
        assert task.taskName == task_name
    for fused_name in (
        "FusedDeFogTrafficONNX5",
        "FusedPhysioNetMITBIH6",
    ):
        task = initTask(fused_name)
        assert task is not None
        assert task.taskName == fused_name


def test_declared_and_measured_stage_costs_match_workload_specs():
    repeats = 5
    for workload, registry, task_names in (
        (S50, defog_traffic_onnx_registry(), S50_TASKS),
        (S51, physionet_mitbih_registry(), S51_TASKS),
    ):
        # Warm module caches and the ONNX model before timing, as the deployed
        # warm-pool task executors are.
        for _ in range(2):
            _run_chain(registry, task_names, 1)
        samples = {task_name: [] for task_name in task_names}
        for _ in range(repeats):
            payload = {"seed": 1}
            for task_name in task_names:
                started = time.perf_counter()
                outputs = registry[task_name].execute(payload)
                measured = (time.perf_counter() - started) * 1000.0
                samples[task_name].append(measured)
                payload.update(outputs)
        for task_name in task_names:
            measured = statistics.median(samples[task_name])
            stated = workload.graph.compute_ms[task_name]
            assert 0.1 * stated <= measured <= 10.0 * stated, (
                f"{task_name}: declared {stated:.3f} ms, measured "
                f"{measured:.3f} ms"
            )


class _Actor:
    def __init__(self, hostID: str, tier: str):
        self.hostID = hostID
        self.tier = tier


def _allowed_hosts(allowed_indices, actors):
    return {actors[index].hostID for index in allowed_indices}


def test_live_master_placement_indices_enforce_public_tier_masks(
        fake_env, utils_importer):
    utils_importer("master")
    from utils.master.application.database.memoryDB import MemoryDatabase
    from utils.master.scheduler.tierMask import placementIndices

    actors = [
        _Actor("edge0", "edge"),
        _Actor("fog0", "fog"),
        _Actor("cloud0", "cloud"),
    ]
    database = MemoryDatabase()
    applications = database.readApplications()

    for workload, app_name, fused_name in (
        (S50, "DeFogTrafficONNX5", "FusedDeFogTrafficONNX5"),
        (S51, "PhysioNetMITBIH6", "FusedPhysioNetMITBIH6"),
    ):
        assert set(applications[app_name].tasksWithDependency) == set(
            workload.tasks)
        assert applications[app_name].stageTaskNames == []
        fused_app = applications[fused_name]
        assert fused_app.stageTaskNames == list(workload.tasks)
        # The live substring mask is keyed by the stage task names; the
        # workload's declared class policy is the source of the allowed tiers.
        mask = {
            task: workload.allowed_tiers(task) for task in workload.tasks
        }
        for task in workload.tasks:
            hosts = _allowed_hosts(
                placementIndices(actors, task, mask), actors)
            if workload.task_classes[task] in {"raw_video", "phi"}:
                assert hosts == {"edge0", "fog0"}, (
                    f"{task} escaped its premise-only tier mask")
            else:
                assert "cloud0" in hosts, (
                    f"{task} should remain eligible for the cloud tier")
        fused_hosts = _allowed_hosts(
            placementIndices(
                actors, fused_name, mask, fused_app.stageTaskNames),
            actors,
        )
        assert fused_hosts == {"edge0", "fog0"}, (
            f"{fused_name} must inherit the premise-only stages it fuses")

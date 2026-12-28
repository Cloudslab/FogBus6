"""Real-world applications for the continuum experiments: S08 and onwards.

Why this module exists separately from :mod:`fogbus6_core.continuum.workloads`:
that module holds the three *regime anchors* (W1 unidentifiable, W2
compute-and-byte, W3 security-masked) and their documentation is about regime
separation. An application catalogue has a different job --- it models a real
workload class, names the system it comes from, and is chosen because it stresses
a specific claim --- and it will grow. Keeping the two apart stops the anchors
from being edited whenever an application is added.

The registry is populated explicitly by :func:`register_applications` rather than
at import, because ``workloads`` must not import this module (this module imports
``WorkloadSpec`` from it). ``continuum/__init__`` calls it once.

S08 ``SurveillanceCascade9``
-----------------------------
The canonical edge video analytics pipeline (VideoStorm, NSDI'17; Chameleon,
SIGCOMM'18): an always-on camera whose cheap stages must run on every frame, a
cascade gate that decides whether the expensive detector is worth running, and a
tracker downstream that only sees detections. It is in the suite because it is
the one application that puts a millisecond-scale prefilter and a 240 ms detector
in the same DAG: the prefilter's placement cannot be told apart, the detector's
can, so a single request contains both sides of the identifiability question.

Raw camera frames are private data in every deployment that uses this pipeline,
so the tier mask is the realistic one: raw and derived video stay on-premise
(edge and fog), and only the alert may leave for the cloud.

The task costs are design parameters, not measurements of a particular model.
The *live* implementations in ``fogbus6_core.executor.applications`` do real CPU
work of roughly the declared size; the two are compared in the experiments rather
than assumed equal.
"""

from __future__ import annotations

from .workloads import (
    Edge,
    Task,
    TaskGraph,
    WorkloadSpec,
)

__all__ = [
    "S08",
    "S50",
    "S51",
    "SURVEILLANCE_CASCADE9",
    "DEFOG_TRAFFIC_ONNX5",
    "PHYSIONET_MITBIH6",
    "register_applications",
]

#: Tier policy for camera video: raw and derived frames never leave the premise.
CAMERA_TIERS = ("edge", "fog")
#: An alert is the only thing that may reach the cloud.
ALERT_TIERS = ("edge", "fog", "cloud")


def _surveillance_cascade() -> WorkloadSpec:
    """S08 ``SurveillanceCascade9``: capture, gate, detect, track, alert.

    Two parallel branches between the gate and the tracker --- the detector (240
    ms) and the scene statistics (6 ms) --- so the DAG is layered rather than a
    chain, and a fused placement has to serialise them.

    Payloads: one 3.1 MB YUV420 frame on the capture edge (1920x1080x1.5), a
    389 kB working frame after downscale (480x270x3), 64 kB of boxes, and
    kilobyte-scale downstream messages. The raw frame is the largest payload in
    the suite after the camera-capture pipeline, which is why this application is
    the byte side of the E3 story as well as the compute side.
    """
    # Declared costs are the measured cost of the implementations in
    # ``fogbus6_core.executor.applications`` on one core of the reference host,
    # rounded. They are declarations of what the code does, not estimates from
    # the literature: a cloud VM is 1.5-3x slower and the experiment reports
    # that gap rather than hiding it.
    tasks = (
        Task("capture", 2.351),        # grab and digest a 1080p frame
        Task("downscale", 8.343),      # 1080p -> 480x270 block mean
        Task("motion_gate", 0.206),    # cheap prefilter: is anything there
        Task("detect", 63.195),        # three-layer im2col detector
        Task("scene_stats", 0.757),    # exposure/histogram, parallel branch
        Task("nms", 0.962),            # non-max suppression
        Task("track", 31.096),         # associate detections across frames
        Task("classify", 6.528),       # temporal classification
        Task("alert", 0.002),          # assemble and emit
    )
    edges = (
        Edge("capture", "downscale", 3_110_400.0),
        Edge("downscale", "motion_gate", 388_800.0),
        Edge("motion_gate", "detect", 388_800.0),
        Edge("motion_gate", "scene_stats", 388_800.0),
        Edge("detect", "nms", 65_536.0),
        Edge("nms", "track", 65_536.0),
        Edge("scene_stats", "track", 8_192.0),
        Edge("track", "classify", 16_384.0),
        Edge("classify", "alert", 4_096.0),
    )
    graph = TaskGraph(tasks=tasks, edges=edges)
    classes = {
        "capture": "raw_video",
        "downscale": "raw_video",
        "motion_gate": "raw_video",
        "detect": "raw_video",
        "scene_stats": "raw_video",
        "nms": "raw_video",
        "track": "derived_video",
        "classify": "derived_video",
        "alert": "alert",
    }
    return WorkloadSpec(
        name="SurveillanceCascade9",
        graph=graph,
        task_classes=classes,
        tier_constraints={
            "raw_video": CAMERA_TIERS,
            "derived_video": CAMERA_TIERS,
            "alert": ALERT_TIERS,
        },
        expected_compute_range_ms=(0.002, 63.195),
        expected_payload_range_bytes=(4_096.0, 3_110_400.0),
        shape="layered",
        description=(
            "edge video-analytics cascade: a sub-millisecond prefilter beside a "
            "70 ms detector, with camera data confined to the premise"
        ),
    )


SURVEILLANCE_CASCADE9: WorkloadSpec = _surveillance_cascade()

#: Experiment id for the application, alongside W1/W2/W3.
S08: WorkloadSpec = SURVEILLANCE_CASCADE9


def _defog_traffic_onnx5() -> WorkloadSpec:
    """S50 ``DeFogTrafficONNX5``: real JPEG decode, MobileNetV2 ONNX, NMS.

    Five serial stages over ten public street and scene images and the
    MobileNetV2 ONNX model. Raw frame and letterboxed blob stay on the premise;
    the ONNX score vectors and the final alert are the only stages allowed on
    the cloud tier.
    """
    tasks = (
        Task("S50_decode_frame", 1.05),
        Task("S50_letterbox_blob", 0.85),
        Task("S50_onnx_infer", 50.05),
        Task("S50_nms_associate", 0.15),
        Task("S50_emit_alert", 0.01),
    )
    edges = (
        Edge("S50_decode_frame", "S50_letterbox_blob", 921_600.0),
        Edge("S50_letterbox_blob", "S50_onnx_infer", 3_010_560.0),
        Edge("S50_onnx_infer", "S50_nms_associate", 20_000.0),
        Edge("S50_nms_associate", "S50_emit_alert", 2_048.0),
    )
    graph = TaskGraph(tasks=tasks, edges=edges)
    classes = {
        "S50_decode_frame": "raw_video",
        "S50_letterbox_blob": "raw_video",
        "S50_onnx_infer": "features",
        "S50_nms_associate": "features",
        "S50_emit_alert": "alert",
    }
    return WorkloadSpec(
        name="DeFogTrafficONNX5",
        graph=graph,
        task_classes=classes,
        tier_constraints={
            "raw_video": ("edge", "fog"),
            "features": ("edge", "fog", "cloud"),
            "alert": ("edge", "fog", "cloud"),
        },
        expected_compute_range_ms=(0.01, 50.05),
        expected_payload_range_bytes=(2_048.0, 3_010_560.0),
        shape="serial",
        description=(
            "public-dataset traffic perception: JPEG decode, 5-tile MobileNetV2 "
            "ONNX inference and NMS over ten real images"
        ),
    )


DEFOG_TRAFFIC_ONNX5: WorkloadSpec = _defog_traffic_onnx5()

#: Experiment id for S50.
S50: WorkloadSpec = DEFOG_TRAFFIC_ONNX5


def _physionet_mitbih6() -> WorkloadSpec:
    """S51 ``PhysioNetMITBIH6``: real MIT-BIH Format-212 ECG analysis.

    Six serial stages over ten two-lead 360 Hz clinical ECG slices. Raw and
    derived PHI (decode, filtering, QRS segmentation, morphology and scoring)
    stay on edge and fog; only the de-identified clinical alert may reach cloud.
    """
    tasks = (
        Task("S51_decode_mit212", 0.16),
        Task("S51_bandpass_qrs", 3.60),
        Task("S51_rpeak_segment", 0.24),
        Task("S51_hrv_morphology", 15.90),
        Task("S51_arrhythmia_score", 0.27),
        Task("S51_clinical_alert", 0.01),
    )
    edges = (
        Edge("S51_decode_mit212", "S51_bandpass_qrs", 576_000.0),
        Edge("S51_bandpass_qrs", "S51_rpeak_segment", 576_000.0),
        Edge("S51_rpeak_segment", "S51_hrv_morphology", 354_240.0),
        Edge("S51_hrv_morphology", "S51_arrhythmia_score", 48_000.0),
        Edge("S51_arrhythmia_score", "S51_clinical_alert", 1_024.0),
    )
    graph = TaskGraph(tasks=tasks, edges=edges)
    classes = {
        "S51_decode_mit212": "phi",
        "S51_bandpass_qrs": "phi",
        "S51_rpeak_segment": "phi",
        "S51_hrv_morphology": "phi",
        "S51_arrhythmia_score": "phi",
        "S51_clinical_alert": "alert",
    }
    return WorkloadSpec(
        name="PhysioNetMITBIH6",
        graph=graph,
        task_classes=classes,
        tier_constraints={
            "phi": ("edge", "fog"),
            "alert": ("edge", "fog", "cloud"),
        },
        expected_compute_range_ms=(0.01, 15.90),
        expected_payload_range_bytes=(1_024.0, 576_000.0),
        shape="serial",
        description=(
            "public-dataset clinical ECG analytics: Format-212 decode, QRS "
            "filtering, R-peak segmentation, HRV and wavelet morphology"
        ),
    )


PHYSIONET_MITBIH6: WorkloadSpec = _physionet_mitbih6()

#: Experiment id for S51.
S51: WorkloadSpec = PHYSIONET_MITBIH6


def register_applications() -> None:
    """Add the application catalogue to :data:`workloads.WORKLOADS`.

    Called once from ``continuum/__init__``. Idempotent, so importing this module
    twice cannot double-register.
    """
    from .workloads import WORKLOADS

    WORKLOADS.setdefault("S08", SURVEILLANCE_CASCADE9)
    WORKLOADS.setdefault("S50", S50)
    WORKLOADS.setdefault("S51", S51)

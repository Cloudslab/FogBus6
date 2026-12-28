"""In-memory application database — lets the master run without MariaDB.

Selected with ``--databaseType Memory``. Stores tasks/applications in-process
and seeds all 35 live continuum DAG applications (15 catalog + 20 multi-branch
Alibaba v2018) in both distributed and ``Fused*`` single-executor modes, plus
``NaiveFormulaParallelized``.
"""
from collections.abc import Callable

from ..base import Application
from ..task.base import Task
from ..task.dependency.base import TaskWithDependency
from .base import BaseDatabase


def _application_from_dict(
        name: str,
        tasks_with_dependency: dict[str, dict],
        entry_names,
        stage_task_names=(),
        edge_payloads=None):
    """Build an Application mirroring MySQLDatabase.readApplications.

    Parents/children are fresh Task objects keyed by name (the scheduler
    re-resolves them by name), exactly as the MariaDB path does.
    """
    twd = {}
    for task_name, info in tasks_with_dependency.items():
        twd[task_name] = TaskWithDependency(
            name=task_name,
            parents={Task(p) for p in info.get('parents', [])},
            children={Task(c) for c in info.get('children', [])})
    return Application(
        name,
        twd,
        entryTasks=[twd[n] for n in entry_names],
        stageTaskNames=list(stage_task_names),
        edgePayloads=edge_payloads,
    )


# Registry so a researcher can add a seeded application with one function.
SEEDED_APPLICATION_FACTORIES: dict[str, Callable[[], Application]] = {}


def register_application(name: str, factory: Callable[[], Application]) -> None:
    SEEDED_APPLICATION_FACTORIES[name] = factory


def _naive_formula_serialized():
    """NaiveFormula0 -> NaiveFormula1 -> NaiveFormula2 -> NaiveFormula3."""
    return _application_from_dict(
        'NaiveFormulaSerialized',
        {
            'NaiveFormula0': {'children': ['NaiveFormula1']},
            'NaiveFormula1': {'parents': ['NaiveFormula0'],
                              'children': ['NaiveFormula2']},
            'NaiveFormula2': {'parents': ['NaiveFormula1'],
                              'children': ['NaiveFormula3']},
            'NaiveFormula3': {'parents': ['NaiveFormula2']},
        },
        entry_names=['NaiveFormula0'],
        edge_payloads={
            'NaiveFormula0': {'NaiveFormula1': 256},
            'NaiveFormula1': {'NaiveFormula2': 256},
            'NaiveFormula2': {'NaiveFormula3': 256},
        },
    )


def _naive_formula_parallelized():
    """All four NaiveFormula tasks run in parallel (no dependencies)."""
    return _application_from_dict('NaiveFormulaParallelized', {
        'NaiveFormula0': {},
        'NaiveFormula1': {},
        'NaiveFormula2': {},
        'NaiveFormula3': {},
    }, entry_names=['NaiveFormula0', 'NaiveFormula1', 'NaiveFormula2',
                   'NaiveFormula3'])


def _fused_naive_formula_serialized():
    """One task that runs NaiveFormula0..3 in one process (the fused path)."""
    return _application_from_dict('FusedNaiveFormulaSerialized', {
        'FusedNaiveFormulaSerialized': {},
    }, entry_names=['FusedNaiveFormulaSerialized'],
        stage_task_names=['NaiveFormula0', 'NaiveFormula1', 'NaiveFormula2',
                          'NaiveFormula3'])


def _surveillance_cascade_9():
    """S08: capture -> downscale -> gate -> {detect -> nms} + scene_stats -> track
    -> classify -> alert. Two parallel branches after the gate, so the DAG is
    layered and a fused placement must serialise them."""
    return _application_from_dict(
        'SurveillanceCascade9',
        {
            'SurveillanceCapture': {'children': ['SurveillanceDownscale']},
            'SurveillanceDownscale': {'parents': ['SurveillanceCapture'],
                                      'children': ['SurveillanceMotionGate']},
            'SurveillanceMotionGate': {
                'parents': ['SurveillanceDownscale'],
                'children': ['SurveillanceDetect', 'SurveillanceSceneStats']},
            'SurveillanceDetect': {'parents': ['SurveillanceMotionGate'],
                                   'children': ['SurveillanceNms']},
            'SurveillanceSceneStats': {'parents': ['SurveillanceMotionGate'],
                                       'children': ['SurveillanceTrack']},
            'SurveillanceNms': {'parents': ['SurveillanceDetect'],
                                'children': ['SurveillanceTrack']},
            'SurveillanceTrack': {'parents': ['SurveillanceNms',
                                              'SurveillanceSceneStats'],
                                  'children': ['SurveillanceClassify']},
            'SurveillanceClassify': {'parents': ['SurveillanceTrack'],
                                     'children': ['SurveillanceAlert']},
            'SurveillanceAlert': {'parents': ['SurveillanceClassify']},
        },
        entry_names=['SurveillanceCapture'],
        edge_payloads={
            'SurveillanceCapture': {'SurveillanceDownscale': 3110400},
            'SurveillanceDownscale': {'SurveillanceMotionGate': 388800},
            'SurveillanceMotionGate': {
                'SurveillanceDetect': 388800,
                'SurveillanceSceneStats': 388800,
            },
            'SurveillanceDetect': {'SurveillanceNms': 65536},
            'SurveillanceNms': {'SurveillanceTrack': 65536},
            'SurveillanceSceneStats': {'SurveillanceTrack': 8192},
            'SurveillanceTrack': {'SurveillanceClassify': 16384},
            'SurveillanceClassify': {'SurveillanceAlert': 4096},
        },
    )


#: Real public-dataset applications: serial chains over the vendored assets.
_PUBLIC_CHAIN_SPECS = {
    "DeFogTrafficONNX5": (
        [
            "S50_decode_frame", "S50_letterbox_blob", "S50_onnx_infer",
            "S50_nms_associate", "S50_emit_alert",
        ],
        [
            ("S50_decode_frame", "S50_letterbox_blob", 921600),
            ("S50_letterbox_blob", "S50_onnx_infer", 3010560),
            ("S50_onnx_infer", "S50_nms_associate", 20000),
            ("S50_nms_associate", "S50_emit_alert", 2048),
        ],
    ),
    "PhysioNetMITBIH6": (
        [
            "S51_decode_mit212", "S51_bandpass_qrs", "S51_rpeak_segment",
            "S51_hrv_morphology", "S51_arrhythmia_score", "S51_clinical_alert",
        ],
        [
            ("S51_decode_mit212", "S51_bandpass_qrs", 576000),
            ("S51_bandpass_qrs", "S51_rpeak_segment", 576000),
            ("S51_rpeak_segment", "S51_hrv_morphology", 354240),
            ("S51_hrv_morphology", "S51_arrhythmia_score", 48000),
            ("S51_arrhythmia_score", "S51_clinical_alert", 1024),
        ],
    ),
}

#: All 11 catalogue/anchor DAGs (W2, W3, S09..S47) + all 20 Alibaba v2018 live DAGs.
_CATALOGUE_AND_ALIBABA_DAG_SPECS = {
    'VideoOcrPipeline6': (['W2_video_ingest', 'W2_frame_decode', 'W2_object_detect', 'W2_ocr_infer', 'W2_result_fusion', 'W2_alert_dispatch'], [('W2_video_ingest', 'W2_frame_decode', 2000000), ('W2_frame_decode', 'W2_object_detect', 1500000), ('W2_frame_decode', 'W2_ocr_infer', 800000), ('W2_object_detect', 'W2_result_fusion', 256000), ('W2_ocr_infer', 'W2_result_fusion', 131072), ('W2_result_fusion', 'W2_alert_dispatch', 51200)]),
    'MedicalStreamAnalytics8': (['W3_ingest_vitals', 'W3_parse_vitals', 'W3_parse_labs', 'W3_parse_imaging', 'W3_vitals_anomaly', 'W3_lab_risk_score', 'W3_deidentify_phi', 'W3_stream_aggregate'], [('W3_ingest_vitals', 'W3_parse_vitals', 25600), ('W3_ingest_vitals', 'W3_parse_labs', 40960), ('W3_ingest_vitals', 'W3_parse_imaging', 1048576), ('W3_parse_vitals', 'W3_vitals_anomaly', 204800), ('W3_parse_labs', 'W3_lab_risk_score', 51200), ('W3_parse_imaging', 'W3_deidentify_phi', 2097152), ('W3_vitals_anomaly', 'W3_stream_aggregate', 12288), ('W3_lab_risk_score', 'W3_stream_aggregate', 20480), ('W3_deidentify_phi', 'W3_stream_aggregate', 26624)]),
    'CameraCapturePipeline6': (['S09_capture', 'S09_demosaic', 'S09_denoise', 'S09_tone_map', 'S09_encode', 'S09_store'], [('S09_capture', 'S09_demosaic', 12000000), ('S09_demosaic', 'S09_denoise', 12000000), ('S09_denoise', 'S09_tone_map', 12000000), ('S09_tone_map', 'S09_encode', 6000000), ('S09_encode', 'S09_store', 2000000)]),
    'SplitInference5': (['S10_ingest', 'S10_encode', 'S10_cross', 'S10_infer', 'S10_decode'], [('S10_ingest', 'S10_encode', 802816), ('S10_encode', 'S10_cross', 802816), ('S10_cross', 'S10_infer', 802816), ('S10_infer', 'S10_decode', 4096)]),
    'CloudGameLoop6': (['S15_input', 'S15_render', 'S15_encode', 'S15_packetise', 'S15_stream', 'S15_ack'], [('S15_input', 'S15_render', 65536), ('S15_render', 'S15_encode', 8000000), ('S15_encode', 'S15_packetise', 2000000), ('S15_packetise', 'S15_stream', 1500000), ('S15_stream', 'S15_ack', 1500000)]),
    'BlobAudit5': (['S19_ingest', 'S19_digest', 'S19_parse', 'S19_filter', 'S19_seal'], [('S19_ingest', 'S19_digest', 5242880), ('S19_digest', 'S19_parse', 5242880), ('S19_parse', 'S19_filter', 2097152), ('S19_filter', 'S19_seal', 209715)]),
    'ParallelWide8': (['S33_branch_a', 'S33_branch_b', 'S33_branch_c', 'S33_branch_d', 'S33_branch_e', 'S33_branch_f', 'S33_branch_g', 'S33_branch_h'], []),
    'FedAvgRound8': (['S36_client_a', 'S36_client_b', 'S36_client_c', 'S36_client_d', 'S36_client_e', 'S36_client_f', 'S36_aggregate', 'S36_publish'], [('S36_client_a', 'S36_aggregate', 4194304), ('S36_client_b', 'S36_aggregate', 4194304), ('S36_client_c', 'S36_aggregate', 4194304), ('S36_client_d', 'S36_aggregate', 4194304), ('S36_client_e', 'S36_aggregate', 4194304), ('S36_client_f', 'S36_aggregate', 4194304), ('S36_aggregate', 'S36_publish', 4096)]),
    'WearableECG6': (['S41_read', 'S41_filter', 'S41_features', 'S41_classify', 'S41_summarize', 'S41_alert'], [('S41_read', 'S41_filter', 40960), ('S41_filter', 'S41_features', 40960), ('S41_features', 'S41_classify', 8192), ('S41_classify', 'S41_summarize', 1024), ('S41_summarize', 'S41_alert', 512)]),
    'UAVSurveyFlight6': (['S46_capture_tile', 'S46_geotag', 'S46_stitch', 'S46_orthomosaic', 'S46_index', 'S46_publish'], [('S46_capture_tile', 'S46_geotag', 6000000), ('S46_geotag', 'S46_stitch', 6000000), ('S46_stitch', 'S46_orthomosaic', 6000000), ('S46_orthomosaic', 'S46_index', 4000000), ('S46_index', 'S46_publish', 262144)]),
    'SurtracTraffic5': (['S47_sense', 'S47_predict', 'S47_schedule', 'S47_plan', 'S47_dispatch'], [('S47_sense', 'S47_predict', 32768), ('S47_predict', 'S47_schedule', 8192), ('S47_schedule', 'S47_plan', 4096), ('S47_plan', 'S47_dispatch', 1024)]),
    'AlibabaLive01': (['A01_t1', 'A01_t2', 'A01_t3', 'A01_t4', 'A01_t5', 'A01_t6'], [('A01_t1', 'A01_t2', 19333), ('A01_t1', 'A01_t3', 19333), ('A01_t2', 'A01_t4', 6554), ('A01_t3', 'A01_t5', 6554), ('A01_t4', 'A01_t6', 6554), ('A01_t5', 'A01_t6', 6554)]),
    'AlibabaLive02': (['A02_t1', 'A02_t2', 'A02_t3', 'A02_t4', 'A02_t5'], [('A02_t1', 'A02_t2', 9830), ('A02_t1', 'A02_t3', 9830), ('A02_t1', 'A02_t4', 9830), ('A02_t1', 'A02_t5', 9830)]),
    'AlibabaLive03': (['A03_t1', 'A03_t2', 'A03_t3', 'A03_t4', 'A03_t5'], [('A03_t1', 'A03_t3', 6554), ('A03_t2', 'A03_t5', 6554), ('A03_t3', 'A03_t4', 6554), ('A03_t3', 'A03_t5', 6554)]),
    'AlibabaLive04': (['A04_t1', 'A04_t2', 'A04_t3', 'A04_t4', 'A04_t5'], [('A04_t1', 'A04_t3', 9830), ('A04_t2', 'A04_t4', 12780), ('A04_t2', 'A04_t5', 12780), ('A04_t3', 'A04_t5', 6554), ('A04_t4', 'A04_t5', 6554)]),
    'AlibabaLive05': (['A05_t1', 'A05_t2', 'A05_t3', 'A05_t4', 'A05_t5'], [('A05_t1', 'A05_t3', 6554), ('A05_t2', 'A05_t4', 6554), ('A05_t3', 'A05_t5', 6554), ('A05_t4', 'A05_t5', 6554)]),
    'AlibabaLive06': (['A06_t1', 'A06_t2', 'A06_t3', 'A06_t4', 'A06_t5', 'A06_t6', 'A06_t7', 'A06_t8'], [('A06_t1', 'A06_t2', 6554), ('A06_t1', 'A06_t3', 6554), ('A06_t1', 'A06_t4', 6554), ('A06_t2', 'A06_t5', 6554), ('A06_t3', 'A06_t6', 6554), ('A06_t4', 'A06_t7', 6554), ('A06_t5', 'A06_t8', 6554), ('A06_t6', 'A06_t8', 6554), ('A06_t7', 'A06_t8', 6554)]),
    'AlibabaLive07': (['A07_t1', 'A07_t2', 'A07_t3', 'A07_t4', 'A07_t5', 'A07_t6', 'A07_t7', 'A07_t8'], [('A07_t1', 'A07_t2', 9830), ('A07_t2', 'A07_t3', 12780), ('A07_t3', 'A07_t4', 9830), ('A07_t3', 'A07_t5', 9830), ('A07_t3', 'A07_t6', 9830), ('A07_t3', 'A07_t7', 9830), ('A07_t3', 'A07_t8', 9830)]),
    'AlibabaLive08': (['A08_t1', 'A08_t2', 'A08_t3', 'A08_t4', 'A08_t5', 'A08_t6', 'A08_t7'], [('A08_t1', 'A08_t4', 6554), ('A08_t1', 'A08_t5', 6554), ('A08_t2', 'A08_t4', 6554), ('A08_t2', 'A08_t5', 6554), ('A08_t3', 'A08_t4', 19333), ('A08_t4', 'A08_t6', 16056), ('A08_t5', 'A08_t7', 6554)]),
    'AlibabaLive09': (['A09_t1', 'A09_t2', 'A09_t3', 'A09_t4', 'A09_t5', 'A09_t6', 'A09_t7', 'A09_t8', 'A09_t9', 'A09_t10'], [('A09_t1', 'A09_t4', 9830), ('A09_t2', 'A09_t5', 9830), ('A09_t3', 'A09_t5', 9830), ('A09_t4', 'A09_t6', 12780), ('A09_t4', 'A09_t7', 12780), ('A09_t4', 'A09_t8', 12780), ('A09_t5', 'A09_t9', 19333), ('A09_t6', 'A09_t9', 9830), ('A09_t7', 'A09_t9', 9830), ('A09_t8', 'A09_t9', 9830), ('A09_t9', 'A09_t10', 19333)]),
    'AlibabaLive10': (['A10_t1', 'A10_t2', 'A10_t3', 'A10_t4', 'A10_t5', 'A10_t6', 'A10_t7'], [('A10_t1', 'A10_t5', 6554), ('A10_t2', 'A10_t6', 6554), ('A10_t3', 'A10_t7', 6554), ('A10_t4', 'A10_t7', 6554), ('A10_t5', 'A10_t7', 6554), ('A10_t6', 'A10_t7', 6554)]),
    'AlibabaLive11': (['A11_t1', 'A11_t2', 'A11_t3', 'A11_t4', 'A11_t5', 'A11_t6', 'A11_t7', 'A11_t8', 'A11_t9', 'A11_t10'], [('A11_t1', 'A11_t2', 16056), ('A11_t1', 'A11_t3', 16056), ('A11_t1', 'A11_t4', 16056), ('A11_t1', 'A11_t5', 16056), ('A11_t1', 'A11_t6', 16056), ('A11_t1', 'A11_t7', 16056), ('A11_t1', 'A11_t8', 16056), ('A11_t1', 'A11_t9', 16056), ('A11_t1', 'A11_t10', 16056), ('A11_t2', 'A11_t10', 12780), ('A11_t3', 'A11_t10', 16056), ('A11_t4', 'A11_t10', 16056), ('A11_t5', 'A11_t10', 16056), ('A11_t6', 'A11_t10', 16056), ('A11_t7', 'A11_t10', 16056), ('A11_t8', 'A11_t10', 16056), ('A11_t9', 'A11_t10', 16056)]),
    'AlibabaLive12': (['A12_t1', 'A12_t2', 'A12_t3', 'A12_t4', 'A12_t5', 'A12_t6', 'A12_t7', 'A12_t8', 'A12_t9'], [('A12_t1', 'A12_t2', 16056), ('A12_t1', 'A12_t3', 16056), ('A12_t1', 'A12_t4', 16056), ('A12_t1', 'A12_t5', 16056), ('A12_t1', 'A12_t6', 16056), ('A12_t1', 'A12_t7', 16056), ('A12_t1', 'A12_t8', 16056), ('A12_t1', 'A12_t9', 16056)]),
    'AlibabaLive13': (['A13_t1', 'A13_t2', 'A13_t3', 'A13_t4', 'A13_t5', 'A13_t6', 'A13_t7', 'A13_t8', 'A13_t9', 'A13_t10', 'A13_t11', 'A13_t12'], [('A13_t1', 'A13_t7', 16056), ('A13_t2', 'A13_t7', 9830), ('A13_t3', 'A13_t4', 9830), ('A13_t3', 'A13_t5', 9830), ('A13_t3', 'A13_t6', 9830), ('A13_t4', 'A13_t7', 12780), ('A13_t5', 'A13_t7', 12780), ('A13_t6', 'A13_t7', 12780), ('A13_t7', 'A13_t8', 25887), ('A13_t7', 'A13_t9', 25887), ('A13_t7', 'A13_t10', 25887), ('A13_t7', 'A13_t11', 25887), ('A13_t8', 'A13_t12', 16056)]),
    'AlibabaLive14': (['A14_t1', 'A14_t2', 'A14_t3', 'A14_t4', 'A14_t5', 'A14_t6', 'A14_t7', 'A14_t8', 'A14_t9', 'A14_t10', 'A14_t11', 'A14_t12', 'A14_t13', 'A14_t14'], [('A14_t1', 'A14_t7', 6554), ('A14_t2', 'A14_t7', 6554), ('A14_t3', 'A14_t12', 6554), ('A14_t4', 'A14_t8', 16056), ('A14_t4', 'A14_t9', 16056), ('A14_t5', 'A14_t8', 12780), ('A14_t6', 'A14_t12', 12780), ('A14_t7', 'A14_t9', 6554), ('A14_t8', 'A14_t10', 12780), ('A14_t9', 'A14_t11', 12780), ('A14_t10', 'A14_t12', 12780), ('A14_t11', 'A14_t13', 6554), ('A14_t12', 'A14_t13', 12780), ('A14_t13', 'A14_t14', 6554)]),
    'AlibabaLive15': (['A15_t1', 'A15_t2', 'A15_t3', 'A15_t4', 'A15_t5', 'A15_t6', 'A15_t7', 'A15_t8', 'A15_t9'], [('A15_t1', 'A15_t6', 9830), ('A15_t2', 'A15_t7', 9830), ('A15_t3', 'A15_t9', 9830), ('A15_t4', 'A15_t8', 9830), ('A15_t5', 'A15_t9', 9830), ('A15_t6', 'A15_t9', 12780), ('A15_t7', 'A15_t9', 12780), ('A15_t8', 'A15_t9', 16056)]),
    'AlibabaLive16': (['A16_t1', 'A16_t2', 'A16_t3', 'A16_t4', 'A16_t5', 'A16_t6', 'A16_t7', 'A16_t8', 'A16_t9', 'A16_t10', 'A16_t11', 'A16_t12', 'A16_t13', 'A16_t14', 'A16_t15', 'A16_t16'], [('A16_t1', 'A16_t12', 12780), ('A16_t2', 'A16_t9', 9830), ('A16_t2', 'A16_t10', 9830), ('A16_t3', 'A16_t13', 9830), ('A16_t4', 'A16_t11', 6554), ('A16_t5', 'A16_t7', 6554), ('A16_t6', 'A16_t14', 9830), ('A16_t7', 'A16_t8', 6554), ('A16_t8', 'A16_t9', 6554), ('A16_t8', 'A16_t10', 6554), ('A16_t8', 'A16_t11', 6554), ('A16_t8', 'A16_t12', 6554), ('A16_t8', 'A16_t14', 6554), ('A16_t9', 'A16_t12', 6554), ('A16_t10', 'A16_t13', 6554), ('A16_t11', 'A16_t14', 6554), ('A16_t12', 'A16_t15', 6554), ('A16_t13', 'A16_t16', 6554), ('A16_t14', 'A16_t16', 9830), ('A16_t15', 'A16_t16', 6554)]),
    'AlibabaLive17': (['A17_t1', 'A17_t2', 'A17_t3', 'A17_t4', 'A17_t5', 'A17_t6', 'A17_t7', 'A17_t8', 'A17_t9', 'A17_t10', 'A17_t11', 'A17_t12', 'A17_t13', 'A17_t14', 'A17_t15', 'A17_t16', 'A17_t17', 'A17_t18'], [('A17_t1', 'A17_t7', 6554), ('A17_t2', 'A17_t17', 6554), ('A17_t3', 'A17_t8', 6554), ('A17_t4', 'A17_t9', 6554), ('A17_t5', 'A17_t14', 6554), ('A17_t6', 'A17_t10', 6554), ('A17_t7', 'A17_t17', 6554), ('A17_t8', 'A17_t11', 6554), ('A17_t9', 'A17_t12', 6554), ('A17_t10', 'A17_t15', 6554), ('A17_t11', 'A17_t13', 6554), ('A17_t12', 'A17_t14', 6554), ('A17_t13', 'A17_t17', 6554), ('A17_t14', 'A17_t15', 6554), ('A17_t15', 'A17_t16', 6554), ('A17_t16', 'A17_t17', 6554), ('A17_t17', 'A17_t18', 6554)]),
    'AlibabaLive18': (['A18_t1', 'A18_t2', 'A18_t3', 'A18_t4', 'A18_t5', 'A18_t6', 'A18_t7', 'A18_t8', 'A18_t9', 'A18_t10', 'A18_t11', 'A18_t12', 'A18_t13', 'A18_t14', 'A18_t15'], [('A18_t1', 'A18_t3', 9830), ('A18_t2', 'A18_t4', 9830), ('A18_t2', 'A18_t5', 9830), ('A18_t2', 'A18_t6', 9830), ('A18_t2', 'A18_t7', 9830), ('A18_t2', 'A18_t8', 9830), ('A18_t3', 'A18_t9', 16056), ('A18_t4', 'A18_t10', 16056), ('A18_t5', 'A18_t11', 16056), ('A18_t6', 'A18_t12', 16056), ('A18_t7', 'A18_t13', 16056), ('A18_t8', 'A18_t14', 16056), ('A18_t9', 'A18_t15', 16056), ('A18_t10', 'A18_t15', 16056), ('A18_t11', 'A18_t15', 16056), ('A18_t12', 'A18_t15', 16056), ('A18_t13', 'A18_t15', 16056), ('A18_t14', 'A18_t15', 16056)]),
    'AlibabaLive19': (['A19_t1', 'A19_t2', 'A19_t3', 'A19_t4', 'A19_t5', 'A19_t6', 'A19_t7', 'A19_t8', 'A19_t9', 'A19_t10', 'A19_t11', 'A19_t12', 'A19_t13', 'A19_t14', 'A19_t15', 'A19_t16', 'A19_t17', 'A19_t18'], [('A19_t1', 'A19_t11', 6554), ('A19_t2', 'A19_t18', 6554), ('A19_t3', 'A19_t12', 6554), ('A19_t4', 'A19_t18', 6554), ('A19_t5', 'A19_t13', 6554), ('A19_t6', 'A19_t18', 6554), ('A19_t7', 'A19_t14', 6554), ('A19_t8', 'A19_t18', 6554), ('A19_t9', 'A19_t15', 6554), ('A19_t10', 'A19_t17', 6554), ('A19_t11', 'A19_t18', 6554), ('A19_t12', 'A19_t18', 6554), ('A19_t13', 'A19_t18', 6554), ('A19_t14', 'A19_t18', 6554), ('A19_t15', 'A19_t16', 6554), ('A19_t16', 'A19_t17', 6554), ('A19_t17', 'A19_t18', 6554)]),
    'AlibabaLive20': (['A20_t1', 'A20_t2', 'A20_t3', 'A20_t4', 'A20_t5', 'A20_t6', 'A20_t7', 'A20_t8', 'A20_t9', 'A20_t10', 'A20_t11', 'A20_t12', 'A20_t13', 'A20_t14', 'A20_t15', 'A20_t16'], [('A20_t1', 'A20_t11', 9830), ('A20_t2', 'A20_t6', 9830), ('A20_t2', 'A20_t11', 9830), ('A20_t3', 'A20_t7', 11469), ('A20_t3', 'A20_t11', 11469), ('A20_t4', 'A20_t8', 9830), ('A20_t5', 'A20_t9', 9830), ('A20_t5', 'A20_t13', 9830), ('A20_t6', 'A20_t14', 17695), ('A20_t7', 'A20_t10', 16056), ('A20_t8', 'A20_t13', 12780), ('A20_t9', 'A20_t11', 16056), ('A20_t10', 'A20_t13', 12780), ('A20_t11', 'A20_t12', 19333), ('A20_t12', 'A20_t16', 16056), ('A20_t13', 'A20_t14', 20972), ('A20_t14', 'A20_t15', 19333), ('A20_t15', 'A20_t16', 16056)]),
}


def _dag_app_factory(app_name: str, task_names: list[str], edges: list[tuple[str, str, int]]):
    def factory():
        parents_of: dict[str, list[str]] = {name: [] for name in task_names}
        children_of: dict[str, list[str]] = {name: [] for name in task_names}
        edge_payloads: dict[str, dict[str, int]] = {}
        for src, dst, bytes_uv in edges:
            children_of[src].append(dst)
            parents_of[dst].append(src)
            edge_payloads.setdefault(src, {})[dst] = int(bytes_uv)
        tasks = {}
        for name in task_names:
            info = {}
            if parents_of[name]:
                info['parents'] = list(parents_of[name])
            if children_of[name]:
                info['children'] = list(children_of[name])
            tasks[name] = info
        entry_names = [name for name in task_names if not parents_of[name]]
        return _application_from_dict(
            app_name,
            tasks,
            entry_names=entry_names,
            edge_payloads=edge_payloads,
        )
    return factory


def _fused_app_factory(app_name, stage_task_names=()):
    """The fused mode of an application: one task node, no edges."""
    def factory():
        return _application_from_dict(
            app_name,
            {app_name: {}},
            entry_names=[app_name],
            stage_task_names=stage_task_names,
        )
    return factory


for _app_name, (_task_names, _edges) in {
    **_CATALOGUE_AND_ALIBABA_DAG_SPECS,
    **_PUBLIC_CHAIN_SPECS,
}.items():
    register_application(_app_name, _dag_app_factory(_app_name, _task_names, _edges))
    register_application(
        f'Fused{_app_name}',
        _fused_app_factory(f'Fused{_app_name}', _task_names),
    )


register_application('SurveillanceCascade9', _surveillance_cascade_9)
register_application(
    'FusedSurveillanceCascade9',
    _fused_app_factory('FusedSurveillanceCascade9', [
        'SurveillanceCapture', 'SurveillanceDownscale',
        'SurveillanceMotionGate', 'SurveillanceDetect',
        'SurveillanceSceneStats', 'SurveillanceNms',
        'SurveillanceTrack', 'SurveillanceClassify',
        'SurveillanceAlert',
    ]),
)
register_application('NaiveFormulaSerialized', _naive_formula_serialized)
register_application('NaiveFormulaParallelized', _naive_formula_parallelized)
register_application('FusedNaiveFormulaSerialized', _fused_naive_formula_serialized)


class MemoryDatabase(BaseDatabase):

    def __init__(self, seed: bool = True):
        self._tasks: dict[str, Task] = {}
        self._applications: dict[str, Application] = {}
        if seed:
            self._seed()

    def _seed(self):
        for name, factory in SEEDED_APPLICATION_FACTORIES.items():
            self._applications[name] = factory()
        # derive the task list from each application's DAG
        for app in self._applications.values():
            for task_name in app.tasksWithDependency:
                self._tasks.setdefault(task_name, Task(task_name))
            for twd in app.tasksWithDependency.values():
                for t in list(twd.parents) + list(twd.children):
                    self._tasks.setdefault(t.name, Task(t.name))

    def readTasks(self) -> dict[str, Task]:
        return dict(self._tasks)

    def writeTask(self, task: Task):
        self._tasks[task.name] = task

    def readApplications(self) -> dict[str, Application]:
        return dict(self._applications)

    def writeApplication(self, application: Application):
        self._applications[application.name] = application

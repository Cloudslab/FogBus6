
from ..tasks.base import BaseTask
from ..tasks.catalogueTasks import TASK_TABLE as _CATALOGUE_TASK_TABLE
from ..tasks.fusedApplications import fused_application_of
from ..tasks.publicApplications import (
    S50_decode_frame,
    S50_emit_alert,
    S50_letterbox_blob,
    S50_nms_associate,
    S50_onnx_infer,
    S51_arrhythmia_score,
    S51_bandpass_qrs,
    S51_clinical_alert,
    S51_decode_mit212,
    S51_hrv_morphology,
    S51_rpeak_segment,
)

#: Every task of every catalogue application, by name.
_CATALOGUE_TASKS = frozenset(_CATALOGUE_TASK_TABLE)

#: S08 SurveillanceCascade9: nine stages, one module. Kept as a table so adding a
#: stage is one line rather than a further branch in the chain below.
_SURVEILLANCE_TASKS = {
    'SurveillanceCapture': 'SurveillanceCapture',
    'SurveillanceDownscale': 'SurveillanceDownscale',
    'SurveillanceMotionGate': 'SurveillanceMotionGate',
    'SurveillanceDetect': 'SurveillanceDetect',
    'SurveillanceSceneStats': 'SurveillanceSceneStats',
    'SurveillanceNms': 'SurveillanceNms',
    'SurveillanceTrack': 'SurveillanceTrack',
    'SurveillanceClassify': 'SurveillanceClassify',
    'SurveillanceAlert': 'SurveillanceAlert',
}

#: S50 DeFogTrafficONNX5 and S51 PhysioNetMITBIH6 task names to classes.
_PUBLIC_APP_TASKS = {
    'S50_decode_frame': S50_decode_frame,
    'S50_letterbox_blob': S50_letterbox_blob,
    'S50_onnx_infer': S50_onnx_infer,
    'S50_nms_associate': S50_nms_associate,
    'S50_emit_alert': S50_emit_alert,
    'S51_decode_mit212': S51_decode_mit212,
    'S51_bandpass_qrs': S51_bandpass_qrs,
    'S51_rpeak_segment': S51_rpeak_segment,
    'S51_hrv_morphology': S51_hrv_morphology,
    'S51_arrhythmia_score': S51_arrhythmia_score,
    'S51_clinical_alert': S51_clinical_alert,
}


def initTask(taskName: str) -> BaseTask | None:
    task = None
    if taskName == 'NaiveFormula0':
        from ..tasks.naiveFormula0 import NaiveFormula0
        task = NaiveFormula0()
    elif taskName == 'NaiveFormula1':
        from ..tasks.naiveFormula1 import NaiveFormula1
        task = NaiveFormula1()
    elif taskName == 'NaiveFormula2':
        from ..tasks.naiveFormula2 import NaiveFormula2
        task = NaiveFormula2()
    elif taskName == 'NaiveFormula3':
        from ..tasks.naiveFormula3 import NaiveFormula3
        task = NaiveFormula3()
    elif taskName == 'FusedNaiveFormulaSerialized':
        from ..tasks.fusedNaiveFormulaSerialized import (
            FusedNaiveFormulaSerialized,
        )
        task = FusedNaiveFormulaSerialized()
    elif taskName.startswith('ObjectDetectionYolov7'):
        from ..tasks.object_detection_yolov7 import ObjectDetectionYoloV7
        task = ObjectDetectionYoloV7()
    elif taskName in _CATALOGUE_TASKS:
        from ..tasks.catalogueTasks import CatalogueTask
        task = CatalogueTask(taskName)
    elif fused_application_of(taskName) is not None:
        # A fused application is one task that runs every stage of its
        # distributed counterpart in this process; the mapping lives in one
        # table so the two cannot drift apart.
        from ..tasks.fusedApplications import FusedApplication
        task = FusedApplication(fused_application_of(taskName))
    elif taskName in _SURVEILLANCE_TASKS:
        import importlib
        module = importlib.import_module(
            '..tasks.surveillanceCascade9', package=__package__)
        task = getattr(module, _SURVEILLANCE_TASKS[taskName])()
    elif taskName in _PUBLIC_APP_TASKS:
        task = _PUBLIC_APP_TASKS[taskName]()
    elif taskName.startswith('TrafficLightStatus'):
        from ..tasks.trafficLightStatus import TrafficLightStatus
        task = TrafficLightStatus()
    return task

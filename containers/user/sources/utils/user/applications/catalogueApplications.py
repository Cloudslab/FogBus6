"""User-side applications for the catalogue: one class per row.

All six verified applications are serial chains, so the user side is the same
program with a different name and a different first stage. The class is generated
from the table in the task executor's catalogue module rather than written six
times; a hand-written copy of the same six lines is six places for a typo.

The request carries a seed. Every stage derives its data from it, so the payload
that crosses the network is kilobyte-scale state and the frame stays where it is
captured --- the same convention S08 uses.
"""

from pprint import pformat
from time import time

from ...component.basic import BasicComponent
from .base import ApplicationUserSide

#: application name -> the id the master registers it under
CATALOGUE_APPLICATIONS = {
    "VideoOcrPipeline6": "W2",
    "MedicalStreamAnalytics8": "W3",
    "CameraCapturePipeline6": "S09",
    "SplitInference5": "S10",
    "CloudGameLoop6": "S15",
    "BlobAudit5": "S19",
    "ParallelWide8": "S33",
    "FedAvgRound8": "S36",
    "WearableECG6": "S41",
    "UAVSurveyFlight6": "S46",
    "SurtracTraffic5": "S47",
    "DeFogTrafficONNX5": "S50",
    "PhysioNetMITBIH6": "S51",
    **{f"AlibabaLive{idx:02d}": f"A{idx:02d}" for idx in range(1, 21)},
}


class CatalogueApplication(ApplicationUserSide):
    """One request through a catalogue application."""

    def __init__(self, appName, basicComponent: BasicComponent):
        super().__init__(appName=appName, basicComponent=basicComponent)

    def prepare(self):
        pass

    def _run(self):
        self.basicComponent.debugLogger.info(
            'Application is running: %s', self.appName)

        print('seed = ', end='')
        seed = int(input())

        # Marker and timer before the queue, for the reason given in
        # surveillanceCascade9.py: a post-send marker inverts against a fast
        # result and drops the fastest requests from the sample.
        lastDataSentTime = time()
        self.basicComponent.debugLogger.info(
            'Data has sent (seed): %d', seed)
        self.dataToSubmit.put({'seed': seed})

        result = self.resultForActuator.get()
        responseTime = (time() - lastDataSentTime) * 1000
        self.responseTime.update(responseTime)
        self.responseTimeCount += 1

        summary = {
            key: result.get(key)
            for key in ('detect', 'score', 'trace', 'kept', 'tracks',
                        'alert', 'sha256', 'records', 'top_class',
                        'detections', 'beats', 'ectopic', 'sum', 'count',
                        'copied', 'checksum', 'digest', 'bytes',
                        'json_bytes', 'sink_count')
            if isinstance(result, dict) and key in result
        }
        if not summary and isinstance(result, dict):
            summary = {
                k: v for k, v in result.items() if k != 'sink_results'
            }
        self.basicComponent.debugLogger.info(
            'The result is: \r\n%s', pformat(summary))


def make_application(app_name):
    """The user-side class for a catalogue application, bound to its name."""
    if app_name not in CATALOGUE_APPLICATIONS:
        raise KeyError(f"unknown catalogue application {app_name!r}")

    class _Application(CatalogueApplication):
        def __init__(self, basicComponent: BasicComponent):
            CatalogueApplication.__init__(self, app_name, basicComponent)

    _Application.__name__ = f"Catalogue_{app_name}"
    return _Application

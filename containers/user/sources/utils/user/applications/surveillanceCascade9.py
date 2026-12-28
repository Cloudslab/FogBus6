from pprint import pformat
from time import time

from ...component.basic import BasicComponent
from .base import ApplicationUserSide


class SurveillanceCascade9(ApplicationUserSide):
    """S08: a camera request through the nine-stage edge cascade.

    The request carries a seed; every stage derives its data from it, so the raw
    frame is generated where the capture task runs rather than crossed the
    network. The user-side clock is the same one every E1 condition uses.
    """

    def __init__(
            self,
            basicComponent: BasicComponent):
        super().__init__(
            appName='SurveillanceCascade9',
            basicComponent=basicComponent)

    def prepare(self):
        pass

    def _run(self):
        self.basicComponent.debugLogger.info(
            'Application is running: %s', self.appName)

        # The seed is the request's only input, and it plays the part a,b,c play
        # in the NaiveFormula applications.
        print('seed = ', end='')
        seed = int(input())

        inputData = {'seed': seed}

        # The marker goes out *before* the data is queued, and the timer starts
        # with it. FogBus2's applications queue the request and then log, which
        # makes the log line a *post-send* marker: when the result comes back
        # faster than the main thread is rescheduled, the result line is written
        # first and the measured interval is negative. That is not a clock
        # problem and not a slow request --- it is a boundary drawn on the wrong
        # side of the send, and it silently drops exactly the fastest requests.
        lastDataSentTime = time()
        self.basicComponent.debugLogger.info(
            'Data has sent (seed): %d', seed)
        self.dataToSubmit.put(inputData)

        result = self.resultForActuator.get()
        responseTime = (time() - lastDataSentTime) * 1000
        self.responseTime.update(responseTime)
        self.responseTimeCount += 1

        summary = {
            'alert': result.get('alert'),
            'detections': result.get('detections'),
            'tracks': result.get('tracks'),
            'kept': result.get('kept'),
        }
        self.basicComponent.debugLogger.info(
            'The result is: \r\n%s', pformat(summary))

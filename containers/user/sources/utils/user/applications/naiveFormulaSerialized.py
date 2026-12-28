from pprint import pformat
from time import time

from ...component.basic import BasicComponent
from .base import ApplicationUserSide


class NaiveFormulaSerialized(ApplicationUserSide):

    def __init__(
            self,
            basicComponent: BasicComponent):
        super().__init__(
            appName='NaiveFormulaSerialized',
            basicComponent=basicComponent)

    def prepare(self):
        pass

    def _run(self):
        self.basicComponent.debugLogger.info(
            'Application is running: %s', self.appName)

        # get user input of a, b, and c
        print('a = ', end='')
        a = int(input())
        print('b = ', end='')
        b = int(input())
        print('c = ', end='')
        c = int(input())

        inputData = {
            'a': a,
            'b': b,
            'c': c
        }

        # put it in to data uploading queue
        # Marker and timer before the queue, so a fast result cannot be logged
        # before the send it belongs to (see surveillanceCascade9.py).
        lastDataSentTime = time()
        self.basicComponent.debugLogger.info(
            'Data has sent (a, b, c): %.2f, %.2f, %.2f', a, b, c)
        self.dataToSubmit.put(inputData)

        # wait for all the final result
        result = self.resultForActuator.get()
        responseTime = (time() - lastDataSentTime) * 1000
        self.responseTime.update(responseTime)
        self.responseTimeCount += 1

        for key, value in result.items():
            result[key] = '{:.4f}'.format(value)
        self.basicComponent.debugLogger.info(
            'The result is: \r\n%s', pformat(result))

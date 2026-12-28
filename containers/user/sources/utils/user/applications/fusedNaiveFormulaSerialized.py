"""The fused fast path as the user sees it: one task, not four.

This application is the measurement counterpart of
:class:`~utils.user.applications.naiveFormulaSerialized.NaiveFormulaSerialized`.
It reads the same three integers from stdin, submits the same ``{a, b, c}``
payload and prints the same terminal result; the only difference is that it
submits **one** task of type ``FusedNaiveFormulaSerialized``, which runs the
whole chain in its own process, instead of four chained tasks that each run in
a separate interpreter.

That single registration is what makes the measured response-time difference
attributable to the execution mode: the I/O, the input parsing, the submission
queue and the result formatting are line-for-line the baseline application's.
"""

from pprint import pformat
from time import time

from ...component.basic import BasicComponent
from .base import ApplicationUserSide


class FusedNaiveFormulaSerialized(ApplicationUserSide):

    def __init__(
            self,
            basicComponent: BasicComponent):
        super().__init__(
            appName='FusedNaiveFormulaSerialized',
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

        # wait for the final result; the fused task is the only task, so the
        # first result the actuator sees is already the terminal one
        result = self.resultForActuator.get()
        responseTime = (time() - lastDataSentTime) * 1000
        self.responseTime.update(responseTime)
        self.responseTimeCount += 1

        for key, value in result.items():
            result[key] = '{:.4f}'.format(value)
        self.basicComponent.debugLogger.info(
            'The result is: \r\n%s', pformat(result))

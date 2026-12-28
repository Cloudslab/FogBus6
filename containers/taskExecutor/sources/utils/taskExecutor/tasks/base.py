from abc import abstractmethod

from ...types import ProcessingTime, SequenceMedian


class BaseTask:

    def __init__(self, taskID: int, taskName: str):
        self.taskID = taskID
        self.taskName = taskName
        self.taskCalls = 0
        self.processingTime = SequenceMedian()
        self.medianProcessingTime = ProcessingTime(
            taskExecutorName=taskName)
        self.processedCount = 0

    @abstractmethod
    def exec(self, inputData):
        pass

    def resetPerRequest(self) -> None:
        """Forget anything the previous request left on this task body.

        A task executor process serves one stage and is now reused across
        requests, so a body that keeps partial results between calls would mix
        the two requests, and the processing-time median it uploads every thirty
        seconds would describe neither request. The default body keeps nothing
        but the median window, which is reset here for every body.
        """
        self.processingTime = SequenceMedian()
        self.medianProcessingTime = ProcessingTime(
            taskExecutorName=self.medianProcessingTime.taskExecutorName)

    def updateProcessingTime(self, processingTime: float):
        self.processingTime.update(processingTime)
        self.medianProcessingTime.processingTime = self.processingTime.median()

from ...component.platformInfo import PlatformInfo
from ..basic.autoDictionary import AutoDictionary
from ..basic.serializableDictionary import SerializableDictionary
from .resources import Resources


class ProcessingTime(AutoDictionary, SerializableDictionary):
    def __init__(
        self,
        taskExecutorName: str,
        processingTime: int = 0,
        resources: Resources = Resources(),  # noqa: B008
        platform: PlatformInfo = PlatformInfo(),
    ):
        self.taskExecutorName = taskExecutorName
        self.processingTime = processingTime
        self.resources = resources
        self.platform = platform

    @staticmethod
    def fromDict(inDict: dict):
        processingTime = ProcessingTime(
            platform=PlatformInfo.fromDict(inDict["platform"]),
            taskExecutorName=inDict["taskExecutorName"],
            processingTime=inDict["processingTime"],
            resources=Resources.fromDict(inDict["resources"]),
        )
        return processingTime

    def toDict(self) -> dict:
        inDict = {
            "platform": self.platform.toDict(),
            "taskExecutorName": self.taskExecutorName,
            "processingTime": self.processingTime,
            "resources": self.resources.toDict(),
        }
        return inDict

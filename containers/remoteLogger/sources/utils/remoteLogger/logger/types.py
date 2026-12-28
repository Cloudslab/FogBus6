
from ...types.hostProfiles.actorResources import ActorResources
from ...types.hostProfiles.images import Images
from ...types.hostProfiles.processingTime import ProcessingTime
from ...types.hostProfiles.runningContainres import RunningContainers

AllImages = dict[str, Images]
AllResources = dict[str, ActorResources]
AllRunningContainers = dict[str, RunningContainers]
AllDataRate = dict[str, dict[str, float]]
AllDelay = dict[str, dict[str, float]]
AllLatency = dict[str, dict[str, float]]
AllPacketSize = dict[str, dict[str, int]]
AllProcessingTime = dict[str, ProcessingTime]
AllResponseTime = dict[str, float]

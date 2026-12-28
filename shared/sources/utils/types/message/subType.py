from enum import Enum, unique


@unique
class MessageSubType(Enum):
    NONE = ""
    DEFAULT = "default"
    EXPERIMENTAL = "experimental"
    REGISTER = "register"
    REGISTERED = "registered"
    RUN_TASK_EXECUTOR = "runTaskExecutor"
    LOOKUP = "lookup"
    READY = "ready"
    SERVICE_READY = "serviceReady"
    SENSORY_DATA = "sensoryData"
    INTERMEDIATE_DATA = "intermediateData"
    WAITING = "waiting"
    WAIT = "wait"
    REUSE = "reuse"
    RESULT = "result"
    FINAL_RESULT = "finalResult"
    EXIT = "exit"
    STOP = "stop"
    GET_PROFILES = "getProfiles"
    PROFILES_INFO = "profilesInfo"
    INIT_NEW_MASTER = "initNewMaster"
    MEDIAN_RECEIVED_PACKET_SIZE = "medianReceivedPacketSize"
    MEDIAN_PROCESSING_TIME = "medianProcessingTime"
    HOST_RESOURCES = "hostResources"
    RESPONSE_TIME = "responseTime"
    DELAYS = "delays"
    CONTAINER_IMAGES_AND_RUNNING_CONTAINERS = (
        "containerImagesAndRunningContainers"  # noqa: E501
    )
    LATENCY = "latency"
    REQUEST_PROFILES = "requestProfiles"
    ALL_RESOURCES_PROFILES = "allResourcesProfiles"
    REQUEST_ACTORS_INFO = "requestActorsInfo"
    ACTORS_INFO = "actorsInfo"
    ADVERTISE_MASTER = "advertiseMaster"
    DATA_RATE_TEST = "dataRateTest"
    LATENCY_TEST = "latencyTest"
    CONNECT_TO_NEW_MASTER = "connectToNewMaster"
    TIME_DIFFERENCE = "timeDifference"
    ACTORS_COUNT = "actorsCount"
    PROBE = "probe"
    NO_ACTOR = "noActor"
    #: Actor -> master: this host refused the placement (it is over its own
    #: utilisation limit), so the task has to go somewhere else. Distinct from
    #: NO_ACTOR, which is master -> user and means no actor exists at all.
    PLACEMENT_REJECTED = "placementRejected"
    #: The commit-time check refused the placement; the user request is over.
    SECURITY_DENIED = "securityDenied"
    PROFILES = "profiles"

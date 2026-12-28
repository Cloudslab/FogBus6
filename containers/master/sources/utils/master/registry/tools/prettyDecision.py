from pprint import pformat

from ...scheduler.types.decision import Decision
from ..registered.actors import RegisteredActors


def prettyDecision(decision: Decision, registeredActor: RegisteredActors):
    inDict = {}
    taskNameList = decision.user.taskNameList
    indexToHostID = decision.indexToHostID
    indexSequence = decision.indexSequence
    for i, taskName in enumerate(taskNameList):
        if isinstance(indexToHostID, dict):
            # Random/RoundRobin: {actorIndex: hostID}; indexSequence[i] is the
            # chosen actor index for task i.
            actorHostID = indexToHostID[indexSequence[i]]
        else:
            # NSGA: per-task list of hostIDs.
            actorHostID = indexToHostID[i]
        inDict[taskName] = registeredActor[actorHostID].nameLogPrinting
    return pformat(inDict, indent=8)

from random import randint
from time import time

from sec_conec_policy.registry import register_scheduler

from ....types import Component
from ...registry.roles.actor import Actor
from ...registry.roles.user import User
from ..base import BaseScheduler as SchedulerPolicy
from ..baseScaler.base import Scaler
from ..baseScaler.policies.scalerRandomPolicy import ScalerRandomPolicy
from ..tierMask import placementIndices
from ..types import Decision


@register_scheduler('RoundRobin')
class SchedulerRoundRobinPolicy(SchedulerPolicy):
    def __init__(
            self,
            isContainerMode: bool,
            *args,
            **kwargs):
        """
        :param isContainerMode: Whether this component is running in container
        :param args:
        :param kwargs:
        """
        super().__init__('RoundRobin', isContainerMode, *args, **kwargs)

    def _schedule(self, *args, **kwargs) -> Decision:
        """
        :param args:
        :param kwargs:
        :return: A decision object
        """

        user: User = kwargs['user']
        allActors: list[Actor] = kwargs['allActors']
        # Get what tasks are required
        taskNameList = user.application.taskNameList

        startTime = time()
        indexSequence = ['' for _ in range(len(taskNameList))]
        indexToHostID = {}
        # Each task cycles through the actors its residency mask permits, in
        # registration order. With no mask the candidate list is every actor, so
        # the rotation is the historical i % actorsNum.
        tierMask = getattr(user.application, 'tierMask', None) or {}
        # A fused application declares the stages its single task executes, and
        # a fused placement has to satisfy every stage's residency rule, so the
        # candidates are the intersection over those stages rather than the
        # fused task's own class (which usually names no stage at all).
        stageTaskNames = list(
            getattr(user.application, 'stageTaskNames', None) or [])
        rotation = 0
        for i, task in enumerate(taskNameList):
            candidates = placementIndices(allActors, task, tierMask,
                                          stageTaskNames)
            actorIndex = candidates[rotation % len(candidates)]
            rotation += 1
            indexSequence[i] = str(actorIndex)
            actor = allActors[actorIndex]
            indexToHostID[str(actorIndex)] = actor.hostID
        schedulingTime = (time() - startTime) * 1000

        # Create a decision object and return.
        #
        # No objective estimate. ``Estimator.estimateCost`` takes the NSGA
        # chromosome convention --- one entry per task followed by two entries for
        # the user's entry and exit actors --- and scores ``indexSequence[:-2]``
        # against the task list. Round-robin produces a task-only sequence,
        # because that is what the decision consumer requires: for a dict
        # ``indexToHostID`` it iterates ``indexSequence`` and indexes
        # ``application.taskNameList[i]``, so a sequence two entries longer would
        # overflow the task list. Calling the estimator with the task-only
        # sequence raised ``Individual length (2) is not correct (4)`` inside
        # ``_registerUser``, which aborted registration: no decision was queued,
        # nothing was dispatched, and every request hung until the user-side
        # timeout. A round-robin policy has no objective to estimate in the first
        # place, so it leaves ``cost`` at the Decision default, as ``Random`` does.
        decision = Decision(
            user=user,
            indexSequence=indexSequence,
            indexToHostID=indexToHostID,
            schedulingTime=schedulingTime
        )
        return decision

    @staticmethod
    def estimateCost(decision: Decision, **kwargs) -> float:
        # We use estimator in NAGA as an Example
        # You may develop your own with the following used values
        from ..estimator.estimator import Estimator
        # Get necessary params from the key args
        user = kwargs['user']
        master = kwargs['master']
        systemPerformance = kwargs['systemPerformance']
        allActors = kwargs['allActors']
        isContainerMode = kwargs['isContainerMode']
        # Init the estimator
        estimator = Estimator(
            user=user,
            master=master,
            systemPerformance=systemPerformance,
            allActors=allActors,
            isContainerMode=isContainerMode)
        indexSequence = [int(i) for i in decision.indexSequence]
        # Estimate the cost
        estimatedCost = estimator.estimateCost(indexSequence)
        return estimatedCost

    def getBestMaster(self, *args, **kwargs) -> Component | None:
        """

        :param args:
        :param kwargs:
        :return: A Master used to ask user to request when this Master is busy
        """
        user: User = kwargs['user']
        knownMasters: list[Component] = kwargs['knownMasters']
        mastersNum = len(knownMasters)
        if mastersNum == 0:
            return None
        return knownMasters[randint(0, mastersNum - 1)]

    def prepareScaler(self, *args, **kwargs) -> Scaler:
        # Create a scaler object and return
        scaler = ScalerRandomPolicy(*args, **kwargs)
        return scaler

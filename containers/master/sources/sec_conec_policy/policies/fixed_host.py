"""Pin every task of a request to one named actor.

A forced placement answers a question the mixed scheduler arm cannot: what does
*this* host cost for *this* request. The existing fleet comparison let whichever
scheduler ran pick the host, so a difference between two policies mixed the
policy effect with the tier and host mix. Pinning removes that mix, and the
per-tier arms are then directly comparable.

The target is read from ``FIXED_HOST_TARGET`` (or the ``fixedHostTarget``
constructor argument) and must name an actor ``hostID``. The policy fails closed
in both directions:

* no target configured is a configuration error, raised at construction rather
  than discovered per request;
* a target that is not registered, or that the request's residency mask does not
  admit for a task, raises :class:`FixedHostUnavailable`. Scheduling somewhere
  else would report a forced arm while running an unforced one.

A fused request executes several stages on one actor, so its candidate set is
the intersection over those stages (``placementIndices`` with the application's
``stageTaskNames``); the target has to satisfy every stage, not the fused task's
own class.
"""

from __future__ import annotations

import os
from time import time

from utils.master.scheduler.tierMask import placementIndices

from sec_conec_policy.base import Decision, SchedulerPolicy
from sec_conec_policy.registry import register_scheduler

#: Environment variable naming the actor ``hostID`` every task is pinned to.
FIXED_HOST_ENV = "FIXED_HOST_TARGET"


class FixedHostUnavailable(RuntimeError):
    """The pinned actor cannot take the request the scheduler was given."""


@register_scheduler("FixedHost")
class FixedHostScheduler(SchedulerPolicy):
    """Every task goes to ``fixedHostTarget``, after the residency mask.

    ``FixedHost`` is selected like any other policy
    (``MASTER_SCHEDULER_NAME=FixedHost``) and is meant for the forced-tier arm
    only; a production run would use it to pin a request to a named host.
    """

    def __init__(
            self,
            isContainerMode: bool = False,
            *args,
            fixedHostTarget: str | None = None,
            **kwargs) -> None:
        super().__init__("FixedHost", isContainerMode, *args, **kwargs)
        target = fixedHostTarget
        if target is None:
            target = os.environ.get(FIXED_HOST_ENV, "")
        target = str(target).strip()
        if not target:
            raise ValueError(
                "FixedHost needs a target: set {} to an actor hostID or pass "
                "fixedHostTarget".format(FIXED_HOST_ENV))
        self.fixedHostTarget = target

    def _schedule(self, *args, **kwargs) -> Decision:
        user = kwargs["user"]
        allActors = kwargs["allActors"]
        taskNameList = list(user.application.taskNameList)

        matches = [
            index for index, actor in enumerate(allActors)
            if str(getattr(actor, "hostID", "")) == self.fixedHostTarget
        ]
        if not matches:
            registered = sorted(
                str(getattr(actor, "hostID", "")) for actor in allActors)
            raise FixedHostUnavailable(
                "pinned host {!r} is not registered; registered hosts are {}"
                .format(self.fixedHostTarget, registered))
        targetIndex = matches[0]

        mask = getattr(user.application, "tierMask", None) or {}
        stageTaskNames = list(
            getattr(user.application, "stageTaskNames", None) or [])

        startTime = time()
        indexSequence = []
        indexToHostID: dict[str, str] = {}
        for taskName in taskNameList:
            candidates = placementIndices(
                allActors, taskName, mask, stageTaskNames)
            if targetIndex not in candidates:
                raise FixedHostUnavailable(
                    "pinned host {!r} is not admissible for task {!r}: the "
                    "residency mask admits actor indices {}"
                    .format(self.fixedHostTarget, taskName, candidates))
            indexSequence.append(str(targetIndex))
            indexToHostID[str(targetIndex)] = allActors[targetIndex].hostID
        schedulingTime = (time() - startTime) * 1000

        return Decision(
            user=user,
            indexSequence=indexSequence,
            indexToHostID=indexToHostID,
            schedulingTime=schedulingTime)

    def getBestMaster(self, *args, **kwargs):
        return None

    def prepareScaler(self, *args, **kwargs):
        return None

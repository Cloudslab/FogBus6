"""Example custom scheduler: assign every task to the least-loaded host.

This is the canonical "your first policy" example — ~20 lines of researcher
code, auto-discovered by the registry because this file lives in
``sec_conec_policy/policies/`` and registers the name ``least_loaded``.

Enable with ``MASTER_SCHEDULER_NAME=least_loaded`` or
``--schedulerName least_loaded``.
"""
from time import time

from sec_conec_policy.base import Decision, SchedulerPolicy
from sec_conec_policy.registry import register_scheduler


def _cpu_load(actor) -> float:
    """Total CPU of a host (defensive read; defaults to 0)."""
    res = getattr(actor, "actorResources", None)
    cpu = getattr(res, "cpu", None) if res is not None else None
    return getattr(cpu, "total", 0) if cpu is not None else 0


@register_scheduler("least_loaded")
class LeastLoadedScheduler(SchedulerPolicy):

    def _schedule(self, *args, **kwargs) -> Decision:
        user = kwargs["user"]
        allActors = kwargs["allActors"]
        taskNameList = user.application.taskNameList

        start = time()
        indexSequence = ["" for _ in taskNameList]
        indexToHostID = {}
        for i in range(len(taskNameList)):
            host = min(allActors, key=_cpu_load)
            hostIndex = allActors.index(host)
            indexSequence[i] = str(hostIndex)
            indexToHostID[str(hostIndex)] = host.hostID
        schedulingTime = (time() - start) * 1000

        return Decision(
            user=user,
            indexSequence=indexSequence,
            indexToHostID=indexToHostID,
            schedulingTime=schedulingTime)

    def getBestMaster(self, *args, **kwargs):
        return None

    def prepareScaler(self, *args, **kwargs):
        return None

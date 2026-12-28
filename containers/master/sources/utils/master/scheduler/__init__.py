import importlib

from sec_conec_policy.registry import _SCHEDULERS, get_scheduler

from .tools import (
    assessResourceScore,
    genMachineIDForTaskHandler,
    initSchedulerByName as _baseInitSchedulerByName,
)


def _lazy_ppo_warm_factory(**kwargs):
    """Lazily import ``online_drl`` when ``PPOWarm`` is first instantiated.

    Avoids importing PyTorch on master boot for non-DRL schedulers while
    ensuring both ``get_scheduler("PPOWarm", ...)`` and ``initSchedulerByName``
    discover ``PPOWarmScheduler`` seamlessly.
    """
    module = importlib.import_module("sec_conec_policy.policies.online_drl")
    return module.PPOWarmScheduler(**kwargs)


_SCHEDULERS.setdefault("PPOWarm", _lazy_ppo_warm_factory)


def initSchedulerByName(
        knownMasters,
        minimumActors,
        schedulerName,
        basicComponent,
        isContainerMode,
        parsedArgs,
        **kwargs):
    """Build ``schedulerName``, forwarding ``parsedArgs`` for ``PPOWarm`` too."""
    if isinstance(schedulerName, str) and schedulerName.upper() == "PPOWARM":
        importlib.import_module("sec_conec_policy.policies.online_drl")
        estimationThreadNum = 4
        if parsedArgs is not None:
            if isinstance(parsedArgs, dict) and 'estimationThreadNum' in parsedArgs:
                estimationThreadNum = parsedArgs['estimationThreadNum']
            elif hasattr(parsedArgs, 'estimationThreadNum'):
                estimationThreadNum = parsedArgs.estimationThreadNum
        scheduler_kwargs = {
            "knownMasters": knownMasters,
            "minimumActors": minimumActors,
            "populationSize": kwargs.get("populationSize", 200),
            "generationNum": kwargs.get("generationNum", 100),
            "basicComponent": basicComponent,
            "estimationThreadNum": estimationThreadNum,
            "isContainerMode": isContainerMode,
            "parsedArgs": parsedArgs,
        }
        return get_scheduler(schedulerName, **scheduler_kwargs)
    return _baseInitSchedulerByName(
        knownMasters=knownMasters,
        minimumActors=minimumActors,
        schedulerName=schedulerName,
        basicComponent=basicComponent,
        isContainerMode=isContainerMode,
        parsedArgs=parsedArgs,
        **kwargs,
    )


__all__ = [
    "assessResourceScore",
    "genMachineIDForTaskHandler",
    "initSchedulerByName",
]

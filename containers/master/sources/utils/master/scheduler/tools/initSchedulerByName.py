
from sec_conec_policy.builtin import register_builtin_schedulers
from sec_conec_policy.registry import get_scheduler

from ....component.basic import BasicComponent
from ....types import Address
from ..base import BaseScheduler


def initSchedulerByName(
        knownMasters: set[Address],
        minimumActors: int,
        schedulerName: str,
        basicComponent: BasicComponent,
        isContainerMode: bool,
        parsedArgs,
        **kwargs) -> BaseScheduler | None:
    """Build the scheduler named ``schedulerName`` via the policy registry.

    Equivalent to the previous hardcoded if/elif factory, but driven by
    ``@register_scheduler`` decorated policies. Unknown names return ``None``
    (callers treat that as an invalid scheduler name). Custom policies dropped
    into ``sec_conec_policy/policies/<name>.py`` are auto-discovered.
    """
    register_builtin_schedulers()
    estimationThreadNum = 4
    if parsedArgs is not None and 'estimationThreadNum' in parsedArgs:
        estimationThreadNum = parsedArgs.estimationThreadNum
    scheduler_kwargs = {
        "knownMasters": knownMasters,
        "minimumActors": minimumActors,
        "populationSize": kwargs.get("populationSize", 200),
        "generationNum": kwargs.get("generationNum", 100),
        "basicComponent": basicComponent,
        "estimationThreadNum": estimationThreadNum,
        "isContainerMode": isContainerMode,
    }
    if schedulerName.upper() in {
        "DRL",
        "PPO",
        "A2C",
        "A3C",
        "DQN",
        "IMPALA",
        "APPO",
    }:
        scheduler_kwargs["parsedArgs"] = parsedArgs
    return get_scheduler(schedulerName, **scheduler_kwargs)

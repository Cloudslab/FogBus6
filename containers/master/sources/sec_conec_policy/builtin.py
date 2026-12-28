"""Register the five built-in scheduler policies into the registry.

The policy modules are imported *lazily* inside :func:`register_builtin_schedulers`
rather than at module top. Importing a policy module pulls in ``utils.master``
(its package init imports ``initSchedulerByName``, which imports this module),
so eager imports would create a circular import when ``builtin`` is the first
master code loaded. Python caches modules, so the function is idempotent.
"""
import logging

logger = logging.getLogger(__name__)

_BUILTIN_MODULES = (
    "utils.master.scheduler.policies.schedulerRandomPolicy",
    "utils.master.scheduler.policies.schedulerRoundRobinPolicy",
    "utils.master.scheduler.policies.schedulerHEFTPolicy",
    "utils.master.scheduler.policies.nsga.ohnsga",
    "utils.master.scheduler.policies.nsga.nsga2",
    "utils.master.scheduler.policies.nsga.nsga3",
    "sec_conec_policy.policies.fixed_host",
    # The registry's fallback import asks for ``policies.<name>``, which is the
    # policy's registered name; this module's file is snake_case, so without the
    # explicit import ``--schedulerName ForcedPlacement`` resolved to None and
    # the master exited as if the name were invalid.
    "sec_conec_policy.policies.forced_placement",
)


def register_builtin_schedulers() -> bool:
    """Import every builtin policy module so its ``@register_scheduler`` runs.

    The NSGA family uses the in-house GA (numpy-only); every module imports
    without external solver dependencies, so all five policies register.
    """
    for module in _BUILTIN_MODULES:
        try:
            __import__(module)
        except ImportError as exc:
            logger.warning(
                "Failed to import builtin policy module %s: %s", module, exc)
    return True

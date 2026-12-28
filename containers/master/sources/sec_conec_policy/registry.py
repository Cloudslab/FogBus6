"""Scheduler policy registry.

A policy is any :class:`~sec_conec_policy.base.SchedulerPolicy` subclass
registered under a name::

    @register_scheduler('my_policy')
    class MyPolicy(SchedulerPolicy): ...

Policies dropped into ``sec_conec_policy/policies/<name>.py`` are
auto-discovered on lookup, so a researcher only has to create the file and
set ``MASTER_SCHEDULER_NAME=<name>``.
"""
import importlib

_SCHEDULERS: dict[str, type] = {}


def register_scheduler(name: str):
    """Decorator registering a scheduler policy class under ``name``."""

    def decorator(cls):
        _SCHEDULERS[name] = cls
        return cls

    return decorator


def unregister_scheduler(name: str) -> None:
    """Remove a registered policy (mainly for tests)."""
    _SCHEDULERS.pop(name, None)


def _auto_import_policy(name: str) -> None:
    """Import ``sec_conec_policy.policies.<name>`` if it exists.

    A researcher's policy file dropped into the ``policies`` package is thus
    discovered by name without any explicit registration call elsewhere.
    """
    try:
        online_drl_names = {
            "DRL", "PPO", "A2C", "A3C", "DQN", "IMPALA", "APPO",
        }
        if name.upper() in online_drl_names:
            importlib.import_module("sec_conec_policy.policies.online_drl")
        else:
            importlib.import_module(f"sec_conec_policy.policies.{name}")
    except ImportError:
        pass


def get_scheduler(schedulerName: str, **kwargs) -> object | None:
    """Instantiate the policy registered under ``schedulerName``.

    Returns ``None`` for unknown names (callers, e.g. ``master.py``, treat
    ``None`` as "invalid scheduler name"). All ``kwargs`` are forwarded to the
    class constructor; the registered name is authoritative for ``.name``.
    """
    cls = _SCHEDULERS.get(schedulerName)
    if cls is None:
        _auto_import_policy(schedulerName)
        cls = _SCHEDULERS.get(schedulerName)
    if cls is None:
        return None
    instance = cls(**kwargs)
    instance.name = schedulerName
    return instance

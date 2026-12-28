"""SecConEC policy extension package — the ONLY place researchers touch.

To add a scheduling policy:
  1. Create ``sec_conec_policy/policies/<name>.py``
  2. Subclass :class:`sec_conec_policy.base.SchedulerPolicy` and implement
     ``_schedule()`` (+ ``getBestMaster`` / ``prepareScaler`` stubs)
  3. Decorate with ``@register_scheduler('<name>')``
  4. Set ``MASTER_SCHEDULER_NAME=<name>`` (or pass ``--schedulerName <name>``)

See ``sec_conec_policy/README.md`` and ``examples/my_first_scheduler.py``.
"""
from .registry import get_scheduler, register_scheduler, unregister_scheduler

__all__ = ["get_scheduler", "register_scheduler", "unregister_scheduler"]

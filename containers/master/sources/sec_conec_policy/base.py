"""Researcher-facing policy interfaces.

These are thin aliases over the framework's real contracts, so a policy
written against this package runs unchanged inside ``master``:

- :class:`SchedulerPolicy` == ``utils.master.scheduler.base.BaseScheduler``
  (abstract hooks: ``_schedule() -> Decision``, ``getBestMaster()``,
  ``prepareScaler()``)
- :class:`ScalerPolicy`    == ``utils.master.scheduler.baseScaler.base.Scaler``
  (abstract hook: ``scale() -> Component``)
- :class:`Decision`        == ``utils.master.scheduler.types.Decision``
  (``indexToHostID`` maps ``{task-position index: hostID}``)

A researcher implements ONE method (:meth:`SchedulerPolicy._schedule`),
registers it, and the framework calls it with ``kwargs['user']`` and
``kwargs['allActors']`` (the eligible hosts).
"""
from utils.master.scheduler.base import BaseScheduler as SchedulerPolicy
from utils.master.scheduler.baseScaler.base import Scaler as ScalerPolicy
from utils.master.scheduler.types import Decision

__all__ = ["SchedulerPolicy", "ScalerPolicy", "Decision"]

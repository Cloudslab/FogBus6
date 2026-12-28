"""Scaler contract: base scaler default, Random's getBestMaster/prepareScaler,
ScalerRandomPolicy.scale. (No scaler registry exists — this replaces the phantom
test the session plans proposed.)
"""

from __future__ import annotations

from unittest.mock import MagicMock


class _MockUser:
    domainName = "d1"


class _MockActor:
    def __init__(self, hostID):
        self.hostID = hostID


def test_base_scheduler_scaler_defaults_none(master_utils):
    from utils.master.scheduler.base import BaseScheduler

    sched = BaseScheduler(schedulerName="x", isContainerMode=False)
    assert sched.scaler is None


def test_random_get_best_master_none_when_no_masters(master_utils):
    from utils.master.scheduler.policies.schedulerRandomPolicy import (
        SchedulerRandomPolicy,
    )

    sched = SchedulerRandomPolicy(isContainerMode=False)
    assert sched.getBestMaster(user=_MockUser(), knownMasters=[]) is None


def test_random_prepare_scaler(master_utils):
    from utils.master.scheduler.baseScaler.policies.scalerRandomPolicy import (
        ScalerRandomPolicy,
    )
    from utils.master.scheduler.policies.schedulerRandomPolicy import (
        SchedulerRandomPolicy,
    )

    sched = SchedulerRandomPolicy(isContainerMode=False)
    scaler = sched.prepareScaler(
        schedulerName="Random", minimumActors=1, basicComponent=MagicMock()
    )
    assert isinstance(scaler, ScalerRandomPolicy)


def test_scaler_random_policy_picks_an_actor(master_utils, monkeypatch):
    from utils.master.scheduler.baseScaler.policies.scalerRandomPolicy import (
        ScalerRandomPolicy,
    )

    scaler = ScalerRandomPolicy(
        schedulerName="Random", minimumActors=1, basicComponent=MagicMock()
    )
    actor = scaler.scale(
        user=_MockUser(), allActors=[_MockActor("h0"), _MockActor("h1")]
    )
    assert actor.hostID in ("h0", "h1")

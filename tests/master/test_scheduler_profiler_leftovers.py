"""Remaining master scheduler / profiler / message / signature branches.

Covers the leftover logic that the other master tests do not reach:
NSGAScaler.scale and sendInitNewMasterMsg, RSA Singer/Verifier, the pure
NSGA-II survivor helpers, MasterResourcesDiscovery, BaseScheduler.schedule,
Decisions persistence, ResourcesProfiler, DataHandler, BaseNSGA's
handleNSGAResult/getBestMaster/prepareScaler/saveEstimatingProgress, and
SchedulerRoundRobinPolicy.getBestMaster/prepareScaler/estimateCost.

Network, DB, and blocking loops are mocked at the boundary; pure math and
message construction use real objects.
"""

from __future__ import annotations

import datetime
import json
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _actor(master_utils, host_id, addr, cores=1, freq=1000.0, util=0.0):
    """A real Actor with real resources, so assessResourceScore is
    meaningful."""
    from utils.master.registry.roles.actor import Actor
    from utils.types.hostProfiles import CPU, ActorResources

    res = ActorResources(cpu=CPU(cores=cores, frequency=freq, utilization=util))
    return Actor(
        addr=addr,
        hostID=host_id,
        componentID=f"c-{host_id}",
        actorResources=res,
        domainName="d1",
    )


def _user(master_utils, name="u1", domain="d1"):
    from utils.master.application.base import Application
    from utils.master.registry.roles.user import User

    t1 = SimpleNamespace(name="t1")
    t2 = SimpleNamespace(name="t2")
    app = Application(
        name="Generic",
        tasksWithDependency={"t1": t1, "t2": t2},
        entryTasks=[t1, t2],
    )
    return User(
        application=app,
        componentID=name,
        hostID=f"h-{name}",
        addr=("10.0.0.9", 6000),
        name=name,
        nameLogPrinting=name,
        nameConsistent=f"USER_{name}",
        domainName=domain,
    )


def _make_key_and_cert(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    key_path = tmp_path / "key.pem"
    key_path.write_bytes(key_pem)

    subject = issuer = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "secconec-test")]
    )
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_path / "cert.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return key_path, cert_path


# ---------------------------------------------------------------------------
# scheduler/policies/nsga/scaler/base.py — NSGAScaler
# ---------------------------------------------------------------------------


class TestNSGAScaler:
    def _scaler(self, master_utils, estimator=None, known_masters=None):
        from utils.master.scheduler.policies.nsga.scaler.base import NSGAScaler

        basic = MagicMock()
        basic.addr = ("10.0.0.5", 5000)
        scaler = NSGAScaler(
            knownMasters=set() if known_masters is None else known_masters,
            schedulerName="NSGA2",
            estimationThreadNum=2,
            minimumActors=1,
            estimator=estimator or MagicMock(),
            basicComponent=basic,
        )
        return scaler, basic

    def test_init_stores_fields(self, master_utils):
        from utils.master.scheduler.baseScaler.base import Scaler
        from utils.master.scheduler.policies.nsga.scaler.base import NSGAScaler

        estimator = MagicMock()
        basic = MagicMock()
        scaler = NSGAScaler(
            knownMasters={("10.0.0.8", 5001)},
            schedulerName="S",
            estimationThreadNum=3,
            minimumActors=2,
            estimator=estimator,
            basicComponent=basic,
        )
        assert isinstance(scaler, Scaler)
        assert scaler.knownMasters == {("10.0.0.8", 5001)}
        assert scaler.estimator is estimator
        assert scaler.estimationThreadNum == 3
        assert scaler.minimumActors == 2
        assert scaler.schedulerName == "S"

    def test_scale_no_actors_sends_ack_and_returns_none(self, master_utils):
        scaler, basic = self._scaler(master_utils)
        user = _user(master_utils)
        # every actor shares the master's IP so the filter drops them all
        actors = [
            _actor(master_utils, "h1", ("10.0.0.5", 6000)),
            _actor(master_utils, "h2", ("10.0.0.5", 6001)),
        ]
        result = scaler.scale(user=user, actors=actors)
        assert result is None
        basic.sendMessage.assert_called_once()
        _, kwargs = basic.sendMessage.call_args
        assert kwargs["messageSubType"].value == "noActor"
        assert kwargs["destination"] is user
        basic.debugLogger.debug.assert_called()

    def test_scale_skips_same_host_and_picks_best_actor(self, master_utils):
        estimator = MagicMock()
        # latency per actor in iteration order: best=A0(5); loop A1(6), A2(3),
        # A3(3), A4(2). A1: latency > min -> skip; A3: equal latency + lower
        # score -> skip; A2 improves min; A4 improves both.
        estimator.latencyRoundTrip.side_effect = [5.0, 6.0, 3.0, 3.0, 2.0]
        known = {("10.0.0.9", 5001)}
        scaler, basic = self._scaler(
            master_utils, estimator=estimator, known_masters=known
        )
        user = _user(master_utils)
        actors = [
            _actor(master_utils, "same-host", ("10.0.0.5", 6000)),  # filtered
            _actor(master_utils, "h0", ("10.0.0.1", 6000), cores=1),  # best0
            _actor(master_utils, "h1", ("10.0.0.2", 6001), cores=1),  # skip
            _actor(master_utils, "h2", ("10.0.0.3", 6002), cores=2),  # update
            _actor(master_utils, "h3", ("10.0.0.4", 6003), cores=1),  # eq-skip
            _actor(master_utils, "h4", ("10.0.0.6", 6004), cores=4),  # best
        ]
        new_master = scaler.scale(user=user, actors=actors)
        assert new_master.addr == ("10.0.0.9", 5001)
        # the SCALING/INIT_NEW_MASTER message went to the final best actor h4
        msgs = [
            c
            for c in basic.sendMessage.call_args_list
            if c.kwargs.get("messageSubType") is not None
            and c.kwargs["messageSubType"].value == "initNewMaster"
        ]
        assert len(msgs) == 1
        assert msgs[0].kwargs["destination"].hostID == "h4"
        data = msgs[0].kwargs["data"]
        assert data["schedulerName"] == "NSGA2"
        assert data["minimumActors"] == 1
        assert data["estimationThreadNum"] == 2

    def test_send_init_new_master_waits_until_masters_appear(
        self, master_utils, monkeypatch
    ):
        from utils.master.scheduler.policies.nsga.scaler import base as m

        monkeypatch.setattr(m, "sleep", lambda *a, **k: None)

        class _GrowingSet:
            def __init__(self, items):
                self._items = set(items)
                self._first = True

            def __len__(self):
                if self._first:
                    self._first = False
                    return 0
                return len(self._items)

            def __iter__(self):
                return iter(self._items)

        scaler, basic = self._scaler(
            master_utils, known_masters=_GrowingSet([("10.0.0.9", 5001)])
        )
        actor = _actor(master_utils, "h1", ("10.0.0.1", 6000))
        master = scaler.sendInitNewMasterMsg(actor)
        assert master.addr == ("10.0.0.9", 5001)
        basic.sendMessage.assert_called_once()


# ---------------------------------------------------------------------------
# registry/signature/base.py — Singer / Verifier / helper
# ---------------------------------------------------------------------------


class TestSignature:
    def _pair(self, tmp_path):
        from utils.master.registry.signature.base import Singer, Verifier

        key_path, cert_path = _make_key_and_cert(tmp_path)
        return Singer(str(key_path)), Verifier(str(cert_path))

    def test_helper_strips_dash_suffix(self, master_utils):
        from utils.master.registry.signature.base import helper

        data = helper(
            {
                "signedAttributes": ["taskName", "a"],
                "taskName": "ObjectDetectionYolov7-x",
                "a": 1,
            }
        )
        assert b"ObjectDetectionYolov7" in data
        assert b"ObjectDetectionYolov7-x" not in data

    def test_helper_without_dash_keeps_task_name(self, master_utils):
        from utils.master.registry.signature.base import helper

        data = helper(
            {"signedAttributes": ["taskName"], "taskName": "Actuator"}
        )
        assert b"Actuator" in data

    def test_helper_without_task_name_skips(self, master_utils):
        from utils.master.registry.signature.base import helper

        data = helper({"signedAttributes": ["a"], "a": 7})
        assert b"Actuator" not in data
        assert b"7" in data

    def test_sign_dictionary_adds_signature(self, master_utils, tmp_path):
        singer, _ = self._pair(tmp_path)
        payload = {
            "signedAttributes": ["taskName"],
            "taskName": "ObjectDetectionYolov7-x",
        }
        signed = singer.sign_dictionary(payload)
        assert "signature" in signed
        assert isinstance(signed["signature"], str)

    def test_sign_verify_roundtrip(self, master_utils, tmp_path):
        singer, verifier = self._pair(tmp_path)
        payload = {
            "signedAttributes": ["taskName"],
            "taskName": "ObjectDetectionYolov7-x",
        }
        signed = singer.sign_dictionary(payload)
        assert verifier.verify_dictionary(signed) is True

    def test_tampered_dictionary_fails(self, master_utils, tmp_path):
        singer, verifier = self._pair(tmp_path)
        payload = {
            "signedAttributes": ["taskName", "a"],
            "taskName": "ObjectDetectionYolov7-x",
            "a": 1,
        }
        signed = singer.sign_dictionary(payload)
        signed["a"] = 2
        assert verifier.verify_dictionary(signed) is False

    def test_verify_signature_rejects_garbage(self, master_utils, tmp_path):
        _, verifier = self._pair(tmp_path)
        assert verifier.verify_signature("not-a-signature", b"data") is False


# ---------------------------------------------------------------------------
# scheduler/policies/nsga/native/survivors.py — pure NSGA-II helpers
# ---------------------------------------------------------------------------


class TestSurvivors:
    def test_non_dominated_rank_single_objective(self, master_utils):
        from utils.master.scheduler.policies.nsga.native.survivors import (
            non_dominated_rank,
        )

        ranks = non_dominated_rank([0.5, 0.2, 1.0])
        assert list(ranks) == [1, 0, 2]

    def test_non_dominated_rank_ties_share_front(self, master_utils):
        from utils.master.scheduler.policies.nsga.native.survivors import (
            non_dominated_rank,
        )

        ranks = non_dominated_rank([0.3, 0.3, 0.7])
        assert list(ranks) == [0, 0, 1]

    def test_non_dominated_rank_single_element(self, master_utils):
        from utils.master.scheduler.policies.nsga.native.survivors import (
            non_dominated_rank,
        )

        assert list(non_dominated_rank([2.0])) == [0]

    def test_crowding_distance_small_front_is_zero(self, master_utils):
        from utils.master.scheduler.policies.nsga.native.survivors import (
            crowding_distance,
        )

        dist = crowding_distance([1.0, 2.0, 3.0], [0, 2])
        assert dist == {0: 0.0, 2: 0.0}

    def test_crowding_distance_spanning_front(self, master_utils):
        from utils.master.scheduler.policies.nsga.native.survivors import (
            crowding_distance,
        )

        dist = crowding_distance([1.0, 2.0, 3.0], [0, 1, 2])
        assert dist[0] == float("inf")
        assert dist[2] == float("inf")
        assert dist[1] == pytest.approx(1.0)

    def test_crowding_distance_zero_span(self, master_utils):
        from utils.master.scheduler.policies.nsga.native.survivors import (
            crowding_distance,
        )

        dist = crowding_distance([1.0, 1.0, 1.0], [0, 1, 2])
        assert dist[0] == float("inf")
        assert dist[2] == float("inf")
        assert dist[1] == 0.0

    def test_select_survivors_keeps_lowest_costs(self, master_utils):
        from utils.master.scheduler.policies.nsga.native.survivors import (
            select_survivors,
        )

        keep = select_survivors(np.asarray([3.0, 1.0, 2.0]), 2)
        assert sorted(keep) == [1, 2]


# ---------------------------------------------------------------------------
# resourcesDiscovery/base.py — MasterResourcesDiscovery
# ---------------------------------------------------------------------------


class TestMasterResourcesDiscovery:
    def _make(self, master_utils, created_by_ip="10.0.0.5", monkeypatch=None):
        from utils.master.resourcesDiscovery.base import (
            MasterResourcesDiscovery,
        )

        basic = MagicMock()
        basic.addr = ("10.0.0.5", 5000)
        basic.me = SimpleNamespace(addr=("10.0.0.5", 5000))
        if monkeypatch is not None:
            import socket

            monkeypatch.setattr(socket, "gethostbyname", lambda domain: domain)
        rd = MasterResourcesDiscovery(
            registry=MagicMock(),
            basicComponent=basic,
            createdByIP=created_by_ip,
            createdByPort=5001,
        )
        # isolate the shared DiscoveredManager class attributes
        rd.discovered = SimpleNamespace(
            masters=set(), actors=set(), remoteLoggers=set()
        )
        return rd, basic

    def test_init_scaled_flag(self, master_utils, monkeypatch):
        rd_scaled, _ = self._make(master_utils, "10.0.0.5", monkeypatch)
        assert rd_scaled.isScaled is True
        rd_plain, _ = self._make(master_utils, "", monkeypatch)
        assert rd_plain.isScaled is False
        assert rd_plain.createdBy.addr == ("", 5001)

    def test_request_logger_from_asks_for_actors_and_profiles(
        self, master_utils, monkeypatch
    ):
        rd, basic = self._make(master_utils, monkeypatch=monkeypatch)
        another = SimpleNamespace(addr=("10.0.0.7", 5002))
        rd.requestLoggerFrom(another)
        subtypes = [
            c.kwargs["messageSubType"].value
            for c in basic.sendMessage.call_args_list
        ]
        assert subtypes == ["requestActorsInfo", "getProfiles"]

    def test_get_actor_addr_from_other_masters_skips_self(
        self, master_utils, monkeypatch
    ):
        from utils.master.resourcesDiscovery import base as m

        monkeypatch.setattr(m, "sleep", lambda *a, **k: None)
        rd, basic = self._make(master_utils, monkeypatch=monkeypatch)
        rd.discovered.masters = {("10.0.0.5", 5000), ("10.0.0.7", 5002)}
        rd.getActorAddrFromOtherMasters()
        # only the other master gets probed
        assert len(basic.sendMessage.call_args_list) == 1
        _, kwargs = basic.sendMessage.call_args
        assert kwargs["messageSubType"].value == "requestActorsInfo"

    def test_advertise_me_to_actors_skips_registered(
        self, master_utils, monkeypatch
    ):
        rd, basic = self._make(master_utils, monkeypatch=monkeypatch)
        registered = _actor(master_utils, "h1", ("10.0.0.2", 6000))
        rd.registry = SimpleNamespace(
            registeredManager=SimpleNamespace(
                actors=SimpleNamespace(copyAll=lambda: [registered])
            )
        )
        rd.discovered.actors = {("10.0.0.2", 6000), ("10.0.0.3", 6001)}
        rd.advertiseMeToActors()
        assert len(basic.sendMessage.call_args_list) == 1
        _, kwargs = basic.sendMessage.call_args
        assert kwargs["messageSubType"].value == "advertiseMaster"
        assert kwargs["destination"].addr == ("10.0.0.3", 6001)

    def test_advertise_me_to_actors_no_actors_is_noop(
        self, master_utils, monkeypatch
    ):
        rd, basic = self._make(master_utils, monkeypatch=monkeypatch)
        rd.discovered.actors = set()
        rd.advertiseMeToActors()
        basic.sendMessage.assert_not_called()

    def test_get_registered_actors_addr_dedupes(
        self, master_utils, monkeypatch
    ):
        rd, _ = self._make(master_utils, monkeypatch=monkeypatch)
        a1 = _actor(master_utils, "h1", ("10.0.0.2", 6000))
        a2 = _actor(master_utils, "h2", ("10.0.0.2", 6000))
        rd.registry = SimpleNamespace(
            registeredManager=SimpleNamespace(
                actors=SimpleNamespace(copyAll=lambda: [a1, a2])
            )
        )
        assert rd.getRegisteredActorsAddr() == {("10.0.0.2", 6000)}


# ---------------------------------------------------------------------------
# scheduler/base.py — BaseScheduler
# ---------------------------------------------------------------------------


class TestBaseScheduler:
    def _concrete(self, master_utils):
        from utils.master.scheduler.base import BaseScheduler
        from utils.master.scheduler.types import Decision

        class _Sched(BaseScheduler):
            def _schedule(self, *args, **kwargs):
                user = kwargs["user"]
                return Decision(
                    user=user,
                    indexSequence=["0"],
                    indexToHostID={"0": "h0"},
                    schedulingTime=0.5,
                )

            def getBestMaster(self, *args, **kwargs):
                return None

            def prepareScaler(self, *args, **kwargs):
                return None

        return _Sched

    def test_init_defaults(self, master_utils):
        from utils.master.scheduler.base import BaseScheduler

        sched = BaseScheduler()
        assert sched.name == ""
        assert sched.isContainerMode is False
        assert sched.scaler is None
        assert sched._waitingCount == 0

    def test_filter_actor_by_domain(self, master_utils):
        cls = self._concrete(master_utils)
        actors = [
            SimpleNamespace(domainName="d1"),
            SimpleNamespace(domainName="d2"),
        ]
        kept = cls.filter_actor("d1", actors)
        assert kept == [actors[0]]

    def test_schedule_success_queues_decision_and_registers(self, master_utils):
        cls = self._concrete(master_utils)
        sched = cls(schedulerName="S")
        user = _user(master_utils)
        rm = MagicMock()
        rm.actors.filter_by_domain.return_value = [
            _actor(master_utils, "h1", ("10.0.0.1", 6000)),
            _actor(master_utils, "h2", ("10.0.0.2", 6001)),
        ]
        basic = MagicMock()
        basic.me = SimpleNamespace(addr=("10.0.0.5", 5000))
        decisions = Queue()
        ok = sched.schedule(
            user=user,
            registeredManager=rm,
            resources=None,
            systemPerformance=MagicMock(),
            basicComponent=basic,
            decisionsQueue=decisions,
        )
        assert ok is True
        assert decisions.qsize() == 1
        decision = decisions.get()
        assert decision.user is user
        _, kwargs = basic.sendMessage.call_args
        assert kwargs["messageType"].value == "registration"
        assert kwargs["messageSubType"].value == "registered"
        assert kwargs["data"]["userID"] == user.componentID
        assert kwargs["destination"] is user

    def test_schedule_no_actors_returns_false(self, master_utils):
        cls = self._concrete(master_utils)
        sched = cls(schedulerName="S")
        user = _user(master_utils)
        rm = MagicMock()
        rm.actors.filter_by_domain.return_value = []
        basic = MagicMock()
        decisions = Queue()
        ok = sched.schedule(
            user=user,
            registeredManager=rm,
            resources=None,
            systemPerformance=MagicMock(),
            basicComponent=basic,
            decisionsQueue=decisions,
        )
        assert ok is False
        assert decisions.empty()
        basic.debugLogger.warning.assert_called_once()
        _, kwargs = basic.sendMessage.call_args
        assert kwargs["messageSubType"].value == "noActor"

    def test_waiting_count_helpers(self, master_utils):
        cls = self._concrete(master_utils)
        sched = cls(schedulerName="S")
        assert sched.readWaitingCount() == 0
        sched.joinWaiting()
        sched.joinWaiting()
        assert sched.readWaitingCount() == 2
        sched.leaveWaiting()
        assert sched.readWaitingCount() == 1

    def test_gen_user_task_token_is_noop(self, master_utils):
        cls = self._concrete(master_utils)
        sched = cls(schedulerName="S")
        assert sched.genUserTaskToken(user=_user(master_utils)) is None


# ---------------------------------------------------------------------------
# profiler/decisions.py — Decisions persistence
# ---------------------------------------------------------------------------


class TestDecisions:
    def test_init_no_file_and_good_empty(
        self, master_utils, tmp_path, monkeypatch
    ):
        from utils.master.profiler.decisions import Decisions

        monkeypatch.chdir(tmp_path)
        d = Decisions()
        assert d.good("appX") == []

    def test_update_records_and_writes_file(
        self, master_utils, tmp_path, monkeypatch
    ):
        from utils.master.profiler.decisions import Decisions

        monkeypatch.chdir(tmp_path)
        d = Decisions()
        d.update("app1", ["0", "1"], ["h0", "h1"])
        assert d.good("app1") == [([0, 1], ["h0", "h1"])]
        assert (tmp_path / "decisions.json").exists()

    def test_update_increments_request_count(
        self, master_utils, tmp_path, monkeypatch
    ):
        from utils.master.profiler.decisions import Decisions

        monkeypatch.chdir(tmp_path)
        d = Decisions()
        d.update("app1", ["0"], ["h0"])
        d.update("app1", ["1"], ["h1"])
        assert len(d.good("app1")) == 2

    def test_clean_early_return_below_threshold(
        self, master_utils, tmp_path, monkeypatch
    ):
        from utils.master.profiler.decisions import Decisions

        monkeypatch.chdir(tmp_path)
        d = Decisions(keptDecisionsCount=100)
        for _ in range(3):
            d.update("app1", ["0"], ["h0"])
        assert len(d.good("app1")) == 3

    def test_clean_truncates_over_loaded_apps(
        self, master_utils, tmp_path, monkeypatch
    ):
        from utils.master.profiler.decisions import Decisions

        monkeypatch.chdir(tmp_path)
        d = Decisions(keptDecisionsCount=100)
        for _ in range(3):
            d.update("appA", ["0"], ["h0"])
        for i in range(300):
            d.update("appB", [str(i)], [f"h{i}"])
        # factor = 100 / 303; appA keeps 1, appB keeps ~99
        assert len(d.good("appA")) == 1
        assert len(d.good("appB")) == 99

    def test_load_from_file_restores_state(
        self, master_utils, tmp_path, monkeypatch
    ):
        from utils.master.profiler.decisions import Decisions

        monkeypatch.chdir(tmp_path)
        first = Decisions()
        first.update("app1", ["0", "1"], ["h0", "h1"])
        first.update("app1", ["2"], ["h2"])
        second = Decisions()
        records = second.good("app1")
        assert len(records) == 2
        assert records[0][0] == [0, 1]
        assert records[1][1] == ["h2"]

    def test_save_file_is_json_serializable(
        self, master_utils, tmp_path, monkeypatch
    ):
        from utils.master.profiler.decisions import Decisions

        monkeypatch.chdir(tmp_path)
        d = Decisions()
        d.update("app1", ["0"], ["h0"])
        with open(tmp_path / "decisions.json") as f:
            content = json.load(f)
        assert content["app1"][0][0] == [0]


# ---------------------------------------------------------------------------
# profiler/resources.py — ResourcesProfiler
# ---------------------------------------------------------------------------


class TestResourcesProfiler:
    def _patch_psutil(
        self, monkeypatch, freq=None, cores=8, percent=37.0, used=40, total=100
    ):
        from utils.master.profiler import resources as m

        monkeypatch.setattr(
            m,
            "cpuFrequency",
            lambda: SimpleNamespace(max=freq) if freq is not None else None,
        )
        monkeypatch.setattr(m, "cpuCount", lambda logical=True: cores)
        monkeypatch.setattr(m, "cpuPercent", lambda interval=0.5: percent)
        monkeypatch.setattr(
            m, "virtualMemory", lambda: SimpleNamespace(used=used, total=total)
        )

    def test_get_cpu_frequency_none_returns_default(
        self, master_utils, monkeypatch
    ):
        from utils.master.profiler.resources import ResourcesProfiler

        self._patch_psutil(monkeypatch, freq=None)
        assert ResourcesProfiler.getCPUFrequency() == 2400.0

    def test_get_cpu_frequency_uses_max(self, master_utils, monkeypatch):
        from utils.master.profiler.resources import ResourcesProfiler

        self._patch_psutil(monkeypatch, freq=2200.0)
        assert ResourcesProfiler.getCPUFrequency() == 2200.0

    def test_get_cpu_cores(self, master_utils, monkeypatch):
        from utils.master.profiler.resources import ResourcesProfiler

        self._patch_psutil(monkeypatch, cores=8)
        assert ResourcesProfiler.getCPUCores() == 8

    def test_get_cpu_utilization_rounds(self, master_utils, monkeypatch):
        from utils.master.profiler.resources import ResourcesProfiler

        self._patch_psutil(monkeypatch, percent=37.0)
        assert ResourcesProfiler.getCPUUtilization() == pytest.approx(0.37)

    def test_peak_helpers(self, master_utils, monkeypatch):
        from utils.master.profiler.resources import ResourcesProfiler

        self._patch_psutil(monkeypatch)
        assert ResourcesProfiler.getCPUUtilizationPeak() == 1.0
        assert ResourcesProfiler.getMemoryUtilizationPeak() == 1.0

    def test_get_memory_utilization(self, master_utils, monkeypatch):
        from utils.master.profiler.resources import ResourcesProfiler

        self._patch_psutil(monkeypatch, used=40, total=100)
        assert ResourcesProfiler.getMemoryUtilization() == pytest.approx(0.4)

    def test_get_memory_maximum(self, master_utils, monkeypatch):
        from utils.master.profiler.resources import ResourcesProfiler

        self._patch_psutil(monkeypatch, total=16000)
        assert ResourcesProfiler.getMemoryMaximum() == 16000

    def test_profile_resources_populates_all_fields(
        self, master_utils, monkeypatch
    ):
        from utils.master.profiler.resources import ResourcesProfiler
        from utils.types.hostProfiles.resources import Resources

        self._patch_psutil(
            monkeypatch, freq=2500.0, cores=4, percent=25.0, used=50, total=200
        )
        res = Resources()
        profiler = ResourcesProfiler(basicComponent=MagicMock(), resources=res)
        profiler.profileResources()
        assert res.cpu.cores == 4
        assert res.cpu.frequency == 2500.0
        assert res.cpu.utilization == pytest.approx(0.25)
        assert res.cpu.utilizationPeak == 1.0
        assert res.memory.maximum == 200
        assert res.memory.utilization == pytest.approx(0.25)
        assert res.memory.utilizationPeak == 1.0


# ---------------------------------------------------------------------------
# messageHandler/dataHandler.py — DataHandler
# ---------------------------------------------------------------------------


class TestDataHandler:
    def _make(self, master_utils, users=None, task_executors=None):
        from utils.master.messageHandler.dataHandler import DataHandler
        from utils.master.registry.registered.taskExecutors import (
            RegisteredTaskExecutors,
        )
        from utils.master.registry.registered.users import RegisteredUsers

        basic = MagicMock()
        registry = SimpleNamespace(
            registeredManager=SimpleNamespace(
                users=users if users is not None else RegisteredUsers(),
                taskExecutors=(
                    task_executors
                    if task_executors is not None
                    else RegisteredTaskExecutors()
                ),
            ),
            # The handler ends the request on its final result: the registry
            # parks the executors and forgets the user whose process is gone.
            finishRequest=MagicMock(return_value=0),
        )
        return DataHandler(basicComponent=basic, registry=registry), basic

    def _sensory_user_and_executors(self, master_utils, app_name):
        from utils.master.application.base import Application
        from utils.master.registry.registered.taskExecutors import (
            RegisteredTaskExecutors,
        )
        from utils.master.registry.registered.users import RegisteredUsers
        from utils.master.registry.roles.taskExecutor import TaskExecutor
        from utils.master.registry.roles.user import User
        from utils.master.registry.types.taskLabeled import TaskLabeled

        t1 = SimpleNamespace(name="t1")
        t2 = SimpleNamespace(name="t2")
        app = Application(
            name=app_name,
            tasksWithDependency={"t1": t1, "t2": t2},
            entryTasks=[t1, t2],
        )
        user = User(
            application=app,
            componentID="u1",
            hostID="hu",
            addr=("10.0.0.1", 6000),
        )
        te1 = TaskExecutor(
            actorID="a1",
            userID="u1",
            task=TaskLabeled(name="t1", token="tok1"),
            addr=("10.0.0.2", 7000),
            hostID="ha",
            componentID="te1",
        )
        te2 = TaskExecutor(
            actorID="a2",
            userID="u1",
            task=TaskLabeled(name="t2", token="tok2"),
            addr=("10.0.0.3", 7001),
            hostID="ha",
            componentID="te2",
        )
        user.taskNameToExecutor = {"t1": te1, "t2": te2}
        users = RegisteredUsers()
        users[user] = user
        tes = RegisteredTaskExecutors()
        tes[te1] = te1
        tes[te2] = te2
        return user, te1, te2, users, tes

    def test_sensory_object_detection_cycles_index(self, master_utils):
        handler, basic = self._make(master_utils)
        _, te1, te2, users, _ = self._sensory_user_and_executors(
            master_utils, "ObjectDetection"
        )
        handler.registry.registeredManager.users = users

        msg1 = SimpleNamespace(data={"userID": "u1", "sensoryData": {"v": 1}})
        handler.handleSensoryData(msg1)
        msg2 = SimpleNamespace(data={"userID": "u1", "sensoryData": {"v": 2}})
        handler.handleSensoryData(msg2)

        destinations = [
            c.kwargs["destination"] for c in basic.sendMessage.call_args_list
        ]
        assert destinations == [te1, te2]
        # sensory data is renamed, not dropped
        data = msg1.data
        assert data["intermediateData"] == {"v": 1}
        assert "sensoryData" not in data
        _, kwargs = basic.sendMessage.call_args_list[0]
        assert kwargs["messageSubType"].value == "intermediateData"

    def test_sensory_non_object_detection_fans_out(self, master_utils):
        handler, basic = self._make(master_utils)
        _, te1, te2, users, _ = self._sensory_user_and_executors(
            master_utils, "GenericApp"
        )
        handler.registry.registeredManager.users = users

        msg = SimpleNamespace(data={"userID": "u1", "sensoryData": {"v": 1}})
        handler.handleSensoryData(msg)
        destinations = [
            c.kwargs["destination"] for c in basic.sendMessage.call_args_list
        ]
        assert destinations == [te1, te2]

    def test_sensory_unknown_user_is_noop(self, master_utils):
        handler, basic = self._make(master_utils)
        msg = SimpleNamespace(data={"userID": "nobody", "sensoryData": {}})
        assert handler.handleSensoryData(msg) is None
        basic.sendMessage.assert_not_called()

    def test_result_unknown_executor_is_noop(self, master_utils):
        handler, basic = self._make(master_utils)
        msg = SimpleNamespace(
            source=SimpleNamespace(componentID="ghost"), data={}
        )
        assert handler.handleResult(msg) is None
        basic.sendMessage.assert_not_called()

    def test_result_wait_timeout_zero_returns(self, master_utils):
        handler, basic = self._make(master_utils)
        _, te1, _, _, tes = self._sensory_user_and_executors(
            master_utils, "GenericApp"
        )
        handler.registry.registeredManager.taskExecutors = tes
        msg = SimpleNamespace(
            source=SimpleNamespace(componentID="te1"), data={"x": 1}
        )
        assert handler.handleResult(msg) is None
        basic.sendMessage.assert_not_called()

    def test_result_user_gone_coolsoff_and_waits(self, master_utils):
        from utils.master.registry.registered.taskExecutors import (
            RegisteredTaskExecutors,
        )
        from utils.master.registry.roles.taskExecutor import TaskExecutor
        from utils.master.registry.types.taskLabeled import TaskLabeled

        handler, basic = self._make(master_utils)
        te = TaskExecutor(
            actorID="a1",
            userID="u1",
            task=TaskLabeled(name="t1", token="tok1"),
            addr=("10.0.0.2", 7000),
            hostID="ha",
            componentID="te1",
            waitTimeout=5,
        )
        tes = RegisteredTaskExecutors()
        tes[te] = te
        handler.registry.registeredManager.taskExecutors = tes

        msg = SimpleNamespace(
            source=SimpleNamespace(componentID="te1"), data={"x": 1}
        )
        handler.handleResult(msg)
        assert basic.sendMessage.call_count == 1
        _, kwargs = basic.sendMessage.call_args
        assert "messageToSend" in kwargs
        assert te.waiting is True  # coolOff flipped the executor

    def test_result_delivers_final_result_to_user(self, master_utils):
        handler, basic = self._make(master_utils)
        user, te1, _, users, tes = self._sensory_user_and_executors(
            master_utils, "GenericApp"
        )
        handler.registry.registeredManager.users = users
        handler.registry.registeredManager.taskExecutors = tes

        msg = SimpleNamespace(
            source=SimpleNamespace(componentID="te1"), data={"result": 42}
        )
        handler.handleResult(msg)
        basic.sendMessage.assert_called_once()
        _, kwargs = basic.sendMessage.call_args
        assert kwargs["messageType"].value == "data"
        assert kwargs["messageSubType"].value == "finalResult"
        assert kwargs["destination"] is user
        assert kwargs["data"] == {"result": 42}
        # The request is over at its final result, which is when its executors
        # become reusable and its dead client stops holding a registry slot.
        handler.registry.finishRequest.assert_called_once_with(user)


# ---------------------------------------------------------------------------
# scheduler/policies/nsga/base.py — BaseNSGA leftovers
# ---------------------------------------------------------------------------


class TestBaseNSGA:
    def _sched(self, master_utils):
        from utils.master.scheduler.policies.nsga.nsga2 import NSGA2

        return NSGA2(
            knownMasters=set(),
            minimumActors=1,
            generationNum=2,
            populationSize=8,
            basicComponent=MagicMock(),
            estimationThreadNum=2,
            isContainerMode=False,
            seed=1,
        )

    def test_save_estimating_progress_writes_file(
        self, master_utils, tmp_path, monkeypatch
    ):
        from utils.master.scheduler.policies.nsga.base import BaseNSGA

        monkeypatch.chdir(tmp_path)
        BaseNSGA.saveEstimatingProgress([0.1, 0.2])
        with open("record.json") as f:
            assert json.load(f) == [0.1, 0.2]

    def test_save_estimating_progress_ignores_permission_error(
        self, master_utils, tmp_path, monkeypatch
    ):
        from utils.master.scheduler.policies.nsga.base import BaseNSGA

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "utils.master.scheduler.policies.nsga.base.os.chmod",
            MagicMock(side_effect=PermissionError("denied")),
        )
        BaseNSGA.saveEstimatingProgress([0.1])  # must not raise

    def test_handle_nsga_result_2d(
        self, master_utils, tmp_path, monkeypatch, capsys
    ):
        sched = self._sched(master_utils)
        monkeypatch.chdir(tmp_path)
        estimator = MagicMock()
        estimator.mapIndexSequenceToHostIDSequence.return_value = [
            "h0",
            "h1",
            "h0",
        ]
        sched.geneticProblem = SimpleNamespace(
            estimator=estimator, evaluationRecords=[0.1, 0.2]
        )
        user = _user(master_utils)
        user.application.nameWithLabel = "Generic"

        result = SimpleNamespace(
            X=np.asarray(
                [[0.0, 1.0, 0.0, 0.5, 0.5], [1.0, 0.0, 1.0, 0.5, 0.5]]
            ),
            F=np.asarray([[0.4], [0.2]]),
        )
        with capsys.disabled():
            decision = sched.handleNSGAResult(user, result, schedulingTime=3.0)
        assert decision.cost == pytest.approx(0.2)
        assert decision.indexSequence == [1, 0, 1, 0, 0]
        assert decision.indexToHostID == ["h0", "h1", "h0"]
        assert decision.schedulingTime == 3.0
        assert len(sched.decisionHistory["Generic"]) == 1

    def test_handle_nsga_result_1d(
        self, master_utils, tmp_path, monkeypatch, capsys
    ):
        sched = self._sched(master_utils)
        monkeypatch.chdir(tmp_path)
        estimator = MagicMock()
        estimator.mapIndexSequenceToHostIDSequence.return_value = ["h1"]
        sched.geneticProblem = SimpleNamespace(
            estimator=estimator, evaluationRecords=[0.5]
        )
        user = _user(master_utils)
        user.application.nameWithLabel = "Generic"

        result = SimpleNamespace(
            X=np.asarray([1.0, 0.0, 0.5, 0.5]), F=np.asarray([0.9])
        )
        with capsys.disabled():
            decision = sched.handleNSGAResult(user, result, schedulingTime=1.0)
        assert decision.cost == pytest.approx(0.9)
        assert decision.indexSequence == [1, 0, 0, 0]

    def test_get_best_master_empty_returns_none(self, master_utils):
        sched = self._sched(master_utils)
        sched.geneticProblem = SimpleNamespace(estimator=MagicMock())
        user = _user(master_utils)
        assert sched.getBestMaster(user, masters=[]) is None

    def test_get_best_master_picks_lowest_latency(self, master_utils):
        sched = self._sched(master_utils)
        estimator = MagicMock()
        estimator.latencyRoundTrip.side_effect = [5.0, 6.0, 2.0, 2.0]
        sched.geneticProblem = SimpleNamespace(estimator=estimator)
        user = _user(master_utils)
        masters = [
            SimpleNamespace(addr=("m0", 1)),
            SimpleNamespace(addr=("m1", 2)),
            SimpleNamespace(addr=("m2", 3)),
            SimpleNamespace(addr=("m3", 4)),
        ]
        # latencies: m0=5 (initial), m1=6 skip, m2=2 update, m3=2 equal -> skip
        best = sched.getBestMaster(user, masters)
        assert best.addr == ("m2", 3)

    def test_prepare_scaler_creates_from_existing_problem(self, master_utils):
        sched = self._sched(master_utils)
        estimator = MagicMock()
        sched.geneticProblem = SimpleNamespace(estimator=estimator)
        user = _user(master_utils)
        scaler = sched.prepareScaler(
            user=user,
            master=MagicMock(),
            allActors=[],
            systemPerformance=MagicMock(),
            isContainerMode=False,
        )
        from utils.master.scheduler.policies.nsga.scaler.base import NSGAScaler

        assert isinstance(scaler, NSGAScaler)
        assert scaler.estimator is estimator
        assert scaler.schedulerName == "NSGA2"
        assert scaler.minimumActors == 1

    def test_prepare_scaler_builds_problem_when_missing(self, master_utils):
        sched = self._sched(master_utils)
        estimator = MagicMock()
        sched.prepareGeneticProblem = lambda **kw: SimpleNamespace(
            estimator=estimator
        )
        sched.geneticProblem = None
        scaler = sched.prepareScaler(
            user=_user(master_utils),
            master=MagicMock(),
            allActors=[],
            systemPerformance=MagicMock(),
            isContainerMode=False,
        )
        assert scaler.estimator is estimator


# ---------------------------------------------------------------------------
# scheduler/policies/schedulerRoundRobinPolicy.py — leftovers
# ---------------------------------------------------------------------------


class TestSchedulerRoundRobin:
    def test_get_best_master_empty_returns_none(self, master_utils):
        from utils.master.scheduler.policies.schedulerRoundRobinPolicy import (
            SchedulerRoundRobinPolicy,
        )

        sched = SchedulerRoundRobinPolicy(isContainerMode=False)
        assert (
            sched.getBestMaster(user=_user(master_utils), knownMasters=[])
            is None
        )

    def test_get_best_master_picks_random_known(
        self, master_utils, monkeypatch
    ):
        from utils.master.scheduler.policies import (
            schedulerRoundRobinPolicy as m,
        )

        monkeypatch.setattr(m, "randint", lambda a, b: b)
        sched = m.SchedulerRoundRobinPolicy(isContainerMode=False)
        known = [
            SimpleNamespace(addr=("m0", 1)),
            SimpleNamespace(addr=("m1", 2)),
        ]
        best = sched.getBestMaster(user=_user(master_utils), knownMasters=known)
        assert best is known[1]

    def test_prepare_scaler_returns_random_policy(self, master_utils):
        from utils.master.scheduler.baseScaler.policies.scalerRandomPolicy import (  # noqa: E501
            ScalerRandomPolicy,
        )
        from utils.master.scheduler.policies.schedulerRoundRobinPolicy import (
            SchedulerRoundRobinPolicy,
        )

        sched = SchedulerRoundRobinPolicy(isContainerMode=False)
        scaler = sched.prepareScaler(
            schedulerName="RoundRobin",
            minimumActors=1,
            basicComponent=MagicMock(),
        )
        assert isinstance(scaler, ScalerRandomPolicy)

    def test_estimate_cost_uses_estimator(self, master_utils, monkeypatch):
        from utils.master.scheduler.policies.schedulerRoundRobinPolicy import (
            SchedulerRoundRobinPolicy,
        )
        from utils.master.scheduler.types import Decision

        fake_estimator = MagicMock()
        fake_estimator.estimateCost.return_value = 7.5
        monkeypatch.setattr(
            "utils.master.scheduler.estimator.estimator.Estimator",
            lambda **kw: fake_estimator,
        )
        user = _user(master_utils)
        decision = Decision(
            user=user,
            indexSequence=["0", "1"],
            indexToHostID={"0": "h0", "1": "h1"},
            schedulingTime=0.1,
        )
        cost = SchedulerRoundRobinPolicy.estimateCost(
            decision,
            user=user,
            master=MagicMock(),
            systemPerformance=MagicMock(),
            allActors=[],
            isContainerMode=False,
        )
        assert cost == 7.5
        fake_estimator.estimateCost.assert_called_once()

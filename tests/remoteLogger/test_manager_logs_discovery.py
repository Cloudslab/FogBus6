"""remoteLogger: LoggerManager orchestration, LogHandler message dispatch and
ResourcesDiscovery lifecycle, plus the remaining MemoryDatabase branches,
ComponentIdentity and BasicComponent helpers.

The DB in these tests is the in-memory MemoryDatabase, so no MariaDB or
socket is touched. Network/system boundaries that are real: socket.gethostbyname
(resource discovery), time.sleep (probe loops), signal.signal and os._exit
(terminate), Communicator.__init__ (binds sockets) -- those are mocked.
"""

from __future__ import annotations

import platform
import signal as signal_mod
import socket
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _manager(utils_importer, database_type="Memory", **kwargs):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.manager import LoggerManager

    return LoggerManager(
        basicComponent=MagicMock(), databaseType=database_type, **kwargs
    )


def _log_handler(utils_importer):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.manager import LoggerManager
    from utils.remoteLogger.messageHandler.logHandler import LogHandler

    lm = LoggerManager(basicComponent=MagicMock(), databaseType="Memory")
    basic = SimpleNamespace(sendMessage=MagicMock())
    return (
        LogHandler(
            basicComponent=basic, debugLogger=MagicMock(), loggerManager=lm
        ),
        lm,
        basic,
    )


def _received_message(
    data,
    *,
    role=None,
    addr=("192.168.1.5", 5000),
    host_id="h1",
    name_consistent="host-h1",
    name="host",
    message_type=None,
    sub_type=None,
    sub_sub_type=None,
):
    from utils.types import (
        Component,
        ComponentRole,
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )

    if role is None:
        role = ComponentRole.ACTOR
    if message_type is None:
        message_type = MessageType.LOG
    if sub_type is None:
        sub_type = MessageSubType.NONE
    if sub_sub_type is None:
        sub_sub_type = MessageSubSubType.NONE
    source = Component(
        role=role,
        addr=addr,
        hostID=host_id,
        nameConsistent=name_consistent,
        name=name,
    )
    return _message(message_type, sub_type, sub_sub_type, data, source)


def _message(message_type, sub_type, sub_sub_type, data, source):
    from utils.connection import MessageReceived

    return MessageReceived(
        messageType=message_type,
        messageSubType=sub_type,
        messageSubSubType=sub_sub_type,
        data=data,
        source=source,
    )


def _source(utils_importer, addr):
    from utils.types import Component, ComponentRole

    return Component(role=ComponentRole.ACTOR, addr=addr)


def _discovery(utils_importer):
    utils_importer("remoteLogger")
    from utils.resourceDiscovery.discovered import (
        DiscoveredActors,
        DiscoveredManager,
        DiscoveredMasters,
        DiscoveredRemoteLoggers,
    )
    from utils.resourceDiscovery.resourceDiscovery import ResourcesDiscovery
    from utils.types import Component, ComponentRole

    bc = SimpleNamespace(
        addr=("192.168.1.1", 1000),
        me=Component(role=ComponentRole.ACTOR, addr=("192.168.1.1", 1000)),
        debugLogger=MagicMock(),
        sendMessage=MagicMock(),
        remoteLogger=Component(
            role=ComponentRole.REMOTE_LOGGER, addr=("192.168.1.2", 1500)
        ),
        master=Component(role=ComponentRole.MASTER, addr=("192.168.1.3", 1500)),
        handleMessage=None,
    )
    rd = ResourcesDiscovery.__new__(ResourcesDiscovery)
    rd.basicComponent = bc
    rd.netGateway = ""
    rd.subnetMask = "255.255.255.0"
    dm = DiscoveredManager.__new__(DiscoveredManager)
    dm.actors = DiscoveredActors(portRange=(1000, 1001))
    dm.masters = DiscoveredMasters(portRange=(1000, 1001))
    dm.remoteLoggers = DiscoveredRemoteLoggers(portRange=(1000, 1001))
    rd.discovered = dm
    rd.remoteLoggerDiscovered = Event()
    rd.masterDiscovered = Event()
    rd.actorDiscovered = Event()
    rd.neighboursIP = None
    return rd


def _basic_component(utils_importer):
    utils_importer("remoteLogger")
    from utils.component.basic import BasicComponent
    from utils.types import Component, ComponentRole

    obj = BasicComponent.__new__(BasicComponent)
    obj.role = ComponentRole.ACTOR
    obj.componentID = "cid"
    obj.addr = ("192.168.1.5", 5000)
    obj.hostID = "h1"
    obj.logLevel = 20
    obj.nameLogPrinting = "nm"
    obj.me = Component(addr=("192.168.1.5", 5000), role=ComponentRole.ACTOR)
    return obj


# ---------------------------------------------------------------------------
# ComponentIdentity
# ---------------------------------------------------------------------------


def test_identity_defaults(fake_env, utils_importer):
    utils_importer("remoteLogger")
    from utils.types import ComponentIdentity

    identity = ComponentIdentity(addr=("192.168.1.5", 5000))
    assert identity.componentID == "?"
    assert identity.hostID == "192.168.1.5"
    assert identity.name == "Default-?_192.168.1.5-5000"
    assert identity.nameLogPrinting == identity.name
    assert identity.nameConsistent == "Default_192.168.1.5"


def test_identity_explicit(fake_env, utils_importer):
    utils_importer("remoteLogger")
    from utils.types import ComponentIdentity, ComponentRole

    identity = ComponentIdentity(
        addr=("10.0.0.7", 7000),
        role=ComponentRole.ACTOR,
        componentID="cid",
        hostID="host-7",
        name="custom-name",
        nameLogPrinting="custom-printing",
        nameConsistent="custom-consistent",
    )
    assert identity.componentID == "cid"
    assert identity.hostID == "host-7"
    assert identity.name == "custom-name"
    assert identity.nameLogPrinting == "custom-printing"
    assert identity.nameConsistent == "custom-consistent"
    assert identity.generateHostID() == "10.0.0.7"
    assert ComponentIdentity.getHostIDFromNameConsistent("x" * 100) == "x" * 64


def test_set_identities_regenerates_name_when_absent(fake_env, utils_importer):
    utils_importer("remoteLogger")
    from utils.types import ComponentIdentity, ComponentRole

    identity = ComponentIdentity(
        addr=("10.0.0.7", 7000),
        role=ComponentRole.ACTOR,
        componentID="cid",
        hostID="host-7",
        name="old-name",
        nameLogPrinting="old-printing",
        nameConsistent="old-consistent",
    )
    # name absent -> regenerated from role/componentID/new addr
    identity.setIdentities(addr=("10.0.0.8", 8000))
    assert identity.addr == ("10.0.0.8", 8000)
    assert identity.name == "Actor-cid_10.0.0.8-8000"
    assert identity.nameLogPrinting == identity.name
    # name provided -> kept; other explicit fields updated
    identity.setIdentities(
        name="new-name",
        componentID="cid2",
        nameLogPrinting="new-printing",
        nameConsistent="new-consistent",
        hostID="host-8",
    )
    assert identity.name == "new-name"
    assert identity.componentID == "cid2"
    assert identity.nameLogPrinting == "new-printing"
    assert identity.nameConsistent == "new-consistent"
    assert identity.hostID == "host-8"


# ---------------------------------------------------------------------------
# MemoryDatabase remaining branches
# ---------------------------------------------------------------------------


def test_memory_database_images_and_containers(fake_env, utils_importer):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.database.memoryDB import MemoryDatabase

    db = MemoryDatabase()

    assert db.readImages("missing") == set()
    db.writeImages("h1", ["i1", "i2"])
    assert db.readImages("h1") == {"i1", "i2"}

    # non-set / empty payloads are not stored (mirrors MySQL behaviour)
    db.writeRunningContainers("h2", ["not-a-set"])
    assert db.readRunningContainers("h2") == set()
    db.writeRunningContainers("h3", set())
    assert db.readRunningContainers("h3") == set()
    db.writeRunningContainers("h1", {"c1", "c2"})
    assert db.readRunningContainers("h1") == {"c1", "c2"}

    assert db.readAllImages() == {"h1": {"i1", "i2"}}
    assert db.readAllRunningContainers() == {"h1": {"c1", "c2"}}


def test_memory_database_cpu_memory_platform(fake_env, utils_importer):
    utils_importer("remoteLogger")
    from utils.component.platformInfo import PlatformInfo
    from utils.remoteLogger.logger.database.memoryDB import MemoryDatabase
    from utils.types import CPU, Memory

    db = MemoryDatabase()
    assert db.readCPU("missing").cores == 1
    assert db.readMemory("missing").maximum == 0
    # empty-platform read returns a default PlatformInfo with real platform data
    assert isinstance(db.readPlatform("missing"), PlatformInfo)
    assert db.readPlatform("missing").machine == platform.machine()

    db.writeCPU(
        "h1",
        CPU(cores=4, frequency=2400.0, utilization=0.5, utilizationPeak=0.9),
    )
    assert db.readCPU("h1").cores == 4
    db.writeMemory(
        "h1", Memory(maximum=1024, utilization=0.3, utilizationPeak=0.6)
    )
    assert db.readMemory("h1").maximum == 1024
    pi = PlatformInfo(
        architecture=["x86_64"],
        machine="m",
        node="n",
        platform_="p",
        processor="pr",
        release="r",
        system="s",
        version="v",
        uname=["u"],
        systemAlias=["sa"],
    )
    db.writePlatform("h1", pi)
    assert db.readPlatform("h1").machine == "m"

    resources = db.readAllResources()["h1"]
    assert resources.cpu.cores == 4
    assert resources.memory.maximum == 1024
    assert resources.platform.machine == "m"
    # no keys -> empty
    assert MemoryDatabase().readAllResources() == {}


def test_memory_database_source_destination_metrics(fake_env, utils_importer):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.database.memoryDB import MemoryDatabase

    db = MemoryDatabase()

    assert db.readDataRate("s", "missing") == 0.0
    db.writeDataRate("s", "d", 1.5)
    assert db.readDataRate("s", "d") == 1.5
    assert db.readAllDataRate() == {"s": {"d": 1.5}}

    assert db.readDelay("s", "missing") == 0.0
    db.writeDelay("s", "d", 2.5)
    assert db.readDelay("s", "d") == 2.5
    assert db.readAllDelay() == {"s": {"d": 2.5}}

    assert db.readLatency("s", "missing") == 0.0
    db.writeLatency("s", "d", 3.5)
    assert db.readLatency("s", "d") == 3.5
    assert db.readAllLatency() == {"s": {"d": 3.5}}

    assert db.readPacketSize("s", "missing") == 0
    db.writePacketSize("s", "d", 100)
    assert db.readPacketSize("s", "d") == 100
    assert db.readAllPacketSize() == {"s": {"d": 100}}


def test_memory_database_processing_response_time(fake_env, utils_importer):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.database.memoryDB import MemoryDatabase
    from utils.types import ProcessingTime

    db = MemoryDatabase()
    empty = db.readProcessingTime("te2")
    assert empty.taskExecutorName == "te2"
    assert db.readResponseTime("missing") == 0.0

    db.writeProcessingTime(
        "te1", ProcessingTime(taskExecutorName="te1", processingTime=7)
    )
    assert db.readProcessingTime("te1").processingTime == 7
    db.writeResponseTime("te1", 5.0)
    assert db.readResponseTime("te1") == 5.0

    assert db.readAllProcessingTime()["te1"].processingTime == 7
    assert db.readAllResponseTime() == {"te1": 5.0}

    asp = db.readAllSystemPerformance()
    assert asp.dataRate == {}
    assert asp.delay == {}
    assert asp.latency == {}
    assert asp.packetSize == {}
    assert asp.processingTime["te1"].processingTime == 7
    assert asp.responseTime == {"te1": 5.0}


# ---------------------------------------------------------------------------
# LoggerManager orchestration
# ---------------------------------------------------------------------------


def test_manager_init_unsupported_database(fake_env, utils_importer):
    from utils.remoteLogger.logger.manager import LoggerManager

    with pytest.raises(ValueError):
        LoggerManager(basicComponent=MagicMock(), databaseType="Nope")


def test_manager_init_mariadb_constructs_mysql(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("remoteLogger")
    import utils.remoteLogger.logger.manager as manager_mod

    fake_mysql = MagicMock()
    monkeypatch.setattr(manager_mod, "MySQLDatabase", fake_mysql)
    lm = manager_mod.LoggerManager(
        basicComponent=MagicMock(),
        databaseType="MariaDB",
        user="u",
        password="p",
        host="h",
        port=3306,
        poolSize=3,
    )
    fake_mysql.assert_called_once_with("u", "p", "h", 3306, poolSize=3)
    assert lm.database is fake_mysql.return_value


def test_manager_save_all_and_retrieve_all(fake_env, utils_importer):
    from utils.component.platformInfo import PlatformInfo
    from utils.remoteLogger.logger.allSystemPerformance import (
        AllSystemPerformance,
    )
    from utils.remoteLogger.logger.manager import LoggerManager
    from utils.types import CPU, ActorResources, Memory, ProcessingTime

    lm = LoggerManager(basicComponent=MagicMock(), databaseType="Memory")
    lm.images = {"h1": {"img1", "img2"}}
    lm.runningContainers = {"h1": {"rc1"}}
    lm.resources = {
        "h1": ActorResources(
            cpu=CPU(
                cores=2, frequency=1000.0, utilization=0.5, utilizationPeak=0.7
            ),
            memory=Memory(maximum=512, utilization=0.4, utilizationPeak=0.6),
            platform=PlatformInfo(
                architecture=["a"],
                machine="m",
                node="n",
                platform_="p",
                processor="pr",
                release="r",
                system="s",
                version="v",
                uname=["u"],
                systemAlias=["sa"],
            ),
        )
    }
    lm.systemPerformance.dataRate = {"s": {"d": 1.0}}
    lm.systemPerformance.delay = {"s": {"d": 2.0}}
    lm.systemPerformance.latency = {"s": {"d": 3.0}}
    lm.systemPerformance.packetSize = {"s": {"d": 4}}
    lm.systemPerformance.processingTime = {
        "te1": ProcessingTime(taskExecutorName="te1", processingTime=9)
    }
    lm.systemPerformance.responseTime = {"te1": 6.0}

    lm.saveAll()

    db = lm.database
    assert db.readImages("h1") == {"img1", "img2"}
    assert db.readRunningContainers("h1") == {"rc1"}
    assert db.readCPU("h1").cores == 2
    assert db.readMemory("h1").maximum == 512
    assert db.readPlatform("h1").machine == "m"
    assert db.readDataRate("s", "d") == 1.0
    assert db.readDelay("s", "d") == 2.0
    assert db.readLatency("s", "d") == 3.0
    assert db.readPacketSize("s", "d") == 4
    assert db.readProcessingTime("te1").processingTime == 9
    assert db.readResponseTime("te1") == 6.0

    # wipe in-memory state, then re-hydrate from the database
    lm.images = {}
    lm.runningContainers = {}
    lm.resources = {}
    lm.systemPerformance = AllSystemPerformance()

    lm.retrieveAll()
    assert lm.images == {"h1": {"img1", "img2"}}
    assert lm.runningContainers == {"h1": {"rc1"}}
    assert lm.resources["h1"].cpu.cores == 2
    assert lm.systemPerformance.dataRate == {"s": {"d": 1.0}}
    assert lm.systemPerformance.delay == {"s": {"d": 2.0}}
    assert lm.systemPerformance.latency == {"s": {"d": 3.0}}
    assert lm.systemPerformance.packetSize == {"s": {"d": 4}}
    assert lm.systemPerformance.processingTime["te1"].processingTime == 9
    assert lm.systemPerformance.responseTime == {"te1": 6.0}


def test_manager_merge_system_performance_parts(fake_env, utils_importer):
    from utils.remoteLogger.logger.allSystemPerformance import (
        AllSystemPerformance,
    )
    from utils.remoteLogger.logger.manager import LoggerManager
    from utils.types import ProcessingTime

    lm = LoggerManager(basicComponent=MagicMock(), databaseType="Memory")
    incoming = AllSystemPerformance(
        dataRate={"a": {"b": 1.0}},
        delay={"a": {"b": 2.0}},
        latency={"a": {"b": 3.0}},
        packetSize={"a": {"b": 4}},
        processingTime={
            "te": ProcessingTime(taskExecutorName="te", processingTime=5)
        },
        responseTime={"te": 6.0},
    )
    lm.mergeSystemPerformance(incoming)
    assert lm.systemPerformance.dataRate == {"a": {"b": 1.0}}
    assert lm.systemPerformance.delay == {"a": {"b": 2.0}}
    assert lm.systemPerformance.latency == {"a": {"b": 3.0}}
    assert lm.systemPerformance.packetSize == {"a": {"b": 4}}
    assert lm.systemPerformance.processingTime["te"].processingTime == 5
    assert lm.systemPerformance.responseTime == {"te": 6.0}


def test_manager_to_dict_and_merge_from_dict(fake_env, utils_importer):
    from utils.component.platformInfo import PlatformInfo
    from utils.remoteLogger.logger.manager import LoggerManager
    from utils.types import CPU, ActorResources, Memory, ProcessingTime

    lm = LoggerManager(basicComponent=MagicMock(), databaseType="Memory")
    lm.images = {"h1": {"img1", "img2"}}
    lm.runningContainers = {"h1": {"rc1"}}
    lm.resources = {
        "h1": ActorResources(
            cpu=CPU(
                cores=2, frequency=1000.0, utilization=0.5, utilizationPeak=0.7
            ),
            memory=Memory(maximum=512, utilization=0.4, utilizationPeak=0.6),
            platform=PlatformInfo(
                architecture=["a"],
                machine="m",
                node="n",
                platform_="p",
                processor="pr",
                release="r",
                system="s",
                version="v",
                uname=["u"],
                systemAlias=["sa"],
            ),
        )
    }
    lm.systemPerformance.dataRate = {"s": {"d": 1.0}}
    lm.systemPerformance.delay = {"s": {"d": 2.0}}
    lm.systemPerformance.latency = {"s": {"d": 3.0}}
    lm.systemPerformance.packetSize = {"s": {"d": 4}}
    lm.systemPerformance.processingTime = {
        "te1": ProcessingTime(taskExecutorName="te1", processingTime=5)
    }
    lm.systemPerformance.responseTime = {"te1": 1.0}

    d = lm.toDict()
    assert set(d["allImages"]["h1"]) == {"img1", "img2"}
    assert set(d["allRunningContainers"]["h1"]) == {"rc1"}
    assert d["allResources"]["h1"]["cpu"]["cores"] == 2
    assert d["allResources"]["h1"]["memory"]["maximum"] == 512
    assert d["allSystemPerformance"]["dataRate"] == {"s": {"d": 1.0}}
    assert (
        d["allSystemPerformance"]["processingTime"]["te1"]["processingTime"]
        == 5
    )
    assert d["allSystemPerformance"]["responseTime"] == {"te1": 1.0}

    lm2 = LoggerManager(basicComponent=MagicMock(), databaseType="Memory")
    lm2.mergeFromDict(d)
    assert lm2.images == {"h1": {"img1", "img2"}}
    assert lm2.runningContainers == {"h1": {"rc1"}}
    assert lm2.resources["h1"].cpu.cores == 2
    assert lm2.resources["h1"].memory.maximum == 512
    assert lm2.systemPerformance.dataRate == {"s": {"d": 1.0}}
    assert lm2.systemPerformance.delay == {"s": {"d": 2.0}}
    assert lm2.systemPerformance.latency == {"s": {"d": 3.0}}
    assert lm2.systemPerformance.packetSize == {"s": {"d": 4}}
    assert lm2.systemPerformance.processingTime["te1"].processingTime == 5
    assert lm2.systemPerformance.responseTime == {"te1": 1.0}


# ---------------------------------------------------------------------------
# LogHandler message dispatch
# ---------------------------------------------------------------------------


def test_log_handler_host_resources(fake_env, utils_importer):
    handler, lm, _ = _log_handler(utils_importer)
    from utils.component.platformInfo import PlatformInfo
    from utils.types import CPU, ActorResources, Memory

    resources = ActorResources(
        cpu=CPU(
            cores=8, frequency=3000.0, utilization=0.2, utilizationPeak=0.4
        ),
        memory=Memory(maximum=2048, utilization=0.1, utilizationPeak=0.2),
        platform=PlatformInfo(
            architecture=["a"],
            machine="m",
            node="n",
            platform_="p",
            processor="pr",
            release="r",
            system="s",
            version="v",
            uname=["u"],
            systemAlias=["sa"],
        ),
    )
    msg = _received_message(
        {"actorResources": resources.toDict()}, name_consistent="host-h1"
    )
    assert handler.handleHostResources(msg) is None
    assert lm.resources["host-h1"].cpu.cores == 8
    assert lm.resources["host-h1"].memory.maximum == 2048


def test_log_handler_images_and_running_containers(fake_env, utils_importer):
    handler, lm, _ = _log_handler(utils_importer)
    msg = _received_message(
        {"images": ["img1", "img2"], "runningContainers": ["rc1"]},
        name_consistent="host-h1",
    )
    assert handler.handleImagesAndRunningContainers(msg) is None
    assert lm.images == {"host-h1": {"img1", "img2"}}
    assert lm.runningContainers == {"host-h1": {"rc1"}}


def test_log_handler_metric_handlers(fake_env, utils_importer):
    handler, lm, _ = _log_handler(utils_importer)
    handler.handleDataRate(_received_message({"dataRate": {"s": {"d": 1.5}}}))
    assert lm.systemPerformance.dataRate == {"s": {"d": 1.5}}

    handler.handleDelays(
        _received_message({"delays": {"d": 2.5}}, name_consistent="h-src")
    )
    assert lm.systemPerformance.delay == {"h-src": {"d": 2.5}}

    handler.handleLatency(_received_message({"latency": {"s": {"d": 3.5}}}))
    assert lm.systemPerformance.latency == {"s": {"d": 3.5}}

    handler.handleMedianReceivedPacketSize(
        _received_message({"sizes": {"s": {"d": 4}}}, name_consistent="h-dst")
    )
    assert lm.systemPerformance.packetSize == {"h-dst": {"s": {"d": 4}}}

    handler.handleResponseTime(
        _received_message({"responseTime": 7.5}, name_consistent="h-te")
    )
    assert lm.systemPerformance.responseTime == {"h-te": 7.5}


def test_log_handler_median_processing_time(fake_env, utils_importer):
    handler, lm, _ = _log_handler(utils_importer)
    from utils.types import ProcessingTime

    pt = ProcessingTime(taskExecutorName="te1", processingTime=10)
    msg = _received_message(
        {"medianProcessTime": pt.toDict()}, name_consistent="host-te1"
    )
    handler.handleMedianProcessingTime(msg)
    assert lm.systemPerformance.processingTime["te1"].processingTime == 10
    assert lm.systemPerformance.processingTime["host-te1"].processingTime == 10


def test_log_handler_request_profiles_from_master(fake_env, utils_importer):
    handler, lm, basic = _log_handler(utils_importer)
    from utils.types import ComponentRole, MessageSubType, MessageType

    lm.images = {"h1": {"i1"}}
    msg = _received_message(
        {}, role=ComponentRole.MASTER, name_consistent="master-h"
    )
    handler.handleRequestProfiles(msg)
    basic.sendMessage.assert_called_once()
    call = basic.sendMessage.call_args
    assert call.kwargs["messageType"] is MessageType.LOG
    assert (
        call.kwargs["messageSubType"] is MessageSubType.ALL_RESOURCES_PROFILES
    )
    assert set(call.kwargs["data"]["profiles"]["allImages"]["h1"]) == {"i1"}
    assert call.kwargs["destination"] is msg.source


def test_log_handler_request_profiles_ignores_non_master(
    fake_env, utils_importer
):
    handler, _, basic = _log_handler(utils_importer)
    from utils.types import ComponentRole

    msg = _received_message({}, role=ComponentRole.ACTOR)
    handler.handleRequestProfiles(msg)
    basic.sendMessage.assert_not_called()


def test_log_handler_profiles_merges(fake_env, utils_importer):
    handler, lm, _ = _log_handler(utils_importer)
    from utils.component.platformInfo import PlatformInfo
    from utils.types import CPU, ActorResources, Memory, ProcessingTime

    src = _manager(utils_importer)
    src.images = {"h1": {"i1"}}
    src.runningContainers = {"h1": {"rc1"}}
    src.resources = {
        "h1": ActorResources(
            cpu=CPU(
                cores=2, frequency=1000.0, utilization=0.5, utilizationPeak=0.7
            ),
            memory=Memory(maximum=512, utilization=0.4, utilizationPeak=0.6),
            platform=PlatformInfo(
                architecture=["a"],
                machine="m",
                node="n",
                platform_="p",
                processor="pr",
                release="r",
                system="s",
                version="v",
                uname=["u"],
                systemAlias=["sa"],
            ),
        )
    }
    src.systemPerformance.dataRate = {"s": {"d": 1.0}}
    src.systemPerformance.processingTime = {
        "te1": ProcessingTime(taskExecutorName="te1", processingTime=3)
    }

    msg = _received_message({"profiles": src.toDict()})
    handler.handleProfiles(msg)
    assert lm.images == {"h1": {"i1"}}
    assert lm.runningContainers == {"h1": {"rc1"}}
    assert lm.resources["h1"].cpu.cores == 2
    assert lm.systemPerformance.dataRate == {"s": {"d": 1.0}}
    assert lm.systemPerformance.processingTime["te1"].processingTime == 3


# ---------------------------------------------------------------------------
# ResourcesDiscovery lifecycle
# ---------------------------------------------------------------------------


def test_discovery_constructor_and_neighbours(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("remoteLogger")
    from utils.resourceDiscovery.resourceDiscovery import ResourcesDiscovery

    monkeypatch.setattr(socket, "gethostbyname", lambda d: "192.168.1.5")
    bc = SimpleNamespace(
        me=SimpleNamespace(addr=("localhost", 5000)), debugLogger=MagicMock()
    )
    rd = ResourcesDiscovery(basicComponent=bc)
    assert rd.netGateway == "192.168.1.0"
    assert str(rd.neighboursIP.network_address) == "192.168.1.0"
    assert isinstance(rd.discovered.remoteLoggers, set)
    assert not rd.remoteLoggerDiscovered.is_set()
    assert not rd.masterDiscovered.is_set()
    assert not rd.actorDiscovered.is_set()

    # explicit netGateway is kept
    rd2 = ResourcesDiscovery(basicComponent=bc, netGateway="10.0.0.0")
    assert rd2.netGateway == "10.0.0.0"


def test_get_ip_address_success_and_error(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("remoteLogger")
    from utils.resourceDiscovery.resourceDiscovery import ResourcesDiscovery

    monkeypatch.setattr(socket, "gethostbyname", lambda domain: "192.168.1.5")
    assert ResourcesDiscovery.get_ip_address("localhost") == "192.168.1.5"

    def _raise(domain):
        raise socket.gaierror("no such host")

    monkeypatch.setattr(socket, "gethostbyname", _raise)
    assert ResourcesDiscovery.get_ip_address("bad.invalid") is None


def test_check_ports_in_range(fake_env, utils_importer):
    rd = _discovery(utils_importer)
    from utils.types import Component, ComponentRole

    rd.basicComponent.remoteLogger = Component(
        role=ComponentRole.REMOTE_LOGGER, addr=("x", 1500)
    )
    rd.basicComponent.master = Component(
        role=ComponentRole.MASTER, addr=("x", 1500)
    )
    rd.basicComponent.me = Component(role=ComponentRole.ACTOR, addr=("x", 1500))
    rd.checkPorts()
    rd.basicComponent.debugLogger.error.assert_not_called()


def test_check_ports_user_and_task_executor_roles(fake_env, utils_importer):
    rd = _discovery(utils_importer)
    from utils.types import Component, ComponentRole

    rd.basicComponent.remoteLogger = Component(
        role=ComponentRole.REMOTE_LOGGER, addr=("x", 1500)
    )
    rd.basicComponent.master = Component(
        role=ComponentRole.MASTER, addr=("x", 1500)
    )
    rd.basicComponent.me = Component(role=ComponentRole.USER, addr=("x", 1500))
    rd.checkPorts()
    rd.basicComponent.me = Component(
        role=ComponentRole.TASK_EXECUTOR, addr=("x", 1500)
    )
    rd.checkPorts()
    rd.basicComponent.debugLogger.error.assert_not_called()


def test_check_port_out_of_range_terminates(
    fake_env, utils_importer, monkeypatch
):
    rd = _discovery(utils_importer)
    from utils.resourceDiscovery import resourceDiscovery as rdm
    from utils.types import Component, ComponentRole

    monkeypatch.setattr(rdm, "terminate", MagicMock())
    comp = Component(role=ComponentRole.ACTOR, addr=("x", 9999))
    rd.checkPortOfRole(comp, (1000, 2000))
    rd.basicComponent.debugLogger.error.assert_called_once()
    rdm.terminate.assert_called_once()
    # in-range port does not terminate
    rdm.terminate.reset_mock()
    comp_in = Component(role=ComponentRole.ACTOR, addr=("x", 1500))
    rd.checkPortOfRole(comp_in, (1000, 2000))
    rdm.terminate.assert_not_called()


def test_discover_component_full_loop(fake_env, utils_importer, monkeypatch):
    rd = _discovery(utils_importer)
    from utils.types import ComponentRole

    rd.neighboursIP = ["192.168.1.1", "192.168.1.2", "192.168.1.3"]
    rd.basicComponent.addr = ("192.168.1.1", 1000)
    rd.discovered.actors.add(("192.168.1.3", 1000))
    monkeypatch.setattr("time.sleep", lambda *a, **k: None)

    def _probe_no_event(self, addr, targetRole):
        pass

    monkeypatch.setattr(type(rd), "probe", _probe_no_event)

    rd.discoverComponent(role=ComponentRole.ACTOR, block=False)
    assert not rd.actorDiscovered.is_set()


def test_discover_component_event_set_returns_early(
    fake_env, utils_importer, monkeypatch
):
    rd = _discovery(utils_importer)
    from utils.types import ComponentRole

    rd.neighboursIP = ["192.168.1.2"]
    monkeypatch.setattr("time.sleep", lambda *a, **k: None)

    def _probe_set_event(self, addr, targetRole):
        self.actorDiscovered.set()

    monkeypatch.setattr(type(rd), "probe", _probe_set_event)

    rd.discoverComponent(role=ComponentRole.ACTOR, block=False, showLog=True)
    rd.basicComponent.debugLogger.debug.assert_called_once()
    rd.basicComponent.debugLogger.info.assert_called_once()


def test_discover_component_block_waits(fake_env, utils_importer, monkeypatch):
    rd = _discovery(utils_importer)
    from utils.types import ComponentRole

    rd.neighboursIP = ["192.168.1.2"]
    rd.basicComponent.addr = ("192.168.1.1", 1000)
    monkeypatch.setattr("time.sleep", lambda *a, **k: None)

    def _probe_add(self, addr, targetRole):
        self.discovered.actors.add(addr)

    monkeypatch.setattr(type(rd), "probe", _probe_add)

    rd.discoverComponent(role=ComponentRole.ACTOR, block=True)
    assert ("192.168.1.1", 1000) in rd.discovered.actors


def test_discover_component_block_waits_until_found(
    fake_env, utils_importer, monkeypatch
):
    rd = _discovery(utils_importer)
    from utils.resourceDiscovery import resourceDiscovery as rdm
    from utils.types import ComponentRole

    rd.neighboursIP = ["192.168.1.2"]
    rd.basicComponent.addr = ("192.168.1.1", 1000)

    def _probe_no_event(self, addr, targetRole):
        pass

    monkeypatch.setattr(type(rd), "probe", _probe_no_event)

    sleep_calls = {"n": 0}

    def _fake_sleep(*a, **k):
        sleep_calls["n"] += 1
        # second sleep is the one inside the blocking wait loop (sleep(1));
        # the first is the in-loop per-neighbour sleep. Populate discovered
        # so the wait loop can observe a found component and break.
        if sleep_calls["n"] == 2:
            rd.discovered.actors.add(("192.168.1.2", 1000))

    monkeypatch.setattr(rdm, "sleep", _fake_sleep)

    rd.discoverComponent(role=ComponentRole.ACTOR, block=True)
    assert sleep_calls["n"] == 2
    assert ("192.168.1.2", 1000) in rd.discovered.actors


def test_discover_component_other_roles_and_none_neighbours(
    fake_env, utils_importer, monkeypatch
):
    rd = _discovery(utils_importer)
    from utils.types import ComponentRole

    monkeypatch.setattr("time.sleep", lambda *a, **k: None)
    monkeypatch.setattr(socket, "gethostbyname", lambda d: "192.168.1.5")

    rd.neighboursIP = None  # exercises the regenerate branch
    rd.discoverComponent(role=ComponentRole.MASTER, block=False)
    assert not rd.masterDiscovered.is_set()  # real probe never sets the event
    assert rd.neighboursIP is not None

    rd.neighboursIP = ["192.168.1.2"]
    rd.discoverComponent(role=ComponentRole.REMOTE_LOGGER, block=False)

    # unsupported role -> returns immediately
    rd.discoverComponent(role=ComponentRole.DEFAULT)


def test_discover_component_wrapper_methods(
    fake_env, utils_importer, monkeypatch
):
    rd = _discovery(utils_importer)
    from utils.types import ComponentRole

    monkeypatch.setattr(rd, "discoverComponent", MagicMock())
    rd.discoverRemoteLoggers()
    rd.discoverComponent.assert_called_with(
        role=ComponentRole.REMOTE_LOGGER, sleepTime=1
    )
    rd.discoverMasters()
    rd.discoverComponent.assert_called_with(
        role=ComponentRole.MASTER, sleepTime=1
    )
    rd.discoverActors()
    rd.discoverComponent.assert_called_with(
        role=ComponentRole.ACTOR, sleepTime=1
    )


def test_probe_sends_discovery_try(fake_env, utils_importer):
    rd = _discovery(utils_importer)
    from utils.types import (
        ComponentRole,
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )

    rd.probe(addr=("192.168.1.9", 5000), targetRole=ComponentRole.ACTOR)
    rd.basicComponent.sendMessage.assert_called_once()
    call = rd.basicComponent.sendMessage.call_args
    assert call.kwargs["messageType"] is MessageType.RESOURCE_DISCOVERY
    assert call.kwargs["messageSubType"] is MessageSubType.PROBE
    assert call.kwargs["messageSubSubType"] is MessageSubSubType.TRY
    assert call.kwargs["data"] == {"targetRole": "Actor"}
    assert call.kwargs["destination"].addr == ("192.168.1.9", 5000)
    assert call.kwargs["ignoreSocketError"] is True
    assert call.kwargs["showFailure"] is False


def test_handle_message_routes_probe_result(fake_env, utils_importer):
    rd = _discovery(utils_importer)
    from utils.types import (
        ComponentRole,
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )

    rd.handleProbeResult = MagicMock()

    result_msg = _message(
        MessageType.RESOURCE_DISCOVERY,
        MessageSubType.PROBE,
        MessageSubSubType.RESULT,
        {"role": ComponentRole.ACTOR.value},
        _source(utils_importer, addr=("192.168.1.9", 5000)),
    )
    rd.handleMessage(result_msg)
    rd.handleProbeResult.assert_called_once()

    rd.handleProbeResult.reset_mock()
    other_msg = _message(
        MessageType.LOG,
        MessageSubType.PROFILES,
        MessageSubSubType.NONE,
        {},
        _source(utils_importer, addr=("192.168.1.9", 5000)),
    )
    rd.handleMessage(other_msg)
    rd.handleProbeResult.assert_not_called()


def test_handle_probe_result_adds_and_dedupes(fake_env, utils_importer):
    rd = _discovery(utils_importer)
    from utils.types import ComponentRole

    msg_rl = _message(
        _msg_type(utils_importer),
        _msg_subtype(utils_importer),
        _msg_subsubtype(utils_importer),
        {"role": ComponentRole.REMOTE_LOGGER.value},
        _source(utils_importer, addr=("192.168.1.9", 5000)),
    )
    rd.handleProbeResult(msg_rl)
    assert ("192.168.1.9", 5000) in rd.discovered.remoteLoggers
    assert rd.remoteLoggerDiscovered.is_set()
    # duplicate -> early return, no state change
    rd.handleProbeResult(msg_rl)
    assert len(rd.discovered.remoteLoggers) == 1

    msg_m = _message(
        _msg_type(utils_importer),
        _msg_subtype(utils_importer),
        _msg_subsubtype(utils_importer),
        {"role": ComponentRole.MASTER.value},
        _source(utils_importer, addr=("192.168.1.10", 5001)),
    )
    rd.handleProbeResult(msg_m)
    assert ("192.168.1.10", 5001) in rd.discovered.masters
    assert rd.masterDiscovered.is_set()
    # duplicate -> early return, no state change
    rd.handleProbeResult(msg_m)
    assert len(rd.discovered.masters) == 1

    msg_a = _message(
        _msg_type(utils_importer),
        _msg_subtype(utils_importer),
        _msg_subsubtype(utils_importer),
        {"role": ComponentRole.ACTOR.value},
        _source(utils_importer, addr=("192.168.1.11", 5002)),
    )
    rd.handleProbeResult(msg_a)
    assert ("192.168.1.11", 5002) in rd.discovered.actors
    assert rd.actorDiscovered.is_set()
    # duplicate -> early return, no state change
    rd.handleProbeResult(msg_a)
    assert len(rd.discovered.actors) == 1


def _msg_type(utils_importer):
    from utils.types import MessageType

    return MessageType.RESOURCE_DISCOVERY


def _msg_subtype(utils_importer):
    from utils.types import MessageSubType

    return MessageSubType.PROBE


def _msg_subsubtype(utils_importer):
    from utils.types import MessageSubSubType

    return MessageSubSubType.RESULT


def test_discover_and_communicate(fake_env, utils_importer, monkeypatch):
    rd = _discovery(utils_importer)
    from utils.resourceDiscovery import resourceDiscovery as rdm
    from utils.types import ComponentRole

    monkeypatch.setattr(rd, "discoverComponent", MagicMock())

    rd.discovered.remoteLoggers.add(("192.168.1.9", 5000))
    rd.discoverAndCommunicate(
        targetRole=ComponentRole.REMOTE_LOGGER, isNotSetInArgs=True
    )
    rd.basicComponent.debugLogger.info.assert_called_once()
    # bound methods compare equal even though identity differs per access
    assert rd.basicComponent.handleMessage == rd.handleMessage
    assert rd.basicComponent.handleMessage.__self__ is rd
    assert rd.basicComponent.remoteLogger.addr == ("192.168.1.9", 5000)

    rd.discovered.masters.add(("192.168.1.10", 5001))
    rd.discoverAndCommunicate(targetRole=ComponentRole.MASTER)
    assert rd.basicComponent.master.addr == ("192.168.1.10", 5001)

    monkeypatch.setattr(rdm, "terminate", MagicMock())
    rd.discoverAndCommunicate(targetRole=ComponentRole.ACTOR)
    rdm.terminate.assert_called_once()
    rd.basicComponent.debugLogger.error.assert_called_once()


def test_clear_discovered(fake_env, utils_importer):
    rd = _discovery(utils_importer)
    rd.discovered.remoteLoggers.add(("a", 1))
    rd.discovered.masters.add(("b", 2))
    rd.discovered.actors.add(("c", 3))
    rd.clearDiscovered()
    assert rd.discovered.remoteLoggers == set()
    assert rd.discovered.masters == set()
    assert rd.discovered.actors == set()


# ---------------------------------------------------------------------------
# BasicComponent helpers (constructed via __new__; sockets/signals mocked)
# ---------------------------------------------------------------------------


def test_basic_component_init(monkeypatch, fake_env, utils_importer):
    from utils.component import communicator as comm_mod
    from utils.component.basic import BasicComponent
    from utils.component.platformInfo import PlatformInfo
    from utils.types import ComponentRole

    obj = _basic_component(utils_importer)
    obj.serveEvent = Event()
    obj.serveEvent.set()

    monkeypatch.setattr(
        comm_mod.Communicator, "__init__", lambda self, **kw: None
    )
    monkeypatch.setattr(signal_mod, "signal", lambda *a, **k: None)

    BasicComponent.__init__(
        obj,
        role=ComponentRole.ACTOR,
        addr=("192.168.1.5", 5000),
        portRange=(1000, 2000),
        logLevel=20,
        masterAddr=("192.168.1.1", 3000),
        remoteLoggerAddr=("192.168.1.2", 4000),
    )
    assert obj.exitTries == 0
    assert obj.maxExitTries == 3
    assert isinstance(obj.platform, PlatformInfo)
    assert obj.name == "Actor-cid_192.168.1.5-5000"


def test_basic_signal_handler(fake_env, utils_importer, monkeypatch):
    from utils.component import basic as basic_mod
    from utils.component.basic import BasicComponent
    from utils.types import (
        Component,
        ComponentRole,
        MessageSubType,
        MessageType,
    )

    monkeypatch.setattr(basic_mod, "terminate", MagicMock())
    obj = BasicComponent.__new__(BasicComponent)
    obj.exitTries = 0
    obj.maxExitTries = 3
    obj.role = ComponentRole.ACTOR
    obj.debugLogger = MagicMock()
    obj.master = Component(role=ComponentRole.MASTER, addr=("x", 1))
    obj.sendMessage = MagicMock()

    obj.signalHandler(None, None)
    assert obj.exitTries == 1
    basic_mod.terminate.assert_not_called()
    call = obj.sendMessage.call_args
    assert call.kwargs["messageType"] is MessageType.TERMINATION
    assert call.kwargs["messageSubType"] is MessageSubType.EXIT
    assert call.kwargs["data"] == {"reason": "Manually interrupted."}
    assert call.kwargs["destination"] is obj.master

    # exitTries exhausted -> terminate
    obj.exitTries = 3
    obj.signalHandler(None, None)
    basic_mod.terminate.assert_called_once()

    # MASTER role -> terminate without message
    obj.exitTries = 1
    obj.role = ComponentRole.MASTER
    obj.sendMessage.reset_mock()
    obj.signalHandler(None, None)
    assert basic_mod.terminate.call_count == 2
    obj.sendMessage.assert_not_called()


def test_basic_handle_signal_registers_handlers(
    fake_env, utils_importer, monkeypatch
):
    from utils.component.basic import BasicComponent

    obj = BasicComponent.__new__(BasicComponent)
    captured = {}
    monkeypatch.setattr(
        signal_mod,
        "signal",
        lambda sig, handler: captured.update({sig: handler}),
    )
    obj.handleSignal()
    assert signal_mod.SIGINT in captured
    assert signal_mod.SIGTERM in captured


def test_basic_handle_stop(fake_env, utils_importer, monkeypatch):
    from utils.component import basic as basic_mod
    from utils.component.basic import BasicComponent

    monkeypatch.setattr(basic_mod, "terminate", MagicMock())
    obj = BasicComponent.__new__(BasicComponent)
    obj.debugLogger = MagicMock()
    msg = SimpleNamespace(
        source=SimpleNamespace(nameLogPrinting="nm"),
        data={"reason": "maintenance"},
    )
    obj.handleStop(msg)
    obj.debugLogger.warning.assert_called_once()
    obj.debugLogger.info.assert_called_once()
    basic_mod.terminate.assert_called_once()


def test_basic_upload_median_received_packet_size(fake_env, utils_importer):
    from utils.component.basic import BasicComponent
    from utils.types import (
        Component,
        ComponentRole,
        MessageSubType,
        MessageType,
    )

    obj = BasicComponent.__new__(BasicComponent)
    obj.receivedPacketSize = MagicMock()
    obj.remoteLogger = Component(
        role=ComponentRole.REMOTE_LOGGER, addr=("x", 1)
    )
    obj.sendMessage = MagicMock()

    obj.receivedPacketSize.calculateAll.return_value = {"h": 1.0}
    obj.uploadMedianReceivedPacketSize()
    call = obj.sendMessage.call_args
    assert call.kwargs["messageType"] is MessageType.LOG
    assert (
        call.kwargs["messageSubType"]
        is MessageSubType.MEDIAN_RECEIVED_PACKET_SIZE
    )
    assert call.kwargs["data"] == {"sizes": {"h": 1.0}}
    assert call.kwargs["destination"] is obj.remoteLogger

    # empty result -> no send
    obj.sendMessage.reset_mock()
    obj.receivedPacketSize.calculateAll.return_value = {}
    obj.uploadMedianReceivedPacketSize()
    obj.sendMessage.assert_not_called()


def test_basic_upload_delays(fake_env, utils_importer):
    from utils.component.basic import BasicComponent
    from utils.types import (
        Component,
        ComponentRole,
        MessageSubType,
        MessageType,
    )

    obj = BasicComponent.__new__(BasicComponent)
    obj.delays = MagicMock()
    obj.remoteLogger = Component(
        role=ComponentRole.REMOTE_LOGGER, addr=("x", 1)
    )
    obj.sendMessage = MagicMock()

    obj.delays.calculateAll.return_value = {"h": 2.0}
    obj.uploadDelays()
    call = obj.sendMessage.call_args
    assert call.kwargs["messageType"] is MessageType.LOG
    assert call.kwargs["messageSubType"] is MessageSubType.DELAYS
    assert call.kwargs["data"] == {"delays": {"h": 2.0}}

    obj.sendMessage.reset_mock()
    obj.delays.calculateAll.return_value = {}
    obj.uploadDelays()
    obj.sendMessage.assert_not_called()

"""Coverage tests for the master entry point, the logger manager orchestration
layer, and the standalone writeDatabase tool.

master.py is the master container's entry point. Its component classes are
mocked so we can exercise argument parsing, the full Master construction
sequence (including the container-overlay and invalid-scheduler branches), the
run() scaled/scale-out paths and the periodic helper methods without binding
sockets or spawning threads.

logger/manager.py orchestrates periodic saveAll/retrieveAll and the
merge/convert helpers against the database backend; it is exercised against a
real MemoryDatabase (the only external boundary, a DB connection, is only
mocked in the MariaDB-constructor test).

writeDatabase.py is a standalone MySQL seeding script guarded by
``if __name__ == '__main__'``; it is executed with a stubbed connection.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
MASTER_SOURCES = ROOT / "containers" / "master" / "sources"


# ---------------------------------------------------------------------------
# master.py: entry point
# ---------------------------------------------------------------------------


@pytest.fixture
def master_sources_dir() -> Path:
    return MASTER_SOURCES


@pytest.fixture
def master_mod(master_utils, master_sources_dir, monkeypatch):
    """Import master.py fresh (top-level sources module) and return it."""
    sys.path.insert(0, str(master_sources_dir))
    sys.modules.pop("master", None)
    try:
        import master

        return master
    finally:
        sys.path.remove(str(master_sources_dir))


@pytest.fixture
def deps(master_mod, monkeypatch):
    """Replace master's imported component classes with mocks."""
    names = [
        "BasicComponent",
        "LoggerManager",
        "ContainerManager",
        "ApplicationManager",
        "MasterProfiler",
        "DiscoveredMasters",
        "initSchedulerByName",
        "Registry",
        "MasterResourcesDiscovery",
        "MasterMessageHandler",
        "PeriodicTaskRunner",
        "NetworkController",
        "terminate",
    ]
    result = {}
    for name in names:
        m = MagicMock()
        setattr(master_mod, name, m)
        result[name] = m
    monkeypatch.setattr(master_mod, "sleep", MagicMock())
    return result


def _build_master(
    master_mod,
    deps,
    *,
    scheduler_name="OHNSGA",
    container_mode=False,
    overlay=False,
):
    bc = deps["BasicComponent"].return_value
    bc.remoteLogger.addr = ("127.0.0.1", 6000)
    cm = deps["ContainerManager"].return_value
    cm.isContainerMode = container_mode
    cm.enableOverlay = overlay
    addr = ("127.0.0.1", 5000)
    master = master_mod.Master(
        containerName="master",
        addr=addr,
        masterAddr=addr,
        remoteLoggerAddr=("127.0.0.1", 6000),
        schedulerName=scheduler_name,
        createdByIP="",
        createdByPort=0,
        minActors=1,
        netGateway="192.168.0.1",
        subnetMask="255.255.255.0",
        databaseType="MariaDB",
        logLevel=10,
        parsedArgs=MagicMock(profileDataRatePeriod=300),
        waitTimeout=5,
        enableTLS=False,
        certFile="",
        keyFile="",
        domainName="fogbus2",
        enableOverlay=overlay,
    )
    return master, deps


def test_parse_arg_defaults(master_mod, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["master"])
    args = master_mod.parseArg()
    assert args.advertiseIP is None
    assert args.bindPort == 0
    assert args.remoteLoggerIP == ""
    assert args.remoteLoggerPort == 0
    # None, not "OHNSGA": the sentinel lets an explicit
    # --schedulerName OHNSGA be distinguished from an omitted CLI flag.
    assert args.schedulerName is None
    assert args.createdByIP == ""
    assert args.createdByPort == 0
    assert args.minimumActors == 1
    assert args.estimationThreadNum == 4
    assert args.databaseType == "MariaDB"
    assert args.verbose == 10
    assert args.profileDataRatePeriod == 5 * 60
    assert args.taskExecutorCoolPeriod == 0
    assert args.containerName == ""
    assert args.enableTLS is False
    assert args.certFile == ""
    assert args.keyFile == ""
    assert args.domainName == "fogbus2"
    assert args.enableOverlay is False


def test_parse_arg_all_options(master_mod, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "master",
            "--advertiseIP",
            "10.0.0.5",
            "--bindPort",
            "6000",
            "--remoteLoggerIP",
            "10.0.0.6",
            "--remoteLoggerPort",
            "6001",
            "--schedulerName",
            "NSGA2",
            "--createdByIP",
            "10.0.0.1",
            "--createdByPort",
            "5000",
            "--minimumActors",
            "3",
            "--estimationThreadNum",
            "8",
            "--databaseType",
            "Memory",
            "--verbose",
            "30",
            "--profileDataRatePeriod",
            "60",
            "--taskExecutorCoolPeriod",
            "5",
            "--containerName",
            "master-1",
            "--enableTLS",
            "False",
            "--certFile",
            "/c/server.crt",
            "--keyFile",
            "/c/server.key",
            "--domainName",
            "example.com",
            "--enableOverlay",
            "False",
        ],
    )
    args = master_mod.parseArg()
    assert args.advertiseIP == "10.0.0.5"
    assert args.bindPort == 6000
    assert args.remoteLoggerIP == "10.0.0.6"
    assert args.remoteLoggerPort == 6001
    assert args.schedulerName == "NSGA2"
    assert args.createdByIP == "10.0.0.1"
    assert args.createdByPort == 5000
    assert args.minimumActors == 3
    assert args.estimationThreadNum == 8
    assert args.databaseType == "Memory"
    assert args.verbose == 30
    assert args.profileDataRatePeriod == 60
    assert args.taskExecutorCoolPeriod == 5
    assert args.containerName == "master-1"
    assert args.certFile == "/c/server.crt"
    assert args.keyFile == "/c/server.key"
    assert args.domainName == "example.com"


def test_parse_arg_unknown_option_exits(master_mod, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["master", "--bogusOption"])
    with pytest.raises(SystemExit):
        master_mod.parseArg()


def test_parse_arg_invalid_int_exits(master_mod, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["master", "--bindPort", "not-an-int"])
    with pytest.raises(SystemExit):
        master_mod.parseArg()


def test_master_construction_wires_components(master_mod, deps):
    master, deps = _build_master(master_mod, deps)
    addr = ("127.0.0.1", 5000)
    deps["BasicComponent"].assert_called_once_with(
        role=master_mod.ComponentRole.MASTER,
        addr=addr,
        masterAddr=addr,
        remoteLoggerAddr=("127.0.0.1", 6000),
        logLevel=10,
        ignoreSocketError=True,
        portRange=master_mod.ConfigMaster.portRange,
        enableTLS=False,
        certFile="",
        keyFile="",
        domainName="fogbus2",
    )
    deps["ContainerManager"].assert_called_once()
    deps["ApplicationManager"].assert_called_once_with(databaseType="MariaDB")
    deps["MasterProfiler"].assert_called_once_with(
        basicComponent=deps["BasicComponent"].return_value,
        loggerManager=deps["LoggerManager"].return_value,
        minActors=1,
    )
    deps["initSchedulerByName"].assert_called_once()
    assert (
        deps["initSchedulerByName"].call_args.kwargs["schedulerName"]
        == "OHNSGA"
    )
    deps["Registry"].assert_called_once()
    deps["MasterResourcesDiscovery"].assert_called_once()
    deps["MasterMessageHandler"].assert_called_once()
    deps["PeriodicTaskRunner"].assert_called_once()
    # not in container mode -> no docker overlay controller
    assert master.networkController is None
    assert deps["NetworkController"].call_count == 0
    assert master.registry is deps["Registry"].return_value
    assert master.scheduler is deps["initSchedulerByName"].return_value
    assert master.messageHandler is deps["MasterMessageHandler"].return_value
    assert master.periodicTaskRunner is deps["PeriodicTaskRunner"].return_value


def test_master_construction_overlay_network_controller(master_mod, deps):
    master, deps = _build_master(
        master_mod, deps, container_mode=True, overlay=True
    )
    cm = deps["ContainerManager"].return_value
    deps["NetworkController"].assert_called_once_with(cm.dockerClient)
    assert master.networkController is deps["NetworkController"].return_value


def test_master_construction_container_mode_without_overlay(master_mod, deps):
    master, _ = _build_master(
        master_mod, deps, container_mode=True, overlay=False
    )
    assert master.networkController is None


def test_master_invalid_scheduler_terminates(master_mod, deps):
    deps["initSchedulerByName"].return_value = None
    _build_master(master_mod, deps)
    deps["BasicComponent"].return_value.debugLogger.error.assert_called_once()
    deps["terminate"].assert_called_once()


def test_master_scheduler_name_env_is_the_fallback(
    master_mod, deps, monkeypatch
):
    """No --schedulerName at all (the None sentinel): the env names the arm."""
    monkeypatch.setattr(master_mod.ConfigMaster, "schedulerName", "CUSTOM")
    _build_master(master_mod, deps, scheduler_name=None)
    assert (
        deps["initSchedulerByName"].call_args.kwargs["schedulerName"]
        == "CUSTOM"
    )


def test_master_scheduler_name_default_when_neither_is_set(
    master_mod, deps, monkeypatch
):
    monkeypatch.setattr(master_mod.ConfigMaster, "schedulerName", "")
    _build_master(master_mod, deps, scheduler_name=None)
    assert (
        deps["initSchedulerByName"].call_args.kwargs["schedulerName"]
        == "OHNSGA"
    )


def test_master_scheduler_name_explicit_ohnsga_beats_env(
    master_mod, deps, monkeypatch
):
    """An explicit --schedulerName OHNSGA overrides MASTER_SCHEDULER_NAME.

    Precedence is decided on CLI flag presence rather than comparing against the
    default string, so an explicit flag always wins over the environment.
    """
    monkeypatch.setattr(master_mod.ConfigMaster, "schedulerName", "Random")
    master, _ = _build_master(master_mod, deps, scheduler_name="OHNSGA")
    assert (
        deps["initSchedulerByName"].call_args.kwargs["schedulerName"]
        == "OHNSGA"
    )
    logged = [
        call.args[0] % call.args[1:]
        for call in master_mod.BasicComponent.return_value
        .debugLogger.info.call_args_list
        if call.args and isinstance(call.args[0], str)
        and call.args[0].startswith("Effective scheduler")
    ]
    assert logged, "startup must record the effective scheduler"
    assert "Effective scheduler: OHNSGA" in logged[-1]


def test_master_scheduler_name_explicit_wins(master_mod, deps, monkeypatch):
    monkeypatch.setattr(master_mod.ConfigMaster, "schedulerName", "Random")
    _build_master(master_mod, deps, scheduler_name="NSGA3")
    assert (
        deps["initSchedulerByName"].call_args.kwargs["schedulerName"] == "NSGA3"
    )


def test_resolve_scheduler_name_three_cases(master_mod):
    """The resolved name and its provenance for all three sources."""
    resolve = master_mod.resolveSchedulerName
    assert resolve(None, None) == ("OHNSGA", "default")
    assert resolve(None, "Random") == ("Random", "env")
    assert resolve("OHNSGA", "Random") == ("OHNSGA", "cli")
    assert resolve("NSGA2", None) == ("NSGA2", "cli")
    assert resolve("", "Random") == ("Random", "env")
    assert resolve("  ", "  ") == ("OHNSGA", "default")


def test_discover_if_unset_calls_discovery(master_mod, deps):
    master, deps = _build_master(master_mod, deps)
    deps["BasicComponent"].return_value.remoteLogger.addr = ("", 0)
    master.discoverIfUnset()
    deps[
        "MasterResourcesDiscovery"
    ].return_value.discoverAndCommunicate.assert_called_once_with(
        targetRole=master_mod.ComponentRole.REMOTE_LOGGER
    )


def test_discover_if_unset_skips_when_configured(master_mod, deps):
    master, deps = _build_master(master_mod, deps)
    # addr is already configured in _build_master -> no discovery
    deps[
        "MasterResourcesDiscovery"
    ].return_value.discoverAndCommunicate.assert_not_called()
    master.discoverIfUnset()
    deps[
        "MasterResourcesDiscovery"
    ].return_value.discoverAndCommunicate.assert_not_called()


def test_run_scaled_branch(master_mod, deps):
    master, deps = _build_master(master_mod, deps)
    mrd = deps["MasterResourcesDiscovery"].return_value
    mrd.isScaled = True
    created_by = MagicMock()
    mrd.createdBy = created_by
    master.run()
    mrd.requestLoggerFrom.assert_called_once_with(created_by)
    bc = deps["BasicComponent"].return_value
    bc.sendMessage.assert_called_once_with(
        messageType=master_mod.MessageType.RESOURCE_DISCOVERY,
        messageSubType=master_mod.MessageSubType.PROBE,
        messageSubSubType=master_mod.MessageSubSubType.RESULT,
        data={"role": master_mod.ComponentRole.MASTER.value},
        destination=created_by,
    )
    deps[
        "MasterProfiler"
    ].return_value.dataRateTestEvent.set.assert_called_once()


def test_run_wait_for_actors_branch(master_mod, deps):
    master, deps = _build_master(master_mod, deps)
    mrd = deps["MasterResourcesDiscovery"].return_value
    mrd.isScaled = False
    actors = []
    deps["Registry"].return_value.registeredManager.actors = actors
    profiler = deps["MasterProfiler"].return_value
    profiler.minHosts = 1
    # sleep appends an actor so the blocking wait loop terminates
    master_mod.sleep.side_effect = lambda *a, **k: actors.append("a1")
    master.run()
    assert actors == ["a1"]
    profiler.gotEnoughActors.set.assert_called_once()
    bc = deps["BasicComponent"].return_value
    assert bc.debugLogger.debug.call_count == 2
    # The startup scheduler disclosure is the other info line.
    bc.debugLogger.info.assert_any_call("Serving...")


def test_prepare_period_tasks(master_mod, deps):
    master, _ = _build_master(master_mod, deps)
    tasks = master.preparePeriodTasks()
    assert len(tasks) == 9
    assert tasks[0] == (master.uploadDataRate, 30)
    assert tasks[1][0] is (
        deps["MasterProfiler"].return_value.periodicallyProfileDataRate
    )
    assert tasks[1][1] == 300
    assert tasks[3][0] == master.updateResources
    assert tasks[4][0] is (
        deps["MasterProfiler"].return_value.loggerManager.saveAll
    )
    assert tasks[5][0] is (
        deps["MasterProfiler"].return_value.loggerManager.retrieveAll
    )
    assert tasks[6][0] == master.uploadProfiles
    assert tasks[7][0] == master.requestProfiler
    assert tasks[8][0] is (
        deps["MasterResourcesDiscovery"].return_value.advertiseMeToActors
    )
    assert tasks[8][1] == 12 * 3600


def test_upload_data_rate(master_mod, deps):
    master, deps = _build_master(master_mod, deps)
    profiler = deps["MasterProfiler"].return_value
    profiler.loggerManager.systemPerformance.dataRate = 12.5
    deps["Registry"].return_value.registeredManager.actors = ["a1"]
    master.uploadDataRate()
    bc = deps["BasicComponent"].return_value
    bc.sendMessage.assert_called_once_with(
        messageType=master_mod.MessageType.LOG,
        messageSubType=master_mod.MessageSubType.DATA_RATE_TEST,
        messageSubSubType=master_mod.MessageSubSubType.RESULT,
        data={"dataRate": 12.5},
        destination=bc.remoteLogger,
    )
    assert profiler.registeredActors == ["a1"]


def test_upload_latency(master_mod, deps):
    master, deps = _build_master(master_mod, deps)
    profiler = deps["MasterProfiler"].return_value
    profiler.loggerManager.systemPerformance.latency = 2.5
    master.uploadLatency()
    bc = deps["BasicComponent"].return_value
    bc.sendMessage.assert_called_once_with(
        messageType=master_mod.MessageType.LOG,
        messageSubType=master_mod.MessageSubType.LATENCY,
        messageSubSubType=master_mod.MessageSubSubType.RESULT,
        data={"latency": 2.5},
        destination=bc.remoteLogger,
    )


def test_upload_profiles(master_mod, deps):
    master, deps = _build_master(master_mod, deps)
    profiler = deps["MasterProfiler"].return_value
    profiler.loggerManager.toDict.return_value = {"profiles": 1}
    master.uploadProfiles()
    deps["BasicComponent"].return_value.sendMessage.assert_called_once_with(
        messageType=master_mod.MessageType.LOG,
        messageSubType=master_mod.MessageSubType.PROFILES,
        data={"profiles": {"profiles": 1}},
        destination=deps["BasicComponent"].return_value.remoteLogger,
    )


def test_update_resources(master_mod, deps):
    master, deps = _build_master(master_mod, deps)
    master.updateResources()
    deps["MasterProfiler"].return_value.me.profileResources.assert_called_once()


def test_request_profiler(master_mod, deps):
    master, deps = _build_master(master_mod, deps)
    master.requestProfiler()
    deps["BasicComponent"].return_value.sendMessage.assert_called_once_with(
        messageType=master_mod.MessageType.LOG,
        messageSubType=master_mod.MessageSubType.REQUEST_PROFILES,
        data={},
        destination=deps["BasicComponent"].return_value.remoteLogger,
    )


def test_master_main_block(master_utils, monkeypatch):
    """Run master.py's ``__main__`` block end-to-end with mocked components."""
    import utils
    import utils.master as um
    from utils.master.networkController import networks as net_mod

    basic = MagicMock()
    basic.remoteLogger.addr = ("127.0.0.1", 6000)
    container_mgr = MagicMock()
    container_mgr.isContainerMode = False
    container_mgr.enableOverlay = False
    scheduler = MagicMock()

    monkeypatch.setattr(utils, "BasicComponent", basic)
    monkeypatch.setattr(utils, "ContainerManager", container_mgr)
    monkeypatch.setattr(utils, "DiscoveredMasters", MagicMock())
    monkeypatch.setattr(utils, "PeriodicTaskRunner", MagicMock())
    monkeypatch.setattr(utils, "terminate", MagicMock())
    monkeypatch.setattr(um, "ApplicationManager", MagicMock())
    monkeypatch.setattr(um, "initSchedulerByName", lambda **kw: scheduler)
    monkeypatch.setattr(um, "LoggerManager", MagicMock())
    monkeypatch.setattr(um, "MasterMessageHandler", MagicMock())
    monkeypatch.setattr(um, "MasterProfiler", MagicMock())
    monkeypatch.setattr(um, "MasterResourcesDiscovery", MagicMock())
    monkeypatch.setattr(um, "Registry", MagicMock())
    monkeypatch.setattr(net_mod, "NetworkController", MagicMock())

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "master",
            "--advertiseIP",
            "10.0.0.5",
            "--bindPort",
            "6000",
            "--schedulerName",
            "OHNSGA",
            "--minimumActors",
            "2",
        ],
    )

    src = (MASTER_SOURCES / "master.py").read_text()
    ns = {"__name__": "__main__", "__file__": str(MASTER_SOURCES / "master.py")}
    exec(compile(src, str(MASTER_SOURCES / "master.py"), "exec"), ns)

    basic.assert_called_once()
    container_mgr.assert_called_once()
    um.ApplicationManager.assert_called_once()
    um.Registry.assert_called_once()
    utils.PeriodicTaskRunner.assert_called_once()
    # run() took the scaled-branch path (resourcesDiscovery mock is truthy)
    basic.return_value.debugLogger.info.assert_any_call("Serving...")


# ---------------------------------------------------------------------------
# logger/manager.py: orchestration layer on top of the database backend
# ---------------------------------------------------------------------------


@pytest.fixture
def logger_manager(master_utils):
    from utils.master.logger.manager import LoggerManager

    return LoggerManager(basicComponent=MagicMock(), databaseType="Memory")


def test_constructor_memory(logger_manager):
    from utils.master.logger.database.memoryDB import MemoryDatabase

    assert isinstance(logger_manager.database, MemoryDatabase)


def test_constructor_mysql(monkeypatch, master_utils):
    from utils.master.logger.database.base import connector
    from utils.master.logger.database.mysqlDB import MySQLDatabase
    from utils.master.logger.manager import LoggerManager

    fake_conn = MagicMock()
    connect_mock = MagicMock(return_value=fake_conn)
    monkeypatch.setattr(connector, "connect", connect_mock)
    lm = LoggerManager(basicComponent=MagicMock(), databaseType="MariaDB")
    assert isinstance(lm.database, MySQLDatabase)
    # three connection pools of three connections each are built
    assert connect_mock.call_count == 3 * 3


def test_constructor_unsupported_database_raises(master_utils):
    from utils.master.logger.manager import LoggerManager

    with pytest.raises(ValueError):
        LoggerManager(basicComponent=MagicMock(), databaseType="Oracle")


def test_save_all_persists_all_metrics(logger_manager):
    from utils.component.platformInfo import PlatformInfo
    from utils.types import CPU, ActorResources, Memory, ProcessingTime

    lm = logger_manager
    lm.images = {"h1": {"img1"}}
    lm.runningContainers = {"h1": {"c1"}}
    lm.resources = {
        "h1": ActorResources(
            cpu=CPU(cores=2, frequency=2400.0),
            memory=Memory(maximum=4096, utilization=0.5),
            platform=PlatformInfo(machine="x86_64"),
        )
    }
    lm.systemPerformance.dataRate["s"] = {"d": 1.5}
    lm.systemPerformance.delay["s"] = {"d": 2.0}
    lm.systemPerformance.latency["s"] = {"d": 3.0}
    lm.systemPerformance.packetSize["s"] = {"d": 100}
    lm.systemPerformance.processingTime["h1"] = ProcessingTime(
        taskExecutorName="h1", processingTime=10
    )
    lm.systemPerformance.responseTime["h1"] = 42.0

    lm.saveAll()

    db = lm.database
    assert db.readImages("h1") == {"img1"}
    assert db.readRunningContainers("h1") == {"c1"}
    assert db.readAllResources()["h1"].cpu.cores == 2
    assert db.readAllResources()["h1"].memory.maximum == 4096
    assert db.readAllResources()["h1"].platform.machine == "x86_64"
    assert db.readAllDataRate() == {"s": {"d": 1.5}}
    assert db.readAllDelay() == {"s": {"d": 2.0}}
    assert db.readAllLatency() == {"s": {"d": 3.0}}
    assert db.readAllPacketSize() == {"s": {"d": 100}}
    assert db.readAllProcessingTime()["h1"].processingTime == 10
    assert db.readAllResponseTime() == {"h1": 42.0}


def test_retrieve_all_merges_from_db(logger_manager):
    from utils.component.platformInfo import PlatformInfo
    from utils.types import CPU, Memory, ProcessingTime

    lm = logger_manager
    db = lm.database
    db.writeImages("h1", {"img1"})
    db.writeRunningContainers("h1", {"c1"})
    db.writeCPU("h1", CPU(cores=4))
    db.writeMemory("h1", Memory(maximum=8192))
    db.writePlatform("h1", PlatformInfo(machine="aarch64"))
    db.writeDataRate("s", "d", 1.5)
    db.writeDelay("s", "d", 2.0)
    db.writeLatency("s", "d", 3.0)
    db.writePacketSize("s", "d", 100)
    db.writeProcessingTime(
        "h1", ProcessingTime(taskExecutorName="h1", processingTime=10)
    )
    db.writeResponseTime("h1", 42.0)

    lm.retrieveAll()

    assert lm.images == {"h1": {"img1"}}
    assert lm.runningContainers == {"h1": {"c1"}}
    assert lm.resources["h1"].cpu.cores == 4
    assert lm.resources["h1"].memory.maximum == 8192
    assert lm.resources["h1"].platform.machine == "aarch64"
    assert lm.systemPerformance.dataRate == {"s": {"d": 1.5}}
    assert lm.systemPerformance.delay == {"s": {"d": 2.0}}
    assert lm.systemPerformance.latency == {"s": {"d": 3.0}}
    assert lm.systemPerformance.packetSize == {"s": {"d": 100}}
    assert lm.systemPerformance.processingTime["h1"].processingTime == 10
    assert lm.systemPerformance.responseTime == {"h1": 42.0}


def test_merge_source_destination_existing_and_new_sources(logger_manager):
    lm = logger_manager
    lm.systemPerformance.dataRate["s"] = {"d": 1.0}
    lm.mergeDataRate({"s": {"d2": 2.0}, "s2": {"d": 3.0}})
    assert lm.systemPerformance.dataRate == {
        "s": {"d": 1.0, "d2": 2.0},
        "s2": {"d": 3.0},
    }


def test_merge_processing_and_response_time(logger_manager):
    from utils.types import ProcessingTime

    lm = logger_manager
    lm.mergeProcessingTime(
        {"h2": ProcessingTime(taskExecutorName="h2", processingTime=5)}
    )
    lm.mergeResponseTime({"h2": 12.5})
    assert lm.systemPerformance.processingTime["h2"].processingTime == 5
    assert lm.systemPerformance.responseTime == {"h2": 12.5}


def test_to_dict_serializes_all_sections(logger_manager):
    from utils.component.platformInfo import PlatformInfo
    from utils.types import CPU, ActorResources, Memory, ProcessingTime

    lm = logger_manager
    lm.images = {"h1": {"img1", "img2"}}
    lm.runningContainers = {"h1": {"c1"}}
    lm.resources = {
        "h1": ActorResources(
            cpu=CPU(cores=2),
            memory=Memory(maximum=4096),
            platform=PlatformInfo(machine="x86_64"),
        )
    }
    lm.systemPerformance.responseTime["h1"] = 42.0
    lm.systemPerformance.processingTime["h1"] = ProcessingTime(
        taskExecutorName="h1", processingTime=10
    )

    d = lm.toDict()
    assert set(d["allImages"]["h1"]) == {"img1", "img2"}
    assert d["allRunningContainers"] == {"h1": ["c1"]}
    assert d["allResources"]["h1"]["cpu"]["cores"] == 2
    assert d["allResources"]["h1"]["platform"]["machine"] == "x86_64"
    assert d["allSystemPerformance"]["responseTime"] == {"h1": 42.0}
    assert (
        d["allSystemPerformance"]["processingTime"]["h1"]["processingTime"]
        == 10
    )


def test_merge_from_dict_roundtrips(logger_manager):
    from utils.component.platformInfo import PlatformInfo
    from utils.master.logger.allSystemPerformance import AllSystemPerformance
    from utils.types import CPU, ActorResources, Memory, ProcessingTime

    lm = logger_manager
    resources = ActorResources(
        cpu=CPU(cores=8),
        memory=Memory(maximum=16384),
        platform=PlatformInfo(machine="x86_64"),
    )
    system_performance = AllSystemPerformance(
        responseTime={"h1": 42.0},
        processingTime={
            "h1": ProcessingTime(taskExecutorName="h1", processingTime=10)
        },
    )
    lm.mergeFromDict(
        {
            "allImages": {"h1": ["img1", "img2"]},
            "allRunningContainers": {"h1": ["c1"]},
            "allResources": {"h1": resources.toDict()},
            "allSystemPerformance": system_performance.toDict(),
        }
    )

    assert lm.images == {"h1": {"img1", "img2"}}
    assert lm.runningContainers == {"h1": {"c1"}}
    assert lm.resources["h1"].cpu.cores == 8
    assert lm.resources["h1"].memory.maximum == 16384
    assert lm.systemPerformance.responseTime == {"h1": 42.0}
    assert lm.systemPerformance.processingTime["h1"].processingTime == 10


def test_save_source_destination_runs_runner_per_entry(logger_manager):
    """_saveSourceDestination feeds every (source, destination, data) triple
    to the DB runner through the LoopSourceDestination decorator."""
    lm = logger_manager
    runner = MagicMock()
    lm.systemPerformance.latency["a"] = {"b": 1.0, "c": 2.0}
    lm._saveSourceDestination(dictInDict={"x": {"y": 5.0}}, runner=runner)
    runner.assert_called_once_with("x", "y", 5.0)


# ---------------------------------------------------------------------------
# writeDatabase.py: standalone MySQL seeding tool
# ---------------------------------------------------------------------------


def _run_write_database(monkeypatch, conn, tasks):
    src = (MASTER_SOURCES / "writeDatabase.py").read_text()
    ns = {
        "__name__": "__main__",
        "__file__": str(MASTER_SOURCES / "writeDatabase.py"),
    }
    import builtins

    import mysql.connector as connector_mod

    monkeypatch.setattr(connector_mod, "connect", lambda **kw: conn)
    buf = io.StringIO(json.dumps(tasks))
    real_open = builtins.open

    def fake_open(path, mode="r", *args, **kwargs):
        if path == "dependencies.json":
            return buf
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    exec(compile(src, str(MASTER_SOURCES / "writeDatabase.py"), "exec"), ns)


def test_write_database_inserts_tasks_and_commits(monkeypatch):
    conn = MagicMock()
    cursor = MagicMock()
    conn.cursor.return_value = cursor
    tasks = {
        "tasks": {
            "t1": {"id": 1, "name": "NaiveFormula0"},
            "t2": {"id": 2, "name": "NaiveFormulaParallelized"},
        }
    }
    _run_write_database(monkeypatch, conn, tasks)

    conn.cursor.assert_called_once()
    expected_sql_1 = (
        "INSERT INTO tasks (id,name) "
        'VALUES(1,"NaiveFormula0") '
        'ON DUPLICATE KEY UPDATE name="NaiveFormula0"'
    )
    expected_sql_2 = (
        "INSERT INTO tasks (id,name) "
        'VALUES(2,"NaiveFormulaParallelized") '
        'ON DUPLICATE KEY UPDATE name="NaiveFormulaParallelized"'
    )
    cursor.execute.assert_any_call(expected_sql_1)
    cursor.execute.assert_any_call(expected_sql_2)
    assert cursor.execute.call_count == 2
    conn.commit.assert_called_once()


def test_entry_passes_the_cool_period_to_the_registry(master_mod, monkeypatch):
    """``--taskExecutorCoolPeriod`` must reach the Master constructor.

    The flag was parsed, documented and tested for years, the Master accepted a
    ``waitTimeout``, and the registry implemented cool-and-reuse, but the entry
    point never passed the parsed value: ``waitTimeout`` stayed 0, every
    executor was terminated when its request ended, and every request paid a
    fresh interpreter and registration for each of its tasks.
    """
    captured = {}

    class _Recorder:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run(self):
            captured["ran"] = True

    monkeypatch.setattr(master_mod, "Master", _Recorder)
    args = MagicMock()
    args.taskExecutorCoolPeriod = 7

    master = master_mod.buildMaster(args)

    assert isinstance(master, _Recorder)
    assert captured["waitTimeout"] == 7


def test_entry_keeps_reuse_off_by_default(master_mod, monkeypatch):
    captured = {}

    class _Recorder:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(master_mod, "Master", _Recorder)
    args = MagicMock()
    args.taskExecutorCoolPeriod = 0

    master_mod.buildMaster(args)

    assert captured["waitTimeout"] == 0

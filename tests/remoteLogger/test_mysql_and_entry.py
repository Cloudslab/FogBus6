"""RemoteLogger MySQLDatabase SQL builders + remoteLogger.py entry point.

MySQLDatabase is exercised through its DB-I/O seam: `threadSafeWrite` /
`threadSafeRead` are MagicMocks, so we assert the SQL strings and parameter
tuples the builders produce and the values the readers decode - never a live
database. `__init__` is covered with `connectionsPool` mocked.

remoteLogger.py is the container entry point. The class under test spawns
`BasicComponent` (whose constructor blocks on a server event) plus managers,
so those collaborators are mocked at the module level. `parseArg` runs against
patched ``sys.argv``, and the ``if __name__ == '__main__'`` block is executed
via ``runpy.run_path`` with the same collaborators mocked. There is no
accept/serve loop inside remoteLogger.py itself (the periodic-task loop lives
in the mocked PeriodicTaskRunner), so nothing is left intentionally looping.
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

SOURCES = (
    Path(__file__).resolve().parent.parent.parent
    / "containers"
    / "remoteLogger"
    / "sources"
)


def _db(utils_importer):
    """MySQLDatabase with __init__ skipped and the DB-I/O seam mocked."""
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.database.mysqlDB import MySQLDatabase

    db = MySQLDatabase.__new__(MySQLDatabase)
    db.threadSafeWrite = MagicMock()
    db.threadSafeRead = MagicMock()
    for attr in ("connImages", "connResources", "connSystemPerformance"):
        setattr(db, attr, MagicMock())
    return db


# ---------------------------------------------------------------------------
# MySQLDatabase: construction + SQL builders / readers
# ---------------------------------------------------------------------------


def test_init_creates_three_connection_pools(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.database.mysqlDB import MySQLDatabase

    db = MySQLDatabase.__new__(MySQLDatabase)
    pool = MagicMock()
    monkeypatch.setattr(MySQLDatabase, "connectionsPool", pool)
    db.__init__(
        user="u",
        password="p",
        host="h",
        port=3307,
        dbImages="img",
        dbResources="res",
        dbSystemPerformance="perf",
    )
    assert pool.call_count == 3
    db_names = [call.kwargs["dbName"] for call in pool.call_args_list]
    assert db_names == ["img", "res", "perf"]
    assert db.connImages is pool.return_value
    assert db.connResources is pool.return_value
    assert db.connSystemPerformance is pool.return_value


def test_read_system_performance_source_destination(fake_env, utils_importer):
    db = _db(utils_importer)
    db.threadSafeRead.return_value = [[3.5]]
    out = db.readSystemPerformanceSourceDestination("dataRate", "s1", "d1")
    assert out == 3.5
    sql = db.threadSafeRead.call_args[0][1]
    assert (
        sql == "SELECT dataRate FROM dataRate "
        'WHERE source="s1" AND destination="d1"'
    )
    assert db.threadSafeRead.call_args[0][0] is db.connSystemPerformance


def test_system_performance_wrappers(fake_env, utils_importer):
    db = _db(utils_importer)
    db.threadSafeRead.return_value = [[1.5]]
    db.writeDataRate("s", "d", 1.5)
    assert db.threadSafeWrite.called
    assert db.readDataRate("s", "d") == 1.5
    db.writeDelay("s", "d", 2.5)
    assert 'VALUES("s","d",2.5)' in db.threadSafeWrite.call_args[0][1]
    assert db.readDelay("s", "d") == 1.5
    db.writeLatency("s", "d", 3.5)
    assert "latency" in db.threadSafeWrite.call_args[0][1]
    assert db.readLatency("s", "d") == 1.5


def test_write_packet_size_swaps_source_destination(fake_env, utils_importer):
    db = _db(utils_importer)
    db.writePacketSize("src", "dst", 512)
    sql = db.threadSafeWrite.call_args[0][1]
    # quirk: writePacketSize forwards source=destination, destination=source
    assert 'VALUES("dst","src",512)' in sql
    assert "packetSize" in sql
    db.threadSafeRead.return_value = [[7]]
    assert db.readPacketSize("src", "dst") == 7


def test_read_system_performance_name_consistent(fake_env, utils_importer):
    db = _db(utils_importer)
    db.threadSafeRead.return_value = [["6.5"]]
    out = db.readSystemPerformanceNameConsistent("responseTime", "n1")
    assert out == "6.5"
    sql = db.threadSafeRead.call_args[0][1]
    assert (
        sql == 'SELECT responseTime FROM responseTime WHERE nameConsistent="n1"'
    )


def test_write_name_consistent_quotes_string_data(fake_env, utils_importer):
    db = _db(utils_importer)
    db.writeSystemPerformanceNameConsistent("processingTime", "n1", "abc")
    sql = db.threadSafeWrite.call_args[0][1]
    assert "INSERT INTO processingTime" in sql
    assert "VALUES(\"n1\",'abc')" in sql
    assert "UPDATE processingTime='abc'" in sql


def test_write_name_consistent_plain_numeric_data(fake_env, utils_importer):
    db = _db(utils_importer)
    db.writeSystemPerformanceNameConsistent("responseTime", "n1", 3.5)
    sql = db.threadSafeWrite.call_args[0][1]
    assert 'VALUES("n1",3.5)' in sql
    assert "UPDATE responseTime=3.5" in sql


def test_write_and_read_processing_time_roundtrip(fake_env, utils_importer):
    from utils.types import ProcessingTime

    db = _db(utils_importer)
    pt = ProcessingTime(taskExecutorName="te1", processingTime=5)
    db.writeProcessingTime("n1", pt)
    sql = db.threadSafeWrite.call_args[0][1]
    assert "processingTime" in sql and "taskExecutorName" in sql
    db.threadSafeRead.return_value = [[json.dumps(pt.toDict())]]
    out = db.readProcessingTime("n1")
    assert out.taskExecutorName == "te1"
    assert out.processingTime == 5


def test_write_and_read_response_time(fake_env, utils_importer):
    db = _db(utils_importer)
    db.writeResponseTime("n1", 4.5)
    assert "responseTime" in db.threadSafeWrite.call_args[0][1]
    db.threadSafeRead.return_value = [[4.5]]
    assert db.readResponseTime("n1") == 4.5


def test_write_and_read_resources(fake_env, utils_importer):
    db = _db(utils_importer)
    db.writeResources("h1", "cpuCores", 8)
    sql = db.threadSafeWrite.call_args[0][1]
    assert 'INSERT INTO hosts (hostID,"cpuCores") VALUES("h1",8)' in sql
    assert "UPDATE cpuCores=8" in sql
    db.threadSafeRead.return_value = [[0.7]]
    assert db.readResources("h1", "cpuUtilization") == 0.7


def test_write_and_read_cpu(fake_env, utils_importer):
    from utils.types import CPU

    db = _db(utils_importer)
    db.writeCPU(
        "h1",
        CPU(cores=4, frequency=2400.0, utilization=0.5, utilizationPeak=0.8),
    )
    sql = db.threadSafeWrite.call_args[0][1]
    assert "cpuCores" in sql and "cpuUtilizationPeak" in sql
    db.threadSafeRead.return_value = [[4, 2400.0, 0.5, 0.8]]
    cpu = db.readCPU("h1")
    assert cpu.cores == 4
    assert cpu.frequency == 2400.0
    assert cpu.utilization == 0.5
    assert cpu.utilizationPeak == 0.8


def test_write_and_read_memory(fake_env, utils_importer):
    from utils.types import Memory

    db = _db(utils_importer)
    db.writeMemory(
        "h1", Memory(maximum=1024, utilization=0.5, utilizationPeak=0.9)
    )
    sql = db.threadSafeWrite.call_args[0][1]
    assert "memoryMaximum" in sql and "memoryUtilizationPeak" in sql
    db.threadSafeRead.return_value = [1024, 0.5, 0.9]
    mem = db.readMemory("h1")
    assert mem.maximum == 1024
    assert mem.utilization == 0.5
    assert mem.utilizationPeak == 0.9


def test_write_and_read_platform(fake_env, utils_importer):
    from utils.component.platformInfo import PlatformInfo

    db = _db(utils_importer)
    pi = PlatformInfo(
        architecture=["x86_64"],
        machine="m",
        node="n",
        platform_="p",
        processor="proc",
        release="r",
        system="linux",
        version="v",
        uname=["u"],
        systemAlias=["a"],
    )
    db.writePlatform("h1", pi)
    assert "platform" in db.threadSafeWrite.call_args[0][1]
    db.threadSafeRead.return_value = [[json.dumps(pi.toDict())]]
    out = db.readPlatform("h1")
    assert out.machine == "m"
    assert out.node == "n"
    assert out.systemAlias == ["a"]


def test_write_and_read_host_id_images(fake_env, utils_importer):
    db = _db(utils_importer)
    db.writeHostIDImages("images", "h1", {"img1"})
    sql = db.threadSafeWrite.call_args[0][1]
    assert "INSERT INTO hosts (hostID,images)" in sql
    assert '["img1"]' in sql
    db.threadSafeRead.return_value = [['["img1","img2"]']]
    assert db.readHostIDImages("images", "h1") == '["img1","img2"]'


def test_write_and_read_images(fake_env, utils_importer):
    db = _db(utils_importer)
    db.writeImages("h1", {"a", "b"})
    assert "images" in db.threadSafeWrite.call_args[0][1]
    db.threadSafeRead.return_value = [['["a","b"]']]
    assert db.readImages("h1") == {"a", "b"}


def test_write_running_containers_ignores_non_set(fake_env, utils_importer):
    db = _db(utils_importer)
    db.writeRunningContainers("h1", ["not", "a", "set"])
    db.threadSafeWrite.assert_not_called()


def test_write_running_containers_ignores_empty_set(fake_env, utils_importer):
    db = _db(utils_importer)
    db.writeRunningContainers("h1", set())
    db.threadSafeWrite.assert_not_called()


def test_write_and_read_running_containers(fake_env, utils_importer):
    db = _db(utils_importer)
    db.writeRunningContainers("h1", {"rc1", "rc2"})
    assert "runningContainers" in db.threadSafeWrite.call_args[0][1]
    db.threadSafeRead.return_value = [['["rc1","rc2"]']]
    assert db.readRunningContainers("h1") == {"rc1", "rc2"}


def test_read_all_images(fake_env, utils_importer):
    db = _db(utils_importer)
    db.threadSafeRead.return_value = [["h1", '["a","b"]'], ["h2", '["c"]']]
    out = db.readAllImages()
    assert out == {"h1": {"a", "b"}, "h2": {"c"}}


def test_read_all_running_containers_skips_bad_json(fake_env, utils_importer):
    db = _db(utils_importer)
    # loads(None) raises TypeError, which the method swallows via continue
    db.threadSafeRead.return_value = [["h1", '["x"]'], ["h2", None]]
    out = db.readAllRunningContainers()
    assert out == {"h1": {"x"}}


def test_read_all_resources(fake_env, utils_importer):
    from utils.component.platformInfo import PlatformInfo

    db = _db(utils_importer)
    platform_dict = PlatformInfo(
        architecture=["a"],
        machine="m",
        node="n",
        platform_="p",
        processor="pr",
        release="r",
        system="linux",
        version="v",
        uname=["u"],
        systemAlias=["s"],
    ).toDict()
    row = ["h1", 4, 2400.0, 0.5, 0.8, 1024, 0.6, 0.9, json.dumps(platform_dict)]
    db.threadSafeRead.return_value = [row]
    out = db.readAllResources()
    assert set(out.keys()) == {"h1"}
    res = out["h1"]
    assert res.cpu.cores == 4
    assert res.cpu.utilizationPeak == 0.8
    assert res.memory.maximum == 1024
    assert res.memory.utilizationPeak == 0.9
    assert res.platform.machine == "m"


def test_read_all_system_performance_assembles_all_metrics(
    fake_env, utils_importer
):
    db = _db(utils_importer)
    db.readAllDataRate = MagicMock(return_value={"s": {"d": 1.0}})
    db.readAllDelay = MagicMock(return_value={"s": {"d": 2.0}})
    db.readAllLatency = MagicMock(return_value={"s": {"d": 3.0}})
    db.readAllPacketSize = MagicMock(return_value={"s": {"d": 4}})
    db.readAllProcessingTime = MagicMock(return_value={})
    db.readAllResponseTime = MagicMock(return_value={"n": 5.0})
    sp = db.readAllSystemPerformance()
    assert sp.dataRate == {"s": {"d": 1.0}}
    assert sp.delay == {"s": {"d": 2.0}}
    assert sp.latency == {"s": {"d": 3.0}}
    assert sp.packetSize == {"s": {"d": 4}}
    assert sp.responseTime == {"n": 5.0}


def test_read_all_data_rate(fake_env, utils_importer):
    db = _db(utils_importer)
    db.threadSafeRead.return_value = [["s", "d", 1.0], ["s", "d2", 2.0]]
    out = db.readAllDataRate()
    assert out == {"s": {"d": 1.0, "d2": 2.0}}


def test_read_all_delay_latency_packet_size(fake_env, utils_importer):
    db = _db(utils_importer)
    db.threadSafeRead.return_value = [["s", "d", 1.0]]
    assert db.readAllDelay() == {"s": {"d": 1.0}}
    assert db.readAllLatency() == {"s": {"d": 1.0}}
    assert db.readAllPacketSize() == {"s": {"d": 1.0}}


def test_read_all_processing_time(fake_env, utils_importer):
    from utils.types import ProcessingTime

    db = _db(utils_importer)
    pt = ProcessingTime(taskExecutorName="te1", processingTime=3)
    db.threadSafeRead.return_value = [["n1", json.dumps(pt.toDict())]]
    out = db.readAllProcessingTime()
    assert set(out.keys()) == {"n1"}
    assert out["n1"].taskExecutorName == "te1"
    assert out["n1"].processingTime == 3


def test_read_all_response_time(fake_env, utils_importer):
    db = _db(utils_importer)
    db.threadSafeRead.return_value = [["n1", 5.0], ["n2", 6.0]]
    assert db.readAllResponseTime() == {"n1": 5.0, "n2": 6.0}


# ---------------------------------------------------------------------------
# remoteLogger.py entry point
# ---------------------------------------------------------------------------


@pytest.fixture
def remote_logger_module(fake_env, utils_importer, monkeypatch):
    """Import the remoteLogger entry-point module fresh, with its utils copy."""
    utils_importer("remoteLogger")
    monkeypatch.syspath_prepend(str(SOURCES))
    sys.modules.pop("remoteLogger", None)
    import remoteLogger

    return remoteLogger


def test_parse_arg_defaults(fake_env, remote_logger_module, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["remoteLogger.py"])
    args = remote_logger_module.parseArg()
    assert args.bindIP is None
    assert args.bindPort == 0
    assert args.verbose == 10
    assert args.containerName == ""
    assert args.enableTLS is False
    assert args.certFile == ""
    assert args.keyFile == ""
    assert args.domainName == "fogbus2"
    assert args.databaseType == "MariaDB"


def test_parse_arg_full_options(fake_env, remote_logger_module, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "remoteLogger.py",
            "--bindIP",
            "10.0.0.5",
            "--bindPort",
            "9090",
            "--verbose",
            "20",
            "--containerName",
            "logger-1",
            "--enableTLS",
            "True",
            "--certFile",
            "c.pem",
            "--keyFile",
            "k.pem",
            "--domainName",
            "fogbus2.local",
            "--databaseType",
            "Memory",
        ],
    )
    args = remote_logger_module.parseArg()
    assert args.bindIP == "10.0.0.5"
    assert args.bindPort == 9090
    assert args.verbose == 20
    assert args.containerName == "logger-1"
    assert args.enableTLS is True
    assert args.certFile == "c.pem"
    assert args.keyFile == "k.pem"
    assert args.domainName == "fogbus2.local"
    assert args.databaseType == "Memory"


def test_init_builds_all_collaborators(
    fake_env, remote_logger_module, monkeypatch
):
    import utils

    bm, lm, rdm, mh, cm, prm = (MagicMock() for _ in range(6))
    monkeypatch.setattr(remote_logger_module, "BasicComponent", bm)
    monkeypatch.setattr(remote_logger_module, "LoggerManager", lm)
    monkeypatch.setattr(remote_logger_module, "ResourcesDiscovery", rdm)
    monkeypatch.setattr(remote_logger_module, "RemoteLoggerMessageHandler", mh)
    monkeypatch.setattr(remote_logger_module, "ContainerManager", cm)
    monkeypatch.setattr(remote_logger_module, "PeriodicTaskRunner", prm)

    rl = remote_logger_module.RemoteLogger(
        addr=("10.0.0.5", 9090),
        logLevel=20,
        containerName="logger-1",
        enableTLS=True,
        certFile="c.pem",
        keyFile="k.pem",
        domainName="fogbus2.local",
        databaseType="Memory",
    )

    bm.assert_called_once()
    bc_kwargs = bm.call_args.kwargs
    assert bc_kwargs["role"] is utils.ComponentRole.REMOTE_LOGGER
    assert bc_kwargs["addr"] == ("10.0.0.5", 9090)
    assert bc_kwargs["logLevel"] == 20
    assert bc_kwargs["masterAddr"] == ("0.0.0.0", 0)
    assert bc_kwargs["portRange"] == utils.ConfigRemoteLogger.portRange
    assert bc_kwargs["enableTLS"] is True
    assert bm.return_value.remoteLogger is bm.return_value.me

    lm.assert_called_once_with(
        basicComponent=bm.return_value, databaseType="Memory"
    )
    rdm.assert_called_once_with(basicComponent=bm.return_value)
    mh.assert_called_once_with(
        resourcesDiscovery=rdm.return_value,
        basicComponent=bm.return_value,
        loggerManager=lm.return_value,
    )
    cm.assert_called_once_with(
        basicComponent=bm.return_value, containerName="logger-1"
    )

    tasks = prm.call_args.kwargs["periodicTasks"]
    assert tasks == [
        (lm.return_value.saveAll, 10),
        (lm.return_value.retrieveAll, 10),
    ]
    assert rl.periodicTaskRunner is prm.return_value


def test_run_retrieves_all_and_renames_container(
    fake_env, remote_logger_module
):
    rl = remote_logger_module.RemoteLogger.__new__(
        remote_logger_module.RemoteLogger
    )
    rl.loggerManager = MagicMock()
    rl.containerManager = MagicMock()
    rl.basicComponent = MagicMock()
    rl.run()
    rl.loggerManager.retrieveAll.assert_called_once_with()
    rl.containerManager.tryRenamingContainerName.assert_called_once_with(
        newName=rl.basicComponent.nameLogPrinting
    )
    rl.basicComponent.debugLogger.info.assert_called_once_with("Running ...")


def test_prepare_period_tasks(fake_env, remote_logger_module):
    rl = remote_logger_module.RemoteLogger.__new__(
        remote_logger_module.RemoteLogger
    )
    rl.loggerManager = MagicMock()
    tasks = rl.preparePeriodTasks()
    assert tasks == [
        (rl.loggerManager.saveAll, 10),
        (rl.loggerManager.retrieveAll, 10),
    ]


def test_main_block_parses_and_runs(
    fake_env, remote_logger_module, monkeypatch
):
    import utils
    import utils.remoteLogger

    bm, lm, rdm, mh, cm, prm = (MagicMock() for _ in range(6))
    # runpy re-executes the file; from-imports resolve against the live utils
    # modules, so patch the names there.
    monkeypatch.setattr(utils, "BasicComponent", bm)
    monkeypatch.setattr(utils, "ResourcesDiscovery", rdm)
    monkeypatch.setattr(utils, "ContainerManager", cm)
    monkeypatch.setattr(utils, "PeriodicTaskRunner", prm)
    monkeypatch.setattr(utils.remoteLogger, "LoggerManager", lm)
    monkeypatch.setattr(utils.remoteLogger, "RemoteLoggerMessageHandler", mh)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "remoteLogger.py",
            "--bindIP",
            "10.0.0.5",
            "--bindPort",
            "9090",
            "--databaseType",
            "Memory",
        ],
    )

    runpy.run_path(str(SOURCES / "remoteLogger.py"), run_name="__main__")

    assert bm.call_args.kwargs["addr"] == ("10.0.0.5", 9090)
    assert lm.call_args.kwargs["databaseType"] == "Memory"
    lm.return_value.retrieveAll.assert_called_once_with()
    cm.return_value.tryRenamingContainerName.assert_called_once_with(
        newName=bm.return_value.nameLogPrinting
    )
    bm.return_value.debugLogger.info.assert_called_once_with("Running ...")
    assert prm.call_args.kwargs["periodicTasks"] == [
        (lm.return_value.saveAll, 10),
        (lm.return_value.retrieveAll, 10),
    ]

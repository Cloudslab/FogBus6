"""MySQL/Oracle DB adapters: SQL construction and connection boundaries.

The three concrete adapters (logger MySQLDatabase, application
MySQLDatabase, OracleAutonomousDatabase) build SQL strings and execute them
on connection/cursor objects.  We construct the adapters against mocked
connections/cursors so no real database is ever opened, then assert on the
SQL text, the SQL parameters, the connection pool that was targeted, and the
returned domain objects.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------


def _platform_dict():
    return {
        "architecture": ["64bit", "ELF"],
        "machine": "x86_64",
        "node": "n1",
        "platform": "Linux-6.1.0",
        "processor": "x86_64",
        "release": "6.1.0",
        "system": "Linux",
        "version": "#1 SMP",
        "uname": ["Linux", "n1", "6.1.0", "#1 SMP", "x86_64", "x86_64"],
        "systemAlias": ["", "", ""],
    }


def _processing_time_dict():
    return {
        "platform": _platform_dict(),
        "taskExecutorName": "te1",
        "processingTime": 10,
        "resources": {
            "cpu": {
                "cores": 4,
                "frequency": 2400.0,
                "utilization": 0.5,
                "utilizationPeak": 0.9,
            },
            "memory": {
                "maximum": 8000,
                "utilization": 0.3,
                "utilizationPeak": 0.5,
            },
        },
    }


def _logger_db():
    """Bare logger MySQLDatabase with MagicMock connection queues."""
    from utils.master.logger.database.mysqlDB import MySQLDatabase

    db = MySQLDatabase.__new__(MySQLDatabase)
    db.connImages = _fresh_queue()
    db.connResources = _fresh_queue()
    db.connSystemPerformance = _fresh_queue()
    return db


def _fresh_queue():
    queue = MagicMock()
    queue.get.return_value = (MagicMock(), MagicMock())
    return queue


def _bind(queue, fetchall):
    """Configure queue.get() to hand back a cursor returning `fetchall`."""
    conn = MagicMock()
    cursor = MagicMock()
    cursor.fetchall.return_value = fetchall
    queue.get.return_value = (conn, cursor)
    return conn, cursor


def _sql_of(queue):
    conn, cursor = queue.get.return_value
    return cursor.execute.call_args[0][0]


def _tasks_dependencies_json():
    return json.dumps(
        {
            "t1": {"parents": [], "children": ["t2"]},
            "t2": {"parents": ["t1"], "children": []},
        }
    )


# ==========================================================================
# logger MySQLDatabase: constructor
# ==========================================================================


def test_logger_mysql_init_builds_three_connection_pools(master_utils):
    from utils.master.logger.database.mysqlDB import MySQLDatabase

    with patch("mysql.connector.connect") as connect:
        connect.return_value = MagicMock()
        db = MySQLDatabase(user="u", password="p", host="dbhost", port=3307)

    assert connect.call_count == 9  # 3 pools x 3 threads
    databases = [call.kwargs["database"] for call in connect.call_args_list]
    assert databases.count("fogbus2_images") == 3
    assert databases.count("fogbus2_resources") == 3
    assert databases.count("fogbus2_systemperformance") == 3
    # every connection in the pool got a cursor
    for call in connect.call_args_list:
        call.return_value.cursor.assert_called_once()
    assert db.connImages.qsize() == 3
    assert db.connResources.qsize() == 3
    assert db.connSystemPerformance.qsize() == 3


# ==========================================================================
# logger MySQLDatabase: system-performance source/destination tables
# ==========================================================================


def test_logger_write_system_performance_source_destination(master_utils):
    db = _logger_db()
    db.writeSystemPerformanceSourceDestination("dataRate", "src", "dst", 1.5)
    assert _sql_of(db.connSystemPerformance) == (
        "INSERT INTO dataRate (source,destination,dataRate) "
        'VALUES("src","dst",1.5) ON DUPLICATE KEY UPDATE dataRate=1.5;'
    )


def test_logger_read_system_performance_source_destination(master_utils):
    db = _logger_db()
    _bind(db.connSystemPerformance, [[7.5]])
    assert (
        db.readSystemPerformanceSourceDestination("dataRate", "src", "dst")
        == 7.5
    )
    assert _sql_of(db.connSystemPerformance) == (
        'SELECT dataRate FROM dataRate WHERE source="src" AND destination="dst"'
    )


def test_logger_data_rate_roundtrip(master_utils):
    db = _logger_db()
    db.writeDataRate("src", "dst", 1.5)
    assert "dataRate" in _sql_of(db.connSystemPerformance)
    _bind(db.connSystemPerformance, [[1.5]])
    assert db.readDataRate("src", "dst") == 1.5


def test_logger_delay_roundtrip(master_utils):
    db = _logger_db()
    db.writeDelay("src", "dst", 2.5)
    assert "INSERT INTO delay" in _sql_of(db.connSystemPerformance)
    _bind(db.connSystemPerformance, [[2.5]])
    assert db.readDelay("src", "dst") == 2.5


def test_logger_latency_roundtrip(master_utils):
    db = _logger_db()
    db.writeLatency("src", "dst", 3.5)
    assert "INSERT INTO latency" in _sql_of(db.connSystemPerformance)
    _bind(db.connSystemPerformance, [[3.5]])
    assert db.readLatency("src", "dst") == 3.5


def test_logger_packet_size_roundtrip_swaps_source_destination(master_utils):
    db = _logger_db()
    db.writePacketSize("src", "dst", 100)
    # the adapter swaps source/destination when writing packet size
    assert _sql_of(db.connSystemPerformance) == (
        "INSERT INTO packetSize (source,destination,packetSize) "
        'VALUES("dst","src",100) ON DUPLICATE KEY UPDATE packetSize=100;'
    )
    _bind(db.connSystemPerformance, [[100]])
    assert db.readPacketSize("src", "dst") == 100


# ==========================================================================
# logger MySQLDatabase: nameConsistent tables
# ==========================================================================


def test_logger_read_write_system_performance_name_consistent(master_utils):
    db = _logger_db()

    db.writeSystemPerformanceNameConsistent("responseTime", "nc", 42.0)
    assert _sql_of(db.connSystemPerformance) == (
        "INSERT INTO responseTime (nameConsistent,responseTime) "
        'VALUES("nc",42.0) ON DUPLICATE KEY UPDATE responseTime=42.0;'
    )

    _bind(db.connSystemPerformance, [["42.0"]])
    assert (
        db.readSystemPerformanceNameConsistent("responseTime", "nc") == "42.0"
    )
    assert _sql_of(db.connSystemPerformance) == (
        'SELECT responseTime FROM responseTime WHERE nameConsistent="nc"'
    )


def test_logger_name_consistent_str_data_is_quoted(master_utils):
    db = _logger_db()
    db.writeSystemPerformanceNameConsistent("processingTime", "nc", "somejson")
    assert "VALUES(\"nc\",'somejson')" in _sql_of(db.connSystemPerformance)


def test_logger_processing_time_roundtrip(master_utils):
    from utils.types import ProcessingTime

    db = _logger_db()

    db.writeProcessingTime(
        "nc", ProcessingTime(taskExecutorName="te1", processingTime=10)
    )
    sql = _sql_of(db.connSystemPerformance)
    assert "INSERT INTO processingTime" in sql
    assert "taskExecutorName" in sql
    assert '"nc"' in sql

    _bind(db.connSystemPerformance, [[json.dumps(_processing_time_dict())]])
    read = db.readProcessingTime("nc")
    assert read.taskExecutorName == "te1"
    assert read.processingTime == 10
    assert read.resources.cpu.cores == 4
    assert read.platform.machine == "x86_64"


def test_logger_response_time_roundtrip(master_utils):
    db = _logger_db()
    db.writeResponseTime("nc", 9.5)
    assert "INSERT INTO responseTime" in _sql_of(db.connSystemPerformance)
    _bind(db.connSystemPerformance, [[9.5]])
    assert db.readResponseTime("nc") == 9.5


# ==========================================================================
# logger MySQLDatabase: resources table
# ==========================================================================


def test_logger_write_resources(master_utils):
    db = _logger_db()
    db.writeResources("h1", "cpuUtilization", 0.8)
    assert _sql_of(db.connResources) == (
        'INSERT INTO hosts (hostID,"cpuUtilization") '
        'VALUES("h1",0.8) ON DUPLICATE KEY UPDATE cpuUtilization=0.8'
    )


def test_logger_read_resources(master_utils):
    db = _logger_db()
    _bind(db.connResources, [[0.9]])
    assert db.readResources("h1", "cpuUtilization") == 0.9
    assert _sql_of(db.connResources) == (
        'SELECT cpuUtilization FROM hosts WHERE hostID="h1"'
    )


def test_logger_cpu_roundtrip(master_utils):
    from utils.types import CPU

    db = _logger_db()
    db.writeCPU(
        "h1",
        CPU(cores=4, frequency=2400.0, utilization=0.5, utilizationPeak=0.9),
    )
    sql = _sql_of(db.connResources)
    assert sql.startswith(
        "INSERT INTO hosts (hostID,cpuCores,cpuFrequency,"
        'cpuUtilization,cpuUtilizationPeak) VALUES("h1",4,'
    )
    assert "cpuCores=4" in sql and "cpuFrequency=2400.000000" in sql

    _bind(db.connResources, [[4, 2400.0, 0.5, 0.9]])
    cpu = db.readCPU("h1")
    assert cpu.cores == 4
    assert cpu.frequency == 2400.0
    assert cpu.utilization == 0.5
    assert cpu.utilizationPeak == 0.9


def test_logger_memory_roundtrip(master_utils):
    from utils.types import Memory

    db = _logger_db()
    db.writeMemory(
        "h1", Memory(maximum=8000, utilization=0.3, utilizationPeak=0.5)
    )
    assert _sql_of(db.connResources) == (
        "INSERT INTO hosts (hostID,memoryMaximum,"
        "memoryUtilization,memoryUtilizationPeak) "
        'VALUES("h1",8000,0.3,0.5) ON DUPLICATE KEY UPDATE '
        "memoryMaximum=8000,memoryUtilization=0.3,"
        "memoryUtilizationPeak=0.5"
    )

    _bind(db.connResources, [8000, 0.3, 0.5])
    memory = db.readMemory("h1")
    assert memory.maximum == 8000
    assert memory.utilization == 0.3
    assert memory.utilizationPeak == 0.5


def test_logger_platform_roundtrip(master_utils):
    from utils.component.platformInfo import PlatformInfo

    db = _logger_db()
    db.writePlatform(
        "h1",
        PlatformInfo(
            architecture=["64bit", "ELF"],
            machine="x86_64",
            node="n1",
            platform_="Linux",
            processor="x86_64",
            release="6.1",
            system="Linux",
            version="v",
            uname=["u"],
            systemAlias=["s"],
        ),
    )
    sql = _sql_of(db.connResources)
    assert "INSERT INTO hosts (hostID,platform )" in sql
    assert '"machine": "x86_64"' in sql

    _bind(db.connResources, [[json.dumps(_platform_dict())]])
    platform = db.readPlatform("h1")
    assert platform.machine == "x86_64"
    assert platform.node == "n1"


# ==========================================================================
# logger MySQLDatabase: images / running containers
# ==========================================================================


def test_logger_host_images_roundtrip(master_utils):
    db = _logger_db()
    db.writeHostIDImages("images", "h1", {"img1", "img2"})
    sql = _sql_of(db.connImages)
    assert "INSERT INTO hosts (hostID,images)" in sql
    assert '"img1"' in sql and '"img2"' in sql

    _bind(db.connImages, [['["img1","img2"]']])
    assert db.readHostIDImages("images", "h1") == '["img1","img2"]'


def test_logger_write_read_images(master_utils):
    db = _logger_db()
    db.writeImages("h1", {"img1"})
    assert "INSERT INTO hosts (hostID,images)" in _sql_of(db.connImages)

    _bind(db.connImages, [['["img1","img2"]']])
    assert db.readImages("h1") == {"img1", "img2"}


def test_logger_write_running_containers_guards(master_utils):
    db = _logger_db()
    # non-set input is rejected with no SQL
    db.writeRunningContainers("h1", ["c1"])
    assert not db.connImages.get.return_value[1].execute.called
    # empty set is rejected with no SQL
    db.writeRunningContainers("h1", set())
    assert not db.connImages.get.return_value[1].execute.called
    # non-empty set writes through
    db.writeRunningContainers("h1", {"c1"})
    assert "runningContainers" in _sql_of(db.connImages)


def test_logger_read_running_containers(master_utils):
    db = _logger_db()
    _bind(db.connImages, [['["c1"]']])
    assert db.readRunningContainers("h1") == {"c1"}


def test_logger_read_all_images(master_utils):
    db = _logger_db()
    _bind(db.connImages, [("h1", '["img1","img2"]'), ("h2", "[]")])
    assert db.readAllImages() == {"h1": {"img1", "img2"}, "h2": set()}


def test_logger_read_all_running_containers_skips_bad_rows(master_utils):
    db = _logger_db()
    # second row is NULL -> json.loads raises TypeError -> skipped
    _bind(db.connImages, [("h1", '["c1"]'), ("h2", None)])
    assert db.readAllRunningContainers() == {"h1": {"c1"}}


# ==========================================================================
# logger MySQLDatabase: read-all aggregates
# ==========================================================================


def test_logger_read_all_resources(master_utils):
    db = _logger_db()
    _bind(
        db.connResources,
        [
            (
                "h1",
                4,
                2400.0,
                0.5,
                0.9,
                8000,
                0.3,
                0.5,
                json.dumps(_platform_dict()),
            )
        ],
    )
    resources = db.readAllResources()
    assert set(resources) == {"h1"}
    host = resources["h1"]
    assert host.cpu.cores == 4
    assert host.memory.maximum == 8000
    assert host.platform.machine == "x86_64"


def test_logger_read_all_system_performance(master_utils):
    from utils.types import ProcessingTime

    db = _logger_db()
    q = db.connSystemPerformance
    conns = [MagicMock() for _ in range(6)]
    cursors = [MagicMock() for _ in range(6)]
    rows = [
        [("s", "d", 1.5)],  # dataRate
        [("s", "d", 2.5)],  # delay
        [("s", "d", 3.5)],  # latency
        [("s", "d", 100)],  # packetSize
        [("nc", json.dumps(_processing_time_dict()))],  # processingTime
        [("nc", 9.5)],  # responseTime
    ]
    for cursor, row in zip(cursors, rows, strict=True):
        cursor.fetchall.return_value = row
    q.get.side_effect = list(zip(conns, cursors, strict=True))

    sp = db.readAllSystemPerformance()
    assert sp.dataRate == {"s": {"d": 1.5}}
    assert sp.delay == {"s": {"d": 2.5}}
    assert sp.latency == {"s": {"d": 3.5}}
    assert sp.packetSize == {"s": {"d": 100}}
    assert isinstance(sp.processingTime["nc"], ProcessingTime)
    assert sp.processingTime["nc"].taskExecutorName == "te1"
    assert sp.responseTime == {"nc": 9.5}


def test_logger_result_to_all_source_destination(master_utils):
    from utils.master.logger.database.mysqlDB import MySQLDatabase

    result = MySQLDatabase.resultToAllSourceDestination(
        [("s1", "d1", 1.0), ("s1", "d2", 2.0), ("s2", "d1", 3.0)]
    )
    assert result == {"s1": {"d1": 1.0, "d2": 2.0}, "s2": {"d1": 3.0}}


def test_logger_read_all_data_rate(master_utils):
    db = _logger_db()
    _bind(db.connSystemPerformance, [("s", "d", 1.5)])
    assert db.readAllDataRate() == {"s": {"d": 1.5}}


def test_logger_read_all_delay(master_utils):
    db = _logger_db()
    _bind(db.connSystemPerformance, [("s", "d", 2.5)])
    assert db.readAllDelay() == {"s": {"d": 2.5}}


def test_logger_read_all_latency(master_utils):
    db = _logger_db()
    _bind(db.connSystemPerformance, [("s", "d", 3.5)])
    assert db.readAllLatency() == {"s": {"d": 3.5}}


def test_logger_read_all_packet_size(master_utils):
    db = _logger_db()
    _bind(db.connSystemPerformance, [("s", "d", 100)])
    assert db.readAllPacketSize() == {"s": {"d": 100}}


def test_logger_read_all_processing_time(master_utils):
    from utils.types import ProcessingTime

    db = _logger_db()
    _bind(
        db.connSystemPerformance, [("nc", json.dumps(_processing_time_dict()))]
    )
    result = db.readAllProcessingTime()
    assert set(result) == {"nc"}
    assert isinstance(result["nc"], ProcessingTime)
    assert result["nc"].processingTime == 10


def test_logger_read_all_response_time(master_utils):
    db = _logger_db()
    _bind(db.connSystemPerformance, [("nc", 9.5)])
    assert db.readAllResponseTime() == {"nc": 9.5}


# ==========================================================================
# application MySQLDatabase
# ==========================================================================


def _app_mysql_db():
    from utils.master.application.database.mysqlDB import MySQLDatabase

    conn_tasks = MagicMock()
    conn_apps = MagicMock()
    with patch(
        "mysql.connector.connect", side_effect=[conn_tasks, conn_apps]
    ) as connect:
        db = MySQLDatabase(user="u", password="p")
    return db, conn_tasks, conn_apps, connect


def test_app_mysql_init(master_utils):
    db, conn_tasks, conn_apps, connect = _app_mysql_db()
    assert db.dbTasks is conn_tasks
    assert db.dbApplications is conn_apps
    assert db.cursorTask is conn_tasks.cursor()
    assert db.cursorApplication is conn_apps.cursor()
    databases = [call.kwargs["database"] for call in connect.call_args_list]
    assert databases == ["fogbus2_tasks", "fogbus2_applications"]


def test_app_mysql_read_tasks(master_utils):
    db, conn_tasks, _, _ = _app_mysql_db()
    db.cursorTask.fetchall.return_value = [("t1",), ("t2",)]
    tasks = db.readTasks()
    assert list(tasks) == [("t1",), ("t2",)]
    assert tasks[("t1",)].name == ("t1",)
    assert db.cursorTask.execute.call_args[0][0] == "SELECT * FROM tasks"


def test_app_mysql_write_task(master_utils):
    db, conn_tasks, _, _ = _app_mysql_db()
    db.writeTask("taskX")
    sql = db.cursorTask.execute.call_args[0][0]
    assert 'INSERT INTO tasks (name) VALUES("taskX")' == sql
    conn_tasks.commit.assert_called_once()


def test_app_mysql_read_applications(master_utils):
    db, _, conn_apps, _ = _app_mysql_db()
    db.cursorApplication.fetchall.return_value = [
        (
            0,
            "app1",
            _tasks_dependencies_json(),
            json.dumps(["t1"]),
            0,
        )
    ]
    applications = db.readApplications()
    assert set(applications) == {"app1"}
    app = applications["app1"]
    assert app.name == "app1"
    assert app.entryTaskNameList == ["t1"]
    assert set(app.tasksWithDependency) == {"t1", "t2"}
    assert {t.name for t in app.tasksWithDependency["t1"].children} == {"t2"}
    assert {t.name for t in app.tasksWithDependency["t2"].parents} == {"t1"}
    assert db.cursorApplication.execute.call_args[0][0] == (
        "SELECT * FROM applications"
    )


def test_app_mysql_write_application_passthrough(master_utils):
    from utils.master.application.base import Application

    db, _, _, _ = _app_mysql_db()
    assert db.writeApplication(Application("appX", {}, entryTasks=[])) is None


# ==========================================================================
# OracleAutonomousDatabase (adb.py)
# ==========================================================================


class _Lob:
    """Fake Oracle LOB with a read() -> str surface."""

    def __init__(self, text):
        self._text = text

    def read(self):
        return self._text


def _oracle_db():
    from utils.master.application.database.adb import OracleAutonomousDatabase

    conn = MagicMock()
    with patch("cx_Oracle.connect", return_value=conn) as connect:
        db = OracleAutonomousDatabase(user="u", password="p", dsn="dsn")
    return db, conn, connect


def test_oracle_init(master_utils):
    db, conn, connect = _oracle_db()
    assert connect.call_args.kwargs == {
        "user": "u",
        "password": "p",
        "dsn": "dsn",
    }
    assert db.cursor is conn.cursor()


def test_oracle_read_tasks(master_utils):
    db, _, _ = _oracle_db()
    db.cursor.fetchall.return_value = [("t1",), ("t2",)]
    tasks = db.readTasks()
    assert set(tasks) == {"t1", "t2"}
    assert tasks["t1"].name == "t1"
    assert "SELECT NAME FROM" in db.cursor.execute.call_args[0][0]


def test_oracle_write_task_passthrough(master_utils):
    db, _, _ = _oracle_db()
    assert db.writeTask("taskX") is None


def test_oracle_read_applications(master_utils):
    db, _, _ = _oracle_db()
    db.cursor.fetchall.return_value = [
        (
            "app1",
            _Lob(_tasks_dependencies_json()),
            _Lob(json.dumps(["t1"])),
        )
    ]
    applications = db.readApplications()
    assert set(applications) == {"app1"}
    app = applications["app1"]
    assert app.entryTaskNameList == ["t1"]
    assert set(app.tasksWithDependency) == {"t1", "t2"}
    assert {t.name for t in app.tasksWithDependency["t1"].children} == {"t2"}
    assert "SELECT * FROM (" in db.cursor.execute.call_args[0][0]
    assert "ADMIN.APPLICATIONS" in db.cursor.execute.call_args[0][0]


def test_oracle_write_application_passthrough(master_utils):
    from utils.master.application.base import Application

    db, _, _ = _oracle_db()
    assert db.writeApplication(Application("appX", {}, entryTasks=[])) is None


def test_mysql_db_main_block_constructs_database(master_utils, monkeypatch):
    # The `__main__` dev block constructs MySQLDatabase() which would open
    # three real connection pools; stub the connection seam so no DB is
    # contacted, then exec the module body as __main__ to cover the block.
    import utils.master.logger.database.mysqlDB as mysql_mod
    from utils.master.logger.database import base

    monkeypatch.setattr(
        base.BaseDatabase,
        "connectionsPool",
        staticmethod(lambda *a, **k: MagicMock()),
    )
    src = mysql_mod.__file__
    with open(src) as f:
        code = f.read()
    ns = {
        "__name__": "__main__",
        "__file__": src,
        "__package__": "utils.master.logger.database",
    }
    exec(compile(code, src, "exec"), ns)

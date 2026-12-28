"""RemoteLogger MySQLDatabase: SQL-string builders + pure helpers.

Constructed via __new__ to skip __init__ (connections pool); the DB-I/O
seam (threadSafeWrite/threadSafeRead) is a MagicMock, so we assert SQL shape,
never a live database.
"""

from __future__ import annotations

from unittest.mock import MagicMock


def _db(utils_importer):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.database.mysqlDB import MySQLDatabase

    db = MySQLDatabase.__new__(MySQLDatabase)
    db.threadSafeWrite = MagicMock()
    db.threadSafeRead = MagicMock()
    # __new__ bypasses __init__, so wire the connection handles it touches
    for attr in (
        "connSystemPerformance",
        "connCPU",
        "connResources",
        "connMemory",
        "connPlatform",
        "connProcessingTime",
    ):
        setattr(db, attr, MagicMock())
    return db


def test_result_to_all_source_destination(fake_env, utils_importer):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.database.mysqlDB import MySQLDatabase

    out = MySQLDatabase.resultToAllSourceDestination(
        [("s", "d", 1.0), ("s", "d2", 2.0)]
    )
    assert out == {"s": {"d": 1.0, "d2": 2.0}}


def test_write_system_performance_builds_insert_sql(fake_env, utils_importer):
    db = _db(utils_importer)
    db.writeSystemPerformanceSourceDestination(
        "fogbus2_systemperformance", "s1", "d1", 3.5
    )

    sql = db.threadSafeWrite.call_args[0][1]
    assert "INSERT INTO fogbus2_systemperformance" in sql
    assert '"s1"' in sql
    assert '"d1"' in sql
    assert "3.5" in sql
    assert "ON DUPLICATE KEY" in sql


def test_write_cpu_builds_sql(fake_env, utils_importer):
    from utils.types import CPU

    db = _db(utils_importer)
    db.writeCPU(
        "h1",
        CPU(cores=4, frequency=2400.0, utilization=0.5, utilizationPeak=0.8),
    )
    sql = db.threadSafeWrite.call_args[0][1]
    assert "INSERT INTO" in sql or "UPDATE" in sql
    assert "4" in sql

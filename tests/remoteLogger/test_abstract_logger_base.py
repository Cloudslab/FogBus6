"""Abstract-contract and concrete-helper tests for the remoteLogger logger base.

``BaseDatabase`` in ``utils.remoteLogger.logger.database.base`` uses plain
``@abstractmethod`` without an ``ABCMeta`` metaclass, so it can be
instantiated directly. Each abstract method is asserted to raise
``NotImplementedError`` (the interface every concrete adapter must implement).
The three concrete helpers are exercised for real behavior with a real
``Queue`` and a mocked ``mysql.connector.connect``: ``threadSafeWrite`` must
execute the SQL, commit, and return the ``(conn, cursor)`` pair to the queue;
``threadSafeRead`` must execute, fetch, and round-trip the pair;
``connectionsPool`` must build a queue of ``(connection, cursor)`` pairs.
"""

from __future__ import annotations

from queue import Queue
from unittest.mock import MagicMock, patch

import pytest


def _base_db(fake_env, utils_importer):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.database.base import BaseDatabase

    return BaseDatabase


# ---------------------------------------------------------------------------
# concrete helper: threadSafeWrite / threadSafeRead queue round-trip
# ---------------------------------------------------------------------------


def test_thread_safe_write_executes_commits_and_roundtrips(
    fake_env, utils_importer
):
    BaseDatabase = _base_db(fake_env, utils_importer)

    conn = MagicMock()
    cursor = MagicMock()
    queue = Queue()
    queue.put((conn, cursor))

    BaseDatabase.threadSafeWrite(queue, "INSERT INTO t (a) VALUES(1)")

    cursor.execute.assert_called_once_with("INSERT INTO t (a) VALUES(1)")
    conn.commit.assert_called_once()
    # the (conn, cursor) pair must be returned to the pool for reuse
    assert queue.get() == (conn, cursor)


def test_thread_safe_read_returns_rows_and_roundtrips(fake_env, utils_importer):
    BaseDatabase = _base_db(fake_env, utils_importer)

    conn = MagicMock()
    cursor = MagicMock()
    cursor.fetchall.return_value = [["h1", "img1"], ["h2", "img2"]]
    queue = Queue()
    queue.put((conn, cursor))

    rows = BaseDatabase.threadSafeRead(queue, "SELECT * FROM hosts")

    cursor.execute.assert_called_once_with("SELECT * FROM hosts")
    cursor.fetchall.assert_called_once()
    assert rows == [["h1", "img1"], ["h2", "img2"]]
    assert queue.get() == (conn, cursor)


def test_connections_pool_builds_queue_of_connection_cursor_pairs(
    fake_env, utils_importer
):
    BaseDatabase = _base_db(fake_env, utils_importer)

    conn = MagicMock()
    with patch("mysql.connector.connect", return_value=conn) as connect:
        queue = BaseDatabase.connectionsPool(
            host="dbhost",
            port=3307,
            user="u",
            password="p",
            dbName="fogbus2",
            threadNum=3,
        )

    assert connect.call_count == 3
    for call in connect.call_args_list:
        assert call.kwargs == {
            "host": "dbhost",
            "port": 3307,
            "user": "u",
            "password": "p",
            "database": "fogbus2",
        }
        call.return_value.cursor.assert_called_once()
    assert queue.qsize() == 3
    conn_item = queue.get()
    assert conn_item[0] is conn
    assert conn_item[1] is conn.cursor.return_value


def test_connections_pool_accepts_extra_kwargs(fake_env, utils_importer):
    BaseDatabase = _base_db(fake_env, utils_importer)

    conn = MagicMock()
    with patch("mysql.connector.connect", return_value=conn) as connect:
        queue = BaseDatabase.connectionsPool(
            host="h",
            port=3306,
            user="u",
            password="p",
            dbName="db",
            threadNum=1,
            charset="utf8mb4",
        )
    assert connect.call_args.kwargs["charset"] == "utf8mb4"
    assert queue.qsize() == 1


# ---------------------------------------------------------------------------
# abstract contract: every abstract method raises NotImplementedError
# ---------------------------------------------------------------------------


def test_logger_database_abstract_methods_raise_not_implemented(
    fake_env, utils_importer
):
    BaseDatabase = _base_db(fake_env, utils_importer)

    db = BaseDatabase()

    with pytest.raises(NotImplementedError):
        db.writeImages("h1", [])
    with pytest.raises(NotImplementedError):
        db.readImages("h1")
    with pytest.raises(NotImplementedError):
        db.writeRunningContainers("h1", ["c1"])
    with pytest.raises(NotImplementedError):
        db.readRunningContainers("h1")
    with pytest.raises(NotImplementedError):
        db.writeCPU("h1", None)
    with pytest.raises(NotImplementedError):
        db.readCPU("h1")
    with pytest.raises(NotImplementedError):
        db.writeMemory("h1", None)
    with pytest.raises(NotImplementedError):
        db.readMemory("h1")
    with pytest.raises(NotImplementedError):
        db.writeDataRate("s", "d", 1.0)
    with pytest.raises(NotImplementedError):
        db.readDataRate("s", "d")
    with pytest.raises(NotImplementedError):
        db.writeDelay("s", "d", 1.0)
    with pytest.raises(NotImplementedError):
        db.readDelay("s", "d")
    with pytest.raises(NotImplementedError):
        db.writeLatency("s", "d", 1.0)
    with pytest.raises(NotImplementedError):
        db.readLatency("s", "d")
    with pytest.raises(NotImplementedError):
        db.writePacketSize("s", "d", 1.0)
    with pytest.raises(NotImplementedError):
        db.readPacketSize("s", "d")
    with pytest.raises(NotImplementedError):
        db.writeProcessingTime("nc", None)
    with pytest.raises(NotImplementedError):
        db.readProcessingTime("nc")
    with pytest.raises(NotImplementedError):
        db.writeResponseTime("nc", 1.0)
    with pytest.raises(NotImplementedError):
        db.readResponseTime("nc")
    with pytest.raises(NotImplementedError):
        db.readAllImages()
    with pytest.raises(NotImplementedError):
        db.readAllRunningContainers()
    with pytest.raises(NotImplementedError):
        db.readAllResources()
    with pytest.raises(NotImplementedError):
        db.readAllSystemPerformance()

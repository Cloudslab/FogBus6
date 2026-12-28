"""Coverage for the last remaining shared-utility gaps.

Import strategy
---------------
The dedup source tree ``shared/sources/utils`` cannot be imported standalone:
it is physically missing ``types/component/identity.py`` and
``component/basic.py`` (which its package ``__init__`` files reference), so it
is not a complete top-level package.  The per-container copies of the files
under test are byte-identical to the shared originals, and pytest-cov with
``--cov=shared/sources`` attributes identical-content copies to the shared
paths.  These tests therefore exercise the ``master`` copy (loaded via
``utils_importer``) and the coverage lands on the shared files.

Container-only files are loaded from their own copy:
- ``utils/remoteLogger/logger/manager.py`` and ``.../database/mysqlDB.py``
  exist only under ``containers/remoteLogger/sources``.
- ``utils/master/profiler/dataRate.py`` exists only under
  ``containers/master/sources``.

Unreachable line note
---------------------
``LoggerManager._saveSourceDestination`` (manager.py:231-236) is wrapped by
``LoopSourceDestination``, whose ``__init__`` is ``pass`` (it never stores the
wrapped function) and whose ``__call__`` only walks ``dictInDict`` and drives
the ``runner``.  The method body ``pass`` at manager.py:236 can therefore never
execute; the test below asserts the decorator's observable behavior instead.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, Mock

import pytest


# ---------------------------------------------------------------------------
# shared/sources/utils/tools/snakeToCamel.py (lines 2-6)
# ---------------------------------------------------------------------------
def test_snake_to_camel_lowercase_is_uppercased(fake_env, utils_importer):
    utils_importer("master")
    from utils.tools.snakeToCamel import snakeToCamel

    assert snakeToCamel("hello") == "HELLO"
    assert snakeToCamel("hello_world") == "HELLO_WORLD"
    assert snakeToCamel("") == ""


def test_snake_to_camel_mixed_case_is_title_cased(fake_env, utils_importer):
    utils_importer("master")
    from utils.tools.snakeToCamel import snakeToCamel

    assert snakeToCamel("Hello_world") == "HelloWorld"
    # already-camel input has no underscore to split; title() lowercases
    # the rest
    assert snakeToCamel("HelloWorld") == "Helloworld"
    # all-lowercase multi-word input is uppercased as a whole
    assert snakeToCamel("a_b_c") == "A_B_C"


# ---------------------------------------------------------------------------
# shared/sources/utils/tools/debugLogger.py (lines 40-44: createFile branch)
# ---------------------------------------------------------------------------
def test_debug_logger_creates_and_writes_file(
    fake_env, utils_importer, tmp_path, monkeypatch
):
    utils_importer("master")
    from utils.tools.debugLogger import newDebugLogger

    monkeypatch.chdir(tmp_path)
    log = newDebugLogger(
        loggerName="cov_debugger", levelName=logging.INFO, createFile=True
    )
    log.info("hello-file")
    logfile = tmp_path / "cov_debugger.log"
    assert logfile.exists()
    assert "hello-file" in logfile.read_text()
    assert any(
        hasattr(h, "baseFilename") and "cov_debugger.log" in h.baseFilename
        for h in log.handlers
    )


def test_debug_logger_console_only_keeps_level(fake_env, utils_importer):
    utils_importer("master")
    from utils.tools.debugLogger import newDebugLogger

    log = newDebugLogger(
        loggerName="cov_console_only", levelName=logging.DEBUG, createFile=False
    )
    assert log.level == logging.DEBUG
    assert log.name == "cov_console_only"


# ---------------------------------------------------------------------------
# shared/sources/utils/types/exceptions/message.py (lines 4, 11) and
# shared/sources/utils/types/exceptions/connection.py (line 4)
# ---------------------------------------------------------------------------
def test_message_exception_constructs(fake_env, utils_importer):
    utils_importer("master")
    from utils.types.exceptions.message import (
        MessageDoesNotContainSourceInfo,
        MessageDoesNotContainType,
    )

    with pytest.raises(MessageDoesNotContainSourceInfo) as e1:
        raise MessageDoesNotContainSourceInfo()
    assert str(e1.value) == "Message does not contain source information"

    with pytest.raises(MessageDoesNotContainType) as e2:
        raise MessageDoesNotContainType()
    assert str(e2.value) == "Message does not contain Type"


def test_cannot_bind_addr_constructs(fake_env, utils_importer):
    utils_importer("master")
    from utils.types.exceptions.connection import CannotBindAddr

    with pytest.raises(CannotBindAddr) as e:
        raise CannotBindAddr()
    assert str(e.value) == "can not bind address"


# ---------------------------------------------------------------------------
# shared/sources/utils/types/basic/serializableList.py (lines 9, 13) and
# serializableDictionary.py (lines 9, 13): abstract-contract bodies
# ---------------------------------------------------------------------------
def test_serializable_list_abstract_contract(fake_env, utils_importer):
    utils_importer("master")
    from utils.types.basic.serializableList import SerializableList

    assert SerializableList.fromList([1, 2]) is None
    assert SerializableList().toList() is None


def test_serializable_dictionary_abstract_contract(fake_env, utils_importer):
    utils_importer("master")
    from utils.types.basic.serializableDictionary import SerializableDictionary

    assert SerializableDictionary.fromDict({"a": 1}) is None
    assert SerializableDictionary().toDict() is None


# ---------------------------------------------------------------------------
# shared/sources/utils/types/basic/autoDictionary.py (lines 8, 13)
# ---------------------------------------------------------------------------
def test_auto_dictionary_exposes_only_public_attributes(
    fake_env, utils_importer
):
    utils_importer("master")
    from utils.types.basic.autoDictionary import AutoDictionary

    class HostInfo(AutoDictionary):
        pass

    info = HostInfo()
    info.hostID = "h1"
    info._secret = "hidden"
    assert info._dict() == {"hostID": "h1"}
    assert repr(info) == "{'hostID': 'h1'}"
    assert dict(info) == {"hostID": "h1"}


# ---------------------------------------------------------------------------
# shared/sources/utils/connection/messageReceiver.py (lines 200, 204):
# abstract `handle` / `handleMessage` bodies reached unbound (no ABCMeta)
# ---------------------------------------------------------------------------
def test_message_receiver_abstract_handlers(fake_env, utils_importer):
    utils_importer("master")
    from utils.connection.messageReceiver import MessageReceiver

    # handle()/handleMessage() are plain @abstractmethod bodies (pass) with no
    # ABCMeta metaclass, so they can be invoked unbound; both must no-op.
    assert MessageReceiver.handle(None) is None
    assert MessageReceiver.handleMessage(None) is None


# ---------------------------------------------------------------------------
# shared/sources/utils/component/platformInfo.py (lines 103-104: __main__ block)
# ---------------------------------------------------------------------------
def test_platform_info_main_block(fake_env, utils_importer):
    utils_importer("master")
    import utils.component.platformInfo as pi

    src = pi.__file__
    with open(src) as f:
        code = f.read()
    # Re-run the module body as __main__ so the dev block constructs + prints.
    ns = {
        "__name__": "__main__",
        "__file__": src,
        "__package__": "utils.component",
    }
    exec(compile(code, src, "exec"), ns)


# ---------------------------------------------------------------------------
# shared/sources/utils/debugLogPrinter/base.py (line 20: renew without logLevel)
# ---------------------------------------------------------------------------
def test_debug_log_printer_renew_defaults_to_stored_level(
    fake_env, utils_importer
):
    utils_importer("master")
    from utils.debugLogPrinter.base import DebugLogPrinter

    printer = DebugLogPrinter(logLevel=logging.DEBUG)
    printer.renewDebugLogger("cov_renewed")  # logLevel omitted -> stored level
    assert printer.debugLogger.name == "cov_renewed"
    assert printer.debugLogger.level == logging.DEBUG

    printer.renewDebugLogger("cov_renewed_info", logLevel=logging.INFO)
    assert printer.debugLogger.level == logging.INFO


# ---------------------------------------------------------------------------
# containers/master/sources/utils/master/profiler/dataRate.py (line 50: the
# wait-for-hosts sleep)
# ---------------------------------------------------------------------------
def test_data_rate_profiler_waits_for_min_hosts(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("master")
    import utils.master.profiler.dataRate as dr
    from utils.master.profiler.dataRate import DataRateProfiler

    hosts = []

    class GrowingActors:
        def __len__(self):
            return len(hosts)

        def copyAll(self):
            return []

    def fake_sleep(*args, **kwargs):
        hosts.append("host-dummy")

    # dataRate binds `from time import sleep`
    monkeypatch.setattr(dr, "sleep", fake_sleep)
    profiler = DataRateProfiler(
        basicComponent=Mock(), loggerManager=Mock(), minActors=2
    )
    profiler.profileDataRate(GrowingActors())
    # while-loop slept until len() reached minActors (2) + 1 inner-loop sleep
    assert len(hosts) == 3
    assert profiler.dataRateTestEvent.is_set()


# ---------------------------------------------------------------------------
# containers/remoteLogger/sources/utils/remoteLogger/logger/manager.py
# (line 236)
# ---------------------------------------------------------------------------
def test_manager_save_source_destination_decorator_drives_runner(
    fake_env, utils_importer
):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.manager import LoggerManager

    manager = LoggerManager.__new__(LoggerManager)
    runner = Mock()
    # saveDataRate/savePacketSize funnel here through LoopSourceDestination,
    # which walks the nested dict and calls runner(source, destination, data).
    manager._saveSourceDestination(
        dictInDict={"s1": {"d1": 1.0, "d2": 2.0}}, runner=runner
    )
    assert runner.call_args_list == [
        (("s1", "d1", 1.0), {}),
        (("s1", "d2", 2.0), {}),
    ]


# ---------------------------------------------------------------------------
# containers/remoteLogger/sources/utils/remoteLogger/logger/database/mysqlDB.py
# (line 481: __main__ dev block)
# ---------------------------------------------------------------------------
def test_mysql_db_main_block_with_mocked_connections(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("remoteLogger")
    import utils.remoteLogger.logger.database.base as base
    import utils.remoteLogger.logger.database.mysqlDB as mysql_mod

    # The __main__ block constructs MySQLDatabase() which would open 3 real
    # connection pools; stub the connection seam so no DB is contacted.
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
        "__package__": "utils.remoteLogger.logger.database",
    }
    exec(compile(code, src, "exec"), ns)

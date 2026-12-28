"""Config classes parse dotenv values into typed attributes.

Import happens inside each test so the ``fake_env`` fixture is active first
(the config modules read ``dotenv_values()`` at module import time).
"""

from __future__ import annotations

import pytest


def test_config_master_reads_port_range(master_utils):
    from utils.config.configMaster import ConfigMaster

    assert ConfigMaster.portRange == (1000, 2000)


def test_config_actor_reads_port_range(fake_env, utils_importer):
    utils_importer("actor")
    from utils.config.configActor import ConfigActor

    assert ConfigActor.portRange == (1000, 2000)


def test_config_master_scheduler_name_defaults_empty(master_utils):
    from utils.config.configMaster import ConfigMaster

    # FAKE_ENV sets MASTER_SCHEDULER_NAME="" -> falls back to the default
    assert ConfigMaster.schedulerName == ""
    assert ConfigMaster.populationSize == 200
    assert ConfigMaster.generationNum == 100


def test_config_only_scheduler_selection_works(
    monkeypatch, utils_importer, fake_env
):
    """Config-only selection (MASTER_SCHEDULER_NAME) reaches the factory.

    Mirrors master.py's precedence: an explicit CLI value wins, but the
    'OHNSGA' default is replaced by MASTER_SCHEDULER_NAME so a researcher can
    switch policies without touching any spawn path.
    """
    env = dict(fake_env)
    env["MASTER_SCHEDULER_NAME"] = "least_loaded"
    monkeypatch.setattr("dotenv.dotenv_values", lambda *a, **k: env)

    utils_importer("master")  # fresh import under the patched env
    from utils.config import ConfigMaster

    assert ConfigMaster.schedulerName == "least_loaded"

    # master.py precedence: default 'OHNSGA' is replaced by the env value
    schedulerName = "OHNSGA"
    if schedulerName == "OHNSGA" and ConfigMaster.schedulerName:
        schedulerName = ConfigMaster.schedulerName
    assert schedulerName == "least_loaded"

    from sec_conec_policy.registry import get_scheduler

    sched = get_scheduler(schedulerName, isContainerMode=False)
    assert sched is not None
    assert sched.name == "least_loaded"


def test_config_user_taskexecutor_remotelogger_port_range(master_utils):
    from utils.config.configRemoteLogger import ConfigRemoteLogger
    from utils.config.configUser import ConfigUser
    from utils.config.taskExecutor import ConfigTaskExecutor

    # upper bound is exclusive (+1)
    assert ConfigUser.portRange == (1000, 2001)
    assert ConfigTaskExecutor.portRange == (1000, 2001)
    assert ConfigRemoteLogger.portRange == (1000, 2001)


def test_config_mysql_environment(master_utils):
    from utils.master.config.mysqlEnvironment import MySQLEnvironment

    assert MySQLEnvironment.user == "dummy"
    assert MySQLEnvironment.host == "dummy"
    assert MySQLEnvironment.port == 3306
    assert MySQLEnvironment.password == "dummy"


def _reload_with_env(module_name, env):
    import importlib

    importlib.invalidate_caches()
    mod = importlib.import_module(module_name)
    return importlib.reload(mod)


def test_config_port_range_single_value(fake_env, monkeypatch, utils_importer):
    utils_importer("master")
    monkeypatch.setattr(
        "dotenv.dotenv_values",
        lambda *a, **k: {"ACTOR_PORT_RANGE": "5000-5000"},
    )
    import importlib

    import utils.config.configActor as mod

    importlib.reload(mod)
    assert mod.ConfigActor.portRange == (5000, 5000)


def test_config_missing_dotenv_uses_clean_room_defaults(
    fake_env, monkeypatch, utils_importer
):
    utils_importer("master")
    monkeypatch.setattr("dotenv.dotenv_values", lambda *a, **k: {})
    monkeypatch.delenv("ACTOR_PORT_RANGE", raising=False)
    import importlib

    import utils.config.configActor as mod

    importlib.reload(mod)
    assert mod.ConfigActor.portRange == (50000, 50100)

    monkeypatch.setenv("ACTOR_PORT_RANGE", "6100-6200")
    importlib.reload(mod)
    assert mod.ConfigActor.portRange == (6100, 6200)


def test_config_non_int_port_raises_valueerror(
    fake_env, monkeypatch, utils_importer
):
    utils_importer("master")
    monkeypatch.setattr(
        "dotenv.dotenv_values", lambda *a, **k: {"ACTOR_PORT_RANGE": "abc-def"}
    )
    import importlib

    import utils.config.configActor as mod

    with pytest.raises(ValueError):
        importlib.reload(mod)


def test_config_master_population_size_non_int(
    fake_env, monkeypatch, utils_importer
):
    utils_importer("master")
    monkeypatch.setattr(
        "dotenv.dotenv_values",
        lambda *a, **k: {
            "MASTER_PORT_RANGE": "1000-2000",
            "MASTER_POPULATION_SIZE": "abc",
        },
    )
    import importlib

    import utils.config.configMaster as mod

    with pytest.raises(ValueError):
        importlib.reload(mod)

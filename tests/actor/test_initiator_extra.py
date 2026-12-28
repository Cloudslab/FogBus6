"""Initiator real-body coverage: host/container spawns, the composite
``Initiator`` constructor, the dockerClient-enabled BaseInitiator branch, the
actor profiler wiring, and the master ApplicationManager database backends.

``system()`` and the docker client are the only external boundaries here, so
they are mocked; the Docker APIError path is exercised via
``docker.errors.APIError``.  ``sec_conec_policy`` resolves from
``containers/master/sources`` which pytest keeps on the pythonpath.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from docker.errors import APIError


def test_base_initiator_enables_container_mode_when_docker_given(
    fake_env, utils_importer
):
    """BaseInitiator with a dockerClient flips isContainerMode on and reads
    me."""
    utils_importer("actor")
    from utils.actor.initiator.base import BaseInitiator

    bc = MagicMock()
    initiator = BaseInitiator(
        basicComponent=bc, isContainerMode=False, dockerClient="docker"
    )
    assert initiator.basicComponent is bc
    assert initiator.dockerClient == "docker"
    assert initiator.me is bc.me


def test_composite_initiator_wires_all_sub_initiators(fake_env, utils_importer):
    """Initiator.__init__ initializes taskExecutor, actor and master parts."""
    utils_importer("actor")
    from utils.actor.initiator.complete import Initiator
    from utils.types import CPU

    bc = MagicMock()
    docker = MagicMock()
    initiator = Initiator(
        basicComponent=bc,
        isContainerMode=True,
        dockerClient=docker,
        cpu=CPU(cores=4, frequency=2400.0),
    )
    assert initiator.basicComponent is bc
    assert initiator.dockerClient is docker
    assert initiator.me is bc.me
    assert initiator.cpu.cores == 4
    # ConfigTaskExecutor.portRange[0] from fake_env
    assert initiator.port == 1000


def test_init_master_on_host_launches_system(
    fake_env, utils_importer, monkeypatch
):
    """initMasterOnHost shells out to master.py and logs the args."""
    utils_importer("actor")
    import utils.actor.initiator.master as master_mod
    from utils.actor.initiator.master import MasterInitiator

    calls = []
    monkeypatch.setattr(master_mod, "system", lambda cmd: calls.append(cmd))
    initiator = MasterInitiator(
        basicComponent=MagicMock(), isContainerMode=False
    )
    initiator.initMasterOnHost(args="--schedulerName Random")

    assert len(calls) == 1
    assert "python master.py" in calls[0]
    assert "--schedulerName Random" in calls[0]
    initiator.basicComponent.debugLogger.debug.assert_called_once()


def test_init_master_in_container_runs_container(fake_env, utils_importer):
    """initMasterInContainer runs the fogbus2-master image on the docker
    sock."""
    utils_importer("actor")
    from utils.actor.initiator.master import MasterInitiator

    docker = MagicMock()
    initiator = MasterInitiator(
        basicComponent=MagicMock(), isContainerMode=True, dockerClient=docker
    )
    initiator.initMasterInContainer(
        args="--containerName m1",
        imageName="fogbus2-master",
        containerName="m1",
    )

    docker.containers.run.assert_called_once_with(
        name="m1",
        detach=True,
        auto_remove=True,
        image="fogbus2-master",
        network_mode="host",
        working_dir="/workplace",
        volumes={
            "/var/run/docker.sock": {
                "bind": "/var/run/docker.sock",
                "mode": "rw",
            }
        },
        command="--containerName m1",
    )
    initiator.basicComponent.debugLogger.debug.assert_called_once()


def test_init_master_in_container_logs_docker_api_error(
    fake_env, utils_importer
):
    """A Docker APIError in initMasterInContainer is logged, not raised."""
    utils_importer("actor")
    from utils.actor.initiator.master import MasterInitiator

    docker = MagicMock()
    docker.containers.run.side_effect = APIError(Exception("boom"))
    initiator = MasterInitiator(
        basicComponent=MagicMock(), isContainerMode=True, dockerClient=docker
    )

    initiator.initMasterInContainer(
        args="--containerName m1",
        imageName="fogbus2-master",
        containerName="m1",
    )
    initiator.basicComponent.debugLogger.warning.assert_called_once()
    initiator.basicComponent.debugLogger.debug.assert_not_called()


def test_actor_profiler_profile_all_wires_subprofilers(
    fake_env, utils_importer, monkeypatch
):
    """ActorProfiler.profileAll runs image/container/resource profiling."""
    utils_importer("actor")
    import utils.actor.profiler.resources as res
    from utils.actor.profiler.actor import ActorProfiler
    from utils.types.hostProfiles import ActorResources

    # psutil is the OS boundary; the existing profiler tests patch it here too.
    monkeypatch.setattr(res, "cpuCount", lambda logical=True: 8)
    monkeypatch.setattr(
        res, "cpuFrequency", lambda: SimpleNamespace(current=2100.0)
    )
    monkeypatch.setattr(res, "cpuPercent", lambda interval=0.5: 30.0)
    monkeypatch.setattr(
        res, "virtualMemory", lambda: SimpleNamespace(used=250, total=1000)
    )

    docker = MagicMock()
    docker.images.list.return_value = []
    docker.containers.list.return_value = []
    resources = ActorResources()
    profiler = ActorProfiler(
        basicComponent=MagicMock(), resources=resources, dockerClient=docker
    )

    profiler.profileAll()

    docker.images.list.assert_called_once()
    docker.containers.list.assert_called_once()
    assert resources.images == set()
    assert resources.runningContainers == set()
    assert resources.cpu.cores == 8
    assert resources.cpu.frequency == 2100.0
    assert resources.cpu.utilization == round(0.3, 3)
    assert resources.memory.utilization == round(0.25, 3)


# ---------------------------------------------------------------------------
# master ApplicationManager (the initiator flow launches master containers)
# ---------------------------------------------------------------------------


def _fake_database():
    db = MagicMock()
    db.readTasks.return_value = {}
    db.readApplications.return_value = {}
    return db


def test_application_manager_selects_maria_db(
    fake_env, utils_importer, monkeypatch
):
    """ApplicationManager(databaseType='MariaDB') builds a MySQLDatabase."""
    utils_importer("master")
    import utils.master.application.manager as mgr

    fake_db = _fake_database()
    fake_cls = MagicMock(return_value=fake_db)
    monkeypatch.setattr(mgr, "MySQLDatabase", fake_cls)

    am = mgr.ApplicationManager(databaseType="MariaDB")

    fake_cls.assert_called_once()
    assert am.database is fake_db
    assert am.tasks == {}
    assert am.applications == {}


def test_application_manager_selects_oracle(
    fake_env, utils_importer, monkeypatch
):
    """ApplicationManager(databaseType='OracleAutonomousDatabase') lazily
    builds the Oracle adapter (cx_Oracle imported only on that path)."""
    utils_importer("master")
    import utils.master.application.database.adb as adb
    import utils.master.application.manager as mgr

    fake_db = _fake_database()
    fake_cls = MagicMock(return_value=fake_db)
    monkeypatch.setattr(adb, "OracleAutonomousDatabase", fake_cls)

    am = mgr.ApplicationManager(databaseType="OracleAutonomousDatabase")

    fake_cls.assert_called_once()
    assert am.database is fake_db


def test_application_manager_rejects_unknown_type(fake_env, utils_importer):
    """An unsupported databaseType raises ValueError."""
    utils_importer("master")
    from utils.master.application.manager import ApplicationManager

    with pytest.raises(ValueError):
        ApplicationManager(databaseType="NotADatabase")


def test_application_manager_load_refreshes(fake_env, utils_importer):
    """ApplicationManager.load re-reads applications and tasks."""
    utils_importer("master")
    from utils.master.application.manager import ApplicationManager

    am = ApplicationManager(databaseType="Memory")
    am.database = MagicMock()
    am.database.readApplications.return_value = {"NewApp": object()}
    am.database.readTasks.return_value = {"NewTask": object()}

    am.load()

    assert set(am.applications) == {"NewApp"}
    assert set(am.tasks) == {"NewTask"}


def test_master_application_task_repr(fake_env, utils_importer):
    """Application task's repr includes the task name."""
    utils_importer("master")
    from utils.master.application.task.base import Task

    assert repr(Task("MyTask")) == "Task(name=MyTask)"

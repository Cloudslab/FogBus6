"""Actor entry point: argument parsing, init wiring, and the run helpers.

actor.py is an entry-point module (no ``utils/`` prefix), so it is imported by
temporarily putting ``containers/actor/sources`` on ``sys.path``. The blocking
pieces (BasicComponent construction, docker, PeriodicTaskRunner's background
threads) are the external boundaries and are mocked; the wiring, arg parsing
and message-building helpers are exercised for real.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

SOURCES = (
    Path(__file__).resolve().parent.parent.parent
    / "containers"
    / "actor"
    / "sources"
)


def _import_actor(utils_importer):
    """Load actor's utils copy, then import the actor entry-point module."""
    utils_importer("actor")
    sys.modules.pop("actor", None)
    sys.path.insert(0, str(SOURCES))
    try:
        import actor

        return actor
    finally:
        sys.path.remove(str(SOURCES))


def _run_main_tail(actor, mocks):
    """Execute the ``if __name__ == '__main__'`` block of actor.py.

    The block cannot run on normal import, so the guarded body is extracted,
    dedented and exec'd against the real module globals. It is padded back to
    the real file's line numbers and compiled against ``actor.__file__`` so
    coverage attributes the executed lines to actor.py. ``parseArg``/``Actor``
    are swapped for fakes (mocks) supplied by the test.
    """
    lines = Path(actor.__file__).read_text().splitlines()
    marker = next(
        i
        for i, line in enumerate(lines, 1)
        if line == "if __name__ == '__main__':"
    )
    body = textwrap.dedent("\n".join(lines[marker:]))
    padded = "\n" * marker + body
    for name, value in mocks.items():
        setattr(actor, name, value)
    exec(compile(padded, actor.__file__, "exec"), actor.__dict__)
    for name in mocks:
        actor.__dict__.pop(name, None)


# ---------------------------------------------------------------------------
# parseArg
# ---------------------------------------------------------------------------


def test_parse_arg_defaults(fake_env, utils_importer, monkeypatch):
    actor = _import_actor(utils_importer)
    monkeypatch.setattr(sys, "argv", ["actor.py"])
    args = actor.parseArg()
    assert args.bindIP is None
    assert args.bindPort == 0
    assert args.masterIP is None
    assert args.masterPort == 0
    assert args.containerName == ""
    assert args.verbose == 10
    # default '' is run through type=bool -> bool('') is False
    assert args.enableTLS is False
    assert args.certFile == ""
    assert args.keyFile == ""
    assert args.domainName == "fogbus2"
    assert args.enableOverlay is False


def test_parse_arg_full_options(fake_env, utils_importer, monkeypatch):
    actor = _import_actor(utils_importer)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "actor.py",
            "--bindIP",
            "10.0.0.1",
            "--bindPort",
            "6000",
            "--masterIP",
            "10.0.0.2",
            "--masterPort",
            "5000",
            "--containerName",
            "Actor_1",
            "--verbose",
            "20",
            "--enableTLS",
            "True",
            "--certFile",
            "/certs/c.crt",
            "--keyFile",
            "/certs/k.key",
            "--domainName",
            "fogbus2",
            "--enableOverlay",
            "True",
        ],
    )
    args = actor.parseArg()
    assert args.bindIP == "10.0.0.1"
    assert args.bindPort == 6000
    assert args.masterIP == "10.0.0.2"
    assert args.masterPort == 5000
    assert args.containerName == "Actor_1"
    assert args.verbose == 20
    assert args.enableTLS is True
    assert args.certFile == "/certs/c.crt"
    assert args.keyFile == "/certs/k.key"
    assert args.domainName == "fogbus2"
    # argparse bool(): any non-empty string is truthy, so --enableOverlay
    # True (and even "False") converts to True. Characterization of existing
    # behavior.
    assert args.enableOverlay is True


def test_parse_arg_bare_enable_overlay_is_none(
    fake_env, utils_importer, monkeypatch
):
    actor = _import_actor(utils_importer)
    monkeypatch.setattr(sys, "argv", ["actor.py", "--enableOverlay"])
    args = actor.parseArg()
    assert args.enableOverlay is None


def test_parse_arg_invalid_port_type_exits(
    fake_env, utils_importer, monkeypatch
):
    actor = _import_actor(utils_importer)
    monkeypatch.setattr(sys, "argv", ["actor.py", "--bindPort", "not-an-int"])
    with pytest.raises(SystemExit):
        actor.parseArg()


def test_parse_arg_unknown_option_exits(fake_env, utils_importer, monkeypatch):
    actor = _import_actor(utils_importer)
    monkeypatch.setattr(sys, "argv", ["actor.py", "--bogus"])
    with pytest.raises(SystemExit):
        actor.parseArg()


# ---------------------------------------------------------------------------
# Actor.__init__ wiring
# ---------------------------------------------------------------------------


def test_constructor_wires_subcomponents(fake_env, utils_importer, monkeypatch):
    actor = _import_actor(utils_importer)
    bc = MagicMock()
    bc.master.addr = ("", 0)  # empty master -> discovery branch
    rd = MagicMock()
    cm = MagicMock()
    cm.isContainerMode = True
    profiler = MagicMock()
    initiator = MagicMock()
    handler = MagicMock()
    runner = MagicMock()

    # keep the mock *classes* so call assertions survive the `with` exit
    basic_cls = MagicMock(return_value=bc)
    discovery_cls = MagicMock(return_value=rd)
    container_cls = MagicMock(return_value=cm)
    profiler_cls = MagicMock(return_value=profiler)
    initiator_cls = MagicMock(return_value=initiator)
    handler_cls = MagicMock(return_value=handler)
    runner_cls = MagicMock(return_value=runner)

    with (
        patch.object(actor, "BasicComponent", basic_cls),
        patch.object(actor, "ResourcesDiscovery", discovery_cls),
        patch.object(actor, "ContainerManager", container_cls),
        patch.object(actor, "ActorProfiler", profiler_cls),
        patch.object(actor, "Initiator", initiator_cls),
        patch.object(actor, "ActorMessageHandler", handler_cls),
        patch.object(actor, "PeriodicTaskRunner", runner_cls),
    ):
        a = actor.Actor(
            addr=("127.0.0.1", 6000),
            masterAddr=("10.0.0.2", 5000),
            logLevel=10,
            containerName="Actor_1",
            enableTLS=True,
            certFile="/certs/c.crt",
            keyFile="/certs/k.key",
            domainName="fogbus2",
            enableOverlay=True,
        )

    assert a.basicComponent is bc
    assert a.resourcesDiscovery is rd
    assert a.containerManager is cm
    assert a.profiler is profiler
    assert a.initiator is initiator
    assert a.messageHandler is handler
    assert a.periodicTaskRunner is runner
    assert a.currPath == str(Path.cwd().resolve())

    basic_cls.assert_called_once()
    call_kwargs = basic_cls.call_args.kwargs
    assert call_kwargs["role"].name == "ACTOR"
    assert call_kwargs["addr"] == ("127.0.0.1", 6000)
    assert call_kwargs["masterAddr"] == ("10.0.0.2", 5000)
    assert call_kwargs["ignoreSocketError"] is True

    # empty master addr -> discovery ran, and ports checked in both cases
    rd.discoverAndCommunicate.assert_called_once_with(
        targetRole=actor.ComponentRole.MASTER, isNotSetInArgs=True
    )
    rd.checkPorts.assert_called_once()

    discovery_cls.assert_called_once_with(basicComponent=bc)
    container_cls.assert_called_once_with(
        basicComponent=bc, containerName="Actor_1", enableOverlay=True
    )
    profiler_cls.assert_called_once_with(
        basicComponent=bc, dockerClient=cm.dockerClient
    )
    initiator_cls.assert_called_once_with(
        basicComponent=bc,
        isContainerMode=True,
        dockerClient=cm.dockerClient,
        cpu=profiler.resources.cpu,
    )
    handler_cls.assert_called_once_with(
        resourcesDiscovery=rd,
        containerManager=cm,
        basicComponent=bc,
        initiator=initiator,
        profiler=profiler,
    )
    # preparePeriodTasks() is real: two tasks with default 2.0s heartbeat and 1800s image sync
    assert runner_cls.call_args.kwargs["basicComponent"] is bc
    periodicTasks = runner_cls.call_args.kwargs["periodicTasks"]
    assert periodicTasks[0] == (a.uploadResources, 2.0)
    assert periodicTasks[1] == (a.uploadImages, 1800)


def test_constructor_skips_discovery_when_master_set(fake_env, utils_importer):
    actor = _import_actor(utils_importer)
    bc = MagicMock()
    bc.master.addr = ("10.0.0.2", 5000)  # non-empty master
    rd = MagicMock()

    with (
        patch.object(actor, "BasicComponent", return_value=bc),
        patch.object(actor, "ResourcesDiscovery", return_value=rd),
        patch.object(actor, "ContainerManager", return_value=MagicMock()),
        patch.object(actor, "ActorProfiler", return_value=MagicMock()),
        patch.object(actor, "Initiator", return_value=MagicMock()),
        patch.object(actor, "ActorMessageHandler", return_value=MagicMock()),
        patch.object(actor, "PeriodicTaskRunner", return_value=MagicMock()),
    ):
        _ = actor.Actor(addr=("127.0.0.1", 6000), masterAddr=("10.0.0.2", 5000))

    rd.discoverAndCommunicate.assert_not_called()
    rd.checkPorts.assert_called_once()


# ---------------------------------------------------------------------------
# Actor instance methods (init skipped via object.__new__)
# ---------------------------------------------------------------------------


def _new_actor(actor, **attrs):
    a = object.__new__(actor.Actor)
    for name, value in attrs.items():
        setattr(a, name, value)
    return a


def test_discover_if_unset_uses_discovery_when_master_empty(
    fake_env, utils_importer
):
    actor = _import_actor(utils_importer)
    from utils.types import Component, ComponentRole

    rd = MagicMock()
    a = _new_actor(
        actor,
        basicComponent=SimpleNamespace(
            master=Component(addr=("", 0), role=ComponentRole.MASTER)
        ),
        resourcesDiscovery=rd,
    )
    a.discoverIfUnset()
    rd.discoverAndCommunicate.assert_called_once_with(
        targetRole=ComponentRole.MASTER, isNotSetInArgs=True
    )
    rd.checkPorts.assert_called_once()


def test_discover_if_unset_skips_discovery_when_master_set(
    fake_env, utils_importer
):
    actor = _import_actor(utils_importer)
    from utils.types import Component, ComponentRole

    rd = MagicMock()
    a = _new_actor(
        actor,
        basicComponent=SimpleNamespace(
            master=Component(addr=("10.0.0.2", 5000), role=ComponentRole.MASTER)
        ),
        resourcesDiscovery=rd,
    )
    a.discoverIfUnset()
    rd.discoverAndCommunicate.assert_not_called()
    rd.checkPorts.assert_called_once()


def test_run_calls_register(fake_env, utils_importer):
    actor = _import_actor(utils_importer)
    a = _new_actor(actor)
    a.register = MagicMock()
    a.run()
    a.register.assert_called_once_with()


def test_prepare_period_tasks(fake_env, utils_importer):
    actor = _import_actor(utils_importer)
    a = _new_actor(actor)
    tasks = a.preparePeriodTasks()
    assert tasks[0][0] == a.uploadResources
    assert tasks[0][1] == 2.0
    assert tasks[1][0] == a.uploadImages
    assert tasks[1][1] == 1800


def test_upload_resources_profiles_and_sends(fake_env, utils_importer):
    actor = _import_actor(utils_importer)
    from utils.types import MessageSubType, MessageType

    profiler = MagicMock()
    profiler.resources.toDict.return_value = {"cpu": 4}
    master = MagicMock()
    bc = MagicMock()
    bc.master = master
    a = _new_actor(actor, profiler=profiler, basicComponent=bc)
    a.uploadResources()

    profiler.profileAll.assert_called_once_with()
    bc.sendMessage.assert_called_once()
    kwargs = bc.sendMessage.call_args.kwargs
    assert kwargs["messageType"] == MessageType.LOG
    assert kwargs["messageSubType"] == MessageSubType.HOST_RESOURCES
    assert kwargs["destination"] is master
    assert kwargs["data"]["actorResources"] == {"cpu": 4}
    assert "cgroupV2" in kwargs["data"]
    assert isinstance(kwargs["data"]["localActiveExecutors"], int)


def test_upload_resources_reaps_exited_executors_via_initiator(
    fake_env, utils_importer
):
    actor = _import_actor(utils_importer)

    profiler = MagicMock()
    profiler.resources.toDict.return_value = {"cpu": 4}
    initiator = MagicMock()
    initiator.reapExitedExecutors.return_value = 3
    bc = MagicMock()
    bc.master = MagicMock()
    a = _new_actor(
        actor, profiler=profiler, basicComponent=bc, initiator=initiator
    )
    a.uploadResources()

    initiator.reapExitedExecutors.assert_called_once_with()
    profiler.profileAll.assert_called_once_with()
    bc.sendMessage.assert_called_once()


def test_upload_images_sends_container_state(fake_env, utils_importer):
    actor = _import_actor(utils_importer)
    from utils.types import MessageSubType, MessageType

    profiler = MagicMock()
    # ordered iterables so the produced lists are deterministic
    profiler.resources.images = ["cloudslab/task:1.0", "alpine:3.14"]
    profiler.resources.runningContainers = ["te1", "te2"]
    master = MagicMock()
    bc = MagicMock()
    bc.master = master
    a = _new_actor(actor, profiler=profiler, basicComponent=bc)
    a.uploadImages()

    bc.sendMessage.assert_called_once_with(
        messageType=MessageType.LOG,
        messageSubType=MessageSubType.CONTAINER_IMAGES_AND_RUNNING_CONTAINERS,
        data={
            "images": ["cloudslab/task:1.0", "alpine:3.14"],
            "runningContainers": ["te1", "te2"],
        },
        destination=master,
    )


def test_register_sends_registration(fake_env, utils_importer):
    actor = _import_actor(utils_importer)
    from utils.types import MessageSubType, MessageType

    profiler = MagicMock()
    profiler.resources.toDict.return_value = {"cpu": 4}
    master = MagicMock()
    bc = MagicMock()
    bc.master = master
    bc.domainName = "fogbus2"
    a = _new_actor(actor, profiler=profiler, basicComponent=bc)
    a.register()

    profiler.profileAll.assert_called_once_with()
    assert bc.debugLogger.info.call_count == 2
    from utils.config import ConfigActor

    bc.sendMessage.assert_called_once_with(
        messageType=MessageType.REGISTRATION,
        messageSubType=MessageSubType.REGISTER,
        destination=master,
        # The tier travels with the registration so the master's residency
        # masks can match it.
        data={
            "actorResources": {"cpu": 4},
            "domainName": "fogbus2",
            "tier": ConfigActor.tier,
        },
    )


def test_register_oserror_terminates(fake_env, utils_importer, monkeypatch):
    actor = _import_actor(utils_importer)
    from utils.types import MessageType

    profiler = MagicMock()
    bc = MagicMock()
    bc.master = MagicMock()
    bc.master.addr = ("10.0.0.2", 5000)
    bc.sendMessage.side_effect = OSError("cannot reach master")
    terminate = MagicMock()
    monkeypatch.setattr(actor, "terminate", terminate)
    a = _new_actor(actor, profiler=profiler, basicComponent=bc)

    a.register()

    bc.sendMessage.assert_called_once()
    assert (
        bc.sendMessage.call_args.kwargs["messageType"]
        == MessageType.REGISTRATION
    )
    bc.debugLogger.error.assert_called_once()
    terminate.assert_called_once_with()


# ---------------------------------------------------------------------------
# __main__ block
# ---------------------------------------------------------------------------


class _ActorRecorder:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def run(self):
        self.ran = True


def test_main_block_constructs_and_runs(fake_env, utils_importer, monkeypatch):
    actor = _import_actor(utils_importer)
    args = SimpleNamespace(
        bindIP="10.0.0.1",
        bindPort=6000,
        masterIP="10.0.0.2",
        masterPort=5000,
        containerName="Actor_1",
        verbose=20,
        enableTLS=True,
        certFile="/certs/c.crt",
        keyFile="/certs/k.key",
        domainName="fogbus2",
        enableOverlay=False,
    )
    monkeypatch.setattr(actor, "parseArg", lambda: args)
    monkeypatch.setattr(actor, "Actor", _ActorRecorder)

    _run_main_tail(actor, {})

    recorder = actor.__dict__.get("actor_")
    assert recorder is not None
    assert recorder.kwargs == {
        "addr": ("10.0.0.1", 6000),
        "masterAddr": ("10.0.0.2", 5000),
        "containerName": "Actor_1",
        "logLevel": 20,
        "enableTLS": True,
        "certFile": "/certs/c.crt",
        "keyFile": "/certs/k.key",
        "domainName": "fogbus2",
        "enableOverlay": False,
    }
    assert recorder.ran is True

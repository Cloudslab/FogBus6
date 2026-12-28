"""TaskExecutor entry point: argument parsing, init wiring, run helpers and
the __main__ childrenTaskTokens normalization.

taskExecutor.py is an entry-point module (no ``utils/`` prefix), so it is
imported by temporarily putting ``containers/taskExecutor/sources`` on
``sys.path``. BasicComponent construction and PeriodicTaskRunner's background
threads are external boundaries and are mocked; the task registry, profiler,
registration manager and message-building helpers run for real.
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
    / "taskExecutor"
    / "sources"
)


def _import_task_executor(utils_importer):
    """Load taskExecutor's utils copy, then import the entry-point module."""
    utils_importer("taskExecutor")
    sys.modules.pop("taskExecutor", None)
    sys.path.insert(0, str(SOURCES))
    try:
        import taskExecutor

        return taskExecutor
    finally:
        sys.path.remove(str(SOURCES))


def _run_main_tail(te, mocks):
    """Execute the ``if __name__ == '__main__'`` block of taskExecutor.py.

    The block cannot run on normal import, so the guarded body is extracted,
    dedented and exec'd against the real module globals. It is padded back to
    the real file's line numbers and compiled against ``te.__file__`` so
    coverage attributes the executed lines to taskExecutor.py. ``parseArg`` /
    ``TaskExecutor`` are swapped for fakes (mocks) supplied by the test.
    """
    lines = Path(te.__file__).read_text().splitlines()
    marker = next(
        i
        for i, line in enumerate(lines, 1)
        if line == "if __name__ == '__main__':"
    )
    body = textwrap.dedent("\n".join(lines[marker:]))
    padded = "\n" * marker + body
    for name, value in mocks.items():
        setattr(te, name, value)
    exec(compile(padded, te.__file__, "exec"), te.__dict__)
    for name in mocks:
        te.__dict__.pop(name, None)


# ---------------------------------------------------------------------------
# parseArg
# ---------------------------------------------------------------------------

_FULL_ARGS = [
    "taskExecutor.py",
    "--bindIP",
    "10.0.0.1",
    "--bindPort",
    "7000",
    "--network",
    "net1",
    "--masterIP",
    "10.0.0.2",
    "--masterPort",
    "5000",
    "--userID",
    "u1",
    "--taskName",
    "NaiveFormula0",
    "--taskToken",
    "tok0",
    "--childrenTaskTokens",
    "tok1,tok2",
    "--actorID",
    "a1",
    "--totalCPUCores",
    "8",
    "--cpuFrequency",
    "2400.0",
    "--verbose",
    "20",
    "--containerName",
    "TE_1",
    "--networkName",
    "net1",
    "--enableTLS",
    "True",
    "--certFile",
    "/c/c.crt",
    "--keyFile",
    "/c/k.key",
    "--domainName",
    "fogbus2",
]


def test_parse_arg_full(fake_env, utils_importer, monkeypatch):
    te = _import_task_executor(utils_importer)
    monkeypatch.setattr(sys, "argv", _FULL_ARGS)
    args = te.parseArg()
    assert args.bindIP == "10.0.0.1"
    assert args.bindPort == 7000
    assert args.network == "net1"
    assert args.masterIP == "10.0.0.2"
    assert args.masterPort == 5000
    assert args.userID == "u1"
    assert args.taskName == "NaiveFormula0"
    assert args.taskToken == "tok0"
    assert args.childrenTaskTokens == "tok1,tok2"
    assert args.actorID == "a1"
    assert args.totalCPUCores == 8
    assert args.cpuFrequency == 2400.0
    assert args.verbose == 20
    assert args.containerName == "TE_1"
    assert args.networkName == "net1"
    assert args.enableTLS is True
    assert args.certFile == "/c/c.crt"
    assert args.keyFile == "/c/k.key"
    assert args.domainName == "fogbus2"


def test_parse_arg_defaults(fake_env, utils_importer, monkeypatch):
    te = _import_task_executor(utils_importer)
    monkeypatch.setattr(sys, "argv", _FULL_ARGS)
    args = te.parseArg()
    assert args.bindPort == 7000  # explicit value, not the default
    assert args.verbose == 20
    assert args.containerName == "TE_1"
    assert args.networkName == "net1"
    assert args.domainName == "fogbus2"


def test_parse_arg_bare_succeeds_with_defaults(
    fake_env, utils_importer, monkeypatch
):
    # no option carries required=True; a bare invocation parses to defaults
    te = _import_task_executor(utils_importer)
    monkeypatch.setattr(sys, "argv", ["taskExecutor.py"])
    args = te.parseArg()
    assert args.bindIP is None
    assert args.bindPort == 0
    assert args.network is None
    assert args.masterIP is None
    assert args.masterPort is None
    assert args.userID is None
    assert args.taskName is None
    assert args.taskToken is None
    assert args.childrenTaskTokens is None
    assert args.actorID is None
    assert args.totalCPUCores is None
    assert args.cpuFrequency is None
    assert args.verbose == 10
    assert args.containerName == ""
    assert args.networkName == ""
    assert args.enableTLS is None
    assert args.certFile == ""
    assert args.keyFile == ""
    assert args.domainName == "fogbus2"


def test_parse_arg_invalid_int_exits(fake_env, utils_importer, monkeypatch):
    te = _import_task_executor(utils_importer)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "taskExecutor.py",
            "--bindIP",
            "1.2.3.4",
            "--network",
            "net1",
            "--masterIP",
            "1.2.3.4",
            "--masterPort",
            "5000",
            "--userID",
            "u1",
            "--taskName",
            "t",
            "--taskToken",
            "tok",
            "--childrenTaskTokens",
            "None",
            "--actorID",
            "a1",
            "--totalCPUCores",
            "not-an-int",
            "--cpuFrequency",
            "2400.0",
        ],
    )
    with pytest.raises(SystemExit):
        te.parseArg()


def test_parse_arg_unknown_option_exits(fake_env, utils_importer, monkeypatch):
    te = _import_task_executor(utils_importer)
    monkeypatch.setattr(sys, "argv", _FULL_ARGS + ["--bogus"])
    with pytest.raises(SystemExit):
        te.parseArg()


# ---------------------------------------------------------------------------
# TaskExecutor.__init__ wiring
# ---------------------------------------------------------------------------


def test_constructor_valid_task_wires_components(fake_env, utils_importer):
    te = _import_task_executor(utils_importer)
    import threading

    bc = MagicMock()
    # explicit mock *classes* so call assertions survive the `with` exit
    basic_cls = MagicMock(return_value=bc)
    runner_cls = MagicMock()
    with (
        patch.object(te, "BasicComponent", basic_cls),
        patch.object(te, "PeriodicTaskRunner", runner_cls),
    ):
        ex = te.TaskExecutor(
            addr=("127.0.0.1", 7000),
            masterAddr=("10.0.0.2", 5000),
            userID="u1",
            taskName="NaiveFormula0",
            taskToken="tok0",
            childTaskTokens=["tok1", "tok2"],
            actorID="a1",
            totalCPUCores=8,
            cpuFreq=2400.0,
            containerName="TE_1",
            networkName="net1",
            logLevel=10,
        )

    assert ex.basicComponent is bc
    # real initTask() registry resolved the name
    assert ex.task.taskName == "NaiveFormula0"
    assert ex.containerName == "TE_1"
    assert ex.networkName == "net1"
    # real RegistrationManager
    assert ex.registrationManager.userID == "u1"
    assert ex.registrationManager.actorID == "a1"
    assert ex.registrationManager.taskName == "NaiveFormula0"
    assert ex.registrationManager.taskToken == "tok0"
    assert ex.registrationManager.childrenTaskTokens == ["tok1", "tok2"]
    # real ContainerManager; containerName set -> container mode
    assert ex.containerManager.isContainerMode is True
    assert ex.containerManager.containerName == "TE_1"
    assert ex.containerManager.networkName == "net1"
    # real ResourcesProfiler wired to the task's median-processing resources
    assert ex.profiler.resources is ex.task.medianProcessingTime.resources
    assert isinstance(ex.resetEvent, threading.Event)
    # real TaskExecutorMessageHandler
    assert ex.messageHandler.task is ex.task
    assert ex.messageHandler.basicComponent is bc
    # preparePeriodTasks() is real: two tasks with fixed periods
    assert runner_cls.call_args.kwargs["basicComponent"] is bc
    periodicTasks = runner_cls.call_args.kwargs["periodicTasks"]
    assert periodicTasks[0] == (ex.uploadMedianProcessTime, 30)
    assert periodicTasks[1] == (ex.updateResources, 60)

    basic_cls.assert_called_once()
    kwargs = basic_cls.call_args.kwargs
    assert kwargs["role"].name == "TASK_EXECUTOR"
    assert kwargs["addr"] == ("127.0.0.1", 7000)
    assert kwargs["masterAddr"] == ("10.0.0.2", 5000)


def test_constructor_invalid_task_terminates(
    fake_env, utils_importer, monkeypatch
):
    te = _import_task_executor(utils_importer)
    bc = MagicMock()
    terminate = MagicMock()
    monkeypatch.setattr(te, "terminate", terminate)
    with patch.object(te, "BasicComponent", return_value=bc):
        ex = te.TaskExecutor(
            addr=("127.0.0.1", 7000),
            masterAddr=("10.0.0.2", 5000),
            userID="u1",
            taskName="NoSuchTask",
            taskToken="tok0",
            childTaskTokens=[],
            actorID="a1",
            totalCPUCores=8,
            cpuFreq=2400.0,
        )

    assert ex.task is None
    bc.debugLogger.error.assert_called_once_with(
        "TaskName invalid: %s", "NoSuchTask"
    )
    terminate.assert_called_once_with()
    # construction stopped before the rest of the wiring
    assert not hasattr(ex, "registrationManager")


# ---------------------------------------------------------------------------
# TaskExecutor instance methods (init skipped via object.__new__)
# ---------------------------------------------------------------------------


def _new_task_executor(te, **attrs):
    ex = object.__new__(te.TaskExecutor)
    for name, value in attrs.items():
        setattr(ex, name, value)
    return ex


def test_update_resources_profiles(fake_env, utils_importer):
    te = _import_task_executor(utils_importer)
    profiler = MagicMock()
    ex = _new_task_executor(te, profiler=profiler)
    ex.updateResources()
    profiler.profileResources.assert_called_once_with()


def test_upload_median_process_time_skips_when_zero(fake_env, utils_importer):
    te = _import_task_executor(utils_importer)
    task = te.initTask("NaiveFormula0")
    task.medianProcessingTime.processingTime = 0.0
    bc = MagicMock()
    ex = _new_task_executor(te, task=task, basicComponent=bc)
    ex.uploadMedianProcessTime()
    bc.sendMessage.assert_not_called()


def test_upload_median_process_time_sends(fake_env, utils_importer):
    te = _import_task_executor(utils_importer)
    task = te.initTask("NaiveFormula0")
    task.medianProcessingTime.processingTime = 3.5
    bc = MagicMock()
    bc.master = MagicMock()
    ex = _new_task_executor(te, task=task, basicComponent=bc)
    ex.uploadMedianProcessTime()

    bc.sendMessage.assert_called_once_with(
        messageType=te.MessageType.LOG,
        messageSubType=te.MessageSubType.MEDIAN_PROCESSING_TIME,
        data={"medianProcessTime": task.medianProcessingTime.toDict()},
        destination=bc.master,
    )
    payload = bc.sendMessage.call_args.kwargs["data"]["medianProcessTime"]
    assert payload["processingTime"] == 3.5
    assert payload["taskExecutorName"] == "NaiveFormula0"


def test_run_calls_register(fake_env, utils_importer):
    te = _import_task_executor(utils_importer)
    ex = _new_task_executor(te)
    ex.register = MagicMock()
    ex.run()
    ex.register.assert_called_once_with()


def test_register_sends_and_waits(fake_env, utils_importer):
    te = _import_task_executor(utils_importer)
    import threading

    bc = MagicMock()
    bc.master.addr = ("10.0.0.2", 5000)
    registered = threading.Event()
    registered.set()
    bc.isRegistered = registered
    rm = te.RegistrationManager(
        basicComponent=bc,
        userID="u1",
        actorID="a1",
        taskName="NaiveFormula0",
        taskToken="tok0",
        childrenTaskTokens=[],
        totalCPUCores=8,
        cpuFreq=2400.0,
    )
    ex = _new_task_executor(te, registrationManager=rm, basicComponent=bc)
    ex.register()

    bc.sendMessage.assert_called_once_with(
        messageType=te.MessageType.REGISTRATION,
        messageSubType=te.MessageSubType.REGISTER,
        data={
            "userID": "u1",
            "actorID": "a1",
            "taskName": "NaiveFormula0",
            "taskToken": "tok0",
            "domainName": bc.domainName,
            "bindAddr": list(bc.addr),
        },
        destination=bc.master,
    )
    assert registered.is_set()
    bc.debugLogger.debug.assert_called_once_with("Registered.")


def test_prepare_period_tasks(fake_env, utils_importer):
    te = _import_task_executor(utils_importer)
    ex = _new_task_executor(te)
    tasks = ex.preparePeriodTasks()
    assert tasks[0][0] == ex.uploadMedianProcessTime
    assert tasks[0][1] == 30
    assert tasks[1][0] == ex.updateResources
    assert tasks[1][1] == 60


# ---------------------------------------------------------------------------
# __main__ block
# ---------------------------------------------------------------------------


class _TaskExecutorRecorder:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def run(self):
        self.ran = True


def _base_args(**overrides):
    args = {
        "bindIP": "10.0.0.1",
        "bindPort": 7000,
        "network": "net1",
        "masterIP": "10.0.0.2",
        "masterPort": 5000,
        "userID": "u1",
        "taskName": "NaiveFormula0",
        "taskToken": "tok0",
        "childrenTaskTokens": "None",
        "actorID": "a1",
        "totalCPUCores": 8,
        "cpuFrequency": 2400.0,
        "verbose": 20,
        "containerName": "TE_1",
        "networkName": "net1",
        "enableTLS": True,
        "certFile": "/c/c.crt",
        "keyFile": "/c/k.key",
        "domainName": "fogbus2",
    }
    args.update(overrides)
    return SimpleNamespace(**args)


def _run_main(te, monkeypatch, args):
    monkeypatch.setattr(te, "parseArg", lambda: args)
    monkeypatch.setattr(te, "TaskExecutor", _TaskExecutorRecorder)
    _run_main_tail(te, {})
    return te.__dict__.get("taskExecutor_")


def test_main_block_children_none(fake_env, utils_importer, monkeypatch):
    te = _import_task_executor(utils_importer)
    recorder = _run_main(te, monkeypatch, _base_args(childrenTaskTokens="None"))
    assert recorder is not None
    assert recorder.kwargs["childTaskTokens"] == []
    assert recorder.ran is True


def test_main_block_children_csv(fake_env, utils_importer, monkeypatch):
    te = _import_task_executor(utils_importer)
    recorder = _run_main(
        te, monkeypatch, _base_args(childrenTaskTokens="tok1,tok2,tok3")
    )
    assert recorder.kwargs["childTaskTokens"] == ["tok1", "tok2", "tok3"]


def test_main_block_children_already_list(
    fake_env, utils_importer, monkeypatch
):
    te = _import_task_executor(utils_importer)
    recorder = _run_main(
        te, monkeypatch, _base_args(childrenTaskTokens=["x", "y"])
    )
    assert recorder.kwargs["childTaskTokens"] == ["x", "y"]


def test_main_block_wires_task_executor(fake_env, utils_importer, monkeypatch):
    te = _import_task_executor(utils_importer)
    recorder = _run_main(te, monkeypatch, _base_args())
    assert recorder.kwargs == {
        "containerName": "TE_1",
        "networkName": "net1",
        "addr": ("10.0.0.1", 7000),
        "masterAddr": ("10.0.0.2", 5000),
        "userID": "u1",
        "taskName": "NaiveFormula0",
        "taskToken": "tok0",
        "childTaskTokens": [],
        "actorID": "a1",
        "totalCPUCores": 8,
        "cpuFreq": 2400.0,
        "logLevel": 20,
        "enableTLS": True,
        "certFile": "/c/c.crt",
        "keyFile": "/c/k.key",
        "domainName": "fogbus2",
    }

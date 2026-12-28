"""User component logic: response-time upload, stop summary, actuator
factory."""

from __future__ import annotations

from time import time
from unittest.mock import MagicMock


def _user_instance():
    u = __import__("user").User.__new__(__import__("user").User)
    u.basicComponent = MagicMock()
    u.basicComponent.master = MagicMock()
    u.actuator = MagicMock()
    return u


def test_upload_median_response_time_early_return_when_zero(
    fake_env, utils_importer
):
    utils_importer("user")
    u = _user_instance()
    u.actuator.responseTime.median.return_value = 0
    u.uploadMedianResponseTime()
    u.basicComponent.sendMessage.assert_not_called()


def test_upload_median_response_time_sends_log(fake_env, utils_importer):
    utils_importer("user")
    u = _user_instance()
    u.actuator.responseTime.median.return_value = 42.0
    u.uploadMedianResponseTime()
    u.basicComponent.sendMessage.assert_called_once()
    sent = u.basicComponent.sendMessage.call_args.kwargs["data"]
    assert sent["responseTime"] == 42.0


def test_handle_stop_builds_summary(fake_env, utils_importer, monkeypatch):
    import os

    from utils.connection.message import MessageReceived
    from utils.types import (
        Component,
        ComponentRole,
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )
    from utils.user.messageHandler.handler import UserMessageHandler

    # UserMessageHandler.handleStop ends with terminate() (os._exit(0)); a real
    # call would kill the pytest process mid-suite with exit 0, truncating the
    # remaining tests and the pass-rate summary. No-op it for this test.
    monkeypatch.setattr(os, "_exit", lambda code: None)

    utils_importer("user")
    handler = UserMessageHandler.__new__(UserMessageHandler)
    handler.basicComponent = MagicMock()
    handler.actuator = MagicMock()
    handler.actuator.startTime = time() * 1000
    handler.actuator.appName = "NaiveFormula1"
    handler.actuator.responseTime.median.return_value = 10.0

    msg = MessageReceived(
        messageType=MessageType.TERMINATION,
        messageSubType=MessageSubType.STOP,
        messageSubSubType=MessageSubSubType.NONE,
        data={"reason": "No Reason", "packetSize": 100},
        source=Component(
            addr=("127.0.0.1", 1), role=ComponentRole.MASTER, componentID="m1"
        ),
    )
    handler.handleStop(msg)
    handler.basicComponent.debugLogger.info.assert_called_once()


def test_init_actuator_factory(fake_env, utils_importer):
    utils_importer("user")
    from utils.user.tools.initActuator import initActuator

    bc = MagicMock()
    assert initActuator("NaiveFormulaSerialized", bc) is not None
    assert initActuator("NaiveFormulaParallelized", bc) is not None
    assert initActuator("UnknownApp", bc) is None

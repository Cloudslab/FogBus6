"""ActorMessageHandler.canInitComponent thresholds (constructed via __new__)."""

from __future__ import annotations

from unittest.mock import MagicMock


def _handler(utils_importer):
    utils_importer("actor")
    from utils.actor.messageHandler.handler import ActorMessageHandler

    handler = ActorMessageHandler.__new__(ActorMessageHandler)
    handler.basicComponent = MagicMock()
    handler.profiler = MagicMock()
    return handler


def test_can_init_component_rejects_high_cpu(fake_env, utils_importer):
    handler = _handler(utils_importer)
    handler.profiler.resources.cpu.utilization = 0.9
    handler.profiler.resources.memory.utilization = 0.1
    assert handler.canInitComponent() is False


def test_can_init_component_rejects_high_memory(fake_env, utils_importer):
    handler = _handler(utils_importer)
    handler.profiler.resources.cpu.utilization = 0.1
    handler.profiler.resources.memory.utilization = 0.9
    assert handler.canInitComponent() is False


def test_can_init_component_accepts_low_utilization(fake_env, utils_importer):
    handler = _handler(utils_importer)
    handler.profiler.resources.cpu.utilization = 0.1
    handler.profiler.resources.memory.utilization = 0.1
    assert handler.canInitComponent() is True

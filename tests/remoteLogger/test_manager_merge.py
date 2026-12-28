"""RemoteLogger LoggerManager merge helpers (pure dict merging)."""

from __future__ import annotations


def _manager(utils_importer):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.manager import LoggerManager

    return LoggerManager.__new__(LoggerManager)


def test_merge_source_destination(fake_env, utils_importer):
    manager = _manager(utils_importer)
    target = {}
    # production calls these as self._mergeSourceDestination(self, ...) because
    # the SynchronizedAttribute decorator does not bind self on instance access
    manager._mergeSourceDestination(
        manager, {"s": {"d": 1.0}}, target, attributeName="allSourceDestination"
    )
    assert target == {"s": {"d": 1.0}}
    manager._mergeSourceDestination(
        manager,
        {"s": {"d2": 2.0}},
        target,
        attributeName="allSourceDestination",
    )
    assert target == {"s": {"d": 1.0, "d2": 2.0}}


def test_merge_images(fake_env, utils_importer):
    manager = _manager(utils_importer)
    manager.images = {"a": 1}
    manager._mergeImages(manager, {"b": 2}, attributeName="images")
    assert manager.images == {"a": 1, "b": 2}

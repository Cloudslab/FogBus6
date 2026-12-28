"""remoteLogger's logger MemoryDatabase + manager selection."""

from __future__ import annotations

from unittest.mock import MagicMock


def test_remote_logger_manager_selects_memory(fake_env, utils_importer):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.manager import LoggerManager

    lm = LoggerManager(basicComponent=MagicMock(), databaseType="Memory")
    assert type(lm.database).__name__ == "MemoryDatabase"
    lm.systemPerformance.dataRate["s"] = {"d": 2.5}
    lm.saveAll()
    assert lm.database.readAllDataRate() == {"s": {"d": 2.5}}

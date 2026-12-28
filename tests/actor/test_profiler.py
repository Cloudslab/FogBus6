"""Actor ResourcesProfiler arithmetic (psutil patched at the module
boundary)."""

from __future__ import annotations

import types


def test_get_memory_utilization(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    import utils.actor.profiler.resources as res

    monkeypatch.setattr(
        res,
        "virtualMemory",
        lambda: types.SimpleNamespace(used=250, total=1000),
    )
    assert res.ResourcesProfiler.getMemoryUtilization() == 0.25


def test_get_cpu_frequency_fallback_when_none(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    import utils.actor.profiler.resources as res

    monkeypatch.setattr(res, "cpuFrequency", lambda: None)
    assert res.ResourcesProfiler.getCPUFrequency() == 2400.0


def test_get_cpu_utilization_scaled(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    import utils.actor.profiler.resources as res

    monkeypatch.setattr(res, "cpuPercent", lambda interval: 50.0)
    assert res.ResourcesProfiler.getCPUUtilization() == round(0.5, 3)

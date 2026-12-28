"""Actor TaskExecutorMonitor: container list / stat collection and result
gathering logic, run with fake queues that terminate the infinite loops.

Import discipline: every test calls `utils_importer("actor")` first so the
`utils.actor.taskExecutorMonitor` reference is actor's (not master's).
"""

from __future__ import annotations

from queue import Empty
from unittest.mock import MagicMock

import pytest


class _FakeQueue:
    """Queue stand-in whose get() raises Empty once drained, so the monitor's
    infinite loops terminate (the handler only catches Empty in one method)."""

    def __init__(self, items=None):
        self.items = list(items or [])
        self.puts = []

    def get(self):
        if not self.items:
            raise Empty()
        return self.items.pop(0)

    def put(self, item):
        self.puts.append(item)
        self.items.append(item)


def _monitor(utils_importer, numThreads=2):
    from utils.actor.taskExecutorMonitor import TaskExecutorMonitor

    return TaskExecutorMonitor(dockerClient=MagicMock(), numThreads=numThreads)


def test_init(fake_env, utils_importer):
    utils_importer("actor")
    dc = MagicMock()
    monitor = _monitor(utils_importer, numThreads=3)
    monitor.dockerClient = dc
    assert monitor.dockerClient is dc
    assert monitor._containerStatNumThreads == 3


def test_run_container_stat_spawns_threads(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    import utils.actor.taskExecutorMonitor as mon

    fake_thread = MagicMock()
    monkeypatch.setattr(mon, "threading", MagicMock())
    mon.threading.Thread = fake_thread

    monitor = _monitor(utils_importer, numThreads=2)
    monitor._runContainerStat()

    assert fake_thread.call_count == 4  # 1 list + 2 stat handlers + 1 gather
    targets = [c.kwargs["target"] for c in fake_thread.call_args_list]
    assert targets[0] == monitor._listContainers
    assert monitor._containerStatHandler in targets
    assert monitor._gatherResults in targets
    assert fake_thread.call_args_list[1].kwargs["name"] == "Handler-0"
    assert fake_thread.call_args_list[2].kwargs["name"] == "Handler-1"


def test_list_containers_puts_running(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    import utils.actor.taskExecutorMonitor as mon

    monitor = _monitor(utils_importer)
    queue = _FakeQueue()
    monitor._containers = queue
    # t=1000, then diffs: 1 (sleep branch), 31 (list), 62 (stop)
    times = iter([1000.0, 1001.0, 1031.0, 1062.0])
    monkeypatch.setattr(mon, "time", lambda: next(times))
    monkeypatch.setattr(mon, "sleep", lambda *a: None)
    c1 = MagicMock()
    c1.name = "c1"
    c2 = MagicMock()
    c2.name = "c2"
    monitor.dockerClient.runningContainers.list.side_effect = [
        [c1, c2],
        RuntimeError("stop"),
    ]

    with pytest.raises(RuntimeError):
        monitor._listContainers()

    assert queue.puts == [c1, c2]


def test_list_containers_handles_not_found(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    import utils.actor.taskExecutorMonitor as mon

    monitor = _monitor(utils_importer)
    monitor._containers = _FakeQueue()
    times = iter([1000.0, 1031.0, 1062.0])
    monkeypatch.setattr(mon, "time", lambda: next(times))
    monkeypatch.setattr(mon, "sleep", lambda *a: None)
    monitor.dockerClient.runningContainers.list.side_effect = [
        mon.docker.errors.NotFound("gone"),
        RuntimeError("stop"),
    ]

    with pytest.raises(RuntimeError):
        monitor._listContainers()


def _container(tags, name="c1", stats=None, stats_error=None):
    container = MagicMock()
    container.image.tags = tags
    container.name = name
    if stats_error is not None:
        container.stats.side_effect = stats_error
    else:
        container.stats.return_value = stats
    return container


def _stats():
    return {
        "cpu_stats": {
            "cpu_utilization": {"total_utilization": 80},
            "system_cpu_utilization": 200,
        },
        "precpu_stats": {
            "cpu_utilization": {"total_utilization": 20},
            "system_cpu_utilization": 100,
        },
        "memory_stats": {
            "utilization": 512,
            "max_utilization": 700,
            "limit": 1024,
        },
    }


def test_container_stat_handler_collects_stats(fake_env, utils_importer):
    utils_importer("actor")
    monitor = _monitor(utils_importer)
    no_tags = _container(tags=[])
    excluded = _container(tags=["actor:1.0"])
    good = _container(tags=["cloudslab/task:1.0"], name="te1", stats=_stats())
    broken = _container(
        tags=["cloudslab/task:1.0"], name="te2", stats_error=Exception("boom")
    )
    out = _FakeQueue()
    monitor._containerStats = out
    monitor._containers = _FakeQueue([no_tags, excluded, good, broken])

    with pytest.raises(Empty):
        monitor._containerStatHandler()

    assert len(out.puts) == 1
    name, resources = out.puts[0]
    assert name == "te1"
    assert resources["cpuUtilization"] == 60
    assert resources["systemCPUUtilization"] == 100
    assert resources["memoryUtilization"] == 512
    assert resources["peekMemoryUtilization"] == 700
    assert resources["maxMemory"] == 1024


def test_container_stat_handler_multiple_containers(fake_env, utils_importer):
    utils_importer("actor")
    monitor = _monitor(utils_importer)
    first = _container(tags=["cloudslab/a:1.0"], name="a1", stats=_stats())
    second = _container(tags=["cloudslab/b:1.0"], name="b1", stats=_stats())
    out = _FakeQueue()
    monitor._containerStats = out
    monitor._containers = _FakeQueue([first, second])

    with pytest.raises(Empty):
        monitor._containerStatHandler()

    assert [n for n, _ in out.puts] == ["a1", "b1"]


def test_gather_results(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    import utils.actor.taskExecutorMonitor as mon

    monitor = _monitor(utils_importer)
    monitor.resources = {}

    def fake_get():
        if len(monitor.resources) < 2:
            return (f"te{len(monitor.resources) + 1}", {"cpu": 1})
        raise Empty()

    queue = MagicMock()
    queue.get.side_effect = fake_get
    monitor._containerStats = queue
    sleeps = []

    def fake_sleep(secs):
        sleeps.append(secs)
        if len(sleeps) >= 2:
            raise RuntimeError("stop")

    monkeypatch.setattr(mon, "sleep", fake_sleep)

    with pytest.raises(RuntimeError):
        monitor._gatherResults()

    assert monitor.resources == {"te1": {"cpu": 1}, "te2": {"cpu": 1}}
    assert sleeps == [5, 5]

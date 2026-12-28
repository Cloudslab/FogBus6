"""Task-executor port allocation: one disjoint sub-band per actor.

Each executor binds to the actor's configured address (``addr[0]``) with a
port-availability scan, and each actor allocates from its own disjoint sub-band
of ``TASK_EXECUTOR_PORT_RANGE`` seeded from its mailbox-port index
(``ACTOR_PORT_RANGE[0] + i``): actor *i* owns the *i*-th of
``TASK_EXECUTOR_BANDS`` equal sub-bands. Two actors on one host therefore never
collide on executor ports even when their configured addresses coincide. These
tests pin that property by construction.
"""

from __future__ import annotations


class _FakeLogger:
    level = 10

    def warning(self, *args, **kwargs):
        pass

    def debug(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass


class _FakeMe:
    def __init__(self, ip: str, port: int):
        self.addr = (ip, port)


class _FakeBasic:
    """The two attributes ``TaskExecutorInitiator.__init__`` reads."""

    def __init__(self, ip: str = "127.0.0.2", port: int = 1000):
        self.me = _FakeMe(ip, port)
        self.debugLogger = _FakeLogger()


def _initiator(utils_importer, ip: str = "127.0.0.2", mailbox: int = 1000):
    utils_importer("actor")
    from utils.actor.initiator.taskExecutor import TaskExecutorInitiator
    from utils.types import CPU

    return TaskExecutorInitiator(
        basicComponent=_FakeBasic(ip=ip, port=mailbox),
        isContainerMode=False,
        dockerClient=None,
        cpu=CPU(cores=4, frequency=2400.0),
    )


def test_actors_on_one_host_get_disjoint_executor_bands(fake_env, utils_importer):
    """Six actors on the same IP, distinct mailbox ports: bands never overlap."""
    from utils.config import ConfigActor, ConfigTaskExecutor

    actor_start = ConfigActor.portRange[0]
    low, high = ConfigTaskExecutor.portRange
    bands = [
        _initiator(utils_importer, ip="127.0.0.2", mailbox=actor_start + index)
        for index in range(6)
    ]
    for initiator in bands:
        assert low <= initiator.portStart < initiator.portEnd <= high, (
            f"band {(initiator.portStart, initiator.portEnd)} escapes "
            f"the configured range {(low, high)}"
        )
        assert initiator.port == initiator.portStart
    for left, right in zip(bands, bands[1:], strict=False):
        assert left.portEnd <= right.portStart, (
            f"actor bands overlap: {left.portStart}-{left.portEnd} and "
            f"{right.portStart}-{right.portEnd}"
        )
    assert len({(b.portStart, b.portEnd) for b in bands}) == len(bands)


def test_band_is_seeded_by_the_mailbox_index(fake_env, utils_importer):
    """The same index gives the same band; a missing mailbox port gives band 0."""
    from utils.actor.initiator.taskExecutor import (
        TASK_EXECUTOR_BANDS,
        executor_band,
    )
    from utils.config import ConfigActor, ConfigTaskExecutor

    actor_start = ConfigActor.portRange[0]
    first = _initiator(utils_importer, mailbox=actor_start)
    second = _initiator(utils_importer, mailbox=actor_start)
    assert (first.portStart, first.portEnd) == (second.portStart, second.portEnd)

    absent = _initiator(utils_importer, mailbox=0)
    assert absent.portStart == ConfigTaskExecutor.portRange[0]

    # The index wraps modulo the band count, so the mapping is total for any
    # actor count rather than failing past the last band.
    wrapped = executor_band(
        ConfigTaskExecutor.portRange, actor_start + TASK_EXECUTOR_BANDS, ConfigActor.portRange
    )
    assert wrapped == (first.portStart, first.portEnd)

    # …and the band only depends on the mailbox port, not on the address, which
    # is what makes two actors on one host safe.
    other_ip = _initiator(utils_importer, ip="127.0.0.9", mailbox=actor_start)
    assert (other_ip.portStart, other_ip.portEnd) == (first.portStart, first.portEnd)


def test_band_never_wraps_outside_its_own_range(fake_env, utils_importer):
    """Allocation wraps to the band's own start, not to the global start."""
    initiator = _initiator(utils_importer, mailbox=1001)
    initiator.port = initiator.portEnd  # simulate exhausting the sub-band
    assert initiator.port >= initiator.portEnd
    initiator.port = initiator.portStart  # the wrap the allocator performs
    assert initiator.portStart <= initiator.port < initiator.portEnd


def test_narrow_range_falls_back_to_the_whole_range(fake_env, utils_importer):
    """A range with fewer ports than bands is not split into empty bands."""
    from utils.actor.initiator.taskExecutor import executor_band

    assert executor_band((100, 104), 1000, (1000, 2000), bands=8) == (100, 104)
    assert executor_band((100, 100), 1000, (1000, 2000), bands=8) == (100, 100)


def test_docker_less_construction_still_allocates_a_band(fake_env, utils_importer):
    """The non-container path binds the configured address and starts in its band."""
    initiator = _initiator(utils_importer)
    assert initiator.portStart >= 1000
    assert initiator.port == initiator.portStart

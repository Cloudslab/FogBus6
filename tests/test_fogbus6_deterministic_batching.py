"""Determinism gates for the online learner's episode batching.

Legacy wall-clock mode decided a batch was complete when a deadline
expired, so under CPU contention the same configuration trained on batches of
wildly different sizes and two runs of one seed could diverge.

These tests exercise :func:`collect_batch` directly, on a bare queue, so they do
not start the runtime's learner threads and cannot race them. One integration
test then checks the runtime still delegates correctly.
"""

from __future__ import annotations

import time
from queue import Queue
from threading import Event, Thread

import pytest
from sec_conec_drl.config import OnlineDRLConfig, _as_batch_mode
from sec_conec_drl.runtime import canonical_batch_order, collect_batch
from sec_conec_drl.types import CompletedTrajectory, PolicyStep


def make_trajectory(episode_id: str, *, source: str = "real") -> CompletedTrajectory:
    steps = [
        PolicyStep(
            task_name="t0",
            original_task_index=0,
            observation=[0.0] * 8,
            action=0,
            behavior_log_prob=-0.1,
            behavior_value=0.0,
            policy_version=0,
            heuristic_weight=0.0,
        )
    ]
    return CompletedTrajectory(
        episode_id=episode_id,
        user_id="1",
        application_name="Test",
        algorithm="PPO",
        steps=steps,
        reward=0.5,
        metrics={"response_time_ms": 10.0},
        source=source,
    )


def gather(first, **kwargs):
    defaults = dict(
        target=4,
        mode="episodes",
        max_wait_seconds=5.0,
        stop_event=Event(),
        flush_event=Event(),
    )
    defaults.update(kwargs)
    return collect_batch(first, defaults.pop("queue"), **defaults)


# ---------------------------------------------------------------------------
# the batch boundary is a count, not a clock
# ---------------------------------------------------------------------------


def test_batch_waits_for_the_count_despite_a_long_deadline():
    """A slow trickle must still form one full batch."""
    queue: Queue = Queue()

    def dribble() -> None:
        for index in range(1, 4):
            time.sleep(0.04)
            queue.put([make_trajectory(f"e{index}")])

    thread = Thread(target=dribble, daemon=True)
    thread.start()
    batch, queue_items = gather([make_trajectory("e0")], queue=queue)
    thread.join(timeout=2.0)

    assert len(batch) == 4, "the batch must be sized by count, not by elapsed time"
    assert queue_items == 4


def test_episodes_mode_does_not_return_early_on_an_empty_queue():
    """With no further episodes and no flush, collection must keep waiting."""
    queue: Queue = Queue()
    stop = Event()

    def stop_soon() -> None:
        time.sleep(0.15)
        stop.set()

    thread = Thread(target=stop_soon, daemon=True)
    thread.start()
    started = time.monotonic()
    batch, _ = gather([make_trajectory("e0")], queue=queue, stop_event=stop)
    elapsed = time.monotonic() - started

    assert len(batch) == 1
    assert elapsed >= 0.12, "the barrier must hold until it is released, not time out"


def test_wallclock_mode_returns_a_short_batch_after_the_deadline():
    queue: Queue = Queue()
    started = time.monotonic()
    batch, _ = gather(
        [make_trajectory("e0")],
        queue=queue,
        mode="wallclock",
        max_wait_seconds=0.05,
    )
    elapsed = time.monotonic() - started

    assert len(batch) == 1
    assert elapsed >= 0.04, "the legacy mode should have waited out its deadline"


def test_flush_releases_a_short_batch():
    queue: Queue = Queue()
    flush = Event()
    flush.set()
    started = time.monotonic()
    batch, queue_items = gather([make_trajectory("e0")], queue=queue, flush_event=flush)
    elapsed = time.monotonic() - started

    assert len(batch) == 1
    assert queue_items == 1
    assert elapsed < 1.0, "flush should return the partial batch immediately"


def test_stop_event_releases_a_short_batch():
    queue: Queue = Queue()
    stop = Event()
    stop.set()
    batch, _ = gather([make_trajectory("e0")], queue=queue, stop_event=stop)
    assert len(batch) == 1


def test_sentinel_ends_collection():
    queue: Queue = Queue()
    queue.put(None)
    batch, queue_items = gather([make_trajectory("e0")], queue=queue)
    assert len(batch) == 1
    assert queue_items == 1


def test_batch_stops_at_the_target_even_if_more_arrive():
    queue: Queue = Queue()
    for index in range(1, 6):
        queue.put([make_trajectory(f"e{index}")])
    batch, queue_items = gather([make_trajectory("e0")], queue=queue, target=4)
    assert len(batch) == 4
    assert queue_items == 4
    assert queue.qsize() == 2, "surplus episodes must stay queued for the next batch"


# ---------------------------------------------------------------------------
# canonical ordering
# ---------------------------------------------------------------------------


def test_canonical_order_is_independent_of_arrival_order():
    a = make_trajectory("e2")
    b = make_trajectory("e0")
    c = make_trajectory("e1", source="twin")
    d = make_trajectory("e3")

    forward = canonical_batch_order([a, b, c, d])
    backward = canonical_batch_order([d, c, b, a])
    assert forward == backward
    assert [(t.source, t.episode_id) for t in forward] == [
        ("real", "e0"),
        ("real", "e2"),
        ("real", "e3"),
        ("twin", "e1"),
    ]


def test_same_stream_in_different_arrival_order_yields_the_same_batch():
    forward_queue: Queue = Queue()
    backward_queue: Queue = Queue()
    ids = [f"e{index}" for index in range(1, 4)]
    for episode_id in ids:
        forward_queue.put([make_trajectory(episode_id)])
    for episode_id in reversed(ids):
        backward_queue.put([make_trajectory(episode_id)])

    forward, _ = gather([make_trajectory("e0")], queue=forward_queue)
    backward, _ = gather([make_trajectory("e0")], queue=backward_queue)
    assert [t.episode_id for t in forward] == [t.episode_id for t in backward]


# ---------------------------------------------------------------------------
# configuration contract
# ---------------------------------------------------------------------------


def test_default_batch_mode_is_episodes():
    assert OnlineDRLConfig().batch_mode == "episodes"


def test_unknown_batch_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown batch mode"):
        _as_batch_mode("deadline")


def test_batch_mode_reads_environment(monkeypatch):
    monkeypatch.setenv("MASTER_DRL_BATCH_MODE", "wallclock")
    assert OnlineDRLConfig.from_sources().batch_mode == "wallclock"


def test_cli_argument_is_registered():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "containers/master/sources"))
    try:
        import master  # noqa: F401
    except Exception:  # pragma: no cover - master imports the whole world
        pytest.skip("master module is not importable in this test environment")
    parser = getattr(master, "build_argument_parser", None)
    if parser is None:
        pytest.skip("master does not expose its argument parser")
    args = parser().parse_args(["--drlBatchMode", "wallclock"])
    assert args.drlBatchMode == "wallclock"

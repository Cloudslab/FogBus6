"""The live schedulers enforce the application's residency mask.

The twin restricts a task to the actors whose tier its class permits
(``feasible_hosts`` in ``fogbus6_core.pramana``). Before this, the live master's
``Random`` and ``RoundRobin`` indexed the whole actor list, so an S08-shaped
request whose camera-class stages are confined to edge and fog could be placed
on a cloud actor, and the fleet campaigns were mask-free for exactly that reason.
These tests pin the rule in the live path: across many placements no camera-class
task lands on a cloud actor, while alert-class tasks remain eligible for one. A
mask the deployment cannot satisfy is refused rather than applied and forgotten,
and a fused request --- one task that runs every stage in one process --- is
placed on the intersection of its stages' masks, so a fused S08 cannot reach the
cloud even though its own task name carries no stage class.
"""

from __future__ import annotations

from types import SimpleNamespace

#: The S08 shape: eight stages, four camera-class and four alert-class.
S08_TASKS = [f"camera{index}" for index in range(4)] + [
    f"alert{index}" for index in range(4)
]
S08_MASK = {
    "camera": ("edge", "fog"),
    "alert": ("edge", "fog", "cloud"),
}


class _Actor:
    def __init__(self, hostID: str, tier: str | None):
        self.hostID = hostID
        self.tier = tier


class _Application:
    def __init__(self, tasks, mask, stageTaskNames=()):
        self.taskNameList = list(tasks)
        self.tierMask = dict(mask)
        self.stageTaskNames = list(stageTaskNames)


def _user(tasks=None, mask=None, stageTaskNames=()):
    return SimpleNamespace(
        application=_Application(
            tasks or S08_TASKS,
            mask if mask is not None else S08_MASK,
            stageTaskNames)
    )


def _actors():
    return [
        _Actor("edge0", "edge"),
        _Actor("fog0", "fog"),
        _Actor("cloud0", "cloud"),
    ]


def _random(utils_importer):
    utils_importer("master")
    from utils.master.scheduler.policies.schedulerRandomPolicy import (
        SchedulerRandomPolicy,
    )

    return SchedulerRandomPolicy(isContainerMode=False)


def _round_robin(utils_importer):
    utils_importer("master")
    from utils.master.scheduler.policies.schedulerRoundRobinPolicy import (
        SchedulerRoundRobinPolicy,
    )

    return SchedulerRoundRobinPolicy(isContainerMode=False)


def _placed(decision, actors, tasks):
    """(task, actor) for every task in the decision."""
    return [
        (task, actors[int(decision.indexSequence[index])])
        for index, task in enumerate(tasks)
    ]


def test_random_never_places_camera_on_cloud(fake_env, utils_importer):
    scheduler = _random(utils_importer)
    user = _user()
    actors = _actors()
    cloud_alert = 0
    for _ in range(100):
        decision = scheduler._schedule(user=user, allActors=actors)
        for task, actor in _placed(decision, actors, S08_TASKS):
            if task.startswith("camera"):
                assert actor.tier in {"edge", "fog"}, (
                    f"a camera-class task was placed on {actor.tier}"
                )
            elif actor.tier == "cloud":
                cloud_alert += 1
    # The mask must not be so coarse that it forbids alert from the cloud too.
    assert cloud_alert > 0, "alert never reached the cloud actor in 100 placements"


def test_round_robin_never_places_camera_on_cloud(fake_env, utils_importer):
    scheduler = _round_robin(utils_importer)
    user = _user()
    actors = _actors()
    cloud_alert = 0
    for _ in range(100):
        decision = scheduler._schedule(user=user, allActors=actors)
        for task, actor in _placed(decision, actors, S08_TASKS):
            if task.startswith("camera"):
                assert actor.tier in {"edge", "fog"}, (
                    f"a camera-class task was placed on {actor.tier}"
                )
            elif actor.tier == "cloud":
                cloud_alert += 1
    assert cloud_alert > 0, "alert never reached the cloud actor in 100 placements"


def test_no_mask_keeps_every_actor_eligible(fake_env, utils_importer):
    scheduler = _round_robin(utils_importer)
    actors = _actors()
    decision = scheduler._schedule(user=_user(mask={}), allActors=actors)
    tiers = {actor.tier for _, actor in _placed(decision, actors, S08_TASKS)}
    assert "cloud" in tiers, "without a mask the rotation still reaches the cloud"


def test_unlabelled_actor_is_not_eligible_for_a_masked_class(fake_env, utils_importer):
    scheduler = _round_robin(utils_importer)
    actors = [_Actor("edge0", "edge"), _Actor("unknown0", None)]
    decision = scheduler._schedule(
        user=_user(tasks=["camera0"], mask=S08_MASK), allActors=actors)
    assert decision.indexToHostID["0"] == "edge0"


def test_task_no_class_matches_is_unconstrained(fake_env, utils_importer):
    scheduler = _round_robin(utils_importer)
    actors = _actors()
    decision = scheduler._schedule(
        user=_user(tasks=["report0"], mask=S08_MASK), allActors=actors)
    # The rotation starts at the first actor and the task has no class.
    assert decision.indexToHostID["0"] == actors[0].hostID


def test_mask_with_no_candidate_is_refused(fake_env, utils_importer):
    """An unsatisfiable mask raises; it never widens to the unmasked list."""
    import pytest

    utils_importer("master")
    from utils.master.scheduler import tierMask

    actors = [_Actor("cloud0", "cloud")]
    with pytest.raises(tierMask.MaskUnsatisfiableError) as raised:
        tierMask.allowedIndices(actors, "camera0", S08_MASK)
    assert raised.value.taskName == "camera0"
    assert raised.value.tiers == ("edge", "fog")
    assert raised.value.registered == ("cloud",)
    assert "refused" in str(raised.value)


def test_unlabelled_deployment_is_refused_for_a_masked_class(
        fake_env, utils_importer):
    """No actor reported a tier, so no actor can be proved compliant."""
    import pytest

    utils_importer("master")
    from utils.master.scheduler import tierMask

    actors = [_Actor("unknown0", None), _Actor("unknown1", None)]
    with pytest.raises(tierMask.MaskUnsatisfiableError):
        tierMask.allowedIndices(actors, "camera0", S08_MASK)
    # …while an unconstrained task still places on every actor.
    assert tierMask.allowedIndices(actors, "report0", S08_MASK) == [0, 1]


def test_scheduler_refuses_an_unsatisfiable_mask(fake_env, utils_importer):
    """The refusal reaches the scheduler and stops the request."""
    import pytest

    scheduler = _round_robin(utils_importer)
    from utils.master.scheduler.tierMask import MaskUnsatisfiableError

    actors = [_Actor("cloud0", "cloud")]
    with pytest.raises(MaskUnsatisfiableError):
        scheduler._schedule(
            user=_user(tasks=["camera0"], mask=S08_MASK), allActors=actors)


def test_fused_placement_intersects_the_stage_masks(fake_env, utils_importer):
    """A fused S08 runs every stage in one process, so the camera rule binds."""
    utils_importer("master")
    from utils.master.scheduler import tierMask

    actors = _actors()
    stages = S08_TASKS
    fused = tierMask.placementIndices(
        actors, "FusedSurveillanceCascade9", S08_MASK, stages)
    assert [actors[index].hostID for index in fused] == ["edge0", "fog0"]
    # Without the stage list the fused task name matches no class, which is the
    # hazard the intersection removes: the mask would silently not apply.
    assert tierMask.placementIndices(
        actors, "FusedSurveillanceCascade9", S08_MASK, []) == [0, 1, 2]


def test_fused_placement_is_refused_when_the_stages_disagree(
        fake_env, utils_importer):
    """Two stages confined to disjoint tiers have no single compliant host."""
    import pytest

    utils_importer("master")
    from utils.master.scheduler import tierMask

    mask = {"camera": ("edge",), "alert": ("cloud",)}
    actors = [_Actor("edge0", "edge"), _Actor("cloud0", "cloud")]
    with pytest.raises(tierMask.MaskUnsatisfiableError):
        tierMask.placementIndices(
            actors, "FusedSurveillanceCascade9", mask, S08_TASKS)
    # A deployment that hosts both classes on one tier places the fused request.
    assert tierMask.placementIndices(
        [_Actor("edge0", "edge")], "FusedSurveillanceCascade9",
        {"camera": ("edge",), "alert": ("edge",)}, S08_TASKS) == [0]


def test_fused_application_carries_the_stages_it_fuses(
        fake_env, utils_importer):
    """The stage list survives the database's serialisation and its copy."""
    utils_importer("master")
    from utils.master.application.base import Application
    from utils.master.application.database.memoryDB import MemoryDatabase

    application = Application(
        "FusedSurveillanceCascade9", {}, entryTasks=[], stageTaskNames=S08_TASKS)
    clone = application.copy(withLabel="1")
    assert clone.stageTaskNames == S08_TASKS
    assert Application.fromDict(application.toDict()).stageTaskNames == S08_TASKS

    database = MemoryDatabase()
    seeded = database.readApplications()["FusedSurveillanceCascade9"]
    assert len(seeded.stageTaskNames) == 9
    assert set(seeded.stageTaskNames) == {
        "SurveillanceCapture", "SurveillanceDownscale", "SurveillanceMotionGate",
        "SurveillanceDetect", "SurveillanceSceneStats", "SurveillanceNms",
        "SurveillanceTrack", "SurveillanceClassify", "SurveillanceAlert"}
    # The distributed application fuses nothing and declares no stages.
    assert database.readApplications()["SurveillanceCascade9"].stageTaskNames == []


def test_random_keeps_a_fused_request_off_cloud(fake_env, utils_importer):
    """The fused path, through the scheduler, never leaves the permitted tiers."""
    scheduler = _random(utils_importer)
    actors = _actors()
    user = _user(tasks=["FusedSurveillanceCascade9"], stageTaskNames=S08_TASKS)
    for _ in range(100):
        decision = scheduler._schedule(user=user, allActors=actors)
        for _, actor in _placed(decision, actors, ["FusedSurveillanceCascade9"]):
            assert actor.tier in {"edge", "fog"}, (
                f"a fused S08 request was placed on {actor.tier}")


def test_longest_mask_key_wins(fake_env, utils_importer):
    utils_importer("master")
    from utils.master.scheduler.tierMask import taskClass

    mask = {"camera": ("edge",), "camera-alert": ("cloud",)}
    assert taskClass("camera-alert0", mask) == "camera-alert"
    assert taskClass("camera0", mask) == "camera"


def test_application_carries_the_master_mask(fake_env, utils_importer, monkeypatch):
    """An application built without a mask inherits the configured one."""
    utils_importer("master")
    from utils.master.application.base import Application

    monkeypatch.setattr(
        "utils.config.configMaster.ConfigMaster.tierMask",
        {"camera": ("edge", "fog")},
    )
    app = Application("App", {}, entryTasks=[])
    assert app.tierMask == {"camera": ("edge", "fog")}
    # …and it survives the serialisation the database and copy use.
    clone = app.copy(withLabel="1")
    assert clone.tierMask == app.tierMask

"""Registry scheduling: Registered containers + Registry register/deregister
flows.

Covers:
- utils/master/registry/registered/base.py      (generic Registered container)
- utils/master/registry/registered/actors.py    (RegisteredActors
  keyed by hostID)
- utils/master/registry/registered/taskExecutors.py (RegisteredTaskExecutors
  + coolOff)
- utils/master/registry/base.py                 (Registry: register/deregister
  dispatch, decision handling, resource placement, token resolution)

External boundaries are stubbed: Singer reads a private-key file, so it is
replaced; background ``Thread`` loops (decision handler, resources placement)
are replaced with a recording fake thread so tests never block; ``sleep`` in
the placement loop is a no-op; the MySQL-backed ApplicationManager is a fake
holding an in-memory ``applications`` dict.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest


class _FakeThread:
    """Replacement for threading.Thread: records construction, never runs."""

    instances = []

    def __init__(self, target=None, name=None, args=()):
        self.target = target
        self.name = name
        self.args = args
        _FakeThread.instances.append(self)

    def start(self):
        self.started = True
        return self


class _LoopDone(Exception):
    """Raised by _DecisionQueue to terminate handleDecision's while-True."""


class _DecisionQueue:
    """Queue stub that yields a fixed list of items then raises to break."""

    def __init__(self, items):
        self._items = list(items)

    def get(self):
        if not self._items:
            raise _LoopDone
        return self._items.pop(0)


class _FakeScheduler:
    name = "FakeScheduler"

    def __init__(self, result=True, exc=None):
        self._result = result
        self._exc = exc
        self.calls = []

    def schedule(self, **kwargs):
        self.calls.append(kwargs)
        if self._exc is not None:
            raise self._exc
        return self._result


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _task(master_utils, name):
    from utils.master.application.task.dependency.base import TaskWithDependency

    return TaskWithDependency(name)


def _application(master_utils, task_names=("t1", "t2"), label=""):
    from utils.master.application.base import Application

    tasks = {n: _task(master_utils, n) for n in task_names}
    entry = [_task(master_utils, task_names[0])] if task_names else []
    return Application(
        name="MyApp", tasksWithDependency=tasks, entryTasks=entry, label=label
    )


def _make_registry(
    master_utils,
    monkeypatch,
    container_name="",
    enableOverlay=False,
    waitTimeout=0,
    applications=None,
    scheduler=None,
):
    import utils.master.registry.base as rb

    _FakeThread.instances.clear()
    monkeypatch.setattr(rb, "Thread", _FakeThread)
    monkeypatch.setattr(rb, "sleep", lambda _s: None)
    monkeypatch.setattr(rb, "print_exc", lambda: None)

    singer = MagicMock()
    singer.sign_dictionary.side_effect = lambda d: dict(d)
    monkeypatch.setattr(rb, "Singer", lambda *a, **k: singer)

    basic = MagicMock()
    basic.debugLogger.level = 20
    basic.nameLogPrinting = "MASTER-TEST"
    basic.domainName = "fogbus2"
    basic.me.addr = ("127.0.0.1", 4000)
    basic.key_file = "/no/such/key.pem"

    app_manager = MagicMock()
    app_manager.applications = dict(applications or {})

    if scheduler is None:
        scheduler = _FakeScheduler()

    profiler = MagicMock()
    profiler.me.resources = MagicMock()
    profiler.updateActorResources = MagicMock()

    network = MagicMock()
    network.get_worker_join_token.return_value = "swarm-token"
    network.generate_network_name.return_value = "net-x"

    reg = rb.Registry(
        basicComponent=basic,
        applicationManager=app_manager,
        scheduler=scheduler,
        systemPerformance=MagicMock(),
        profiler=profiler,
        container_name=container_name,
        waitTimeout=waitTimeout,
        networkController=network,
        enableOverlay=enableOverlay,
    )
    return reg, basic, singer, network


def _msg(
    master_utils,
    role,
    addr=("9.9.9.9", 5001),
    host_id="h9",
    component_id="c9",
    data=None,
    domain="fogbus2",
):
    from utils.connection.message import MessageReceived
    from utils.types import (
        Component,
        ComponentRole,
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )

    source = Component(
        addr=addr,
        role=ComponentRole(role),
        componentID=component_id,
        hostID=host_id,
        domainName=domain,
    )
    return MessageReceived(
        messageType=MessageType.REGISTRATION,
        messageSubType=MessageSubType.NONE,
        messageSubSubType=MessageSubSubType.NONE,
        data=data or {},
        source=source,
    )


def _actor_resources_dict(master_utils):
    from utils.types import ActorResources

    return ActorResources().toDict()


def _make_user(
    master_utils, app, component_id="u1", host_id="uh1", addr=("1.1.1.1", 7001)
):
    from utils.master.registry.roles import User

    return User(
        application=app,
        componentID=component_id,
        hostID=host_id,
        nameLogPrinting=f"User-{component_id}",
        nameConsistent=f"User_{component_id}",
        addr=addr,
    )


def _register_actor(master_utils, reg, host_id="h1", addr=("2.2.2.2", 7002)):
    from utils.types import ComponentRole

    msg = _msg(
        master_utils,
        ComponentRole.ACTOR,
        addr=addr,
        host_id=host_id,
        component_id=f"src-{host_id}",
        data={
            "domainName": "fogbus2",
            "actorResources": _actor_resources_dict(master_utils),
        },
    )
    resp = reg.registerActor(msg)
    actor = reg.registeredManager.actors["1"]
    return resp, actor


def _register_user(
    master_utils, reg, app, label="", host_id="hu1", addr=("3.3.3.3", 7003)
):
    from utils.types import ComponentRole

    msg = _msg(
        master_utils,
        ComponentRole.USER,
        addr=addr,
        host_id=host_id,
        component_id=f"src-{host_id}",
        data={
            "applicationName": app.name,
            "label": label,
            "domainName": "fogbus2",
        },
    )
    resp = reg.registerUser(msg)
    user = reg.registeredManager.users["1"]
    return resp, user


# --------------------------------------------------------------------------- #
# registered/base.py -- generic Registered container
# --------------------------------------------------------------------------- #


def test_registered_setitem_getitem_delitem_len(master_utils):
    from utils.master.registry.registered.base import Registered
    from utils.types import Component, ComponentRole

    c = Component(
        addr=("10.0.0.1", 8001),
        role=ComponentRole.ACTOR,
        componentID="c1",
        hostID="h1",
        name="n1",
        nameLogPrinting="nl1",
        nameConsistent="nc1",
    )
    reg = Registered()
    reg[c] = c
    assert len(reg) == 1
    assert reg["c1"] is c
    assert reg["nc1"] is c
    assert reg[("10.0.0.1", 8001)] is c
    # deleting by any key removes the whole component
    del reg["c1"]
    assert len(reg) == 0
    assert reg.copyAll() == []
    # deleting an absent key is a silent no-op
    reg[c] = c
    del reg[("10.0.0.1", 8001)]
    assert len(reg) == 0
    del reg["missing"]
    assert len(reg) == 0
    # _delitem's except-KeyError swallows a partially corrupted index
    reg[c] = c
    del reg.dict[("10.0.0.1", 8001)]
    del reg["c1"]  # must not raise
    assert len(reg) == 0


def test_registered_getitem_unknown_key_raises_keyerror(master_utils):
    from utils.master.registry.registered.base import Registered

    reg = Registered()
    with pytest.raises(KeyError):
        reg["does-not-exist"]


def test_registered_contains_variants(master_utils):
    from utils.master.registry.registered.base import Registered
    from utils.types import Component, ComponentRole

    c = Component(
        addr=("10.0.0.2", 8002),
        role=ComponentRole.ACTOR,
        componentID="c2",
        hostID="h2",
        name="n2",
        nameLogPrinting="nl2",
        nameConsistent="nc2",
    )
    reg = Registered()
    reg[c] = c
    # string lookup: present and absent
    assert "c2" in reg
    assert "nope" not in reg
    # component lookup: by componentID / nameConsistent / addr
    assert c in reg
    other = Component(
        addr=("10.0.0.3", 8003),
        role=ComponentRole.ACTOR,
        componentID="c3",
        hostID="h3",
    )
    assert other not in reg
    # Component whose componentID misses but nameConsistent matches
    by_nc = Component(
        addr=("10.0.0.6", 8006),
        role=ComponentRole.ACTOR,
        componentID="zz",
        hostID="zz",
        nameConsistent="nc2",
    )
    assert by_nc in reg
    # Component whose componentID/nameConsistent miss but addr matches
    by_addr = Component(
        addr=("10.0.0.2", 8002),
        role=ComponentRole.ACTOR,
        componentID="yy",
        hostID="yy",
        nameConsistent="ncy",
    )
    assert by_addr in reg
    # non-Component value is never contained
    assert 42 not in reg


def test_registered_copy_all_and_filter_by_domain(master_utils):
    from utils.master.registry.registered.base import Registered
    from utils.types import Component, ComponentRole

    a = Component(
        addr=("10.0.0.4", 8004),
        role=ComponentRole.ACTOR,
        componentID="a1",
        hostID="h1",
        domainName="fogbus2",
    )
    b = Component(
        addr=("10.0.0.5", 8005),
        role=ComponentRole.ACTOR,
        componentID="b1",
        hostID="h2",
        domainName="other",
    )
    reg = Registered()
    reg[a] = a
    reg[b] = b
    assert set(reg.copyAll()) == {a, b}
    assert reg.filter_by_domain("fogbus2") == [a]
    assert reg.filter_by_domain("missing") == []


# --------------------------------------------------------------------------- #
# registered/actors.py -- RegisteredActors
# --------------------------------------------------------------------------- #


def test_registered_actors_keyed_by_host_id(master_utils):
    from utils.master.registry.registered.actors import RegisteredActors
    from utils.master.registry.roles import Actor

    a = Actor(
        addr=("10.1.1.1", 8006),
        hostID="h-a",
        componentID="a-1",
        name="na",
        nameLogPrinting="nla",
        nameConsistent="nca",
    )
    reg = RegisteredActors()
    reg[a] = a
    assert len(reg) == 1
    # lookup by hostID, componentID, nameConsistent, addr and the object itself
    assert reg["h-a"] is a
    assert reg["a-1"] is a
    assert reg["nca"] is a
    assert reg[("10.1.1.1", 8006)] is a
    assert a in reg
    del reg["h-a"]
    assert len(reg) == 0
    # absent key is a silent no-op
    del reg["h-missing"]
    assert len(reg) == 0


def test_registered_actors_getitem_unknown_raises(master_utils):
    from utils.master.registry.registered.actors import RegisteredActors

    reg = RegisteredActors()
    with pytest.raises(KeyError):
        reg["absent"]


def test_registered_actors_contains_variants(master_utils):
    from utils.master.registry.registered.actors import RegisteredActors
    from utils.master.registry.roles import Actor

    a = Actor(
        addr=("10.1.1.2", 8007),
        hostID="h-b",
        componentID="a-2",
        nameLogPrinting="nlb",
        nameConsistent="ncb",
    )
    reg = RegisteredActors()
    reg[a] = a
    assert "h-b" in reg
    assert "a-2" in reg
    assert "ncb" in reg
    # addr tuples are stored in the dict but _contains rejects non-Component
    # values
    assert ("10.1.1.2", 8007) not in reg
    assert reg[("10.1.1.2", 8007)] is a
    assert a in reg
    assert "missing" not in reg
    # a non-Actor Component is checked by hostID too
    from utils.types import Component, ComponentRole

    probe = Component(
        addr=("10.1.1.3", 8008),
        role=ComponentRole.ACTOR,
        componentID="x",
        hostID="h-b",
    )
    assert probe in reg
    # Component whose hostID misses but componentID matches
    by_cid = Component(
        addr=("10.1.1.4", 8009),
        role=ComponentRole.ACTOR,
        componentID="a-2",
        hostID="zzz",
    )
    assert by_cid in reg
    # Component whose hostID/componentID miss but nameConsistent matches
    by_nc = Component(
        addr=("10.1.1.5", 8010),
        role=ComponentRole.ACTOR,
        componentID="q1",
        hostID="zzz",
        nameConsistent="ncb",
    )
    assert by_nc in reg
    # Component whose hostID/componentID/nameConsistent miss but addr matches
    by_addr = Component(
        addr=("10.1.1.2", 8007),
        role=ComponentRole.ACTOR,
        componentID="q2",
        hostID="zzz",
        nameConsistent="ncq",
    )
    assert by_addr in reg
    assert 99 not in reg


def test_registered_actors_delitem_tolerates_partial_dict(master_utils):
    """_delitem's except-KeyError swallows a partially corrupted index."""
    from utils.master.registry.registered.actors import RegisteredActors
    from utils.master.registry.roles import Actor

    a = Actor(
        addr=("10.1.1.9", 8011),
        hostID="h-d",
        componentID="a-d",
        nameLogPrinting="nd",
        nameConsistent="ncd",
    )
    reg = RegisteredActors()
    reg[a] = a
    # corrupt one dict entry, then delete by a surviving key
    del reg.dict[a.hostID]
    del reg["a-d"]  # must not raise
    assert len(reg) == 0


def test_registered_actors_custom_setitem_overload(master_utils):
    from utils.master.registry.registered.actors import RegisteredActors
    from utils.master.registry.roles import Actor

    a = Actor(addr=("10.1.1.9", 8009), hostID="h-c", componentID="a-3")
    reg = RegisteredActors()
    out = reg.__setitem__(a, a)
    assert out is None
    assert len(reg) == 1


# --------------------------------------------------------------------------- #
# registered/taskExecutors.py -- RegisteredTaskExecutors
# --------------------------------------------------------------------------- #


def _task_executor(
    master_utils, component_id="te1", token="tok-1", wait_timeout=0
):
    from utils.master.registry.roles import TaskExecutor
    from utils.master.registry.types import TaskLabeled

    tl = TaskLabeled.fromDict({"name": "t1", "token": token, "label": ""})
    return TaskExecutor(
        actorID="a1",
        userID="u1",
        task=tl,
        addr=("10.2.2.1", 8010),
        hostID="h-te",
        componentID=component_id,
        nameLogPrinting=f"TE-{component_id}",
        nameConsistent=f"TE_{component_id}",
        waitTimeout=wait_timeout,
    )


def test_registered_task_executors_roundtrip(master_utils):
    from utils.master.registry.registered.taskExecutors import (
        RegisteredTaskExecutors,
    )

    te = _task_executor(master_utils, token="tok-round")
    reg = RegisteredTaskExecutors()
    reg[te] = te
    # The container counts what it holds: its subclass used to skip allItems, so
    # len() was always zero and every "the registry grew" check was vacuous.
    assert len(reg) == 1
    # lookup by componentID / nameConsistent / token / addr
    assert reg["te1"] is te
    assert reg["TE_te1"] is te
    assert reg["tok-round"] is te
    assert reg[("10.2.2.1", 8010)] is te
    assert te in reg
    assert "te1" in reg
    assert "tok-round" in reg
    # absent key raises (RegisteredTaskExecutors._delitem has no missing-key
    # guard)
    del reg["te1"]
    assert "te1" not in reg
    with pytest.raises(KeyError):
        del reg["te1"]


def test_registered_task_executors_contains_non_executor(master_utils):
    from utils.master.registry.registered.taskExecutors import (
        RegisteredTaskExecutors,
    )

    reg = RegisteredTaskExecutors()
    assert 42 not in reg


def test_registered_task_executors_contains_by_secondary_keys(master_utils):
    from utils.master.registry.registered.taskExecutors import (
        RegisteredTaskExecutors,
    )

    te = _task_executor(master_utils, token="tok-sec")
    reg = RegisteredTaskExecutors()
    reg[te] = te
    # nameConsistent matches while componentID differs
    by_nc = _task_executor(master_utils, component_id="x1", token="tok-x1")
    by_nc.nameConsistent = te.nameConsistent
    assert by_nc in reg
    # task token matches while componentID/nameConsistent differ
    by_token = _task_executor(master_utils, component_id="x2", token="tok-sec")
    assert by_token in reg
    # addr matches while componentID/nameConsistent/token differ
    by_addr = _task_executor(master_utils, component_id="x3", token="tok-x3")
    by_addr.addr = te.addr
    assert by_addr in reg


def test_registered_task_executors_delitem_tolerates_partial_dict(master_utils):
    """_delitem's except-KeyError swallows a partially corrupted index."""
    from utils.master.registry.registered.taskExecutors import (
        RegisteredTaskExecutors,
    )

    te = _task_executor(master_utils, token="tok-d")
    reg = RegisteredTaskExecutors()
    reg[te] = te
    del reg.dict[te.addr]
    del reg["te1"]  # must not raise
    assert "te1" not in reg


def test_registered_task_executors_cool_off(master_utils):
    from utils.master.registry.registered.taskExecutors import (
        RegisteredTaskExecutors,
    )

    te = _task_executor(master_utils)
    reg = RegisteredTaskExecutors()
    # cooling off an unregistered executor is a no-op
    reg.coolOff(te)
    assert te.waiting is False
    assert te.task.token == "tok-1"

    reg[te] = te
    reg.coolOff(te)
    assert te.waiting is True
    assert te.task.token == ""
    # cooling off twice is idempotent: the container keeps one record and no
    # second index of parked executors (the pool is the only one)
    reg.coolOff(te)
    assert te.waiting is True
    assert len(reg) == 1
    assert not hasattr(reg, "inCoolOffPeriod")


# --------------------------------------------------------------------------- #
# registry/base.py -- Registry
# --------------------------------------------------------------------------- #


def test_registry_init_spawns_decision_handler(master_utils, monkeypatch):
    reg, _, _, _ = _make_registry(master_utils, monkeypatch)
    handler = _FakeThread.instances[0]
    assert handler.name == "DecisionHandler"
    assert handler.started is True
    assert handler.target == reg.handleDecision


def test_registry_register_client_missing_domain(master_utils, monkeypatch):
    from utils.types import ComponentRole

    reg, _, _, _ = _make_registry(master_utils, monkeypatch)
    msg = _msg(master_utils, ComponentRole.USER, data={"applicationName": "X"})
    resp = reg.registerClient(msg)
    assert resp.data["reason"] == "DomainName not provided"


def test_registry_register_client_invalid_domain(master_utils, monkeypatch):
    from utils.types import ComponentRole

    reg, _, _, _ = _make_registry(master_utils, monkeypatch)
    msg = _msg(
        master_utils, ComponentRole.USER, data={"domainName": "evil.net"}
    )
    resp = reg.registerClient(msg)
    assert resp.data["reason"] == "Invalid domain name"


def test_registry_register_client_dispatches_by_role(master_utils, monkeypatch):
    from utils.types import ComponentRole

    reg, _, _, _ = _make_registry(master_utils, monkeypatch)

    reg.registerUser = MagicMock(return_value="user-ok")
    reg.registerActor = MagicMock(return_value="actor-ok")
    reg.registerTaskExecutor = MagicMock(return_value="te-ok")

    msg_user = _msg(
        master_utils, ComponentRole.USER, data={"domainName": "fogbus2"}
    )
    assert reg.registerClient(msg_user) == "user-ok"
    reg.registerUser.assert_called_once_with(msg_user)

    msg_actor = _msg(
        master_utils, ComponentRole.ACTOR, data={"domainName": "fogbus2"}
    )
    assert reg.registerClient(msg_actor) == "actor-ok"
    reg.registerActor.assert_called_once_with(msg_actor)

    msg_te = _msg(
        master_utils,
        ComponentRole.TASK_EXECUTOR,
        data={"domainName": "fogbus2"},
    )
    assert reg.registerClient(msg_te) == "te-ok"
    reg.registerTaskExecutor.assert_called_once_with(msg_te)

    # an unmapped role produces no response
    msg_other = _msg(
        master_utils,
        ComponentRole.REMOTE_LOGGER,
        data={"domainName": "fogbus2"},
    )
    assert reg.registerClient(msg_other) is None


def test_registry_register_actor_success(master_utils, monkeypatch):
    from utils.types import MessageSubType

    reg, basic, _, _ = _make_registry(master_utils, monkeypatch)
    resp, actor = _register_actor(master_utils, reg)
    assert resp.subType == MessageSubType.REGISTERED
    assert resp.data["actorID"] == "1"
    assert resp.data["nameConsistent"] == "Actor_h1"
    assert len(reg.registeredManager.actors) == 1
    assert reg.registeredManager.actors["h1"] is actor
    reg.profiler.updateActorResources.assert_called_once_with(actor)
    assert actor.actorResources is not None
    basic.debugLogger.debug.assert_any_call(
        "Registered: %s", "Actor-1_2.2.2.2-7002_MASTER-TEST"
    )


def test_registry_register_actor_duplicate_host(master_utils, monkeypatch):
    reg, _, _, _ = _make_registry(master_utils, monkeypatch)
    _register_actor(master_utils, reg, host_id="h1")
    from utils.types import ComponentRole

    msg = _msg(
        master_utils,
        ComponentRole.ACTOR,
        host_id="h1",
        component_id="src-h1-2",
        addr=("2.2.2.3", 7003),
        data={
            "domainName": "fogbus2",
            "actorResources": _actor_resources_dict(master_utils),
        },
    )
    resp = reg.registerActor(msg)
    assert "another" in resp.data["reason"]
    assert len(reg.registeredManager.actors) == 1


def test_registry_register_actor_overlay_join_token(master_utils, monkeypatch):
    reg, _, _, network = _make_registry(
        master_utils, monkeypatch, container_name="master", enableOverlay=True
    )
    resp, _ = _register_actor(master_utils, reg)
    assert resp.data["swarmJoinToken"] == "swarm-token"
    network.get_worker_join_token.assert_called_once()


def test_registry_register_user_known_application(master_utils, monkeypatch):
    app = _application(master_utils)
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    resp, user = _register_user(master_utils, reg, app)
    assert len(reg.registeredManager.users) == 1
    # the user gets a fresh copy of the application (withLabel default '')
    assert user.application.name == "MyApp"
    assert user.application.label == ""
    assert resp is None
    # scheduler got the scheduling request
    assert reg.scheduler.calls
    assert reg.scheduler.calls[0]["user"] is user
    assert reg.scheduler.calls[0]["registeredManager"] is reg.registeredManager


def test_registry_register_user_known_application_with_label(
    master_utils, monkeypatch
):
    app = _application(master_utils)
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, user = _register_user(master_utils, reg, app, label="L")
    assert user.application.nameWithLabel == "MyApp-L"
    assert user.application.taskNameList == ["t1-L", "t2-L"]


def test_registry_register_user_unknown_application(master_utils, monkeypatch):
    reg, basic, _, _ = _make_registry(master_utils, monkeypatch)
    from utils.types import ComponentRole

    msg = _msg(
        master_utils,
        ComponentRole.USER,
        host_id="hu9",
        data={
            "applicationName": "NoSuchApp",
            "label": "",
            "domainName": "fogbus2",
        },
    )
    assert reg.registerUser(msg) is None
    assert len(reg.registeredManager.users) == 0
    basic.debugLogger.warning.assert_called_once()


def test_registry_register_user_object_detection_branch(
    master_utils, monkeypatch
):
    reg, _, _, _ = _make_registry(master_utils, monkeypatch)
    from utils.types import ComponentRole

    msg = _msg(
        master_utils,
        ComponentRole.USER,
        host_id="hu10",
        data={
            "applicationName": "ObjectDetection",
            "task_count": 2,
            "label": "",
            "domainName": "fogbus2",
        },
    )
    reg.registerUser(msg)
    user = reg.registeredManager.users["1"]
    assert user.application.name == "ObjectDetection2Tasks"
    assert len(user.application.taskNameList) == 2
    assert set(user.application.taskNameList) == {
        "ObjectDetectionYolov7#0",
        "ObjectDetectionYolov7#1",
    }


def test_registry_register_user_traffic_light_branch(master_utils, monkeypatch):
    reg, _, _, _ = _make_registry(master_utils, monkeypatch)
    from utils.types import ComponentRole

    msg = _msg(
        master_utils,
        ComponentRole.USER,
        host_id="hu11",
        data={
            "applicationName": "TrafficLightStatus",
            "label": "",
            "domainName": "fogbus2",
        },
    )
    reg.registerUser(msg)
    user = reg.registeredManager.users["1"]
    assert user.application.name == "TrafficLightStatus"
    assert user.application.taskNameList == ["TrafficLightStatus"]


def test_registry_register_user_schedule_failure_no_registration(
    master_utils, monkeypatch
):
    app = _application(master_utils)
    scheduler = _FakeScheduler(result=False)
    reg, basic, _, _ = _make_registry(
        master_utils,
        monkeypatch,
        applications={"MyApp": app},
        scheduler=scheduler,
    )
    from utils.types import ComponentRole

    msg = _msg(
        master_utils,
        ComponentRole.USER,
        host_id="hu12",
        data={"applicationName": "MyApp", "label": "", "domainName": "fogbus2"},
    )
    assert reg.registerUser(msg) is None
    # The user was registered before scheduling; a scheduler that declines means
    # no decision will ever come, so the request is ended rather than left.
    assert len(reg.registeredManager.users) == 0
    assert basic.sendMessage.call_count >= 1


def test_registry_register_user_schedule_exception_returns_terminate(
    master_utils, monkeypatch
):
    app = _application(master_utils)
    scheduler = _FakeScheduler(exc=RuntimeError("boom"))
    reg, _, _, _ = _make_registry(
        master_utils,
        monkeypatch,
        applications={"MyApp": app},
        scheduler=scheduler,
    )
    from utils.types import ComponentRole, MessageSubType

    msg = _msg(
        master_utils,
        ComponentRole.USER,
        host_id="hu13",
        data={"applicationName": "MyApp", "label": "", "domainName": "fogbus2"},
    )
    resp = reg.registerUser(msg)
    assert resp.subType == MessageSubType.STOP
    assert resp.data["reason"] == "boom"


def test_registry_register_user_nsga_exception_releases_lock(
    master_utils, monkeypatch
):
    import utils.master.scheduler.policies.nsga.base as nsga_mod

    app = _application(master_utils)
    sched = object.__new__(nsga_mod.BaseNSGA)
    sched.name = "NSGA"
    sched.lock = MagicMock()
    sched.leaveWaiting = MagicMock()

    def _boom(**kwargs):
        raise RuntimeError("nsga-boom")

    sched.schedule = _boom

    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}, scheduler=sched
    )
    from utils.types import ComponentRole, MessageSubType

    msg = _msg(
        master_utils,
        ComponentRole.USER,
        host_id="hu14",
        data={"applicationName": "MyApp", "label": "", "domainName": "fogbus2"},
    )
    resp = reg.registerUser(msg)
    assert resp.subType == MessageSubType.STOP
    sched.lock.release.assert_called_once()
    sched.leaveWaiting.assert_called_once()


def test_registry_register_user_overlay_creates_network(
    master_utils, monkeypatch
):
    from utils.types import ComponentRole

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, network = _make_registry(
        master_utils,
        monkeypatch,
        container_name="master",
        enableOverlay=True,
        applications={"MyApp": app},
    )
    msg = _msg(
        master_utils,
        ComponentRole.USER,
        host_id="hu16",
        data={"applicationName": "MyApp", "label": "", "domainName": "fogbus2"},
    )
    reg.registerUser(msg)
    network.create_network_for_request.assert_called_once()
    network.connect_container_to_network.assert_called_once()


def test_registry_register_user_spawns_resources_placement(
    master_utils, monkeypatch
):
    from utils.types import ComponentRole

    app = _application(master_utils)
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    # the decision handler thread from __init__ is not a placement thread
    reg.registerUser(
        _msg(
            master_utils,
            ComponentRole.USER,
            host_id="hu15",
            data={
                "applicationName": "MyApp",
                "label": "",
                "domainName": "fogbus2",
            },
        )
    )
    placement_threads = [
        t
        for t in _FakeThread.instances
        if t.name and t.name.startswith("ResourcesPlacement-")
    ]
    assert len(placement_threads) == 1
    assert placement_threads[0].target == reg._checkTaskExecutorForUser
    assert placement_threads[0].args == (reg.registeredManager.users["1"],)


def test_registry_register_task_executor_success(master_utils, monkeypatch):
    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    token = user.taskNameToToken["t1"]
    user.assignTask(
        actor=actor,
        taskNameLabeled="t1",
        taskToken=token,
        childrenTaskTokens=[],
    )

    from utils.types import ComponentRole

    msg = _msg(
        master_utils,
        ComponentRole.TASK_EXECUTOR,
        host_id="h-te",
        component_id="src-te",
        addr=("5.5.5.5", 7005),
        data={
            "userID": "1",
            "actorID": "1",
            "taskName": "t1",
            "taskToken": token,
        },
    )
    reg.registerTaskExecutor(msg)
    te = reg.registeredManager.taskExecutors["1"]
    assert te.actorID == "1"
    assert te.userID == "1"
    assert te.hostID == "h1"
    # REGISTERED response sent to the executor
    basic.sendMessage.assert_called_once()
    _, kwargs = basic.sendMessage.call_args
    assert kwargs["data"]["taskExecutorID"] == "1"
    assert kwargs["data"]["actorHostID"] == "h1"


def test_registry_register_task_executor_invalid_user(
    master_utils, monkeypatch
):
    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    from utils.types import ComponentRole

    msg = _msg(
        master_utils,
        ComponentRole.TASK_EXECUTOR,
        host_id="h-te",
        data={
            "userID": "999",
            "actorID": "1",
            "taskName": "t1",
            "taskToken": "x",
        },
    )
    resp = reg.registerTaskExecutor(msg)
    assert resp.data["reason"] == "Invalid userID"


def test_registry_register_task_executor_invalid_actor(
    master_utils, monkeypatch
):
    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, user = _register_user(master_utils, reg, app)
    from utils.types import ComponentRole

    msg = _msg(
        master_utils,
        ComponentRole.TASK_EXECUTOR,
        host_id="h-te",
        data={
            "userID": "1",
            "actorID": "999",
            "taskName": "t1",
            "taskToken": "x",
        },
    )
    resp = reg.registerTaskExecutor(msg)
    assert resp.data["reason"] == "Invalid actorID"


def test_registry_register_task_executor_claim_failure(
    master_utils, monkeypatch
):
    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    # user has no unclaimed task with this token -> claim fails
    from utils.types import ComponentRole

    msg = _msg(
        master_utils,
        ComponentRole.TASK_EXECUTOR,
        host_id="h-te",
        data={
            "userID": "1",
            "actorID": "1",
            "taskName": "t1",
            "taskToken": user.taskNameToToken["t1"],
        },
    )
    resp = reg.registerTaskExecutor(msg)
    assert resp.data["reason"] == "This Task does not belong to you"
    assert len(reg.registeredManager.taskExecutors) == 0


def test_registry_deregister_actor(master_utils, monkeypatch):
    reg, _, _, _ = _make_registry(master_utils, monkeypatch)
    from utils.master.registry.roles import Actor

    outsider = Actor(addr=("6.6.6.6", 7006), hostID="h-x", componentID="ax")
    resp = reg.deregisterActor(outsider)
    assert resp.data["reason"] == "Not registered"

    _, actor = _register_actor(master_utils, reg)
    # successful deregistration returns None
    assert reg.deregisterActor(actor) is None
    assert len(reg.registeredManager.actors) == 0


def test_registry_deregister_user_handles_executors(master_utils, monkeypatch):
    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, user = _register_user(master_utils, reg, app)

    from utils.master.registry.roles import TaskExecutor
    from utils.master.registry.types import TaskLabeled

    te_wait = TaskExecutor(
        actorID="1",
        userID="1",
        task=TaskLabeled.fromDict(
            {"name": "t1", "token": "tok-w", "label": ""}
        ),
        addr=("7.7.7.7", 7007),
        hostID="h1",
        componentID="tew",
        nameLogPrinting="TEW",
        nameConsistent="TE_wait",
        waitTimeout=5,
    )
    te_stop = TaskExecutor(
        actorID="1",
        userID="1",
        task=TaskLabeled.fromDict(
            {"name": "t1", "token": "tok-s", "label": ""}
        ),
        addr=("7.7.7.8", 7008),
        hostID="h1",
        componentID="tes",
        nameLogPrinting="TES",
        nameConsistent="TE_stop",
        waitTimeout=0,
    )
    reg.registeredManager.taskExecutors[te_wait] = te_wait
    reg.registeredManager.taskExecutors[te_stop] = te_stop
    user.taskNameToExecutor = {"t1": te_wait, "t1-stop": te_stop}

    reg.deregisterUser(user)
    assert len(reg.registeredManager.users) == 0
    # wait-timeout executor was cooled off, not removed
    assert te_wait.waiting is True
    assert te_wait.task.token == ""
    assert te_stop not in reg.registeredManager.taskExecutors
    assert basic.sendMessage.call_count == 2


def test_registry_deregister_user_not_registered(master_utils, monkeypatch):
    reg, _, _, _ = _make_registry(master_utils, monkeypatch)
    from utils.master.application.base import Application
    from utils.master.registry.roles import User

    outsider = User(
        application=Application(
            name="X", tasksWithDependency={}, entryTasks=[]
        ),
        componentID="u-ghost",
    )
    resp = reg.deregisterUser(outsider)
    assert resp.data["reason"] == "Not registered"


def test_registry_deregister_task_executor(master_utils, monkeypatch):
    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    te = _task_executor(master_utils)
    # not registered
    resp = reg.deregisterTaskExecutor(te)
    assert resp.data["reason"] == "Not registered"

    # registered but its user is gone -> only the executor is removed
    orphan = _task_executor(
        master_utils, component_id="orphan", token="tok-orphan"
    )
    reg.registeredManager.taskExecutors[orphan] = orphan
    resp = reg.deregisterTaskExecutor(orphan)
    assert resp.data["reason"] == "Deregister"
    assert orphan not in reg.registeredManager.taskExecutors


def test_an_executor_exit_retries_its_task_not_the_request(
    master_utils, monkeypatch
):
    """One process dying is not the request dying.

    The EXIT of a single executor used to tear down the whole request, so a slow
    sibling or an expired park ended with a failed cell. The exited process is
    dropped, its task goes back on the placement list with its in-flight entry
    cleared, and the request continues.
    """
    from tests.master.test_registry_scheduling import _FakeThread

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    te = _task_executor(master_utils, component_id="te-main", token="tok-main")
    te.userID = user.componentID
    te.hostID = actor.hostID
    reg.registeredManager.taskExecutors[te] = te
    user.taskNameToExecutor = {"t1": te}
    _FakeThread.instances.clear()

    resp = reg.deregisterTaskExecutor(te)

    assert resp.data["reason"] == "Deregister"
    assert te not in reg.registeredManager.taskExecutors
    # the request is still running
    assert user.componentID in reg.registeredManager.users
    assert user.countUnclaimedTask() == 1
    assert any(thread.name and thread.name.startswith("RetryPlacement")
               for thread in _FakeThread.instances)


def test_a_task_retried_too_often_ends_its_request(master_utils, monkeypatch):
    """A task whose executor keeps dying must not spawn processes for ever."""
    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    basic.sendMessage.reset_mock()

    for attempt in range(user.maxTaskRetries + 1):
        te = _task_executor(
            master_utils, component_id=f"te-{attempt}",
            token="tok-main")
        te.userID = user.componentID
        te.hostID = actor.hostID
        reg.registeredManager.taskExecutors[te] = te
        user.taskNameToExecutor = {"t1": te}
        reg.deregisterTaskExecutor(te)

    assert user.componentID not in reg.registeredManager.users
    assert basic.sendMessage.call_count >= 1
    message = basic.sendMessage.call_args.kwargs.get("messageToSend")
    if message is not None:
        assert message.subType.value == "stop"


def test_registry_find_children_task_tokens_unlabeled(master_utils):
    from utils.master.application.base import Application
    from utils.master.application.task.dependency.base import TaskWithDependency
    from utils.master.registry.base import Registry

    # the parent task name carries a '-', so the lookup strips the label part
    child = TaskWithDependency("c")
    parent = TaskWithDependency("a-2", children={child})
    app = Application(
        name="App",
        tasksWithDependency={"a": parent, "c": child},
        entryTasks=[parent],
    )
    user = _make_user(master_utils, app)
    tokens = Registry.findChildrenTaskTokens("a-2", user)
    assert tokens == [user.taskNameToToken["c"]]


def test_registry_find_children_task_tokens_labeled_skips_actuator(
    master_utils,
):
    from utils.master.application.base import Application
    from utils.master.application.task.dependency.base import TaskWithDependency
    from utils.master.registry.base import Registry

    t1 = TaskWithDependency("t1")
    t2 = TaskWithDependency("t2")
    actuator = TaskWithDependency("Actuator")
    t1.children.update({t2, actuator})
    app = Application(
        name="App",
        tasksWithDependency={"t1": t1, "t2": t2},
        entryTasks=[t1],
        label="L",
    )
    user = _make_user(master_utils, app)
    tokens = Registry.findChildrenTaskTokens("t1-L", user)
    assert tokens == [user.taskNameToToken["t2-L"]]


def test_registry_handle_decision_dict_shape(master_utils, monkeypatch):
    from utils.master.scheduler.types.decision import Decision

    # labeled app so taskNameList entries carry '-' and token resolution works
    app = _application(master_utils, label="L")
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    user = _make_user(master_utils, app, component_id="u-h", host_id="uh")
    decision = Decision(
        user=user,
        indexSequence=["0", "0"],
        indexToHostID={"0": actor.hostID},
        schedulingTime=1.5,
        evaluationRecord=[0.5, 0.25],
    )
    reg.decisionsQueue = _DecisionQueue([decision])
    with pytest.raises(_LoopDone):
        reg.handleDecision()
    assert len(user.unclaimedTasks) == 2
    keys = {k[1] for k in user.unclaimedTasks}
    assert keys == set(app.taskNameList)
    # resource placement sent a RUN_TASK_EXECUTOR for each assigned task
    run_calls = [
        c
        for c in basic.sendMessage.call_args_list
        if c.kwargs.get("messageSubType").value == "runTaskExecutor"
    ]
    assert len(run_calls) == 2
    assert run_calls[0].kwargs["destination"] is actor


def test_registry_handle_decision_list_shape(master_utils, monkeypatch):
    from utils.master.scheduler.types.decision import Decision

    app = _application(master_utils, label="L")
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    user = _make_user(master_utils, app, component_id="u-l", host_id="ul")
    decision = Decision(
        user=user,
        indexSequence=[0, 0],
        indexToHostID=[actor.hostID, actor.hostID],
        schedulingTime=0.0,
    )
    reg.decisionsQueue = _DecisionQueue([decision])
    with pytest.raises(_LoopDone):
        reg.handleDecision()
    assert len(user.unclaimedTasks) == 2
    assert basic.sendMessage.call_count == 2


def test_registry_print_decision_log_levels(master_utils, monkeypatch):
    from utils.master.scheduler.types.decision import Decision

    app = _application(master_utils)
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    user = _make_user(master_utils, app, component_id="u-p", host_id="up")
    decision = Decision(
        user=user,
        indexSequence=["0", "0"],
        indexToHostID={"0": actor.hostID},
        schedulingTime=3.0,
        evaluationRecord=[1.0, 2.0],
    )

    def scheduling_summaries():
        return [
            call for call in basic.debugLogger.info.call_args_list
            if call.args and "Scheduling Summary" in str(call.args[0])
        ]

    basic.debugLogger.level = 20
    reg.printDecision(decision)
    # (Registry.__init__ also logs the commit-time gate's mode once.)
    assert len(scheduling_summaries()) == 1

    basic.debugLogger.level = 10
    reg.printDecision(decision)
    assert len(scheduling_summaries()) == 2
    records_call = basic.debugLogger.info.call_args_list[-1]
    assert any("EvaluationRecords" in str(a) for a in records_call.args)


def test_registry_check_task_executor_for_user_spawns_thread(
    master_utils, monkeypatch
):
    app = _application(master_utils)
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    user = _make_user(master_utils, app)
    reg.checkTaskExecutorForUser(user)
    thread = _FakeThread.instances[-1]
    assert thread.target == reg._checkTaskExecutorForUser
    assert thread.args == (user,)
    assert thread.started is True


def test_registry_check_loop_breaks_when_user_unregistered(
    master_utils, monkeypatch
):
    app = _application(master_utils)
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    user = _make_user(master_utils, app)
    # user never registered -> breaks on first sleep
    reg._checkTaskExecutorForUser(user)


def test_registry_check_loop_breaks_when_all_claimed(master_utils, monkeypatch):
    app = _application(master_utils)
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    user = _make_user(master_utils, app)
    reg.registeredManager.users[user] = user
    reg._checkTaskExecutorForUser(user)  # zero unclaimed -> breaks


def test_registry_check_loop_places_unclaimed_resources(
    master_utils, monkeypatch
):
    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    user = _make_user(master_utils, app, component_id="u-c", host_id="uc")
    reg.registeredManager.users[user] = user
    from utils.master.registry.roles import Actor

    actor = Actor(
        addr=("8.8.8.8", 8000), hostID="h-placement", componentID="a-p"
    )
    user.assignTask(
        actor=actor,
        taskNameLabeled="t1",
        taskToken=user.taskNameToToken["t1"],
        childrenTaskTokens=[],
    )

    calls = []

    def _place(user=None):
        calls.append(user)
        # drain the unclaimed task so the loop can terminate
        user.unclaimedTasks.pop(list(user.unclaimedTasks)[0])

    monkeypatch.setattr(reg, "resourcePlace", _place)
    reg._checkTaskExecutorForUser(user)
    assert calls  # resourcePlace ran at least once
    assert user.countUnclaimedTask() == 0


def test_registry_resource_place_init_path(master_utils, monkeypatch):
    from utils.master.registry.roles import Actor

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    actor = Actor(
        addr=("8.8.8.9", 8001),
        hostID="h-rp",
        componentID="a-rp",
        nameLogPrinting="RP",
        nameConsistent="RP_h",
    )
    reg.registeredManager.actors[actor] = actor
    user = _make_user(master_utils, app, component_id="u-rp", host_id="urp")
    user.assignTask(
        actor=actor,
        taskNameLabeled="t1",
        taskToken=user.taskNameToToken["t1"],
        childrenTaskTokens=["child-tok"],
    )
    reg.resourcePlace(user)
    assert basic.sendMessage.call_count == 1
    _, kwargs = basic.sendMessage.call_args
    assert kwargs["messageSubType"].value == "runTaskExecutor"
    assert kwargs["destination"] is actor
    # networkName absent in non-overlay mode
    assert "networkName" not in kwargs["data"]


def test_registry_resource_place_reuse_path(master_utils, monkeypatch):
    from utils.master.registry.roles import Actor, TaskExecutor
    from utils.master.registry.types import TaskLabeled

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    actor = Actor(
        addr=("8.8.8.10", 8002),
        hostID="h-reuse",
        componentID="a-reuse",
        nameLogPrinting="REUSE",
        nameConsistent="REUSE_h",
    )
    reg.registeredManager.actors[actor] = actor
    user = _make_user(
        master_utils, app, component_id="u-reuse", host_id="ureuse"
    )
    # a request that is placing tasks has a registered user; a handoff naming
    # an unregistered one is dropped as stale
    reg.registeredManager.users[user] = user
    user.assignTask(
        actor=actor,
        taskNameLabeled="t1",
        taskToken=user.taskNameToToken["t1"],
        childrenTaskTokens=[],
    )

    cool = TaskExecutor(
        actorID="a-reuse",
        userID="u-reuse",
        task=TaskLabeled.fromDict({"name": "t1", "token": "old", "label": ""}),
        addr=("8.8.8.11", 8003),
        hostID="h-reuse",
        componentID="te-cool",
        nameLogPrinting="COOL",
        nameConsistent="COOL_h",
    )
    reg.registeredManager.taskExecutors[cool] = cool
    reg.registeredManager.coolTaskExecutors = {actor.hostID: {"t1": {cool}}}
    # a parked executor is one the master has told to wait
    cool.waiting = True

    reg.resourcePlace(user)

    # The placement is reserved, not pushed: the parked executor polls, and the
    # poll carries the assignment back. An unsolicited REUSE never arrived.
    assert basic.sendMessage.call_count == 0
    assert cool.componentID in reg.pendingReuse
    assert reg.pendingReuse[cool.componentID]["taskToken"] == user.taskNameToToken["t1"]
    # the cooled executor was popped out of the pool
    assert reg.registeredManager.coolTaskExecutors[actor.hostID]["t1"] == set()
    # and the poll delivers it
    basic.sendMessage.reset_mock()
    assert reg.deliverReuse(cool) is True
    _, kwargs = basic.sendMessage.call_args
    assert kwargs["messageSubType"].value == "reuse"
    assert kwargs["destination"] is cool
    assert kwargs["data"]["userID"] == "u-reuse"
    assert cool.componentID not in reg.pendingReuse


def test_reuse_handoff_names_the_actor_being_placed(master_utils, monkeypatch):
    """The pool is keyed by host, so the handoff must name the placing actor.

    A parked executor is filed under its host, not under the actor that spawned
    it, so another actor on the same host can be handed the same process. The
    handoff used to name no actor at all, and the executor re-registered with
    the one it was spawned for: the master then filed the process, and every
    READY it sent, under the wrong actor.
    """
    from utils.master.registry.roles import Actor, TaskExecutor
    from utils.master.registry.types import TaskLabeled

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    host = "h-shared"
    old = Actor(
        addr=("9.9.9.1", 8101),
        hostID=host,
        componentID="a-old",
        nameLogPrinting="OLD",
        nameConsistent=f"OLD_{host}",
    )
    new = Actor(
        addr=("9.9.9.2", 8102),
        hostID=host,
        componentID="a-new",
        nameLogPrinting="NEW",
        nameConsistent=f"NEW_{host}",
    )
    reg.registeredManager.actors[old] = old
    # The host now belongs to the new actor; the parked executor below was
    # spawned for the old one.
    reg.registeredManager.actors[new] = new
    user = _make_user(master_utils, app, component_id="u-x", host_id="ux")
    reg.registeredManager.users[user] = user
    user.assignTask(
        actor=new,
        taskNameLabeled="t1",
        taskToken=user.taskNameToToken["t1"],
        childrenTaskTokens=[],
    )
    te = TaskExecutor(
        actorID="a-old",
        userID="u-prev",
        task=TaskLabeled.fromDict({"name": "t1", "token": "old", "label": ""}),
        addr=("9.9.9.3", 8103),
        hostID=host,
        componentID="te-shared",
        name="TaskExecutor-t1-",
        nameLogPrinting="TE",
        nameConsistent="TE_shared",
    )
    reg.registeredManager.taskExecutors[te] = te
    reg.registeredManager.coolTaskExecutors = {host: {"t1": {te}}}
    te.waiting = True

    reg.resourcePlace(user)
    assert te.componentID in reg.pendingReuse
    assert reg.deliverReuse(te) is True
    _, kwargs = basic.sendMessage.call_args
    assert kwargs["data"]["actorID"] == "a-new", (
        "the handoff must name the actor this placement was made for")


def test_reuse_handoff_is_dropped_when_the_host_has_no_actor(
    master_utils, monkeypatch
):
    """A placement made for an actor that has left is not delivered.

    Delivering it would re-register the parked process under an actor the
    registry no longer holds, and the registration would be refused as invalid.
    """
    from utils.master.registry.roles import Actor, TaskExecutor
    from utils.master.registry.types import TaskLabeled

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    actor = Actor(
        addr=("9.9.9.4", 8104),
        hostID="h-gone",
        componentID="a-gone",
        nameLogPrinting="GONE",
        nameConsistent="GONE_h",
    )
    reg.registeredManager.actors[actor] = actor
    user = _make_user(master_utils, app, component_id="u-y", host_id="uy")
    reg.registeredManager.users[user] = user
    user.assignTask(
        actor=actor,
        taskNameLabeled="t1",
        taskToken=user.taskNameToToken["t1"],
        childrenTaskTokens=[],
    )
    te = TaskExecutor(
        actorID="a-gone",
        userID="u-y",
        task=TaskLabeled.fromDict({"name": "t1", "token": "old", "label": ""}),
        addr=("9.9.9.5", 8105),
        hostID="h-gone",
        componentID="te-gone",
        name="TaskExecutor-t1-",
        nameLogPrinting="TE2",
        nameConsistent="TE2_gone",
    )
    reg.registeredManager.taskExecutors[te] = te
    reg.registeredManager.coolTaskExecutors = {"h-gone": {"t1": {te}}}
    te.waiting = True

    reg.resourcePlace(user)
    assert te.componentID in reg.pendingReuse
    # the actor left between the placement and the executor's poll
    del reg.registeredManager.actors[actor.componentID]
    basic.sendMessage.reset_mock()
    assert reg.deliverReuse(te) is False
    assert basic.sendMessage.call_count == 0


def test_registry_resource_place_overlay_adds_network(
    master_utils, monkeypatch
):
    from utils.master.registry.roles import Actor

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, network = _make_registry(
        master_utils,
        monkeypatch,
        container_name="master",
        enableOverlay=True,
        applications={"MyApp": app},
    )
    actor = Actor(
        addr=("8.8.8.12", 8004),
        hostID="h-ov",
        componentID="a-ov",
        nameLogPrinting="OV",
        nameConsistent="OV_h",
    )
    reg.registeredManager.actors[actor] = actor
    user = _make_user(master_utils, app, component_id="u-ov", host_id="uov")
    user.assignTask(
        actor=actor,
        taskNameLabeled="t1",
        taskToken=user.taskNameToToken["t1"],
        childrenTaskTokens=[],
    )
    reg.resourcePlace(user)
    network.generate_network_name.assert_called_once_with(user.nameConsistent)
    _, kwargs = basic.sendMessage.call_args
    assert kwargs["data"]["networkName"] == "net-x"
    assert "networkName" in kwargs["data"]["signedAttributes"]


def test_registry_send_init_task_executor_message(master_utils, monkeypatch):
    from utils.master.registry.roles import Actor

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    actor = Actor(
        addr=("8.8.8.13", 8005),
        hostID="h-send",
        componentID="a-send",
        nameLogPrinting="SEND",
        nameConsistent="SEND_h",
    )
    reg.registeredManager.actors[actor] = actor
    user = _make_user(master_utils, app, component_id="u-send", host_id="usend")
    reg.sendInitTaskExecutorMsg(
        hostID=actor.hostID,
        user=user,
        taskNameLabeled="t1",
        taskToken="tok-send",
        childrenTaskTokens=["c1"],
        networkName="",
    )
    basic.sendMessage.assert_called_once()
    _, kwargs = basic.sendMessage.call_args
    assert kwargs["messageSubType"].value == "runTaskExecutor"
    assert kwargs["data"]["taskName"] == "t1"
    assert kwargs["data"]["taskToken"] == "tok-send"
    assert kwargs["data"]["actorID"] == actor.componentID
    assert kwargs["data"]["signedAttributes"] == [
        "taskName",
        "taskToken",
        "actorID",
        "userID",
        "childrenTaskTokens",
    ]


def test_registry_send_reuse_task_executor_message(master_utils, monkeypatch):
    from utils.master.registry.roles import TaskExecutor
    from utils.master.registry.types import TaskLabeled

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    user = _make_user(master_utils, app, component_id="u-sr", host_id="usr")
    cool = TaskExecutor(
        actorID="a1",
        userID="u-sr",
        task=TaskLabeled.fromDict(
            {"name": "t1", "token": "tok-r", "label": ""}
        ),
        addr=("8.8.8.14", 8006),
        hostID="h1",
        componentID="te-sr",
        nameLogPrinting="SR",
        nameConsistent="SR_h",
    )
    reg.registeredManager.taskExecutors[cool] = cool
    reg.registeredManager.coolTaskExecutors = {"h1": {"t1": {cool}}}
    reg.sendReuseTaskExecutorMsg(
        hostID="h1",
        user=user,
        taskNameLabeled="t1",
        taskToken="new-tok",
        childrenTaskTokens=["c1"],
    )
    basic.sendMessage.assert_called_once()
    _, kwargs = basic.sendMessage.call_args
    assert kwargs["messageSubType"].value == "reuse"
    assert kwargs["destination"] is cool
    assert kwargs["data"]["taskToken"] == "new-tok"
    assert kwargs["data"]["userID"] == user.componentID
    assert kwargs["data"]["childrenTaskTokens"] == ["c1"]


# --------------------------------------------------------------------------- #
# registry/base.py -- placement in flight, the duplicate-executor defect
# --------------------------------------------------------------------------- #


def _in_flight_fixture(master_utils, monkeypatch, component_id="u-if"):
    """A registered actor and user with one task assigned, and a fake clock."""
    from utils.master.registry.roles import Actor

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    actor = Actor(
        addr=("8.8.9.1", 8101),
        hostID="h-if",
        componentID="a-if",
        nameLogPrinting="IF",
        nameConsistent="IF_h",
    )
    reg.registeredManager.actors[actor] = actor
    user = _make_user(master_utils, app, component_id=component_id, host_id="uif")
    reg.registeredManager.users[user] = user
    user.assignTask(
        actor=actor,
        taskNameLabeled="t1",
        taskToken=user.taskNameToToken["t1"],
        childrenTaskTokens=[],
    )
    return reg, basic, user


def _drive_loop(reg, user, monkeypatch, ticks, advance=None):
    """Run the placement loop for ``ticks`` ticks, then break out of it.

    ``advance`` overrides how far each tick moves the fake clock, so a test can
    reach the in-flight deadline in fewer ticks than the loop would need.
    """
    import utils.master.registry.base as rb

    clock = [0.0]
    monkeypatch.setattr(rb, "monotonic", lambda: clock[0])
    seen = [0]

    def _sleep(seconds):
        clock[0] += seconds if advance is None else advance
        seen[0] += 1
        if seen[0] >= ticks:
            raise _LoopDone

    monkeypatch.setattr(rb, "sleep", _sleep)
    with pytest.raises(_LoopDone):
        reg._checkTaskExecutorForUser(user)
    return clock


def _placement_sends(basic):
    return [
        call for call in basic.sendMessage.call_args_list
        if call.kwargs.get("messageSubType").value == "runTaskExecutor"
    ]


def test_registry_placement_not_repeated_while_in_flight(
    master_utils, monkeypatch
):
    """Two ticks, one placement.

    A task whose executor is still registering stays in ``unclaimedTasks``, so
    the loop used to place it again on every tick. Each re-send spawned another
    executor: a nine-task graph ran twenty-one processes, and the experiment
    harness refused those cells. The in-flight mark is what makes the second
    tick skip the task.
    """

    reg, basic, user = _in_flight_fixture(master_utils, monkeypatch)
    _drive_loop(reg, user, monkeypatch, ticks=3)

    assert len(_placement_sends(basic)) == 1
    # The task is still unclaimed, so the loop kept running: the thing under
    # test is the placement count, not the termination.
    assert user.countUnclaimedTask() == 1


def test_registry_placement_reissued_after_in_flight_timeout(
    master_utils, monkeypatch
):
    """A placement that never registers is retried, and only after the bound."""
    import utils.master.registry.base as rb

    reg, basic, user = _in_flight_fixture(
        master_utils, monkeypatch, component_id="u-if2"
    )
    # Two ticks reach the deadline in one step each, so the second tick is the
    # first one allowed to re-place; the third sleep ends the loop.
    _drive_loop(
        reg, user, monkeypatch, ticks=3,
        advance=rb.TASK_EXECUTOR_IN_FLIGHT_TIMEOUT)
    assert len(_placement_sends(basic)) == 2


def test_registry_claim_clears_the_in_flight_placement(master_utils, monkeypatch):
    reg, _, user = _in_flight_fixture(
        master_utils, monkeypatch, component_id="u-if3"
    )
    reg.resourcePlace(user)
    key = next(iter(user.unclaimedTasks))
    assert key in user.inFlightPlacements
    assert user.claimTask(
        hostID=key[0], taskNameLabeled=key[1], taskToken=key[2]) is True
    assert key not in user.inFlightPlacements


def test_registry_placement_marks_before_sending(master_utils, monkeypatch):
    """The mark is written before the send, not after it.

    A registration can land between the mark and the end of the send, and a mark
    written afterwards would overwrite the cleared state with a stale deadline.
    """
    reg, basic, user = _in_flight_fixture(
        master_utils, monkeypatch, component_id="u-if4"
    )
    marks_at_send = []
    original = reg.sendInitTaskExecutorMsg

    def _observe(**kwargs):
        marks_at_send.append(dict(user.inFlightPlacements))
        return original(**kwargs)

    monkeypatch.setattr(reg, "sendInitTaskExecutorMsg", _observe)
    reg.resourcePlace(user)
    key = next(iter(user.unclaimedTasks))
    assert marks_at_send and key in marks_at_send[0]


# --------------------------------------------------------------------------- #
# registry/base.py -- the warm pool: reuse, the pool cap, and its cleanup
# --------------------------------------------------------------------------- #


def _parked_executor(master_utils, actor, user, token="tok-parked",
                     component_id="te-parked", name_consistent="TE_parked"):
    """A record that stands where a cooled, reusable executor stands."""
    from utils.master.registry.roles import TaskExecutor
    from utils.master.registry.types import TaskLabeled

    te = TaskExecutor(
        actorID=actor.componentID,
        userID=user.componentID,
        task=TaskLabeled.fromDict({"name": "t1", "token": token, "label": ""}),
        addr=("6.6.6.6", 7006),
        hostID=actor.hostID,
        componentID=component_id,
        name="TaskExecutor-t1-",
        nameLogPrinting=name_consistent,
        nameConsistent=name_consistent,
        waitTimeout=5,
    )
    return te


def _register_message_for(master_utils, te, user, actor, token):
    from utils.types import ComponentRole

    return _msg(
        master_utils,
        ComponentRole.TASK_EXECUTOR,
        addr=te.addr,
        host_id=te.hostID,
        component_id=te.componentID,
        data={
            "userID": user.componentID,
            "actorID": actor.componentID,
            "taskName": "t1",
            "taskToken": token,
            "domainName": "fogbus2",
        },
    )


def test_registry_reuse_updates_the_record_in_place(master_utils, monkeypatch):
    """A reused executor keeps its identity; no second record is minted.

    The process is the same one at the same address, so a new record leaves the
    old object behind under keys no deregistration reaches. The registry then
    grows by one ghost per reuse, and its length stops meaning "executors".
    """
    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    te = _parked_executor(master_utils, actor, user)
    reg.registeredManager.taskExecutors[te] = te
    te.waiting = True
    te.task.token = ""
    reg.registeredManager.coolTaskExecutors = {actor.hostID: {"t1": {te}}}
    before = len(reg.registeredManager.taskExecutors)
    stale_name = te.nameLogPrinting

    user.assignTask(
        actor=actor, taskNameLabeled="t1", taskToken="tok-new",
        childrenTaskTokens=[])
    basic.sendMessage.reset_mock()
    reg.registerTaskExecutor(
        _register_message_for(master_utils, te, user, actor, "tok-new"))

    after = reg.registeredManager.taskExecutors
    assert len(after) == before, "reuse must not add a record"
    assert after[te.componentID] is te, "the same object is updated"
    assert te.waiting is False
    assert te.task.token == "tok-new"
    _, kwargs = basic.sendMessage.call_args
    assert kwargs["messageSubType"].value == "registered"
    assert kwargs["data"]["taskExecutorID"] == te.componentID
    # The printed name carries the request this process serves, and it changed:
    # a reused executor used to log every later request under the name of the
    # one that paid for its interpreter.
    assert kwargs["data"]["nameLogPrinting"] == te.nameLogPrinting
    assert te.nameLogPrinting != stale_name
    assert f"User-{user.componentID}" in te.nameLogPrinting


def test_registry_deregister_drops_the_executor_from_the_pool(
    master_utils, monkeypatch
):
    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    # The user has already left at request end; the parked executor outlives it.
    user = _make_user(master_utils, app, component_id="u-gone", host_id="ugone")
    te = _parked_executor(master_utils, actor, user)
    te.waiting = True
    reg.registeredManager.taskExecutors[te] = te
    reg.registeredManager.coolTaskExecutors = {actor.hostID: {"t1": {te}}}
    reg.registeredManager.taskExecutors.coolOff(te)

    reg.deregisterTaskExecutor(te)

    assert te not in reg.registeredManager.taskExecutors
    assert te not in reg.registeredManager.coolTaskExecutors.get(
        actor.hostID, {}).get("t1", set())


def test_registry_user_deregistration_respects_the_pool_cap(
    master_utils, monkeypatch
):
    """A full pool means terminate, not park: idle processes cost real memory."""
    import utils.master.registry.base as rb

    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    te = _parked_executor(master_utils, actor, user, component_id="te-live")
    reg.registeredManager.taskExecutors[te] = te
    user.taskNameToExecutor = {"t1": te}
    # The pool is already at its cap with other records.
    parked = {
        _parked_executor(master_utils, actor, user, component_id=f"filler-{i}",
                         name_consistent=f"filler-{i}")
        for i in range(rb.EXECUTOR_POOL_CAP)
    }
    reg.registeredManager.coolTaskExecutors = {actor.hostID: {"t1": set(parked)}}

    reg.deregisterUser(user)

    assert te not in reg.registeredManager.taskExecutors
    assert te.waiting is False


def test_registry_reuse_skips_a_parked_executor_that_left_the_registry(
    master_utils, monkeypatch
):
    """A dead parked executor must not receive a placement nobody will register."""
    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    dead = _parked_executor(master_utils, actor, user, component_id="te-dead",
                           name_consistent="TE_dead")
    reg.registeredManager.coolTaskExecutors = {actor.hostID: {"t1": {dead}}}
    user.assignTask(
        actor=actor, taskNameLabeled="t1", taskToken="tok-skip",
        childrenTaskTokens=[])
    basic.sendMessage.reset_mock()

    reg.resourcePlace(user)

    _, kwargs = basic.sendMessage.call_args
    assert kwargs["messageSubType"].value == "runTaskExecutor"
    assert reg.registeredManager.coolTaskExecutors[actor.hostID]["t1"] == set()


def test_registry_pool_cap_terminates_the_executor_that_would_overflow(
    master_utils, monkeypatch
):
    import utils.master.registry.base as rb
    from utils.master.messageHandler.acknowledgementHandler import (
        AcknowledgementHandler,
    )
    from utils.types import ComponentRole

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    te = _parked_executor(master_utils, actor, user, component_id="te-cap",
                          name_consistent="TE_cap")
    reg.registeredManager.taskExecutors[te] = te
    te.waiting = True
    parked = {
        _parked_executor(master_utils, actor, user, component_id=f"filler-{i}",
                         name_consistent=f"filler-{i}")
        for i in range(rb.EXECUTOR_POOL_CAP)
    }
    reg.registeredManager.coolTaskExecutors = {actor.hostID: {"t1": set(parked)}}
    handler = AcknowledgementHandler(registry=reg, basicComponent=basic)
    basic.sendMessage.reset_mock()

    handler.handleTaskExecutorWaiting(
        _msg(
            master_utils,
            ComponentRole.TASK_EXECUTOR,
            addr=te.addr,
            host_id=te.hostID,
            component_id=te.componentID,
            data={},
        )
    )

    pool = reg.registeredManager.coolTaskExecutors[actor.hostID]["t1"]
    assert te not in pool
    assert basic.sendMessage.call_count == 1
    message = basic.sendMessage.call_args.kwargs["messageToSend"]
    assert message.subType.value == "stop"


# --------------------------------------------------------------------------- #
# registry/base.py -- ending a request: park the executors, forget the client
# --------------------------------------------------------------------------- #


def test_registry_finish_request_parks_and_forgets_the_user(
    master_utils, monkeypatch
):
    """The client is killed after its result, so the request must end here.

    Every request whose client process is killed left a user in the registry
    for ever: 141 archived cells put 141 users there, each holding its
    task-to-executor map, and the deregistration the master waits for never
    arrives. The final result is when the request is over, so it is when both
    the parking and the removal happen.
    """
    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    te = _parked_executor(master_utils, actor, user, component_id="te-end",
                          name_consistent="TE_end")
    te.waitTimeout = 5
    reg.registeredManager.taskExecutors[te] = te
    user.taskNameToExecutor = {"t1": te}
    reg.scheduler.on_user_terminated = MagicMock()

    parked = reg.finishRequest(user)

    assert parked == 1
    assert te.waiting is True
    reg.scheduler.on_user_terminated.assert_called_once()
    assert user.componentID not in reg.registeredManager.users


def test_registry_finish_request_terminates_when_reuse_is_off(
    master_utils, monkeypatch
):
    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    te = _parked_executor(master_utils, actor, user, component_id="te-off",
                          name_consistent="TE_off")
    te.waitTimeout = 0
    reg.registeredManager.taskExecutors[te] = te
    user.taskNameToExecutor = {"t1": te}
    basic.sendMessage.reset_mock()

    parked = reg.finishRequest(user)

    assert parked == 0
    assert te not in reg.registeredManager.taskExecutors
    message = basic.sendMessage.call_args.kwargs["messageToSend"]
    assert message.subType.value == "stop"
    assert user.componentID not in reg.registeredManager.users


# --------------------------------------------------------------------------- #
# registry/base.py -- an actor that declines a placement is not silence
# --------------------------------------------------------------------------- #


def _placement_declined_message(master_utils, actor, user, task,
                               token, placement_id):
    from utils.types import ComponentRole

    return _msg(
        master_utils,
        ComponentRole.ACTOR,
        addr=actor.addr,
        host_id=actor.hostID,
        component_id=actor.componentID,
        data={
            "userID": user.componentID,
            "taskName": task,
            "taskToken": token,
            "placementID": placement_id,
            "reason": "busy",
        },
    )


def _place_once(reg, actor, user, task="t1", token="tok"):
    """Place one task the way the decision handler does, and return the attempt.

    The attempt identifier is minted by the placement itself, so the test reads
    it from the registry rather than inventing one; a refusal that names a
    different identifier is the stale case, which has its own test.
    """
    user.assignTask(actor=actor, taskNameLabeled=task, taskToken=token,
                    childrenTaskTokens=[])
    reg.resourcePlace(user)
    return user.inFlightPlacements[(actor.hostID, task, token)]


def test_registry_declined_placement_is_re_placed_on_another_actor(
    master_utils, monkeypatch
):
    """A refusal must free the task and place it elsewhere at once.

    The actor used to return from a busy check in silence, so the master waited
    out the placement's whole in-flight timeout before the task moved; on a
    pinned placement it never moved at all.
    """
    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor_a = _register_actor(master_utils, reg, host_id="h-a")
    _register_actor(master_utils, reg, host_id="h-b", addr=("2.2.2.3", 7003))
    actor_b = reg.registeredManager.actors["2"]
    _, user = _register_user(master_utils, reg, app)
    attempt = _place_once(reg, actor_a, user, token="tok-1")
    basic.sendMessage.reset_mock()

    accepted = reg.rejectPlacement(_placement_declined_message(
        master_utils, actor_a, user, "t1", "tok-1", attempt.placement_id))

    assert accepted is True
    sends = _placement_sends(basic)
    assert len(sends) == 1
    assert sends[0].kwargs["destination"] is actor_b
    # the old attempt is gone; the new one is in flight to the other actor
    assert (actor_a.hostID, "t1", "tok-1") not in user.inFlightPlacements
    assert (actor_b.hostID, "t1", "tok-1") in user.inFlightPlacements
    # and the refusing actor is passed over for a while
    assert actor_a.busyUntil > 0


def test_registry_declined_placement_for_a_stale_attempt_is_ignored(
    master_utils, monkeypatch
):
    """A refusal that arrives after the retry must not release the retry."""
    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor_a = _register_actor(master_utils, reg, host_id="h-a")
    _, user = _register_user(master_utils, reg, app)
    _place_once(reg, actor_a, user, token="tok-2")
    basic.sendMessage.reset_mock()

    accepted = reg.rejectPlacement(_placement_declined_message(
        master_utils, actor_a, user, "t1", "tok-2", "p-old"))

    assert accepted is False
    assert basic.sendMessage.call_count == 0
    # the newer attempt is still in flight, so no duplicate can start
    assert (actor_a.hostID, "t1", "tok-2") in user.inFlightPlacements


def test_registry_declined_placement_after_registration_is_ignored(
    master_utils, monkeypatch
):
    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor_a = _register_actor(master_utils, reg, host_id="h-a")
    _, user = _register_user(master_utils, reg, app)
    attempt = _place_once(reg, actor_a, user, token="tok-3")
    # the executor registered in the meantime: the task is no longer unclaimed
    user.unclaimedTasks.clear()
    basic.sendMessage.reset_mock()

    accepted = reg.rejectPlacement(_placement_declined_message(
        master_utils, actor_a, user, "t1", "tok-3", attempt.placement_id))

    assert accepted is False
    assert basic.sendMessage.call_count == 0


def test_registry_placement_skips_an_actor_that_is_cooling_down(
    master_utils, monkeypatch
):
    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor_a = _register_actor(master_utils, reg, host_id="h-a")
    _register_actor(master_utils, reg, host_id="h-b", addr=("2.2.2.3", 7003))
    actor_b = reg.registeredManager.actors["2"]
    _, user = _register_user(master_utils, reg, app)
    reg.markActorCooling(actor_a)
    basic.sendMessage.reset_mock()

    user.assignTask(actor=actor_a, taskNameLabeled="t1", taskToken="tok-4",
                    childrenTaskTokens=[])
    reg.resourcePlace(user)

    sends = _placement_sends(basic)
    assert len(sends) == 1
    assert sends[0].kwargs["destination"] is actor_b


# --------------------------------------------------------------------------- #
# registry/base.py -- guards that reuse needs around the pool
# --------------------------------------------------------------------------- #


def test_registry_finish_request_cancels_its_reserved_reuse(
    master_utils, monkeypatch
):
    """A reservation must not outlive the request it was made for.

    The reservation is delivered when the executor polls, and the poll can come
    after the request has finished: the executor would then be told about a user
    that no longer exists and be terminated as an unknown user.
    """
    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    te = _parked_executor(master_utils, actor, user, component_id="te-res",
                          name_consistent="TE_res")
    te.waiting = True
    te.waitTimeout = 5
    reg.registeredManager.taskExecutors[te] = te
    reg.registeredManager.coolTaskExecutors = {actor.hostID: {"t1": {te}}}
    user.assignTask(actor=actor, taskNameLabeled="t1", taskToken="tok-res",
                    childrenTaskTokens=[])
    reg.resourcePlace(user)
    assert te.componentID in reg.pendingReuse
    basic.sendMessage.reset_mock()

    reg.finishRequest(user)

    assert reg.pendingReuse == {}
    # and a late poll finds nothing to deliver, so nothing is sent at all
    assert reg.deliverReuse(te) is False
    assert basic.sendMessage.call_count == 0


def test_registry_ignores_a_poll_from_an_executor_that_is_not_parked(
    master_utils, monkeypatch
):
    """A late poll from a reused executor must not put it back in the pool."""
    from utils.master.messageHandler.acknowledgementHandler import (
        AcknowledgementHandler,
    )
    from utils.types import ComponentRole

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    te = _parked_executor(master_utils, actor, user, component_id="te-busy",
                          name_consistent="TE_busy")
    te.waiting = False  # it has been reused and is running a task
    reg.registeredManager.taskExecutors[te] = te
    handler = AcknowledgementHandler(registry=reg, basicComponent=basic)

    handler.handleTaskExecutorWaiting(
        _msg(master_utils, ComponentRole.TASK_EXECUTOR, addr=te.addr,
             host_id=te.hostID, component_id=te.componentID, data={}))

    assert reg.registeredManager.coolTaskExecutors == {}


def test_registry_ignores_a_ready_for_a_stale_task_token(
    master_utils, monkeypatch
):
    """A READY from the executor's previous request cannot fill this barrier."""
    from utils.master.messageHandler.acknowledgementHandler import (
        AcknowledgementHandler,
    )
    from utils.types import ComponentRole

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    te = _parked_executor(master_utils, actor, user, component_id="te-ready",
                          name_consistent="TE_ready")
    te.task.token = "tok-current"
    reg.registeredManager.taskExecutors[te] = te
    reg.registeredManager.users[user] = user
    handler = AcknowledgementHandler(registry=reg, basicComponent=basic)

    handler.handleReady(
        _msg(master_utils, ComponentRole.TASK_EXECUTOR, addr=te.addr,
             host_id=te.hostID, component_id=te.componentID,
             data={"taskToken": "tok-previous"}))

    assert te.ready.is_set() is False


def test_a_poll_that_is_answered_does_not_park_the_executor(
    master_utils, monkeypatch
):
    """The poll that receives a reuse must not leave the process in the pool.

    A parked executor polls until the master hands it work. Parking it first and
    answering afterwards put a process that is now running a request back into
    the idle pool, where the next placement for the stage could reserve it and
    then wait out the reuse deadline on a process that will never poll again.
    """
    from utils.master.messageHandler.acknowledgementHandler import (
        AcknowledgementHandler,
    )
    from utils.types import ComponentRole

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    user = _make_user(master_utils, app, component_id="u-poll", host_id="upoll")
    reg.registeredManager.users[user] = user
    te = _parked_executor(master_utils, actor, user, component_id="te-poll",
                          name_consistent="TE_poll")
    reg.registeredManager.taskExecutors[te] = te
    te.waiting = True
    reg.pendingReuse[te.componentID] = {
        "user": user, "hostID": actor.hostID, "taskNameLabeled": "t1",
        "taskToken": "tok-reuse", "childrenTaskTokens": [],
    }
    handler = AcknowledgementHandler(registry=reg, basicComponent=basic)
    basic.sendMessage.reset_mock()

    handler.handleTaskExecutorWaiting(
        _msg(master_utils, ComponentRole.TASK_EXECUTOR, addr=te.addr,
             host_id=te.hostID, component_id=te.componentID, data={}))

    _, kwargs = basic.sendMessage.call_args
    assert kwargs["messageSubType"].value == "reuse"
    pool = reg.registeredManager.coolTaskExecutors.get(
        actor.hostID, {}).get("t1", set())
    assert te not in pool, "an executor handed work is not idle"


def test_reactivating_an_executor_unparks_it(master_utils, monkeypatch):
    """A reused process is running a request; the pool must forget it."""
    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    te = _parked_executor(master_utils, actor, user, component_id="te-reup",
                          name_consistent="TE_reup")
    reg.registeredManager.taskExecutors[te] = te
    te.waiting = True
    reg.registeredManager.coolTaskExecutors = {actor.hostID: {"t1": {te}}}
    reg.pendingReuse[te.componentID] = {
        "user": user, "hostID": actor.hostID, "taskNameLabeled": "t1",
        "taskToken": "tok-old", "childrenTaskTokens": [],
    }
    user.assignTask(actor=actor, taskNameLabeled="t1", taskToken="tok-new",
                    childrenTaskTokens=[])

    reg.registerTaskExecutor(
        _register_message_for(master_utils, te, user, actor, "tok-new"))

    assert te.waiting is False
    assert te not in reg.registeredManager.coolTaskExecutors.get(
        actor.hostID, {}).get("t1", set())
    assert te.componentID not in reg.pendingReuse


def test_reserving_skips_a_busy_executor_and_keeps_it_parked(
    master_utils, monkeypatch
):
    """A process that is not parked will never poll, so it is not reserved.

    Skipping it must not remove it from the pool either: it will be parked again
    after the request it is running, and a later placement should find it.
    """
    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    user = _make_user(master_utils, app, component_id="u-res", host_id="ures")
    busy = _parked_executor(master_utils, actor, user, component_id="te-busy",
                            name_consistent="TE_busy")
    idle = _parked_executor(master_utils, actor, user, component_id="te-idle",
                            name_consistent="TE_idle")
    for te in (busy, idle):
        reg.registeredManager.taskExecutors[te] = te
    busy.waiting = False
    idle.waiting = True
    reg.registeredManager.coolTaskExecutors = {
        actor.hostID: {"t1": {busy, idle}}}

    reserved = reg.reserveReuse(
        hostID=actor.hostID, user=user, taskNameLabeled="t1",
        taskToken="tok-res", childrenTaskTokens=[])

    assert reserved is True
    assert idle.componentID in reg.pendingReuse
    assert busy.componentID not in reg.pendingReuse
    assert busy in reg.registeredManager.coolTaskExecutors[actor.hostID]["t1"]


def test_a_finished_request_is_not_reported_as_a_failure(master_utils, monkeypatch):
    """A successful request must not reach a policy's failure path.

    The termination hook is how a scheduler hears that a request ended, and the
    reason string alone could not say whether it ended well: the DRL policy
    turned every termination into ``fail_user``, so each successful request wrote
    a failure record and stopped the episode learning from its next result.
    """

    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    _, user = _register_user(master_utils, reg, app)
    recorded = {}

    class _Scheduler:
        def on_user_terminated(self, user, reason="deregistered", success=False):
            recorded.update(reason=reason, success=success)

    reg.scheduler = _Scheduler()

    reg.finishRequest(user, reason="request finished")

    assert recorded["success"] is True
    assert recorded["reason"] == "request finished"


def test_a_declined_schedule_ends_its_request(master_utils, monkeypatch):
    """A request the scheduler declines must not stay registered."""

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg)
    basic.sendMessage.reset_mock()
    reg.scheduler.schedule = lambda **kwargs: False
    from utils.types import ComponentRole

    reg.registerUser(_msg(
        master_utils, ComponentRole.USER, addr=("3.3.3.3", 7003), host_id="hu1",
        component_id="src-hu1",
        data={"applicationName": "MyApp", "label": "", "domainName": "fogbus2"}))

    assert not reg.registeredManager.users.allItems or \
        "1" not in reg.registeredManager.users
    assert basic.sendMessage.call_count >= 1
    message = basic.sendMessage.call_args.kwargs.get("messageToSend")
    if message is not None:
        assert message.subType.value == "stop"


def test_a_locking_handler_releases_its_lock_when_it_raises():
    """The registry's attribute locks must not survive an exception.

    The decorated handlers send messages and call schedulers; a raise inside one
    used to leave the lock held for the master's lifetime, so every later
    registration blocked behind it.
    """
    from utils.types.decorator.synchronizedAttribute import (
        SynchronizedAttribute,
    )

    calls = []

    class Subject:
        @SynchronizedAttribute
        def record(self, attributeName="x"):
            calls.append(attributeName)
            raise RuntimeError("boom")

    subject = Subject()
    for _ in range(3):
        try:
            # the registry calls its decorated handlers with self passed on
            subject.record(subject, attributeName="shared")
        except RuntimeError:
            pass

    assert calls == ["shared", "shared", "shared"]


# --------------------------------------------------------------------------- #
# Cross-session coolTaskExecutors bare-task keying & per-host idle pool cap
# --------------------------------------------------------------------------- #


def test_cool_task_executors_cross_session_bare_task_reuse(
    master_utils, monkeypatch
):
    """An executor parked by label1 is keyed by bare task and reused by label2."""
    from utils.master.messageHandler.acknowledgementHandler import (
        AcknowledgementHandler,
    )
    from utils.master.registry.roles import TaskExecutor
    from utils.master.registry.types import TaskLabeled
    from utils.types import ComponentRole

    app = _application(master_utils, task_names=("taskA",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg, host_id="h-cross")
    user1 = _make_user(
        master_utils,
        app.copy(withLabel="label1"),
        component_id="u-l1",
        host_id="ul1",
    )
    user2 = _make_user(
        master_utils,
        app.copy(withLabel="label2"),
        component_id="u-l2",
        host_id="ul2",
    )
    reg.registeredManager.users[user1] = user1
    reg.registeredManager.users[user2] = user2

    te = TaskExecutor(
        actorID=actor.componentID,
        userID=user1.componentID,
        task=TaskLabeled.fromDict(
            {"name": "taskA", "token": "", "label": "label1"}
        ),
        addr=("6.6.6.11", 7011),
        hostID=actor.hostID,
        componentID="te-cross",
        name="TaskExecutor-taskA-",
        nameLogPrinting="TE_cross",
        nameConsistent="TE_cross",
        waitTimeout=5,
    )
    te.waiting = True
    reg.registeredManager.taskExecutors[te] = te

    handler = AcknowledgementHandler(registry=reg, basicComponent=basic)
    handler.handleTaskExecutorWaiting(
        _msg(
            master_utils,
            ComponentRole.TASK_EXECUTOR,
            addr=te.addr,
            host_id=te.hostID,
            component_id=te.componentID,
            data={},
        )
    )

    host_pool = reg.registeredManager.coolTaskExecutors[actor.hostID]
    assert "taskA" in host_pool
    assert "taskA-label1" not in host_pool
    assert te in host_pool["taskA"]

    # Session 2 with a distinct label places taskA-label2 and reuses te.
    tok2 = user2.taskNameToToken["taskA-label2"]
    user2.assignTask(
        actor=actor,
        taskNameLabeled="taskA-label2",
        taskToken=tok2,
        childrenTaskTokens=[],
    )
    basic.sendMessage.reset_mock()
    reg.resourcePlace(user2)

    assert basic.sendMessage.call_count == 0
    assert te.componentID in reg.pendingReuse
    assert reg.pendingReuse[te.componentID]["taskNameLabeled"] == "taskA-label2"

    # Polling delivers REUSE with bare task name and session 2's user/token.
    assert reg.deliverReuse(te) is True
    _, kwargs = basic.sendMessage.call_args
    assert kwargs["messageSubType"].value == "reuse"
    assert kwargs["data"]["taskName"] == "taskA"
    assert kwargs["data"]["userID"] == user2.componentID
    assert kwargs["data"]["taskToken"] == tok2

    # Direct sendReuseTaskExecutorMsg also matches bare task across labels.
    reg.registeredManager.coolTaskExecutors[actor.hostID]["taskA"] = {te}
    basic.sendMessage.reset_mock()
    assert (
        reg.sendReuseTaskExecutorMsg(
            hostID=actor.hostID,
            user=user2,
            taskNameLabeled="taskA-label2",
            taskToken="tok-direct",
            childrenTaskTokens=[],
        )
        is True
    )
    _, kwargs = basic.sendMessage.call_args
    assert kwargs["messageSubType"].value == "reuse"
    assert kwargs["data"]["taskName"] == "taskA"


def test_host_pool_cap_for_host_ram_tiers_and_env_override(
    master_utils, monkeypatch
):
    """hostPoolCapForHost scales by RAM (bytes/MiB/GiB) and honors env override."""
    from utils.master.registry.roles import Actor
    from utils.types.hostProfiles import ActorResources, Memory

    monkeypatch.delenv("FB6_HOST_EXECUTOR_POOL_CAP", raising=False)
    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )

    cases = [
        ("h-rpi-bytes", int(1.8 * 1024**3), 8),
        ("h-2.5g-bytes", int(2.5 * 1024**3), 8),
        ("h-4g-bytes", 4 * 1024**3, 16),
        ("h-5g-bytes", 5 * 1024**3, 16),
        ("h-8g-bytes", 8 * 1024**3, 48),
        ("h-1800mb", 1800, 8),
        ("h-4096mb", 4096, 16),
        ("h-8192mb", 8192, 48),
        ("h-2gb", 2.0, 8),
        ("h-4gb", 4.0, 16),
        ("h-16gb", 16.0, 48),
        ("h-zero", 0, 48),
    ]
    for idx, (host_id, mem_max, expected) in enumerate(cases, start=1):
        actor = Actor(
            addr=(f"10.1.0.{idx}", 7000 + idx),
            hostID=host_id,
            componentID=f"a-{idx}",
            nameLogPrinting=f"A-{idx}",
            nameConsistent=f"A_{host_id}",
            actorResources=ActorResources(memory=Memory(maximum=mem_max)),
        )
        reg.registeredManager.actors[actor] = actor
        assert reg.hostPoolCapForHost(host_id) == expected

    assert reg.hostPoolCapForHost("h-missing") == 48

    monkeypatch.setenv("FB6_HOST_EXECUTOR_POOL_CAP", "6")
    assert reg.hostPoolCapForHost("h-rpi-bytes") == 6
    assert reg.hostPoolCapForHost("h-8g-bytes") == 6

    monkeypatch.setenv("FB6_HOST_EXECUTOR_POOL_CAP", "0")
    assert reg.hostPoolCapForHost("h-rpi-bytes") == 8
    monkeypatch.setenv("FB6_HOST_EXECUTOR_POOL_CAP", "not-an-int")
    assert reg.hostPoolCapForHost("h-rpi-bytes") == 8


def test_host_pool_cap_enforced_in_pool_has_room_and_waiting_handler(
    master_utils, monkeypatch
):
    """Per-host cap bounds total parked executors across distinct bare tasks."""
    from utils.master.messageHandler.acknowledgementHandler import (
        AcknowledgementHandler,
    )
    from utils.master.registry.roles import Actor, TaskExecutor
    from utils.master.registry.types import TaskLabeled
    from utils.types import ComponentRole
    from utils.types.hostProfiles import ActorResources, Memory

    monkeypatch.delenv("FB6_HOST_EXECUTOR_POOL_CAP", raising=False)
    app = _application(master_utils, task_names=("t0",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    actor = Actor(
        addr=("10.2.0.1", 7101),
        hostID="h-edge2",
        componentID="a-edge2",
        nameLogPrinting="EDGE2",
        nameConsistent="EDGE2_h",
        actorResources=ActorResources(
            memory=Memory(maximum=int(1.8 * 1024**3))
        ),
    )
    reg.registeredManager.actors[actor] = actor
    assert reg.hostPoolCapForHost(actor.hostID) == 8

    # Park 8 executors across 8 distinct bare tasks (each stage has only 1 < 2).
    parked_by_task = {}
    first_te = None
    for i in range(8):
        te = TaskExecutor(
            actorID=actor.componentID,
            userID="u-1",
            task=TaskLabeled.fromDict(
                {"name": f"task{i}", "token": "", "label": f"s{i}"}
            ),
            addr=("10.2.0.1", 8000 + i),
            hostID=actor.hostID,
            componentID=f"te-{i}",
            name=f"TaskExecutor-task{i}-",
            nameLogPrinting=f"TE_{i}",
            nameConsistent=f"TE_{i}",
            waitTimeout=5,
        )
        te.waiting = True
        reg.registeredManager.taskExecutors[te] = te
        parked_by_task[f"task{i}"] = {te}
        if first_te is None:
            first_te = te
    reg.registeredManager.coolTaskExecutors = {actor.hostID: parked_by_task}

    # A 9th distinct bare task has stage count 0 < 2, but host total is 8 == cap.
    te_overflow = TaskExecutor(
        actorID=actor.componentID,
        userID="u-2",
        task=TaskLabeled.fromDict(
            {"name": "task8", "token": "", "label": "s9"}
        ),
        addr=("10.2.0.1", 8099),
        hostID=actor.hostID,
        componentID="te-overflow",
        name="TaskExecutor-task8-",
        nameLogPrinting="TE_overflow",
        nameConsistent="TE_overflow",
        waitTimeout=5,
    )
    te_overflow.waiting = True
    reg.registeredManager.taskExecutors[te_overflow] = te_overflow

    assert reg.poolHasRoom(te_overflow) is False

    handler = AcknowledgementHandler(registry=reg, basicComponent=basic)
    basic.sendMessage.reset_mock()
    handler.handleTaskExecutorWaiting(
        _msg(
            master_utils,
            ComponentRole.TASK_EXECUTOR,
            addr=te_overflow.addr,
            host_id=te_overflow.hostID,
            component_id=te_overflow.componentID,
            data={},
        )
    )
    assert "task8" not in reg.registeredManager.coolTaskExecutors[actor.hostID]
    assert basic.sendMessage.call_count == 1
    msg = basic.sendMessage.call_args.kwargs["messageToSend"]
    assert msg.subType.value == "stop"

    # An already-parked executor re-polling at host cap must NOT be terminated.
    basic.sendMessage.reset_mock()
    handler.handleTaskExecutorWaiting(
        _msg(
            master_utils,
            ComponentRole.TASK_EXECUTOR,
            addr=first_te.addr,
            host_id=first_te.hostID,
            component_id=first_te.componentID,
            data={},
        )
    )
    assert basic.sendMessage.call_count == 0
    assert first_te in reg.registeredManager.coolTaskExecutors[actor.hostID]["task0"]


# --------------------------------------------------------------------------- #
# Reason-aware actor cooldowns in markActorCooling / rejectPlacement
# --------------------------------------------------------------------------- #


def test_registry_mark_actor_cooling_reason_based_cooldowns(
    master_utils, monkeypatch
):
    """Burst and capacity/RAM refusals use fixed non-escalating cooldowns;
    general busy refusals keep exponential 15 -> 30 -> 60s escalation."""
    import utils.master.registry.base as rb

    app = _application(master_utils, task_names=("t1",))
    reg, _, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor = _register_actor(master_utils, reg, host_id="h-cool")
    monkeypatch.setattr(rb, "monotonic", lambda: 1000.0)

    # Burst limit: repeated calls stay at 4s and never increment busyCount.
    for _ in range(3):
        reg.markActorCooling(actor, reason="actor_spawn_burst_limit")
        assert actor.busyUntil == 1004.0
        assert getattr(actor, "busyCount", 0) == 0

    # Capacity full and low memory: repeated calls stay at 10s without escalating.
    for reason in (
        "actor_executor_capacity_full",
        "actor_executor_capacity_full",
        "actor_low_memory",
        "actor_low_memory",
    ):
        reg.markActorCooling(actor, reason=reason)
        assert actor.busyUntil == 1010.0
        assert getattr(actor, "busyCount", 0) == 0

    # Default / 'busy': exact 15 -> 30 -> 60 -> 60 progression.
    expected_deadlines = [1015.0, 1030.0, 1060.0, 1060.0]
    for idx, expected_until in enumerate(expected_deadlines, start=1):
        if idx == 1:
            reg.markActorCooling(actor)
        else:
            reg.markActorCooling(actor, reason="busy")
        assert actor.busyCount == idx
        assert actor.busyUntil == expected_until


def test_registry_reject_placement_forwards_reason_and_one_arg_fallback(
    master_utils, monkeypatch
):
    """rejectPlacement forwards reason to markActorCooling and falls back cleanly
    when a subclass overrides markActorCooling(actor) with a single argument."""
    import utils.master.registry.base as rb

    app = _application(master_utils, task_names=("t1",))
    reg, basic, _, _ = _make_registry(
        master_utils, monkeypatch, applications={"MyApp": app}
    )
    _, actor_a = _register_actor(master_utils, reg, host_id="h-a")
    _register_actor(master_utils, reg, host_id="h-b", addr=("2.2.2.3", 7003))
    actor_b = reg.registeredManager.actors["2"]
    _, user = _register_user(master_utils, reg, app)

    monkeypatch.setattr(rb, "monotonic", lambda: 2000.0)
    attempt = _place_once(reg, actor_a, user, token="tok-burst")
    basic.sendMessage.reset_mock()

    msg = _placement_declined_message(
        master_utils, actor_a, user, "t1", "tok-burst", attempt.placement_id
    )
    msg.data["reason"] = "actor_spawn_burst_limit"
    assert reg.rejectPlacement(msg) is True
    assert actor_a.busyUntil == 2004.0
    assert getattr(actor_a, "busyCount", 0) == 0
    sends = _placement_sends(basic)
    assert len(sends) == 1
    assert sends[0].kwargs["destination"] is actor_b

    # Verify fallback when markActorCooling only accepts (actor,).
    called_with = []
    monkeypatch.setattr(
        reg, "markActorCooling", lambda actor: called_with.append(actor)
    )
    attempt2 = _place_once(reg, actor_b, user, token="tok-legacy")
    msg2 = _placement_declined_message(
        master_utils, actor_b, user, "t1", "tok-legacy", attempt2.placement_id
    )
    msg2.data["reason"] = "actor_low_memory"
    assert reg.rejectPlacement(msg2) is True
    assert called_with == [actor_b]

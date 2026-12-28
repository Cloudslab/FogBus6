"""Frozen protocol surface: enum member counts, wire values, cross-module
consistency.

These enums (shared/sources/utils/types/message/* and component/role.py) are the
inter-component contract — a changed value breaks every component. Pin them.
"""

from __future__ import annotations

MODULES = ["actor", "master", "remoteLogger", "taskExecutor", "user"]


def test_enum_counts(fake_env, utils_importer):
    utils_importer("master")
    from utils.types import (
        ComponentRole,
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )

    assert len(MessageType) == 11
    assert len(MessageSubType) == 43
    assert len(MessageSubSubType) == 7
    assert len(ComponentRole) == 6
    # ComponentRole lacks @unique (role.py:4) — assert value uniqueness
    # explicitly
    assert len(set(v.value for v in ComponentRole)) == 6


def test_enum_wire_strings(fake_env, utils_importer):
    utils_importer("master")
    from utils.types import ComponentRole, MessageSubType, MessageType

    assert MessageType.DATA.value == "data"
    assert MessageType.RESOURCE_DISCOVERY.value == "resourceDiscovery"
    assert MessageSubType.RUN_TASK_EXECUTOR.value == "runTaskExecutor"
    assert MessageSubType.SERVICE_READY.value == "serviceReady"
    assert ComponentRole.MASTER.value == "Master"
    assert ComponentRole.TASK_EXECUTOR.value == "TaskExecutor"


def test_protocol_values_consistent_across_modules(fake_env, utils_importer):
    """Every module imports the shared enums fresh; the wire values must
    match."""
    reference = None
    for module in MODULES:
        utils_importer(module)
        from utils.types import MessageSubType

        values = {v.name: v.value for v in MessageSubType}
        if reference is None:
            reference = values
        else:
            assert values == reference

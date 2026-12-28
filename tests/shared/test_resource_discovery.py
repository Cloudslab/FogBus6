"""Light-touch resource-discovery checks (best-effort; import + pure
round-trip)."""

from __future__ import annotations


def test_resource_discovery_imports(fake_env, utils_importer):
    utils_importer("master")
    import utils.resourceDiscovery  # noqa: F401
    from utils.resourceDiscovery import DiscoveredActors, ResourcesDiscovery

    assert ResourcesDiscovery is not None
    assert DiscoveredActors is not None


def test_discovered_actors_roundtrip_if_serializable(fake_env, utils_importer):
    utils_importer("master")
    from utils.resourceDiscovery.discovered.actors import DiscoveredActors

    instance = DiscoveredActors()
    if hasattr(instance, "toDict"):
        d = instance.toDict()
        # round-trip must be stable if a fromDict exists
        if hasattr(type(instance), "fromDict"):
            assert type(instance).fromDict(d).toDict() == d

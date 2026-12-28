import os

from .base import Config, load_config_environment

environment = load_config_environment(__file__)

portRangeStr = environment["ACTOR_PORT_RANGE"]
portRange = portRangeStr.split("-")


class ConfigActor(Config):
    portRange: tuple[int, int] = (int(portRange[0]), int(portRange[1]))
    #: The tier this host serves (``edge``, ``fog`` or ``cloud``). Reported to
    #: the master at registration so its residency masks can match it; empty
    #: means the host is unlabelled and is not eligible for a masked task class.
    # The process environment wins over .env: one checkout starts several
    # actors on one host, and each needs its own tier.
    tier: str = (
        os.environ.get("ACTOR_TIER")
        or environment.get("ACTOR_TIER")
        or ""
    ).strip().lower()

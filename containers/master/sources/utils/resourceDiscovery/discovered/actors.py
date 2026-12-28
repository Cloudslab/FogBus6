from ...config import ConfigActor
from ...types import ComponentRole
from .base import Discovered

_portRange = ConfigActor.portRange
_actorPortRange: tuple[int, int] = (_portRange[0], _portRange[1] + 1)


class DiscoveredActors(Discovered):
    def __init__(self, portRange: tuple[int, int] = _actorPortRange):
        Discovered.__init__(self, role=ComponentRole.ACTOR, portRange=portRange)

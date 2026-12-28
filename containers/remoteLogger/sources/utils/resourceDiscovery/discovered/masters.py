from ...config import ConfigMaster
from ...types import ComponentRole
from .base import Discovered

_portRange = ConfigMaster.portRange
_masterPortRange: tuple[int, int] = (_portRange[0], _portRange[1] + 1)


class DiscoveredMasters(Discovered):
    def __init__(self, portRange: tuple[int, int] = _masterPortRange):
        Discovered.__init__(
            self, role=ComponentRole.MASTER, portRange=portRange
        )

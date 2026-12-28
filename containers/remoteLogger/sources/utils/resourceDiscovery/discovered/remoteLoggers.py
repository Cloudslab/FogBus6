
from ...config import ConfigRemoteLogger
from ...types import ComponentRole
from .base import Discovered

_portRange = ConfigRemoteLogger.portRange
_remoteLoggerPortRange: tuple[int, int] = (_portRange[0], _portRange[1])


class DiscoveredRemoteLoggers(Discovered):

    def __init__(self, portRange: tuple[int, int] = _remoteLoggerPortRange):
        Discovered.__init__(
            self,
            role=ComponentRole.REMOTE_LOGGER,
            portRange=
            portRange)

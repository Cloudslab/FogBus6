from ....types.basic.address import Address
from ....types.component import Component
from ....types.component.role import ComponentRole
from ....types.hostProfiles import ActorResources


class Actor(Component):

    def __init__(
            self,
            addr: Address = ('0.0.0.0', 0),
            hostID: str = None,
            componentID: str = None,
            name: str = None,
            nameLogPrinting: str = None,
            nameConsistent: str = None,
            actorResources: ActorResources = ActorResources(),
            domainName: str = 'fogbus2',
            tier: str = None):
        Component.__init__(
            self,
            role=ComponentRole.ACTOR,
            addr=addr,
            hostID=hostID,
            componentID=componentID,
            name=name,
            nameLogPrinting=nameLogPrinting,
            nameConsistent=nameConsistent,
            domainName=domainName)
        self.actorResources = actorResources
        #: The tier the actor reported at registration (``ACTOR_TIER``), or
        #: ``None`` when it reported none. Residency masks match on this, and an
        #: unlabelled actor is not eligible for a masked task class.
        self.tier = (str(tier).strip().lower() or None) if tier else None
        #: Until when placements should pass this actor over, and how many
        #: refusals produced it. Set by the registry when the actor declines a
        #: placement; it lives and dies with the registration record.
        self.busyUntil: float = 0.0
        self.busyCount: int = 0

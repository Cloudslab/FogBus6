from abc import abstractmethod

from ....component.basic import BasicComponent
from ....types import Component, MessageSubType, MessageType
from ...registry.roles import User


class Scaler:

    def __init__(
            self,
            schedulerName: str,
            minimumActors: int,
            basicComponent: BasicComponent):
        self.minimumActors = minimumActors
        self.schedulerName = schedulerName
        self.basicComponent = basicComponent

    @abstractmethod
    def scale(self, *args, **kwargs) -> Component:
        raise NotImplementedError

    def notifyUser(self, user: User, anotherMaster: Component):
        data = {'masterAddr': list(anotherMaster.addr)}
        self.basicComponent.sendMessage(
            messageType=MessageType.SCALING,
            messageSubType=MessageSubType.CONNECT_TO_NEW_MASTER,
            data=data,
            destination=user)


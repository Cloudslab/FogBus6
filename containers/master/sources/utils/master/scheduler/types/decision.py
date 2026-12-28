from pprint import pformat

from ....types import SerializableDictionary
from ...registry.roles import User


class Decision(SerializableDictionary):

    def __init__(
            self,
            user: User,
            indexSequence: list[str],
            indexToHostID: dict[str, str],
            schedulingTime: float,
            cost: float = -1,
            evaluationRecord: list[float] = None):
        if evaluationRecord is None:
            self.evaluationRecord = []
        else:
            self.evaluationRecord = evaluationRecord
        self.schedulingTime = schedulingTime
        self.user = user
        self.indexToHostID = indexToHostID
        self.indexSequence = indexSequence
        self.cost: float = cost

    def __repr__(self):
        represent = '{}, {:.2f}'.format(self.user.application.nameWithLabel,
                                  self.cost)
        return represent

    def __str__(self):
        return pformat(
            object=self.__dict__,
            indent=3)

    def hostIDSequence(self) -> list[str]:
        return self.indexToHostID

    @staticmethod
    def fromDict(inDict: dict):
        decision = Decision(
            user=inDict['user'],
            indexSequence=inDict['indexSequence'],
            indexToHostID=inDict['indexToHostID'],
            schedulingTime=inDict['schedulingTime'],
            evaluationRecord=inDict['evaluationRecord'],
            cost=inDict['cost'])
        return decision

    def toDict(self) -> dict:
        inDict = {
            'user': self.user.toDict(),
            'indexSequence': self.indexSequence,
            'indexToHostID': self.indexToHostID,
            'evaluationRecord': self.evaluationRecord,
            'schedulingTime': self.schedulingTime,
            'cost': self.cost}
        return inDict

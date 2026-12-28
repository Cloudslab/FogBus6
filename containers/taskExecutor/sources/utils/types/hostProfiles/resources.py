from ..basic import AutoDictionary
from .cpu import CPU
from .memory import Memory


class Resources(AutoDictionary):
    def __init__(
        self,
        cpu: CPU = CPU(),  # noqa: B008
        memory: Memory = Memory(),
    ):
        self.cpu = cpu
        self.memory = memory

    def toDict(self):
        inDict = {"cpu": self.cpu.toDict(), "memory": self.memory.toDict()}
        return inDict

    @staticmethod
    def fromDict(inDict: dict):
        profiles = Resources(
            cpu=CPU.fromDict(inDict["cpu"]),
            memory=Memory.fromDict(inDict["memory"]),
        )
        return profiles

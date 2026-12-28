from abc import abstractmethod


class SerializableDictionary:
    @staticmethod
    @abstractmethod
    def fromDict(inDict: dict):
        pass

    @abstractmethod
    def toDict(self) -> dict:
        pass

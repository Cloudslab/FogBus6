from abc import abstractmethod


class SerializableList:
    @staticmethod
    @abstractmethod
    def fromList(inList: list):
        pass

    @abstractmethod
    def toList(self) -> list:
        pass

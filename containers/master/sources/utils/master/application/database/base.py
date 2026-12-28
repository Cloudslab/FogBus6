from abc import abstractmethod

from ..base import Application
from ..task.base import Task


class BaseDatabase:
    @abstractmethod
    def readTasks(self) -> list[Task]:
        pass

    @abstractmethod
    def writeTask(self, task: Task):
        pass

    @abstractmethod
    def readApplications(self) -> list[Application]:
        pass

    @abstractmethod
    def writeApplication(self, application: Application):
        pass

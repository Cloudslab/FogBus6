
from ..roles.taskExecutor import TaskExecutor
from .actors import RegisteredActors
from .masters import RegisteredMasters
from .taskExecutors import RegisteredTaskExecutors
from .users import RegisteredUsers


class RegisteredManager:
    def __init__(self):
        self.actors: RegisteredActors = RegisteredActors()
        self.users = RegisteredUsers()
        self.taskExecutors = RegisteredTaskExecutors()
        self.masters = RegisteredMasters()
        # TODO: Thread Safe
        self.coolTaskExecutors: dict[str, dict[str, set[TaskExecutor]]] = {}

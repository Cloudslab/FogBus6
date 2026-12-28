
from ..config import MySQLEnvironment
from .base import Application
from .database.memoryDB import MemoryDatabase
from .database.mysqlDB import MySQLDatabase
from .task.base import Task

Applications = dict[str, Application]
TaskDependencies = dict[str, Task]


class ApplicationManager:

    def __init__(
            self,
            databaseType: str = 'MariaDB'):
        """
        Initialize application manager with requires database
        :param databaseType: the database type
        """
        if databaseType == 'MariaDB':
            self.database = MySQLDatabase(
                user=MySQLEnvironment.user,
                password=MySQLEnvironment.password,
                host=MySQLEnvironment.host,
                port=MySQLEnvironment.port)
        elif databaseType == 'OracleAutonomousDatabase':
            # Imported lazily so cx_Oracle is not required unless this
            # backend is actually selected.
            from .database.adb import OracleAutonomousDatabase
            self.database = OracleAutonomousDatabase()
        elif databaseType == 'Memory':
            self.database = MemoryDatabase()
        else:
            raise ValueError('DatabaseType not supported: ' + databaseType)
        self.tasks: TaskDependencies = self.database.readTasks()
        self.applications: Applications = self.database.readApplications()

    def load(self):
        self.applications = self.database.readApplications()
        self.tasks = self.database.readTasks()

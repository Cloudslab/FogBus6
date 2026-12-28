import os
from json import loads

try:
    import cx_Oracle
except ImportError:
    cx_Oracle = None  # type: ignore[assignment]

from ..base import Application
from ..task.base import Task
from ..task.dependency.base import TaskWithDependency
from .base import BaseDatabase


class OracleAutonomousDatabase(BaseDatabase):

    def __init__(
            self,
            user: str = 'admin',
            password: str = '',
            dsn: str = 'fogbus2_high',
            **kwargs):
        BaseDatabase.__init__(self)

        if cx_Oracle is None:
            raise ImportError("Optional 'cx_Oracle' package is required for OracleAutonomousDatabase")
        connection = cx_Oracle.connect(
            user=user,
            password=password or os.environ.get('ORACLE_ADB_PASSWORD', ''),
            dsn=dsn)

        # Obtain a cursor
        self.cursor = connection.cursor()

    def readTasks(self) -> dict[str, Task]:
        """
        Get tasks from database
        :return: A list of task objects
        """
        sql = 'SELECT NAME FROM ( \
                SELECT t.*, ROWID \
                FROM ADMIN.TASKS t \
            )'
        self.cursor.execute(sql)
        tasks = {}
        rows = self.cursor.fetchall()
        for row in rows:
            taskName = row[0]
            tasks[taskName] = Task(taskName)
        return tasks

    def writeTask(self, taskName: str):
        """
        Save a task in database
        :param taskName: task name
        :return: None
        """
        pass

    def readApplications(self) -> dict[str, Application]:
        """
        Read applications from database
        :return: An application list. Key is application name in str and
        value is application object
        """
        sql = 'SELECT * FROM ( \
                SELECT t.* \
                FROM ADMIN.APPLICATIONS t \
            )'
        self.cursor.execute(sql)
        result = self.cursor.fetchall()
        applications = {}
        for applicationName, tasksWithDependencyStr, entryTasksInJson in \
                result:
            tasksWithDependency = {}
            tasksWithDependencyStr = tasksWithDependencyStr.read()
            entryTasksInJson = entryTasksInJson.read()
            for taskName, taskWithDependencyIndict \
                    in loads(tasksWithDependencyStr).items():
                parents = set([Task(name) for name in
                               taskWithDependencyIndict['parents']])
                children = set([Task(name) for name in
                                taskWithDependencyIndict['children']])
                taskWithDependency = TaskWithDependency(
                    name=taskName,
                    parents=parents,
                    children=children)
                tasksWithDependency[taskName] = taskWithDependency
            entryTasks = []
            for taskName in loads(entryTasksInJson):
                entryTasks.append(tasksWithDependency[taskName])
            applications[applicationName] = Application(
                applicationName,
                tasksWithDependency,
                entryTasks=entryTasks)
        return applications

    def writeApplication(self, application: Application):
        """
        Save an application to database
        :param application: Application object
        :return: None
        """
        pass

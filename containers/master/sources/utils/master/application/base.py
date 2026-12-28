
from ...config import ConfigMaster
from ...types import SerializableDictionary
from .task.dependency.base import TaskWithDependency


class Application(SerializableDictionary):
    def __init__(
            self,
            name: str,
            tasksWithDependency: dict[str, TaskWithDependency],
            entryTasks: list[TaskWithDependency],
            label: str = '',
            tierMask: dict | None = None,
            stageTaskNames: list[str] | None = None,
            edgePayloads: dict[str, dict[str, int]] | None = None):
        self.name = name
        self.tasksWithDependency = tasksWithDependency
        self.entryTasks = entryTasks
        self.label = label
        #: Task class -> tiers the class may execute on. An application that
        #: carries none inherits the master's configured mask, so the live
        #: schedulers enforce residency without every application spec naming it.
        # Normalise to tuples here so the mask survives the list form the
        # database and ``copy`` round-trip uses, and compares equal either way.
        self.tierMask: dict = {
            str(key): (tuple(tiers) if not isinstance(tiers, str) else (tiers,))
            for key, tiers in dict(
                tierMask if tierMask is not None else ConfigMaster.tierMask
            ).items()
        }
        #: The stages a fused application executes in one process, named as the
        #: distributed application names them. Empty for a normal application.
        #: A fused placement runs every stage on one actor, so the schedulers
        #: intersect these stages' residency masks (see
        #: ``utils.master.scheduler.tierMask.fusedAllowedIndices``).
        self.stageTaskNames: list[str] = [
            str(taskName) for taskName in (stageTaskNames or [])]
        #: Directed edge payload map ``{src_bare: {dst_bare: bytes_uv}}``.
        self.edgePayloads: dict[str, dict[str, int]] = {
            str(src): {str(dst): int(val) for dst, val in dict(dsts).items()}
            for src, dsts in dict(edgePayloads or {}).items()
            if isinstance(dsts, dict)
        }
        self.nameWithLabel = name
        self.taskNameList: list[str] = []
        self.sendDataToIndex: int = 0
        self.entryTaskNameList: list[str] = []
        self.refreshAttributes()

    def __repr__(self):
        if self.label == '':
            return 'Application(name = {})'.format(self.name)
        return 'Application(name = {})'.format(self.nameWithLabel)

    def refreshAttributes(self):
        taskList = list(self.tasksWithDependency.keys())
        if self.label == '':
            self.taskNameList = taskList
            self.entryTaskNameList = [task.name for task in self.entryTasks]
            return
        self.nameWithLabel = '{}-{}'.format(self.name, self.label)
        self.taskNameList = ['' for _ in range(len(taskList))]
        for i, taskName in enumerate(taskList):
            self.taskNameList[i] = '{}-{}'.format(taskName, self.label)
        entryTaskNameList = ['{}-{}'.format(task.name, self.label) for task in
                             self.entryTasks]
        self.entryTaskNameList = entryTaskNameList

    @staticmethod
    def fromDict(inDict: dict):
        application = Application(
            name=inDict['name'],
            tasksWithDependency=inDict['tasksWithDependency'],
            entryTasks=inDict['entryTasks'],
            label=inDict['label'],
            tierMask=inDict.get('tierMask'),
            stageTaskNames=inDict.get('stageTaskNames'),
            edgePayloads=inDict.get('edgePayloads'))
        return application

    def toDict(self) -> dict:
        inDict = {
            'name': self.name,
            'tasksWithDependency': self.tasksWithDependency,
            'entryTasks': self.entryTasks,
            'label': self.label,
            'tierMask': {key: list(tiers)
                         for key, tiers in self.tierMask.items()},
            'stageTaskNames': list(self.stageTaskNames),
            'edgePayloads': {
                src: dict(dsts) for src, dsts in self.edgePayloads.items()
            },
        }
        return inDict

    def copy(self, withLabel: str = ''):
        inDict = self.toDict()
        inDict['label'] = withLabel
        duplicatedApplication = self.fromDict(inDict)
        return duplicatedApplication


from ..base import Task


class TaskWithDependency(Task):

    def __init__(
            self,
            name: str,
            parents: set[Task] = None,
            children: set[Task] = None):
        Task.__init__(
            self,
            name=name)
        if parents is None:
            parents = set()
        if children is None:
            children = set()
        self.parents = parents
        self.children = children

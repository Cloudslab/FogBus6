from typing import Union

from ....types import Address
from ..roles import TaskExecutor
from .base import Registered

MapUnion = Union[str, str, str, Address]
MapTuple = tuple[str, str, str, Address]


class RegisteredTaskExecutors(Registered):

    def __init__(self):
        Registered.__init__(self)
        self.keyMap: dict[MapUnion, MapTuple] = {}

    def __setitem__(self, key, taskExecutor: TaskExecutor):
        self._setitem(key=key, taskExecutor=taskExecutor)

    def __delitem__(self, key):
        self._delitem(key)

    def __contains__(self, taskExecutor: TaskExecutor) -> bool:
        return self._contains(taskExecutor=taskExecutor)

    def __getitem__(self, key) -> TaskExecutor:
        return self._getitem(key)

    def _setitem(self, key, taskExecutor):
        self.lock.acquire()
        componentID = taskExecutor.componentID
        nameConsistent = taskExecutor.nameConsistent
        task = taskExecutor.task
        addr = taskExecutor.addr
        self.dict.__setitem__(componentID, taskExecutor)
        self.dict.__setitem__(nameConsistent, taskExecutor)
        self.dict.__setitem__(task.token, taskExecutor)
        self.dict.__setitem__(addr, taskExecutor)
        t = (componentID, nameConsistent, task.token, addr)
        self.keyMap[componentID] = t
        self.keyMap[nameConsistent] = t
        self.keyMap[task.token] = t
        self.keyMap[addr] = t
        # The base container counts what it holds through this set; leaving it
        # empty made len() always zero, so every "the registry grew" check was
        # vacuous and the pool's size could not be reported.
        self.allItems.add(taskExecutor)
        self.lock.release()

    def _getitem(self, key) -> TaskExecutor:
        self.lock.acquire()
        taskExecutor = self.dict[key]
        self.lock.release()
        return taskExecutor

    def _delitem(self, key):
        self.lock.acquire()
        try:
            componentID, nameConsistent, taskToken, addr = self.keyMap[key]
            target = self.dict.get(componentID) or self.dict.get(key)
            self.allItems.discard(target)
            for k in (componentID, taskToken, addr):
                self.dict.pop(k, None)
                self.keyMap.pop(k, None)
            if self.dict.get(nameConsistent) is target:
                self.dict.pop(nameConsistent, None)
            if self.keyMap.get(nameConsistent) == (
                    componentID, nameConsistent, taskToken, addr):
                self.keyMap.pop(nameConsistent, None)
        finally:
            self.lock.release()

    def _contains(self, taskExecutor: TaskExecutor) -> bool:
        self.lock.acquire()
        ret = False
        if isinstance(taskExecutor, str):
            if taskExecutor in self.dict:
                ret = True
            self.lock.release()
            return ret
        if not isinstance(taskExecutor, TaskExecutor):
            self.lock.release()
            return False
        elif taskExecutor.componentID in self.dict:
            ret = True
        elif taskExecutor.nameConsistent in self.dict:
            ret = True
        elif taskExecutor.task.token in self.dict:
            ret = True
        elif taskExecutor.addr in self.dict:
            ret = True
        self.lock.release()
        return ret

    def coolOff(self, taskExecutor: TaskExecutor):
        """Mark an executor idle so the registry may hand it a new task.

        Clearing the token and setting ``waiting`` is the whole record: the
        registry's pool (``coolTaskExecutors``, keyed by host and task) is what
        placement reads, and ``discardCooling`` cleans it. This container used
        to keep a second index of the same parked executors, keyed by consistent
        name, that no placement consulted and only ``getFromCoolOff`` read - and
        that reader was never called, so the index could only drift from the
        pool it duplicated.
        """
        if not self.__contains__(taskExecutor):
            return
        taskExecutor.lock.acquire()
        taskExecutor.task.token = ''
        taskExecutor.waiting = True
        taskExecutor.lock.release()

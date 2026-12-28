from queue import Queue
from threading import Event, Thread

import numpy as np

from ......types import ComponentRole
from .....logger.allSystemPerformance import AllSystemPerformance
from .....registry.roles import Actor, Master, User
from ....estimator import Estimator


class GeneticProblem:
    """Scheduling fitness: estimate each chromosome's cost, then scalarize.

    A chromosome is ``variableNum + 2`` genes: one actor index per task plus
    two load-balancing factors ``a``/``b``. Fitness is the batch-normalized
    scalarization ``F = a * (cost / max_cost) + b * right`` (``geneticProblem``
    scalarizes below). ``max_cost`` is the batch maximum, so F values are only
    comparable within one evaluation batch -- both the GA and its baseline
    share this.

    Cost estimation runs on a small thread-pool keyed off the estimator; the
    workers are daemon threads so the interpreter can exit cleanly at test end.
    """

    def __init__(
            self,
            user: User,
            master: Master,
            systemPerformance: AllSystemPerformance,
            allActors: list[Actor],
            isContainerMode: bool,
            populationSize: int,
            threadNum: int = 4):
        self.threadNum = threadNum
        self.populationSize = populationSize
        self.individualEvents = [Event() for _ in range(self.populationSize)]
        self.individualQueue: Queue[tuple[int, list[int], Event]] = Queue()
        self.result = np.asarray([.0 for _ in range(self.populationSize)])
        self.resultAB = np.asarray([.0 for _ in range(self.populationSize)])
        self.runEvaluationThreadPool(threadNum=threadNum)

        self.estimator = Estimator(
            user=user,
            master=master,
            systemPerformance=systemPerformance,
            allActors=allActors,
            isContainerMode=isContainerMode)

        self.choicesEachVariable = [len(actors) - 1 for actors in
                                    self.estimator.actorsByTaskName.values()]
        self.variableNum = len(self.estimator.taskList)

        A, B = (0.5, 1), (0.1, 1)
        self.lowerBound = [0 for _ in range(self.variableNum)]
        self.lowerBound.extend([A[0], B[0]])
        self.upperBound = list(self.choicesEachVariable)  # copy — see below
        self.upperBound.extend([A[1], B[1]])
        self.n_obj = 1
        self.n_var = self.variableNum + 2
        self.evaluationRecords = []

    def getChoicesEachVariable(self, actorsByTaskName: dict[str, Actor]) \
            -> list[int]:
        choicesEachVariable = [0 for _ in range(len(actorsByTaskName))]
        i = 0
        for taskName, actors in self.estimator.actorsByTaskName.items():
            num = len(actors)
            if num <= 0:
                Exception(
                    'There is no {} has image for {}'.format(
                        ComponentRole.ACTOR.value, taskName))
            choicesEachVariable[i] = num - 1
            i += 1
        return choicesEachVariable

    def runEvaluationThreadPool(self, threadNum: int = 4):
        for i in range(threadNum):
            # daemon: the workers block on the queue for the lifetime of the
            # process; daemon keeps pytest / the interpreter from hanging on
            # exit while scheduling semantics are unchanged.
            Thread(target=self.estimationThread, daemon=True).start()

    def estimationThread(self):
        while True:
            i, individual, event = self.individualQueue.get()
            self.result[i] = self.estimator.estimateCost(individual)
            event.set()

    def _evaluate(self, indexSequenceList, out, *args, **kwargs):
        for i in range(len(indexSequenceList)):
            for j in range(len(indexSequenceList[i][:-2])):
                indexSequenceList[i][j] = int(indexSequenceList[i][j])

        for i, indexSequence in enumerate(indexSequenceList):
            self.individualQueue.put(
                (i, indexSequence, self.individualEvents[i]))
        for event in self.individualEvents:
            event.wait()
            event.clear()

        max_cost = max(self.result)

        N = 3
        M = len(indexSequenceList[0]) - 2
        for i in range(len(self.result)):
            a = indexSequenceList[i][-2]
            b = indexSequenceList[i][-1]
            normalized = self.result[i] / max_cost
            right = 0
            for x in indexSequenceList[i][:-2]:
                x = int(x)
                if x < 1:
                    right += 1
                elif x < 2:
                    right += 0.5
                else:
                    right += 0.01
            right /= M
            self.resultAB[i] = a * normalized + b * right

        # out['F'] = self.result
        out['F'] = self.resultAB
        self.evaluationRecords.append(min(out['F']))

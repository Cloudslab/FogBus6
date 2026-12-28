from functools import lru_cache
from random import randint

from ....tools.camelToSnake import camelToSnake
from ....types import Component
from ...application.task.base import Task
from ...application.task.dependency.base import TaskWithDependency
from ...logger.allSystemPerformance import AllSystemPerformance
from ...registry.roles import Actor, Master, User
from ...registry.roles.nameFactory import NameFactory
from ..tierMask import placementIndices

#: What one unprofiled hop contributes, in milliseconds, explicitly.
#:
#: Before these were named, ``edgeLatency`` returned a magic ``.1`` and
#: ``edgeTransmissionCost`` returned ``packetSize / dataRate`` from the magic
#: pair ``1`` and ``.1`` --- i.e. 10 s divided straight into a millisecond
#: total, so every unprofiled hop cost 10.1 ms whether it crossed a room or a
#: continent. In the shipped live path the data-rate profiler returns before
#: profiling anything (``profiler/dataRate.py`` logs "Data rate profiling has
#: been skipped"), so that constant was the only network cost any NSGA-family
#: arm ever optimised, and it made the fitness placement-independent. The
#: placeholders are still placeholders --- they cannot be measured from
#: nothing --- but they are now named, small enough not to dominate a
#: millisecond-scale total, and counted (``unprofiledHops``) so a run can say
#: how much of its cost model was measured.
UNPROFILED_LATENCY_MS = 0.1
UNPROFILED_TRANSMISSION_MS = 0.1


class Estimator:

    def __init__(
            self,
            user: User,
            master: Master,
            allActors: list[Actor],
            systemPerformance: AllSystemPerformance,
            isContainerMode: bool):
        self.isContainerMode = isContainerMode
        self.systemPerformance = systemPerformance
        self.master = master
        self.nameFactory = NameFactory(nameLogPrinting=master.nameLogPrinting)
        self.user = user
        self.taskList = list(user.application.tasksWithDependency.keys())
        self.taskNameToIndex = self.generateTaskNameToIndex()
        self.allActors = allActors
        self.actorsByTaskName = self.filterActors(allActors)
        self.baseCostForNormalizing = None
        #: Hops whose link the master has not profiled, so a run can disclose
        #: how much of its estimated cost came from the explicit placeholders.
        self.unprofiledHops = 0

    def filterActors(self, allActors: list[Actor]) -> dict[str, list[Actor]]:
        """The actors each task may be placed on: residency mask, then image.

        This list *is* the chromosome domain of the NSGA-family schedulers
        (``GeneticProblem`` takes its per-task bounds from it), so a task the
        application's ``tierMask`` confines to edge/fog must not be represented
        by cloud actors here. That check used to be image-only, so OHNSGA /
        NSGA2 / NSGA3 could search --- and the estimator could score ---
        placements the mask forbids, while Random/RoundRobin filtered through
        ``tierMask.placementIndices``.

        The mask fails closed: a masked class with no admissible actor raises
        (``MaskUnsatisfiableError``) instead of falling back to every actor.
        """
        application = self.user.application
        tierMask = getattr(application, 'tierMask', None) or {}
        stageTaskNames = [
            str(name) for name in
            (getattr(application, 'stageTaskNames', None) or [])]
        availableActors = {}
        for taskName in self.taskList:
            if tierMask:
                indices = placementIndices(
                    allActors, taskName, tierMask, stageTaskNames)
                candidates = [allActors[index] for index in indices]
            else:
                candidates = list(allActors)
            if not self.isContainerMode:
                availableActors[taskName] = candidates
                continue
            imageName = 'fogbus2-{}:1.0'.format(camelToSnake(
                'ObjectDetectionYolov7' if taskName.startswith('ObjectDetectionYolov7') else taskName))
            availableActors[taskName] = []
            for actor in candidates:
                if imageName not in actor.actorResources.images:
                    if 'cloudslab/' + imageName not in \
                            actor.actorResources.images:
                        continue
                availableActors[taskName].append(actor)
            if len(availableActors[taskName]) == 0:
                raise Exception('No available actor for task: ' + taskName)
        return availableActors

    def estimateCost(self, indexSequence: list[int]):
        """
        Estimate the total cost of a chromosome
        :param indexSequence: the index sequence. The value of the this list
        is an int value, which is the index of $availableActors.
        :return: Estimated total cost of the input indexSequence
        """
        individual = self.mapIndexSequenceToActorSequence(indexSequence[:-2])
        # For an application, there may be multiple tasks at the entry
        entryCostList = self.entryCost(individual)
        entryCostList = [[cost] for cost in entryCostList]
        for costIndex, task in enumerate(self.user.application.entryTasks):
            # The dependency of an application can be considered as a graph
            # For each entry, use deep first search to find the maximum cost
            # among all the routes
            self.elseCostDFS(
                sourceTask=task,
                individual=individual,
                entryCost=entryCostList,
                currentCost=entryCostList[costIndex][0],
                costIndex=costIndex)
        # find the maximum cost among all the entries
        maximums = [max(costs) for costs in entryCostList]
        return max(maximums)

    def edgeCost(self, sourceComponent: Component, destComponent: Component) \
            -> float:
        sourceKey = sourceComponent.nameConsistent
        if sourceKey not in self.systemPerformance.delay:
            return self.estimateEdgeCost(sourceComponent, destComponent)
        destKey = destComponent.nameConsistent
        if destKey not in self.systemPerformance.delay[sourceKey]:
            return self.estimateEdgeCost(sourceComponent, destComponent)
        return self.systemPerformance.delay[sourceKey][destKey]

    def latencyRoundTrip(
            self, sourceComponent: Component, destComponent: Component) \
            -> float:
        cost = self.edgeLatency(
            sourceComponent=sourceComponent,
            destComponent=destComponent)
        cost += self.edgeLatency(
            sourceComponent=destComponent,
            destComponent=sourceComponent)
        return cost

    def computingCost(
            self, taskExecutor: Component, actor: Actor) -> float:
        nameConsistent = taskExecutor.nameConsistent
        if nameConsistent not in self.systemPerformance.processingTime:
            return self.estimateComputingCost(
                taskExecutor=taskExecutor, actor=actor)
        processingTime = self.systemPerformance.processingTime[nameConsistent]
        return processingTime.processingTime

    def getActor(
            self, individual: list[Actor], task: TaskWithDependency) -> Actor:
        taskIndex = self.taskNameToIndex[task.name]
        actor = individual[taskIndex]
        return actor

    @lru_cache(maxsize=128)
    def sourceToDestCost(
            self,
            sourceComponent: Component,
            destComponent: Component,
            destActor: Actor | None) -> float:
        edgeCost = self.edgeCost(sourceComponent, destComponent)
        if destActor is None:
            return edgeCost
        computingCost = self.computingCost(
            taskExecutor=destComponent, actor=destActor)
        return edgeCost + computingCost

    def entryCost(self, individual: list[Actor]) -> list[float]:
        entryCostList = []
        for task in self.user.application.entryTasks:
            destComponent, actor = self.convertTask(individual, task)
            stepCost = self.sourceToDestCost(
                sourceComponent=self.master,
                destComponent=destComponent,
                destActor=actor)
            entryCostList.append(stepCost)
        return entryCostList

    def convertTask(
            self, individual: list[Actor], task: TaskWithDependency) \
            -> tuple[Component, Actor] | tuple[Component, None]:
        """
        Simulate if the this actor run this task
        :param individual: list of actors
        :param task: task object
        :return: simulated TaskExecutor and the Actor
        """
        if task.name in {'Actuator', 'Sensor'}:
            return self.master, None
        actor = self.getActor(individual=individual, task=task)
        taskExecutor = self.createTaskExecutor(
            user=self.user, actor=actor, task=task)
        return taskExecutor, actor

    def elseCostDFS(
            self,
            sourceTask: Task,
            individual: list[Actor],
            currentCost: float,
            entryCost: list[list[float]],
            costIndex: int):
        """
        A recursive function to find the maximum cost of a graph
        :param sourceTask: the previous task
        :param individual: the chromosome, list of int
        :param currentCost: cost of current recursion
        :param entryCost: a two dimensions list. x is the number of entries,
        y is the cost of each step
        :param costIndex: x
        :return: tail recursion, see www.geeksforgeeks.org/tail-recursion/
        """
        if sourceTask.name == 'Actuator':
            # if this is the end of current route
            entryCost[costIndex].append(currentCost)
            return
        application = self.user.application
        # get sourceTask object
        sourceTask = application.tasksWithDependency[sourceTask.name]
        if not len(sourceTask.children):
            # if there is no more task
            entryCost[costIndex].append(currentCost)
            return
        sourceComponent, actor = self.convertTask(individual, sourceTask)
        for childTask in sourceTask.children:
            # for each child, estimate the cost of this step
            destComponent, destActor = self.convertTask(individual, childTask)
            stepCost = self.sourceToDestCost(
                sourceComponent=sourceComponent,
                destComponent=destComponent,
                destActor=destActor)
            costIncreased = currentCost + stepCost
            # estimate the rest
            self.elseCostDFS(
                sourceTask=childTask,
                individual=individual,
                currentCost=costIncreased,
                entryCost=entryCost,
                costIndex=costIndex)

    def estimateEdgeCost(self, source: Component, dest: Component) -> float:
        """
        estimate the edge cost
        :param source:
        :param dest:
        :return:
        """
        latency = self.edgeLatency(source, dest)
        transmission = self.edgeTransmissionCost(source, dest)
        # edge cost = latency + transmission time
        return latency + transmission

    def edgeLatency(
            self, sourceComponent: Component,
            destComponent: Component) -> float:
        """One hop's profiled latency in milliseconds.

        An unprofiled hop returns the explicit ``UNPROFILED_LATENCY_MS``
        placeholder rather than a magic number.
        """
        if sourceComponent.hostID not in self.systemPerformance.latency:
            return UNPROFILED_LATENCY_MS
        if destComponent.hostID not in self.systemPerformance.latency:
            return UNPROFILED_LATENCY_MS
        return self.systemPerformance.latency[sourceComponent.hostID][
            destComponent.hostID]

    def edgeDataRate(self, source: Component, dest: Component) -> float:
        """The profiled link rate in bits per second, or 0 when unprofiled.

        ``profilingHandler`` stores ``iperf3``'s ``received_bps``. 0 is the
        explicit "no profile" sentinel; it is never a real rate.
        """
        if source.hostID not in self.systemPerformance.dataRate:
            return 0.0
        if dest.hostID not in self.systemPerformance.dataRate:
            return 0.0
        return self.systemPerformance.dataRate[source.hostID][dest.hostID]

    def edgePacketSize(self, source: Component, dest: Component) -> int:
        """The profiled packet size in bytes, or 0 when unprofiled."""
        if source.hostID not in self.systemPerformance.packetSize:
            return 0
        if dest.hostID not in self.systemPerformance.packetSize:
            return 0
        return self.systemPerformance.packetSize[source.hostID][dest.hostID]

    def edgeTransmissionCost(self, source: Component, dest: Component) -> float:
        """One hop's transmission time in milliseconds.

        ``packetSize`` is bytes and ``dataRate`` bits per second
        (``iprofile``'s ``received_bps``), so the raw quotient is *seconds*;
        the old code added it straight to a millisecond total, which is 1000x
        too small (and 8000x once bytes-to-bits is counted). An unprofiled hop
        contributes the explicit placeholder instead of a fabricated rate.
        """
        packetSize = self.edgePacketSize(source, dest)
        dataRate = self.edgeDataRate(source, dest)
        if packetSize <= 0 or dataRate <= 0:
            self.unprofiledHops += 1
            return UNPROFILED_TRANSMISSION_MS
        return 1000.0 * 8.0 * packetSize / dataRate

    def estimateComputingCost(
            self, taskExecutor: Component, actor: Actor) -> float:
        if taskExecutor.name not in self.systemPerformance.processingTime:
            return .1
        processingTime = self.systemPerformance.processingTime[
            taskExecutor.name]
        resources = processingTime.resources
        dividend = resources.cpu.cores * resources.cpu.frequency
        if dividend == 0:
            return .1
        workload = processingTime.processingTime * dividend
        divider = actor.actorResources.cpu.cores * actor.actorResources.cpu.frequency
        if divider == 0:
            return .1
        estimateProcessingTime = workload / divider
        return estimateProcessingTime

    def mapIndexSequenceToActorSequence(self, indexes: list[int]) \
            -> list[Actor]:
        if len(indexes) is not len(self.taskList):
            raise Exception(
                'Individual length (%d) is not correct (%d)' % (
                    len(indexes), len(self.taskList)))
        actorSequence = [None for _ in range(len(indexes))]
        for j, index in enumerate(indexes):
            taskName = self.taskList[j]
            actorSequence[j] = self.actorsByTaskName[taskName][int(indexes[j])]
        return actorSequence

    def mapIndexSequenceToHostIDSequence(self, indexes: list[int]) \
            -> list[str]:
        actorSequence = self.mapIndexSequenceToActorSequence(indexes[:-2])
        hostIDSequence = self.mapActorSequenceToHostIDSequence(actorSequence)
        return hostIDSequence

    @staticmethod
    def mapActorSequenceToHostIDSequence(actorSequence: list[Actor]) \
            -> list[str]:
        hostIDSequence = [actor.hostID for actor in actorSequence]
        return hostIDSequence

    def mapActorsSequenceToIndexSequence(self, actorSequence: list[Actor]) \
            -> list[int]:
        hostIDSequence = [actor.hostID for actor in actorSequence]
        return self.mapHostIDSequenceToIndexSequence(hostIDSequence)

    def mapHostIDSequenceToIndexSequence(
            self, hostIDSequence: list[str]) -> list[int]:
        if len(hostIDSequence) != len(self.taskList):
            raise Exception(
                'hostIDSequence length (%d) is not correct (%d)' % (
                    len(hostIDSequence), len(self.taskList)))
        indexSequence = [0 for _ in range(len(hostIDSequence))]
        for i, hostID in enumerate(hostIDSequence):
            taskName = self.taskList[i]
            actors = self.actorsByTaskName[taskName]
            indexSequence[i] = self.covertHostIDToIndex(hostID, actors)
        return indexSequence

    @staticmethod
    def covertHostIDToIndex(hostID: str, actors: list[Actor]):
        if not len(actors):
            raise Exception('No available actor')
        for i, actor in enumerate(actors):
            if hostID == actor.hostID:
                return i
        return randint(0, len(actors) - 1)

    def generateTaskNameToIndex(self) -> dict[str, int]:
        taskNameToIndex = {}
        for i, taskName in enumerate(self.taskList):
            taskNameToIndex[taskName] = i
        return taskNameToIndex

    def createTaskExecutor(
            self, user: User, actor: Actor, task: Task) -> Component:
        name, nameLogPrinting, nameConsistent = \
            self.nameFactory.nameTaskExecutor(
                source=actor,
                taskExecutorID='',
                task=task,
                user=user,
                actor=actor)
        taskExecutor = Component(
            name=name,
            nameLogPrinting=nameLogPrinting,
            nameConsistent=nameConsistent,
            addr=('', 0))
        return taskExecutor

import json
import os
from abc import abstractmethod
from threading import Lock
from time import time

import numpy as np

from .....component.basic import BasicComponent
from .....types import Address, Component
from ....logger.allSystemPerformance import AllSystemPerformance
from ....registry.roles import User
from ....registry.roles.actor import Actor
from ....registry.roles.master import Master
from ...base import BaseScheduler
from ...types import Decision
from .geneticProblem import GeneticProblem
from .scaler.base import NSGAScaler


class BaseNSGA(BaseScheduler):
    """Base class for the NSGA-family schedulers (OHNSGA / NSGA2 / NSGA3).

    The in-house GA in :mod:`.native` is the only engine: ``_schedule`` runs
    ``NativeNSGA`` over ``GeneticProblem._evaluate`` and converts the best
    chromosome into a ``Decision`` via ``handleNSGAResult``. Subclasses only
    supply ``generateInitPopulation`` — a seeded population, optionally seeded
    with individuals from past decisions (``decisionHistory``).
    """

    def __init__(
            self,
            knownMasters: set[Address],
            minimumActors: int,
            schedulerName: str,
            generationNum: int,
            populationSize: int,
            basicComponent: BasicComponent,
            estimationThreadNum: int,
            isContainerMode: bool,
            seed: int = None):
        BaseScheduler.__init__(
            self, schedulerName=schedulerName, isContainerMode=isContainerMode)
        self.scaler = NSGAScaler
        self.knownMasters = knownMasters
        self.minimumActors = minimumActors
        self.basicComponent = basicComponent
        self.generationNum = generationNum
        self.populationSize = populationSize
        self.seed = seed                # fixed seed for reproducible runs
        self.decisionHistory: dict[str, list[Decision]] = {}
        self.geneticProblem: GeneticProblem = None
        self.estimationThreadNum = estimationThreadNum
        self.lock = Lock()

    def _schedule(
            self,
            user: User,
            master: Master,
            allActors: list[Actor],
            systemPerformance: AllSystemPerformance,
            isContainerMode: bool) -> Decision:
        """Run the in-house GA and return a scheduling ``Decision``.

        Fitness is ``GeneticProblem._evaluate`` (estimator thread-pool plus the
        batch-normalized scalarization), so scheduling semantics are exactly
        those of the pymoo-based policies this engine replaces.
        """
        from .native import NativeNSGA
        self.joinWaiting()
        self.lock.acquire()
        try:
            self.geneticProblem = self.prepareGeneticProblem(
                user=user, master=master, allActors=allActors,
                systemPerformance=systemPerformance,
                isContainerMode=isContainerMode)
            init = self.generateInitPopulation(
                application=user.application,
                estimator=self.geneticProblem.estimator)
            if isinstance(init, tuple):
                init_population, init_cv = init
            else:
                init_population, init_cv = init, None
            self.basicComponent.debugLogger.debug(
                'Scheduling using: %s', self.name)
            startTime = time() * 1000
            result = self.runGA(init_population, init_cv)
            schedulingTime = time() * 1000 - startTime
            return self.handleNSGAResult(
                user=user, result=result, schedulingTime=schedulingTime)
        finally:
            self.leaveWaiting()
            self.lock.release()

    def runGA(self, init_population, init_cv):
        """Execute the evolutionary loop over ``self.geneticProblem``."""
        from .native import NativeNSGA
        engine = NativeNSGA(
            genetic_problem=self.geneticProblem,
            population_size=self.populationSize,
            generation_num=self.generationNum,
            seed=self.seed)
        return engine.run(init_population, init_cv)

    @abstractmethod
    def generateInitPopulation(self, application, estimator):
        """Return the initial population (and optional CV) for the GA.

        Subclasses return either a plain (populationSize, variableNum+2) array
        or a ``(population, cv)`` tuple when the initial individuals carry a
        constraint vector (OHNSGA uses the scalarized cost as CV so seeded
        history individuals are prioritized by the tournament).
        """

    def prepareGeneticProblem(
            self,
            user: User,
            master: Master,
            allActors: list[Actor],
            systemPerformance: AllSystemPerformance,
            isContainerMode: bool,
            *args,
            **kwargs) -> GeneticProblem:
        geneticProblem = GeneticProblem(
            user=user,
            master=master,
            systemPerformance=systemPerformance,
            allActors=allActors,
            populationSize=self.populationSize,
            threadNum=self.estimationThreadNum,
            isContainerMode=isContainerMode)
        return geneticProblem

    @staticmethod
    def saveEstimatingProgress(record):
        filename = './record.json'
        with open(filename, 'w+') as f:
            json.dump(record, f)
            f.close()
            try:
                os.chmod(filename, 0o666)
            except PermissionError:
                pass

    def handleNSGAResult(self, user: User, result, schedulingTime: float) -> \
            Decision:
        if len(result.X.shape) > 1:
            minIndex = np.argmin(result.F)
            cost = result.F[minIndex][0]
            indexSequence = result.X[minIndex]

            print('!' * 20, indexSequence)
            indexSequence = list(indexSequence.astype(int))
        else:
            cost = result.F[0]
            print('!' * 20, result.X)

            indexSequence = list(result.X.astype(int))
        indexToHostID = self.geneticProblem.estimator.mapIndexSequenceToHostIDSequence(
            indexSequence)
        self.saveEstimatingProgress(self.geneticProblem.evaluationRecords)
        decision = Decision(
            user=user,
            indexSequence=indexSequence,
            cost=cost,
            indexToHostID=indexToHostID,
            schedulingTime=schedulingTime,
            evaluationRecord=self.geneticProblem.evaluationRecords)
        if user.application.nameWithLabel not in self.decisionHistory:
            self.decisionHistory[user.application.nameWithLabel] = []
        self.decisionHistory[user.application.nameWithLabel].append(decision)
        return decision

    def getBestMaster(self, user: User, masters: list[Component]) \
            -> Component | None:
        if not len(masters):
            return None
        bestMaster = masters[0]
        bestCost = self.geneticProblem.estimator.latencyRoundTrip(
            sourceComponent=user,
            destComponent=bestMaster)
        for master in masters[1:]:
            cost = self.geneticProblem.estimator.latencyRoundTrip(
                sourceComponent=user,
                destComponent=master)
            if cost >= bestCost:
                continue
            bestCost = cost
            bestMaster = master
        return bestMaster

    def prepareScaler(
            self,
            user: User,
            master: Master,
            allActors: list[Actor],
            systemPerformance: AllSystemPerformance,
            isContainerMode: bool,
            *args,
            **kwargs) -> NSGAScaler:
        if self.geneticProblem is None:
            self.geneticProblem = self.prepareGeneticProblem(
                user=user,
                master=master,
                allActors=allActors,
                systemPerformance=systemPerformance,
                isContainerMode=isContainerMode)
        scaler = NSGAScaler(
            knownMasters=self.knownMasters,
            schedulerName=self.name,
            minimumActors=self.minimumActors,
            estimationThreadNum=self.estimationThreadNum,
            estimator=self.geneticProblem.estimator,
            basicComponent=self.basicComponent)
        return scaler

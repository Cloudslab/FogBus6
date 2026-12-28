
from sec_conec_policy.registry import register_scheduler

from .....component.basic import BasicComponent
from .....types import Address
from .base import BaseNSGA
from .tools.randomPopulation import randomPopulation


@register_scheduler('NSGA2')
class NSGA2(BaseNSGA):

    def __init__(
            self,
            knownMasters: set[Address],
            minimumActors: int,
            generationNum: int,
            populationSize: int,
            basicComponent: BasicComponent,
            estimationThreadNum: int,
            isContainerMode: bool,
            historyRatio: float = .5,
            seed: int = None):
        BaseNSGA.__init__(
            self,
            knownMasters=knownMasters,
            minimumActors=minimumActors,
            schedulerName='NSGA2',
            generationNum=generationNum,
            populationSize=populationSize,
            basicComponent=basicComponent,
            estimationThreadNum=estimationThreadNum,
            isContainerMode=isContainerMode,
            seed=seed)
        self.historyRatio = historyRatio

    def generateInitPopulation(self, application=None, estimator=None):
        upperBounds = self.geneticProblem.upperBound
        lowerBounds = [0 for _ in range(len(upperBounds))]
        variableNum = self.geneticProblem.variableNum
        initPopulation = randomPopulation(
            lowerBounds=lowerBounds,
            upperBounds=upperBounds,
            variableNum=variableNum,
            populationSize=self.populationSize)
        return initPopulation

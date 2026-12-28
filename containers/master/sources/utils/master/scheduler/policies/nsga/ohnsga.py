import random

import numpy as np
from sec_conec_policy.registry import register_scheduler

from .....component.basic import BasicComponent
from .....types import Address
from ....application.base import Application
from ...estimator import Estimator
from .base import BaseNSGA
from .tools.randomPopulation import randomPopulation


@register_scheduler('OHNSGA')
class OHNSGA(BaseNSGA):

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
            A: tuple[float, float] = (0.1, 1),
            B: tuple[float, float] = (0.1, 1),
            seed: int = None):
        BaseNSGA.__init__(
            self,
            knownMasters=knownMasters,
            minimumActors=minimumActors,
            schedulerName='OHNSGA',
            generationNum=generationNum,
            populationSize=populationSize,
            basicComponent=basicComponent,
            estimationThreadNum=estimationThreadNum,
            isContainerMode=isContainerMode,
            seed=seed)
        self.historyRatio = historyRatio
        self.A = A
        self.B = B

    def generateInitPopulation(
            self, application: Application, estimator: Estimator):
        if application.nameWithLabel not in self.decisionHistory:
            decisionHistory = []
        else:
            decisionHistory = self.decisionHistory[application.nameWithLabel]
        numDecisionHistory = len(decisionHistory)
        numDecisionToUse = int(numDecisionHistory * self.historyRatio)
        decisionHistory = decisionHistory[-numDecisionToUse:]
        indexSequences = self.understandHistory(
            decisionHistory=decisionHistory,
            estimator=estimator)
        initPopulation = self.fillWithRandomIndexSequence(indexSequences)
        return initPopulation

    @staticmethod
    def understandHistory(decisionHistory, estimator):
        indexSequences = [[] for _ in range(len(decisionHistory))]
        for i, decision in enumerate(decisionHistory):
            hostIDSequence = decision.hostIDSequence()
            indexSequences[i] = \
                estimator.mapHostIDSequenceToIndexSequence(hostIDSequence)
        return indexSequences

    def fillWithRandomIndexSequence(self, indexSequences: list[list[int]]):
        # copy the bounds — the trailing [A/B] genes are handled by
        # randomPopulation's factor columns; extending in place mutated the
        # shared GeneticProblem bounds (a pre-existing side effect).
        upperBounds = list(self.geneticProblem.upperBound)
        upperBounds.extend([self.A[1], self.B[1]])
        lowerBounds = [0 for _ in range(len(upperBounds))]
        lowerBounds.extend([self.A[0], self.B[0]])
        variableNum = self.geneticProblem.variableNum
        indexSequencesRandom = randomPopulation(
            lowerBounds=lowerBounds,
            upperBounds=upperBounds,
            variableNum=variableNum,
            populationSize=self.populationSize)

        for i, indexSequence in enumerate(indexSequences):
            indexSequence.extend([self.A[0], self.B[0]])
            random.shuffle(indexSequence)
            indexSequencesRandom[i] = indexSequence
        # evaluate via the same estimator pool + scalarization; the in-house
        # engine uses the F values as constraint (CV) so seeded history
        # individuals are prioritized in the tournament.
        out = {}
        self.geneticProblem._evaluate(indexSequencesRandom, out)
        cv = np.asarray(out['F'], dtype=float).copy()
        return indexSequencesRandom, cv


@register_scheduler('OHNSGAMasked')
class OHNSGAMasked(OHNSGA):
    """Domain-masked Opposition-based Heuristic NSGA-II scheduler.

    Resolves per-task Stage 1 admissible actor indices ``allowed_indices[g]``
    from ``tierMask.placementIndices(...)`` (plus host security flags) and
    restricts initial population sampling, opposition mirroring, history
    seeding, crossover repair, and discrete mutation directly to
    ``allowed_indices[g]`` in O(|V|) time per individual. Legacy ``OHNSGA``
    remains untouched so both can be benchmarked side-by-side.
    """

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
            A: tuple[float, float] = (0.1, 1),
            B: tuple[float, float] = (0.1, 1),
            seed: int = None):
        OHNSGA.__init__(
            self,
            knownMasters=knownMasters,
            minimumActors=minimumActors,
            generationNum=generationNum,
            populationSize=populationSize,
            basicComponent=basicComponent,
            estimationThreadNum=estimationThreadNum,
            isContainerMode=isContainerMode,
            historyRatio=historyRatio,
            A=A,
            B=B,
            seed=seed)
        self.name = 'OHNSGAMasked'
        self._allowed_indices: list[list[int]] = []
        self._allowed_global_indices: list[list[int]] = []
        self._mask_repairs: int = 0

    def resolveAllowedIndices(
            self,
            application: Application,
            allActors: list,
            estimator: Estimator) -> list[list[int]]:
        """Resolve per-gene Stage 1 admissible actor indices ``N_sec(u)``."""
        from ...tierMask import (
            MaskUnsatisfiableError,
            placementIndices,
            registeredTiers,
        )

        tierMask = getattr(application, 'tierMask', None) or {}
        stageTaskNames = [
            str(name)
            for name in (getattr(application, 'stageTaskNames', None) or [])
        ]
        epsSec = getattr(application, 'epsilonSec', None)

        globalAllowed: list[list[int]] = []
        geneAllowed: list[list[int]] = []
        for taskName in estimator.taskList:
            gIndices = placementIndices(
                allActors, taskName, tierMask, stageTaskNames)
            safeGlobal: list[int] = []
            for idx in gIndices:
                actor = allActors[idx]
                if getattr(actor, 'quarantined', False):
                    continue
                if getattr(actor, 'signature_valid', True) is False:
                    continue
                if epsSec is not None:
                    risk = float(getattr(actor, 'risk_score', 0.0) or 0.0)
                    if risk > float(epsSec):
                        continue
                safeGlobal.append(idx)
            if not safeGlobal:
                raise MaskUnsatisfiableError(
                    taskName, (), registeredTiers(allActors))
            allowedHosts = {allActors[idx].hostID for idx in safeGlobal}
            taskActors = estimator.actorsByTaskName[taskName]
            allowedGenes = [
                geneIdx
                for geneIdx, actor in enumerate(taskActors)
                if actor.hostID in allowedHosts
            ]
            if not allowedGenes:
                raise MaskUnsatisfiableError(
                    taskName, (), registeredTiers(allActors))
            globalAllowed.append(safeGlobal)
            geneAllowed.append(allowedGenes)

        self._allowed_global_indices = globalAllowed
        self._allowed_indices = geneAllowed
        return geneAllowed

    def _ensureAllowedIndices(
            self, application: Application, estimator: Estimator) -> list[list[int]]:
        if (
            not self._allowed_indices
            or len(self._allowed_indices) != len(estimator.taskList)
        ):
            return self.resolveAllowedIndices(
                application, estimator.allActors, estimator)
        return self._allowed_indices

    def prepareGeneticProblem(
            self,
            user,
            master,
            allActors,
            systemPerformance,
            isContainerMode: bool,
            *args,
            **kwargs):
        geneticProblem = super().prepareGeneticProblem(
            user=user,
            master=master,
            allActors=allActors,
            systemPerformance=systemPerformance,
            isContainerMode=isContainerMode,
            *args,
            **kwargs)
        allowed = self.resolveAllowedIndices(
            user.application, allActors, geneticProblem.estimator)
        geneticProblem.allowedIndices = allowed
        return geneticProblem

    def generateInitPopulation(
            self, application: Application, estimator: Estimator):
        from .tools.randomPopulation import choicesA, choicesB

        allowed = self._ensureAllowedIndices(application, estimator)
        allowedSets = [set(dom) for dom in allowed]
        rng = (
            np.random.RandomState(self.seed)
            if self.seed is not None
            else np.random.RandomState()
        )
        nInt = self.geneticProblem.variableNum
        popSize = self.populationSize
        pop = np.zeros((popSize, nInt + 2), dtype=float)

        # Sample every gene directly from its Stage 1 admissible domain.
        for g in range(nInt):
            pop[:, g] = rng.choice(allowed[g], size=popSize)
        pop[:, nInt] = rng.choice(choicesA, size=popSize)
        pop[:, nInt + 1] = rng.choice(choicesB, size=popSize)

        # Opposition-based second half mapped strictly within allowed[g].
        half = popSize // 2
        if half > 0:
            posMaps = [
                {val: idx for idx, val in enumerate(dom)} for dom in allowed
            ]
            for i in range(half, popSize):
                src = i - half
                for g in range(nInt):
                    dom = allowed[g]
                    pos = posMaps[g].get(int(pop[src, g]), 0)
                    pop[i, g] = dom[len(dom) - 1 - pos]

        # Seed valid historical decisions, repairing each gene independently
        # in O(|V|) time (never shuffling across heterogeneous gene domains).
        if application.nameWithLabel in self.decisionHistory:
            history = self.decisionHistory[application.nameWithLabel]
        else:
            history = []
        numToUse = int(len(history) * self.historyRatio)
        if numToUse > 0:
            indexSequences = self.understandHistory(
                decisionHistory=history[-numToUse:],
                estimator=estimator)
            for i, seq in enumerate(indexSequences[:popSize]):
                for g in range(min(nInt, len(seq))):
                    val = int(seq[g])
                    if val not in allowedSets[g]:
                        val = int(rng.choice(allowed[g]))
                        self._mask_repairs += 1
                    pop[i, g] = val
                pop[i, nInt] = float(self.A[0])
                pop[i, nInt + 1] = float(self.B[0])

        out = {}
        self.geneticProblem._evaluate(pop, out)
        cv = np.asarray(out['F'], dtype=float).copy()
        return pop, cv

    def _repairOffspringInDomain(
            self,
            offspring: np.ndarray,
            allowed: list[list[int]],
            rng: np.random.RandomState) -> np.ndarray:
        """Project any out-of-domain integer gene into ``allowed[g]`` in O(|V|)."""
        nInt = len(allowed)
        for g in range(nInt):
            dom = allowed[g]
            genes = np.rint(offspring[:, g]).astype(int)
            invalid = ~np.isin(genes, dom)
            if invalid.any():
                count = int(invalid.sum())
                genes[invalid] = rng.choice(dom, size=count)
                self._mask_repairs += count
            offspring[:, g] = genes
        return offspring

    def _mutateInDomain(
            self,
            offspring: np.ndarray,
            allowed: list[list[int]],
            rng: np.random.RandomState,
            eta: float = 3.0) -> np.ndarray:
        """Discrete domain-masked mutation on task genes + polynomial on (a, b)."""
        nOff, nVars = offspring.shape
        nInt = len(allowed)
        prob = 1.0 / max(1, nVars)
        doMut = rng.rand(nOff, nVars) < prob
        mutated = offspring.copy()

        for g in range(nInt):
            col = doMut[:, g]
            if col.any():
                mutated[col, g] = rng.choice(allowed[g], size=int(col.sum()))

        if nVars > nInt:
            u = rng.rand(nOff, nVars - nInt)
            delta = np.where(
                u < 0.5,
                (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0,
                1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0)))
            mutated[:, nInt:] += delta * doMut[:, nInt:]
            lo = np.asarray(self.geneticProblem.lowerBound[nInt:], dtype=float)
            hi = np.asarray(self.geneticProblem.upperBound[nInt:], dtype=float)
            mutated[:, nInt:] = np.clip(mutated[:, nInt:], lo, hi)
        return mutated

    def runGA(self, init_population, init_cv):
        """Domain-masked NSGA-II generational loop guaranteeing 100% Stage 1 compliance."""
        from .native.operators import (
            simulated_binary_crossover,
            tournament_selection,
        )
        from .native.population import NSSGAResult, evaluate
        from .native.survivors import select_survivors
        from .native.termination import should_stop

        rng = (
            np.random.RandomState(self.seed)
            if self.seed is not None
            else np.random.RandomState()
        )
        allowed = self._ensureAllowedIndices(
            self.geneticProblem.estimator.user.application,
            self.geneticProblem.estimator)
        pop = np.asarray(init_population, dtype=float).copy()
        pop = self._repairOffspringInDomain(pop, allowed, rng)
        f = evaluate(self.geneticProblem, pop)
        cv = (
            np.zeros(len(pop))
            if init_cv is None
            else np.asarray(init_cv, dtype=float).copy()
        )

        best_history: list[float] = []
        for gen in range(self.generationNum):
            n_parents = (len(pop) // 2) * 2
            parents = tournament_selection(f, cv, n_parents, rng=rng)
            pairs = parents.reshape(n_parents // 2, 2)
            offspring = simulated_binary_crossover(pop[pairs], rng=rng)
            if len(offspring) < self.populationSize:
                best_row = pop[int(np.argmin(f)) : int(np.argmin(f)) + 1]
                offspring = np.vstack([offspring, best_row])
            offspring = self._repairOffspringInDomain(offspring, allowed, rng)
            offspring = self._mutateInDomain(offspring, allowed, rng)

            f_off = evaluate(self.geneticProblem, offspring)
            cv_off = np.zeros(len(offspring))

            combined = np.vstack([pop, offspring])
            fc = np.concatenate([f, f_off])
            cvc = np.concatenate([cv, cv_off])
            keep = select_survivors(fc, self.populationSize)
            pop = combined[keep]
            f = fc[keep]
            cv = cvc[keep]

            best_history.append(float(np.min(f)))
            if should_stop(gen, best_history, self.generationNum):
                break

        best_idx = int(np.argmin(f))
        return NSSGAResult(x=pop[best_idx], f=float(f[best_idx]))

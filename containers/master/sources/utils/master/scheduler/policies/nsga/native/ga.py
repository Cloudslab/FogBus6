"""In-house NSGA-II/III engine (~70 lines), numpy-only.

Population is a plain (populationSize, variableNum+2) float64 array. Fitness
is ``GeneticProblem._evaluate`` (estimator thread-pool + the batch-normalized
scalarization), so scheduling semantics are preserved exactly. The engine runs
evaluate -> tournament -> SBX -> PM -> survivor each generation and returns an
``NSSGAResult`` with the best chromosome.
"""
import numpy as np

from .operators import (
    polynomial_mutation,
    simulated_binary_crossover,
    tournament_selection,
)
from .population import NSSGAResult, evaluate
from .survivors import select_survivors
from .termination import should_stop


class NativeNSGA:

    def __init__(self, genetic_problem, population_size, generation_num,
                 seed=None):
        self.gp = genetic_problem
        self.population_size = population_size
        self.generation_num = generation_num
        self.seed = seed

    def run(self, init_population, init_cv=None):
        rng = np.random.RandomState(self.seed)
        pop = np.asarray(init_population, dtype=float)
        f = evaluate(self.gp, pop)
        cv = (np.zeros(len(pop))
              if init_cv is None else np.asarray(init_cv, dtype=float).copy())

        best_history = []
        for gen in range(self.generation_num):
            n_parents = (len(pop) // 2) * 2
            parents = tournament_selection(f, cv, n_parents, rng=rng)
            pairs = parents.reshape(n_parents // 2, 2)
            offspring = simulated_binary_crossover(pop[pairs], rng=rng)
            offspring = polynomial_mutation(
                offspring, rng=rng,
                lower=self.gp.lowerBound, upper=self.gp.upperBound,
                n_int=self.gp.variableNum)
            offspring = np.clip(
                offspring, self.gp.lowerBound, self.gp.upperBound)

            f_off = evaluate(self.gp, offspring)
            cv_off = np.zeros(len(offspring))

            combined = np.vstack([pop, offspring])
            fc = np.concatenate([f, f_off])
            cvc = np.concatenate([cv, cv_off])
            keep = select_survivors(fc, self.population_size)
            pop = combined[keep]
            f = fc[keep]
            cv = cvc[keep]

            best_history.append(float(np.min(f)))
            if should_stop(gen, best_history, self.generation_num):
                break

        best_idx = int(np.argmin(f))
        return NSSGAResult(x=pop[best_idx], f=float(f[best_idx]))

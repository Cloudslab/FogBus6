"""Population container, batch evaluation, and the result object.

The in-house GA reuses ``GeneticProblem._evaluate`` for BOTH the estimator
thread-pool cost computation AND the batch-normalized scalarization
(``geneticProblem.py:99-121``: F = a*(cost/max_cost) + b*right). This is the
critical seam — a GA that minimized raw cost would silently drop the
load-balancing penalty and change scheduling semantics.
"""
import numpy as np


class NSSGAResult:
    """Minimal result consumed by ``BaseNSGA.handleNSGAResult``.

    ``.X`` is a numpy array of the best chromosome (length variableNum+2) and
    ``.F`` a 1-element numpy array of its scalarized cost — the contract
    ``BaseNSGA.handleNSGAResult`` consumes.
    """

    def __init__(self, x, f):
        self.X = np.asarray(x)
        self.F = np.asarray([float(f)])


def evaluate(genetic_problem, population):
    """Evaluate a batch of chromosomes via the estimator pool + scalarization.

    ``population`` is a (n, variableNum+2) float array with n <= populationSize
    (the individual events are sized to populationSize). Returns the
    scalarized cost vector F (n,).
    """
    out = {}
    genetic_problem._evaluate(population, out)
    # _evaluate writes into the shared GeneticProblem.resultAB array; a view
    # here would be clobbered by the next batch, silently dropping carried
    # fitnesses (and breaking elitism). Copy so each batch keeps its own F.
    return np.asarray(out["F"], dtype=float).copy()

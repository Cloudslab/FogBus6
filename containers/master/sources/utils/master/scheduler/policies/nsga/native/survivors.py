"""NSGA-II non-dominated sorting + crowding distance and NSGA-III niching.

Every problem here is single-objective (``n_obj=1``, ``geneticProblem.py:58``),
so Pareto fronts collapse to singletons sorted by cost; NSGA-III's das-dennis
reference directions (``dim=1, n_partitions=1``) are degenerate. The survivor
selection therefore reduces to "keep the lowest-cost individuals" — the
general NSGA-II routines are kept for name fidelity and future multi-objective
use.
"""
import numpy as np


def non_dominated_rank(f):
    """Return the Pareto rank of each individual (0 = best front)."""
    f = np.asarray(f, dtype=float)
    n = len(f)
    ranks = np.zeros(n, dtype=int)
    remaining = list(range(n))
    front = 0
    while remaining:
        dominated = np.zeros(len(remaining), dtype=bool)
        for i, pi in enumerate(remaining):
            for pj in remaining:
                if pj == pi:
                    continue
                if f[pj] <= f[pi] and f[pj] < f[pi]:
                    dominated[i] = True
                    break
        survivors = []
        for i, pi in enumerate(remaining):
            if dominated[i]:
                survivors.append(pi)
            else:
                ranks[pi] = front
        remaining = survivors
        front += 1
    return ranks


def crowding_distance(f, front):
    """Crowding distance within a front on objective f."""
    front = list(front)
    dist = {i: 0.0 for i in front}
    if len(front) <= 2:
        return dist
    ordered = sorted(front, key=lambda i: f[i])
    dist[ordered[0]] = float("inf")
    dist[ordered[-1]] = float("inf")
    span = f[ordered[-1]] - f[ordered[0]]
    if span > 0:
        for k in range(1, len(ordered) - 1):
            dist[ordered[k]] += (
                f[ordered[k + 1]] - f[ordered[k - 1]]) / span
    return dist


def select_survivors(f, n_keep):
    """NSGA-II/III survivor selection for the single-objective case.

    Non-dominated fronts are singletons ordered by cost, so this is simply
    keeping the ``n_keep`` lowest-cost individuals.
    """
    return np.argsort(f)[:n_keep]

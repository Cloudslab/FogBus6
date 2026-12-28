"""Integer SBX crossover, polynomial mutation, and binary tournament.

Reproduces the operators the pymoo-era policies configured: integer SBX with
``prob=0.5, eta=3.0``, integer polynomial mutation with ``eta=3.0``, and a
pressure-2 tournament that compares CV first, then F, smaller-is-better,
random on tie.
"""
import numpy as np


def simulated_binary_crossover(parents, prob=0.5, eta=3.0, rng=None):
    """Integer simulated binary crossover.

    ``parents``: (n_pairs, 2, n_vars). Returns offspring (2*n_pairs, n_vars).
    """
    rng = rng if rng is not None else np.random
    n_pairs, _, n_vars = parents.shape
    p1 = parents[:, 0].copy()
    p2 = parents[:, 1].copy()
    do_cross = rng.rand(n_pairs, n_vars) < prob
    u = rng.rand(n_pairs, n_vars)
    beta = np.where(u <= 0.5, 2.0 * u, 1.0 / (2.0 * (1.0 - u)))
    beta = beta ** (1.0 / (eta + 1.0))
    c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
    c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
    c1 = np.where(do_cross, c1, p1)
    c2 = np.where(do_cross, c2, p2)
    return np.vstack([np.rint(c1), np.rint(c2)])


def polynomial_mutation(offspring, eta=3.0, rng=None,
                        lower=None, upper=None, n_int=None):
    """Mutation on a (n, n_vars) batch.

    The leading ``n_int`` integer (task) genes are reset uniformly within
    ``[lower[j], upper[j]]`` with the per-gene probability — a true discrete
    mutation that explores the actor-assignment space (a float polynomial
    delta would round back to the same integer and get stuck). The trailing
    continuous genes (the a/b load-balancing factors) get a polynomial delta.
    """
    rng = rng if rng is not None else np.random
    n, n_vars = offspring.shape
    prob = 1.0 / n_vars
    do_mut = rng.rand(n, n_vars) < prob
    mutated = offspring.copy()

    n_int = n_vars - 2 if n_int is None else n_int
    for j in range(n_int):
        col = do_mut[:, j]
        if col.any():
            lo = int(lower[j]) if lower is not None else 0
            hi = int(upper[j]) if upper is not None else 1
            mutated[col, j] = rng.randint(lo, hi + 1, size=int(col.sum()))

    u = rng.rand(n, n_vars - n_int)
    delta = np.where(
        u < 0.5,
        (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0,
        1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0)))
    mutated[:, n_int:] += delta * do_mut[:, n_int:]
    return mutated


def tournament_selection(f, cv, n_select, pressure=2, rng=None):
    """Binary tournament: pick the better of `pressure` random candidates.

    Compares CV first (if either candidate violates), then F; smaller is
    better; random on exact tie. Returns n_select parent indices.
    """
    rng = rng if rng is not None else np.random
    n = len(f)
    selected = np.empty(n_select, dtype=int)
    for i in range(n_select):
        candidates = rng.randint(0, n, size=pressure)
        best = candidates[0]
        for j in candidates[1:]:
            if _dominates(j, best, f, cv, rng):
                best = j
        selected[i] = best
    return selected


def _dominates(a, b, f, cv, rng):
    if cv[a] > 0.0 or cv[b] > 0.0:
        if cv[a] < cv[b]:
            return True
        if cv[a] > cv[b]:
            return False
        return rng.rand() < 0.5
    if f[a] < f[b]:
        return True
    if f[a] > f[b]:
        return False
    return rng.rand() < 0.5

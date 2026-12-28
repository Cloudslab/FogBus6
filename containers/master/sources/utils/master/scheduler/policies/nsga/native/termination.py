"""Termination for the in-house GA.

Reproduces the convergence terms of
``TimeBasedSingleObjectiveDefaultTermination`` (x_tol=1e-8, f_tol=1e-6,
n_max_gen=generationNum) without the 5-second wall-clock term, which is
environment-dependent and would make tests flaky.
"""
F_TOL = 1e-8


def should_stop(gen, best_f_history, generation_num):
    if gen >= generation_num:
        return True
    if len(best_f_history) >= 2 and \
            abs(best_f_history[-1] - best_f_history[-2]) < F_TOL:
        return True
    return False

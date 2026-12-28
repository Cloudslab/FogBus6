"""In-house genetic algorithm engine — numpy-only, no external solver.

Implements exactly the operators, survivor schemes, and fitness used by the
OHNSGA/NSGA2/NSGA3 policies, so the scheduler contract (Decision shape,
registry flow, message protocol) is unchanged. ``BaseNSGA._schedule`` runs
this engine for every NSGA-family policy.
"""
from .ga import NativeNSGA
from .population import NSSGAResult

__all__ = ["NativeNSGA", "NSSGAResult"]

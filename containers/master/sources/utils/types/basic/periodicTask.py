from collections.abc import Callable

PeriodicTask = tuple[Callable, float]
PeriodicTasks = list[PeriodicTask]

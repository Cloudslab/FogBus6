from collections.abc import Callable
from typing import Any


class LoopSourceDestination:
    def __init__(self, f):
        pass

    def __call__(self, *args, **kwargs):
        dictInDict: dict[str, dict[str, Any]] = kwargs["dictInDict"]
        runner: Callable = kwargs["runner"]
        for source, destinations in dictInDict.items():
            for destination, data in destinations.items():
                runner(source, destination, data)

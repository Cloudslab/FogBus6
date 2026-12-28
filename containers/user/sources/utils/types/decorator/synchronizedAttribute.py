from collections import defaultdict
from threading import Lock


class SynchronizedAttribute:
    """Serialise the handlers that mutate one registry attribute.

    The lock must be released on every path: the decorated bodies send messages
    and call into schedulers, so a raise used to leave the registry's lock held
    for the life of the master and hung every later registration behind it.
    """

    locks: defaultdict[str, Lock] = defaultdict(lambda: Lock())

    def __init__(self, f):
        self.f = f

    def __call__(self, *args, **kwargs):
        lock = self.locks[kwargs["attributeName"]]
        lock.acquire()
        try:
            return self.f(*args, **kwargs)
        finally:
            lock.release()

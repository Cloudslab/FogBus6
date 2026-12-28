try:
    from psutil import cpu_count as cpuCount
    from psutil import cpu_freq as cpuFrequency
    from psutil import cpu_percent as cpuPercent
    from psutil import virtual_memory as virtualMemory
except ImportError:
    import os as _os
    from types import SimpleNamespace as _SimpleNamespace

    def cpuCount(logical: bool = True):  # type: ignore[no-redef]
        return _os.cpu_count() or 1

    def cpuFrequency():  # type: ignore[no-redef]
        return None

    def cpuPercent(interval=None):  # type: ignore[no-redef]
        return 0.0

    def virtualMemory():  # type: ignore[no-redef]
        total = 4 * 1024 ** 3
        avail = 2 * 1024 ** 3
        try:
            info = {}
            with open('/proc/meminfo', encoding='utf-8') as _f:
                for _line in _f:
                    if ':' in _line:
                        _k, _v = _line.split(':', 1)
                        info[_k.strip()] = int(_v.strip().split()[0]) * 1024
            total = info.get('MemTotal', total)
            avail = info.get('MemAvailable', info.get('MemFree', avail))
        except OSError:
            pass
        used = max(0, total - avail)
        pct = round((used / total) * 100.0, 1) if total > 0 else 0.0
        return _SimpleNamespace(total=total, available=avail, used=used, percent=pct)

from ...component.basic import BasicComponent
from ...types.hostProfiles import ActorResources


class ResourcesProfiler:

    def __init__(
            self,
            basicComponent: BasicComponent,
            resources: ActorResources = ActorResources()):
        self.resources = resources
        self.basicComponent = basicComponent

    def profileResources(self):
        # self.basicComponent.debugLogger.info('Profiling Resources...')
        self.resources.cpu.cores = self.getCPUCores()
        self.resources.cpu.frequency = self.getCPUFrequency()
        self.resources.cpu.utilization = self.getCPUUtilization()
        self.resources.cpu.utilizationPeak = self.getCPUUtilizationPeak()
        self.resources.memory.maximum = self.getMemoryMaximum()
        self.resources.memory.utilization = self.getMemoryUtilization()
        self.resources.memory.utilizationPeak = self.getMemoryUtilizationPeak()

    @staticmethod
    def getCPUFrequency():
        cpuFreq = cpuFrequency()
        if cpuFreq is None:
            return 2400.
        currFreq = getattr(cpuFreq, 'current', 0.0) or 0.0
        maxFreq = getattr(cpuFreq, 'max', 0.0) or 0.0
        chosen = currFreq if currFreq > 0.0 else maxFreq
        return float(chosen) if chosen > 0.0 else 2400.

    @staticmethod
    def getCPUCores():
        totalCores = cpuCount(logical=True)
        return totalCores

    @staticmethod
    def getCPUUtilization():
        utilization = cpuPercent(interval=.5) / 100
        return round(utilization, 3)

    @staticmethod
    def getCPUUtilizationPeak():
        # TODO: Implement
        return 1.

    @staticmethod
    def getMemoryUtilization():
        vMem = virtualMemory()
        used = vMem.used
        total = vMem.total
        utilization = used / total
        return round(utilization, 3)

    @staticmethod
    def getMemoryUtilizationPeak():
        # TODO: Implement
        return 1.

    @staticmethod
    def getMemoryMaximum():
        maximum = virtualMemory().total
        return maximum

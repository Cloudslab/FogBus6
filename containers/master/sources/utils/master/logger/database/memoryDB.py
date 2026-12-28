"""In-memory logger database — lets master/remoteLogger run without MariaDB.

Selected with ``--databaseType Memory``. All reads/writes are backed by
in-process dicts; reads return typed-but-empty values until data is written.
Process-local; intended for single-machine demos and environment tests.
"""
import threading

from ....component.platformInfo import PlatformInfo
from ....types import CPU, ActorResources, Memory, ProcessingTime
from ..allSystemPerformance import AllSystemPerformance
from .base import BaseDatabase


class MemoryDatabase(BaseDatabase):

    def __init__(self):
        self._lock = threading.RLock()
        self._images: dict[str, set[str]] = {}
        self._runningContainers: dict[str, set[str]] = {}
        self._cpu: dict[str, CPU] = {}
        self._memory: dict[str, Memory] = {}
        self._platform: dict[str, PlatformInfo] = {}
        self._dataRate: dict[str, dict[str, float]] = {}
        self._delay: dict[str, dict[str, float]] = {}
        self._latency: dict[str, dict[str, float]] = {}
        self._packetSize: dict[str, dict[str, int]] = {}
        self._processingTime: dict[str, ProcessingTime] = {}
        self._responseTime: dict[str, float] = {}

    # --- images / running containers -------------------------------------
    def writeImages(self, hostID: str, images):
        with self._lock:
            self._images[hostID] = set(images)

    def readImages(self, hostID: str):
        with self._lock:
            return set(self._images.get(hostID, set()))

    def writeRunningContainers(self, hostID: str, runningContainers):
        # mirror MySQL: only store non-empty sets
        if not isinstance(runningContainers, set) or not runningContainers:
            return
        with self._lock:
            self._runningContainers[hostID] = set(runningContainers)

    def readRunningContainers(self, hostID: str):
        with self._lock:
            return set(self._runningContainers.get(hostID, set()))

    def readAllImages(self) -> dict[str, set[str]]:
        with self._lock:
            return {h: set(v) for h, v in self._images.items()}

    def readAllRunningContainers(self) -> dict[str, set[str]]:
        with self._lock:
            return {h: set(v) for h, v in self._runningContainers.items()}

    # --- cpu / memory / platform ------------------------------------------
    def writeCPU(self, hostID: str, cpu: CPU):
        with self._lock:
            self._cpu[hostID] = CPU.fromDict(cpu.toDict())

    def readCPU(self, hostID: str) -> CPU:
        with self._lock:
            return CPU.fromDict(self._cpu[hostID].toDict()) \
                if hostID in self._cpu else CPU()

    def writeMemory(self, hostID: str, memory: Memory):
        with self._lock:
            self._memory[hostID] = Memory.fromDict(memory.toDict())

    def readMemory(self, hostID: str) -> Memory:
        with self._lock:
            return Memory.fromDict(self._memory[hostID].toDict()) \
                if hostID in self._memory else Memory()

    def writePlatform(self, hostID: str, platformInfo: PlatformInfo):
        with self._lock:
            self._platform[hostID] = PlatformInfo.fromDict(
                platformInfo.toDict())

    def readPlatform(self, hostID: str) -> PlatformInfo:
        with self._lock:
            return PlatformInfo.fromDict(self._platform[hostID].toDict()) \
                if hostID in self._platform else PlatformInfo()

    def readAllResources(self) -> dict[str, ActorResources]:
        with self._lock:
            host_ids = set(self._cpu) | set(self._memory) | set(self._platform)
            return {
                host_id: ActorResources(
                    cpu=self._cpu.get(host_id, CPU()),
                    memory=self._memory.get(host_id, Memory()),
                    platform=self._platform.get(host_id, PlatformInfo()))
                for host_id in host_ids}

    # --- source/destination metrics (dataRate/delay/latency/packetSize) --
    def writeDataRate(self, source: str, destination: str, dataRate: float):
        with self._lock:
            self._dataRate.setdefault(source, {})[destination] = dataRate

    def readDataRate(self, source: str, destination: str) -> float:
        with self._lock:
            return self._dataRate.get(source, {}).get(destination, 0.0)

    def writeDelay(self, source: str, destination: str, delay: float):
        with self._lock:
            self._delay.setdefault(source, {})[destination] = delay

    def readDelay(self, source: str, destination: str) -> float:
        with self._lock:
            return self._delay.get(source, {}).get(destination, 0.0)

    def writeLatency(self, source: str, destination: str, latency: float):
        with self._lock:
            self._latency.setdefault(source, {})[destination] = latency

    def readLatency(self, source: str, destination: str) -> float:
        with self._lock:
            return self._latency.get(source, {}).get(destination, 0.0)

    def writePacketSize(self, source: str, destination: str, packetSize: int):
        # stored symmetrically — intentionally does NOT replicate the MySQL
        # source/destination swap (a latent bug in mysqlDB.py:122-127)
        with self._lock:
            self._packetSize.setdefault(source, {})[destination] = packetSize

    def readPacketSize(self, source: str, destination: str) -> int:
        with self._lock:
            return self._packetSize.get(source, {}).get(destination, 0)

    # --- name-consistent metrics (processingTime/responseTime) -----------
    def writeProcessingTime(self, nameConsistent: str,
                            processingTime: ProcessingTime):
        with self._lock:
            self._processingTime[nameConsistent] = ProcessingTime.fromDict(
                processingTime.toDict())

    def readProcessingTime(self, nameConsistent: str) -> ProcessingTime:
        with self._lock:
            return ProcessingTime.fromDict(
                self._processingTime[nameConsistent].toDict()) \
                if nameConsistent in self._processingTime \
                else ProcessingTime(taskExecutorName=nameConsistent)

    def writeResponseTime(self, nameConsistent: str, responseTime: float):
        with self._lock:
            self._responseTime[nameConsistent] = responseTime

    def readResponseTime(self, nameConsistent: str) -> float:
        with self._lock:
            return self._responseTime.get(nameConsistent, 0.0)

    # --- read-all ---------------------------------------------------------
    def readAllDataRate(self):
        with self._lock:
            return {s: dict(d) for s, d in self._dataRate.items()}

    def readAllDelay(self):
        with self._lock:
            return {s: dict(d) for s, d in self._delay.items()}

    def readAllLatency(self):
        with self._lock:
            return {s: dict(d) for s, d in self._latency.items()}

    def readAllPacketSize(self):
        with self._lock:
            return {s: dict(d) for s, d in self._packetSize.items()}

    def readAllProcessingTime(self):
        with self._lock:
            return {k: ProcessingTime.fromDict(v.toDict())
                    for k, v in self._processingTime.items()}

    def readAllResponseTime(self):
        with self._lock:
            return dict(self._responseTime)

    def readAllSystemPerformance(self) -> AllSystemPerformance:
        with self._lock:
            return AllSystemPerformance(
                dataRate=self.readAllDataRate(),
                delay=self.readAllDelay(),
                latency=self.readAllLatency(),
                packetSize=self.readAllPacketSize(),
                processingTime=self.readAllProcessingTime(),
                responseTime=self.readAllResponseTime())

import errno
import hashlib
import json
import math
import os
import shlex
import socket
import subprocess
import sys
from threading import Lock
from time import monotonic, time

try:
    import psutil
except ImportError:
    from types import SimpleNamespace as _SimpleNamespace

    class _PsutilFallback:
        class Error(Exception):
            pass

        class NoSuchProcess(Error):
            pass

        class AccessDenied(Error):
            pass

        @staticmethod
        def cpu_count(logical: bool = True):
            return os.cpu_count() or 1

        @staticmethod
        def cpu_percent(interval=None):
            return 0.0

        @staticmethod
        def virtual_memory():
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

        class Process:
            def __init__(self, pid=None):
                self.pid = os.getpid() if pid is None else pid

            def memory_info(self):
                import resource as _res
                ru = _res.getrusage(_res.RUSAGE_SELF).ru_maxrss
                rss = int(ru) * 1024
                return _SimpleNamespace(rss=rss)

    psutil = _PsutilFallback()  # type: ignore[assignment]
try:
    from docker.client import DockerClient
except ImportError:
    DockerClient = object  # type: ignore[misc,assignment]

from ...component.basic import BasicComponent
from ...config import ConfigActor, ConfigTaskExecutor
from ...tools import camelToSnake, filterIllegalCharacter
from ...types import CPU
from .base import BaseInitiator

#: How many disjoint sub-bands the task-executor port range is split into.
#: Eight covers the widest deployment the drivers launch on one host and leaves a
#: usable band in the stock 100-port range; the modulo keeps the mapping total for
#: any actor count. The unused tail (span % bands) stays reserved rather than being
#: handed to the last band, so a band's width is the same for every actor.
TASK_EXECUTOR_BANDS = 8

_GIB_BYTES = float(1024 ** 3)
_MIB_BYTES = float(1024 ** 2)
_RAW_BYTES_THRESHOLD = 64 * 1024 * 1024
_RAW_MIB_THRESHOLD = 512

DEFAULT_MAX_ACTIVE_EXECUTORS_SMALL = 8
DEFAULT_MAX_ACTIVE_EXECUTORS_MEDIUM = 14
DEFAULT_MAX_ACTIVE_EXECUTORS_LARGE = 32
DEFAULT_MAX_ACTIVE_EXECUTORS_XLARGE = 128

DEFAULT_MAX_BURST_SPAWNS_EDGE = 6
DEFAULT_MAX_BURST_SPAWNS_DEFAULT = 32


def _normalize_total_mem_bytes(
    total_mem_bytes: int | float | None,
) -> float | None:
    """Normalize a memory total given in bytes, MiB, or GiB to bytes.

    Falls back to ``psutil.virtual_memory().total`` when ``total_mem_bytes``
    is ``None`` or invalid. Returns ``None`` if neither source is usable.
    """
    raw = total_mem_bytes
    if (
        not isinstance(raw, (int, float))
        or isinstance(raw, bool)
        or not math.isfinite(raw)
        or raw <= 0
    ):
        try:
            vm_total = psutil.virtual_memory().total
        except Exception:
            return None
        if (
            not isinstance(vm_total, (int, float))
            or isinstance(vm_total, bool)
            or not math.isfinite(vm_total)
            or vm_total <= 0
        ):
            return None
        raw = vm_total

    val = float(raw)
    if val >= _RAW_BYTES_THRESHOLD:
        return val
    if val >= _RAW_MIB_THRESHOLD:
        return val * _MIB_BYTES
    return val * _GIB_BYTES


def executor_band(
        portRange: tuple[int, int],
        actorPort: int,
        actorPortRange: tuple[int, int],
        bands: int = TASK_EXECUTOR_BANDS) -> tuple[int, int]:
    """The half-open executor sub-band owned by the actor whose mailbox is ``actorPort``.

    The mailbox port is seeded from the actor's index: the fleet launcher hands
    actor *i* the port ``ACTOR_PORT_RANGE[0] + i``, so the same index seeds the
    executor range and actor *i* owns the *i*-th of ``bands`` equal sub-bands of
    ``TASK_EXECUTOR_PORT_RANGE``. Two actors on one host therefore never allocate
    the same default executor port, even when their configured addresses coincide
    (executors bind ``addr[0]`` and sub-bands remove any remaining assumption
    that those addresses differ).

    When ``FB6_EXECUTOR_BAND_WIDTH`` is set to a positive integer *W*, each
    actor instead receives a compact, deterministic *W*-port slice
    ``[start + band * W, min(end, start + (band + 1) * W))`` (useful when
    reverse SSH tunnels forward a bounded executor port range per actor).

    The mapping is total: a mailbox port outside the actor range, a port of zero
    (the actor was not given one) and a range narrower than ``bands`` all fall
    back to the first or the full band rather than raising.
    """
    start, end = int(portRange[0]), int(portRange[1])
    span = end - start
    if span <= 0:
        return start, start
    try:
        index = int(actorPort) - int(actorPortRange[0])
    except (TypeError, ValueError):
        index = 0
    if index < 0:
        index = 0
    slots = max(1, int(bands))

    raw_width = os.environ.get("FB6_EXECUTOR_BAND_WIDTH", "").strip()
    width_override: int | None = None
    if raw_width:
        try:
            parsed_width = int(raw_width)
            if parsed_width > 0:
                width_override = parsed_width
        except ValueError:
            width_override = None

    if width_override is not None:
        if span <= width_override:
            return start, end
        band = index % slots
        band_start = start + band * width_override
        if band_start >= end:
            band = index % max(1, span // width_override)
            band_start = start + band * width_override
        band_end = min(end, band_start + width_override)
        return band_start, band_end

    width = span // slots
    if width < 1:
        return start, end
    band = index % slots
    return start + band * width, start + (band + 1) * width


def hash_to_base36(data):
    # Hash the data using SHA-256 and get the hexadecimal output
    hex_hash = hashlib.sha256(data.encode()).hexdigest()
    num = int(hex_hash, 16)
    # Base-36 encoding
    chars = '0123456789abcdefghijklmnopqrstuvwxyz'
    result = ''
    while num > 0:
        num, i = divmod(num, 36)
        result = chars[i] + result
    return result


class TaskExecutorInitiator(BaseInitiator):

    #: Defaults for an instance built without ``__init__`` (the handler tests build
    #: one that way, and unpickling would): the whole configured range, which is
    #: what every actor used before the per-actor sub-bands existed.
    portStart: int = ConfigTaskExecutor.portRange[0]
    portEnd: int = ConfigTaskExecutor.portRange[1]

    def __init__(
            self,
            basicComponent: BasicComponent,
            isContainerMode: bool,
            dockerClient: DockerClient,
            cpu: CPU):
        BaseInitiator.__init__(
            self,
            basicComponent=basicComponent,
            isContainerMode=isContainerMode,
            dockerClient=dockerClient)
        self.cpu = cpu
        # Each actor owns its own sub-band of the executor range, indexed by the
        # same integer that seeds its mailbox port (see ``executor_band``).
        self.portStart, self.portEnd = executor_band(
            ConfigTaskExecutor.portRange,
            basicComponent.me.addr[1],
            ConfigActor.portRange,
        )
        self.port = self.portStart
        self._portLock = Lock()
        self._recentPorts: dict[int, float] = {}
        self._procLock = Lock()
        self._spawnedProcs: list[subprocess.Popen] = []
        self._spawnTimes: dict[int, float] = {}

    def _ensure_proc_tracking(self) -> tuple[Lock, list]:
        lock = getattr(self, '_procLock', None)
        if lock is None:
            lock = Lock()
            self._procLock = lock
        procs = getattr(self, '_spawnedProcs', None)
        if procs is None:
            procs = []
            self._spawnedProcs = procs
        if getattr(self, '_spawnTimes', None) is None:
            self._spawnTimes = {}
        return lock, procs

    def reapExitedExecutors(self) -> int:
        """Poll tracked host executor children so exited processes are reaped."""
        lock, procs = self._ensure_proc_tracking()
        with lock:
            spawn_times = self._spawnTimes
            alive = []
            alive_ids: set[int] = set()
            reaped = 0
            for proc in procs:
                try:
                    status = proc.poll()
                except Exception:
                    spawn_times.pop(id(proc), None)
                    reaped += 1
                    continue
                if status is None:
                    alive.append(proc)
                    alive_ids.add(id(proc))
                else:
                    spawn_times.pop(id(proc), None)
                    reaped += 1
            procs[:] = alive
            for stale_id in [k for k in spawn_times if k not in alive_ids]:
                spawn_times.pop(stale_id, None)
            return reaped

    def activeExecutorCount(self) -> int:
        """Reap exited children and return the count of live executor procs."""
        self.reapExitedExecutors()
        lock, procs = self._ensure_proc_tracking()
        with lock:
            return len(procs)

    def recentSpawnCount(self, window_s: float = 6.0) -> int:
        """Count live tracked children spawned within the last ``window_s`` s."""
        self.reapExitedExecutors()
        try:
            window = float(window_s)
        except (TypeError, ValueError):
            window = 6.0
        if not math.isfinite(window) or window <= 0.0:
            return 0
        cutoff = monotonic() - window
        lock, procs = self._ensure_proc_tracking()
        with lock:
            spawn_times = self._spawnTimes
            count = 0
            for proc in procs:
                ts = spawn_times.get(id(proc))
                if ts is not None and ts >= cutoff:
                    count += 1
            return count

    def maxActiveExecutors(
        self, total_mem_bytes: int | float | None = None
    ) -> int:
        """Maximum concurrent active executors permitted on this actor."""
        try:
            port_start = int(self.portStart)
            port_end = int(self.portEnd)
        except (TypeError, ValueError):
            port_band_cap = DEFAULT_MAX_ACTIVE_EXECUTORS_XLARGE
        else:
            if port_end > port_start:
                port_band_cap = max(1, (port_end - port_start) - 2)
            else:
                port_band_cap = DEFAULT_MAX_ACTIVE_EXECUTORS_XLARGE

        raw_env = os.environ.get('FB6_MAX_ACTIVE_EXECUTORS', '').strip()
        if raw_env:
            try:
                env_cap = int(raw_env)
                if env_cap > 0:
                    return min(port_band_cap, env_cap)
            except ValueError:
                pass

        mem_bytes = _normalize_total_mem_bytes(total_mem_bytes)
        if mem_bytes is None:
            ram_cap = DEFAULT_MAX_ACTIVE_EXECUTORS_XLARGE
        else:
            total_gib = mem_bytes / _GIB_BYTES
            if total_gib <= 2.5:
                ram_cap = DEFAULT_MAX_ACTIVE_EXECUTORS_SMALL
            elif total_gib <= 5.0:
                ram_cap = DEFAULT_MAX_ACTIVE_EXECUTORS_MEDIUM
            elif total_gib <= 10.0:
                ram_cap = DEFAULT_MAX_ACTIVE_EXECUTORS_LARGE
            else:
                ram_cap = DEFAULT_MAX_ACTIVE_EXECUTORS_XLARGE
        return min(port_band_cap, ram_cap)

    def maxBurstSpawns(
        self, total_mem_bytes: int | float | None = None
    ) -> int:
        """Maximum cold-import executor spawns allowed within a burst window."""
        raw_env = os.environ.get('FB6_MAX_BURST_SPAWNS', '').strip()
        if raw_env:
            try:
                env_cap = int(raw_env)
                if env_cap > 0:
                    return env_cap
            except ValueError:
                pass

        if os.environ.get('ACTOR_TIER', '').strip().lower() == 'edge':
            return DEFAULT_MAX_BURST_SPAWNS_EDGE

        mem_bytes = _normalize_total_mem_bytes(total_mem_bytes)
        if mem_bytes is not None and (mem_bytes / _GIB_BYTES) <= 5.0:
            return DEFAULT_MAX_BURST_SPAWNS_EDGE
        return DEFAULT_MAX_BURST_SPAWNS_DEFAULT

    @staticmethod
    def _port_is_available(bind_ip: str, port: int) -> bool:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind((bind_ip, int(port)))
            return True
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return False
            # Non-local mock IP in unit tests (e.g., EADDRNOTAVAIL): treat as usable.
            return True
        finally:
            sock.close()

    def _allocate_port(self, bind_ip: str) -> int:
        lock = getattr(self, '_portLock', None)
        if lock is None:
            lock = Lock()
            self._portLock = lock
        recent = getattr(self, '_recentPorts', None)
        if recent is None:
            recent = {}
            self._recentPorts = recent
        with lock:
            start = int(self.portStart)
            end = int(self.portEnd)
            span = max(1, end - start)
            if self.port >= end:
                self.basicComponent.debugLogger.warning("Task Executor Port out of range")
                self.port = start
            now = time()
            for p in [k for k, ts in recent.items() if now - ts > 4.0]:
                recent.pop(p, None)
            probe_ip = (os.environ.get('FB6_BIND_IP') or '').strip() or bind_ip
            candidate = int(self.port)
            for _ in range(span):
                if candidate >= end:
                    self.basicComponent.debugLogger.warning("Task Executor Port out of range")
                    candidate = start
                if candidate not in recent and self._port_is_available(probe_ip, candidate):
                    self.port = candidate + 1
                    recent[candidate] = now
                    return candidate
                candidate += 1
            raise RuntimeError(
                'no free task-executor port in [%d, %d)' % (start, end)
            )

    def initTaskExecutor(
            self,
            userID: str,
            userName: str,
            taskName: str,
            taskToken: str,
            childTaskTokens: list[str],
            isContainerMode: bool,
            networkName: str,
            signedAttributes: list,
            signature: str):
        baseTaskName, label = self.covertTaskName(taskName)
        actor = self.basicComponent.me
        master = self.basicComponent.master
        childTaskTokens = self.serialize(childTaskTokens)
        args = ''
        args += ' --domainName {}'.format(self.basicComponent.domainName)
        chosenPort = self._allocate_port(actor.addr[0])
        args += ' --bindPort %d' % chosenPort

        if self.basicComponent.tls_enabled:
            args += ' --enableTLS True'
            args += ' --certFile server.crt'
            args += ' --keyFile  server.key'
        if not isContainerMode:
            args += ' --bindIP {}'.format(actor.addr[0]) + \
                    ' --masterIP {}'.format(master.addr[0]) + \
                    ' --masterPort %d' % master.addr[1] + \
                    ' --userID {}'.format(userID) + \
                    ' --taskName {}'.format(baseTaskName) + \
                    ' --taskToken {}'.format(taskToken) + \
                    ' --childrenTaskTokens {}'.format(childTaskTokens) + \
                    ' --actorID {}'.format(actor.componentID) + \
                    ' --totalCPUCores %d' % self.cpu.cores + \
                    ' --cpuFrequency {:f}'.format(self.cpu.frequency) + \
                    ' --verbose %d' % self.basicComponent.debugLogger.level
            self.initTaskExecutorOnHost(args=args)
            return

        containerName = '{}_{}_{}_{}'.format(
            taskName,
            userName,
            actor.nameLogPrinting,
            time())
        containerName = filterIllegalCharacter(string=containerName)
        containerName = hash_to_base36(containerName)
        args += ' --bindIP {}'.format(containerName) + \
                ' --masterIP {}'.format(master.addr[0]) + \
                ' --masterPort %d' % master.addr[1] + \
                ' --userID {}'.format(userID) + \
                ' --taskName {}'.format(baseTaskName) + \
                ' --taskToken {}'.format(taskToken) + \
                ' --childrenTaskTokens {}'.format(childTaskTokens) + \
                ' --actorID {}'.format(actor.componentID) + \
                ' --totalCPUCores %d' % self.cpu.cores + \
                ' --cpuFrequency {:f}'.format(self.cpu.frequency) + \
                ' --verbose %d' % self.basicComponent.debugLogger.level
        args += ' --containerName {}'.format(containerName)
        if networkName:
            args += ' --networkName {}'.format(networkName)
        if baseTaskName.startswith('ObjectDetectionYolov7'):
            baseTaskName = 'ObjectDetectionYolov7'
        imageName = 'cloudslab/fogbus2-{}:1.0'.format(camelToSnake(baseTaskName))

        self.initTaskExecutorInContainer(
            imageName=imageName,
            containerName=containerName,
            args=args,
            networkName=networkName,
            signedAttributes=signedAttributes,
            signature=signature)

    def initTaskExecutorOnHost(self,
                               args: str):
        script_path = os.path.dirname(os.path.abspath(__file__))
        te_sources_dir = os.path.abspath(
            os.path.join(script_path, '../../../../../taskExecutor/sources')
        )
        tasks_dir = os.path.join(te_sources_dir, 'utils/taskExecutor/tasks')
        if tasks_dir not in sys.path:
            sys.path.insert(0, tasks_dir)
        self.basicComponent.debugLogger.info(args)
        py_bin_raw = sys.executable or 'python3'
        env = os.environ.copy()
        existing_py = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = (
            f'{tasks_dir}{os.pathsep}{existing_py}' if existing_py else tasks_dir
        )
        self.reapExitedExecutors()
        proc = subprocess.Popen(
            [py_bin_raw, 'taskExecutor.py', *shlex.split(args)],
            cwd=te_sources_dir,
            env=env,
        )
        if proc is not None:
            now = monotonic()
            lock, procs = self._ensure_proc_tracking()
            with lock:
                procs.append(proc)
                self._spawnTimes[id(proc)] = now
        self.basicComponent.debugLogger.debug(
            'Init TaskExecutor on host:\n %s', args)

    def initTaskExecutorInContainer(
            self,
            args: str,
            imageName: str,
            containerName: str,
            networkName: str,
            signedAttributes: list,
            signature: str):
        signedAttributes = json.dumps(signedAttributes)

        labels = {
            'signedAttributes': signedAttributes,
            'signature': signature
        }
        self.dockerClient.containers.run(
            name=containerName,
            detach=True,
            auto_remove=True,
            image=imageName,
            network=networkName,
            working_dir='/workplace',
            volumes={
                '/var/run/docker.sock':
                    {
                        'bind': '/var/run/docker.sock',
                        'mode': 'rw'}},
            command=args,
            labels=labels)
        self.basicComponent.debugLogger.debug(
            'Init TaskExecutor in container:\n%s', args)

    @staticmethod
    def serialize(childrenTaskTokens: list[str]) -> str:
        if not len(childrenTaskTokens):
            return 'None'
        return ','.join(childrenTaskTokens)

    @staticmethod
    def covertTaskName(taskName: str) -> tuple[str, str]:
        dashIndex = taskName.find('-')
        if dashIndex == -1:
            label = 'None'
        else:
            label = taskName[dashIndex:]
        baseTaskName = taskName[:dashIndex]
        return baseTaskName, label

import hashlib
import hmac
import json
import math
import os
from json.decoder import JSONDecodeError
from threading import Lock
from time import sleep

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
    from iperf3 import Client as NetProfClient
    from iperf3 import Server as NetProfServer
except (ImportError, OSError):
    def NetProfClient(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError("Optional 'iperf3' / libiperf.so.0 is not installed")

    def NetProfServer(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError("Optional 'iperf3' / libiperf.so.0 is not installed")

try:
    from pythonping import ping as testLatency
except ImportError:
    def testLatency(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError("Optional 'pythonping' package is not installed")

from ...component import BasicComponent
from ...connection.message.received import MessageReceived
from ...container.manager import ContainerManager
from ...resourceDiscovery.resourceDiscovery import ResourcesDiscovery
from ...types import Component
from ...types.message.subSubType import MessageSubSubType
from ...types.message.subType import MessageSubType
from ...types.message.type import MessageType
from ..initiator.complete import Initiator
from ..profiler.actor import ActorProfiler

DEFAULT_ACTOR_EPSILON_SEC = 0.25
DEFAULT_ACTOR_QUARANTINE_THRESHOLD = 0.75
DEFAULT_FUSED_RSS_MB = 160.0
FUSED_RSS_SAFETY_FACTOR = 1.15
DEFAULT_DISPATCH_TOKEN_SECRET = b'fb6-epoch-key'
CGROUP_V2_MEMORY_MAX_PATH = '/sys/fs/cgroup/memory.max'
DEFAULT_ACTOR_MIN_FREE_MB = 300
EXECUTOR_COLD_IMPORT_EST_MB = 38
EXECUTOR_BURST_WINDOW_S = 6.0
EXECUTOR_RAM_PROJECTION_WINDOW_S = 4.0

#: Measured peak fused RSS (MB) per application, mirrored from
#: ``taskExecutor.tasks.fusedApplications.ESTIMATED_FUSED_RSS_MB`` so the Actor
#: container can enforce pre-fusion ``memory.max`` feasibility without importing
#: the TaskExecutor package tree.
ESTIMATED_FUSED_RSS_MB = {
    'CameraCapturePipeline6': 185.0,
    'SplitInference5': 170.0,
    'CloudGameLoop6': 175.0,
    'WearableECG6': 160.0,
    'UAVSurveyFlight6': 180.0,
    'SurtracTraffic5': 165.0,
    'SurveillanceCascade9': 215.0,
    'DeFogTrafficONNX5': 240.0,
    'PhysioNetMITBIH6': 160.0,
    'VideoOcrPipeline6': 184.0,
    'MedicalStreamAnalytics8': 186.0,
    'BlobAudit5': 168.0,
    'ParallelWide8': 188.0,
    'FedAvgRound8': 182.0,
    'AlibabaLive01': 167.2,
    'AlibabaLive02': 166.0,
    'AlibabaLive03': 166.0,
    'AlibabaLive04': 166.0,
    'AlibabaLive05': 166.0,
    'AlibabaLive06': 169.6,
    'AlibabaLive07': 169.6,
    'AlibabaLive08': 168.4,
    'AlibabaLive09': 172.0,
    'AlibabaLive10': 168.4,
    'AlibabaLive11': 172.0,
    'AlibabaLive12': 170.8,
    'AlibabaLive13': 174.4,
    'AlibabaLive14': 176.8,
    'AlibabaLive15': 170.8,
    'AlibabaLive16': 179.2,
    'AlibabaLive17': 181.6,
    'AlibabaLive18': 178.0,
    'AlibabaLive19': 181.6,
    'AlibabaLive20': 179.2,
}

_DISPATCH_TOKEN_FIELDS = (
    'host_id',
    'actor_tier',
    'siem_epoch',
    'epsilon_sec',
    'allowed_tiers',
    'max_fused_rss_mb',
)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    val = raw.strip().lower()
    if not val:
        return default
    return val in ('1', 'true', 'yes', 'on')


def _parse_finite_memory_mb(raw) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip().lower()
    if not text or text in ('max', 'inf', '+inf', 'infinity', 'unlimited'):
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _read_cgroup_memory_max_mb(path: str = CGROUP_V2_MEMORY_MAX_PATH) -> float | None:
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            raw = handle.read().strip()
    except OSError:
        return None
    if not raw or raw.lower() == 'max':
        return None
    try:
        limit_bytes = int(raw)
    except ValueError:
        return None
    return float(limit_bytes) / (1024.0 * 1024.0)


def _load_local_security_json() -> tuple[dict | None, bool]:
    """Read optional ``ACTOR_LOCAL_SECURITY_JSON``.

    Returns ``(state_dict_or_none, failed_closed)``. When the env var is unset
    or empty, performs no filesystem I/O and returns ``(None, False)``.
    """
    path = os.environ.get('ACTOR_LOCAL_SECURITY_JSON', '').strip()
    if not path:
        return None, False
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            parsed = json.load(handle)
    except (OSError, ValueError, TypeError):
        return None, True
    if not isinstance(parsed, dict):
        return None, True
    return parsed, False


def _verify_dispatch_token_mac(token: dict, secret: bytes) -> bool:
    provided = token.get('hmac_sha256')
    if not isinstance(provided, str) or not provided:
        return False
    for key in ('host_id', 'actor_tier', 'siem_epoch', 'epsilon_sec'):
        if key not in token:
            return False
    try:
        canonical = json.dumps(
            {key: token.get(key) for key in _DISPATCH_TOKEN_FIELDS},
            sort_keys=True,
            separators=(',', ':'),
            ensure_ascii=True,
        ).encode('utf-8')
    except (TypeError, ValueError):
        return False
    expected = hmac.new(secret, canonical, hashlib.sha256).hexdigest()
    return hmac.compare_digest(provided, expected)


def _fused_estimated_rss_mb(task_name: str) -> float:
    base_name = task_name.split('-', 1)[0]
    app_name = base_name[len('Fused'):] if base_name.startswith('Fused') else base_name
    return float(ESTIMATED_FUSED_RSS_MB.get(app_name, DEFAULT_FUSED_RSS_MB))


class ActorMessageHandler:

    def __init__(
            self,
            resourcesDiscovery: ResourcesDiscovery,
            containerManager: ContainerManager,
            basicComponent: BasicComponent,
            initiator: Initiator,
            profiler: ActorProfiler):
        self.resourcesDiscovery = resourcesDiscovery
        self.containerManager = containerManager
        self.profiler = profiler
        self.initiator = initiator
        self.basicComponent = basicComponent
        self.basicComponent.handleMessage = self.handleMessage
        self._runningIperfClient = Lock()
        self._runningIperfServer = Lock()
        self._min_siem_epoch = 0

    def handleMessage(self,
                      message: MessageReceived):
        if message.typeIs(
                messageType=MessageType.PLACEMENT,
                messageSubType=MessageSubType.RUN_TASK_EXECUTOR):
            self.handleInitTaskExecutor(message)
            return
        if message.typeIs(
                messageType=MessageType.RESOURCE_DISCOVERY,
                messageSubType=MessageSubType.ADVERTISE_MASTER):
            self.handleAdvertise(message)
            return
        if message.typeIs(
                messageType=MessageType.SCALING,
                messageSubType=MessageSubType.INIT_NEW_MASTER):
            self.handleInitMaster(message)
            return
        if message.typeIs(
                messageType=MessageType.PROFILING,
                messageSubType=MessageSubType.DATA_RATE_TEST,
                messageSubSubType=MessageSubSubType.RECEIVE):
            self.handleDataRateTestReceive(message)
            return
        if message.typeIs(
                messageType=MessageType.PROFILING,
                messageSubType=MessageSubType.DATA_RATE_TEST,
                messageSubSubType=MessageSubSubType.SEND):
            self.handleDataRateTestSend(message)
            return

        if message.typeIs(
                messageType=MessageType.REGISTRATION,
                messageSubType=MessageSubType.REGISTERED):
            self.handleRegistered(message)
            return

        if message.typeIs(
                messageType=MessageType.RESOURCE_DISCOVERY,
                messageSubType=MessageSubType.PROBE,
                messageSubSubType=MessageSubSubType.RESULT):
            self.resourcesDiscovery.handleMessage(message=message)
            return

    def handleRegistered(self,
                         message: MessageReceived):
        source = message.source
        self.basicComponent.master = source
        data = message.data
        componentID = data['actorID']
        name = data['name']
        nameLogPrinting = data['nameLogPrinting']
        nameConsistent = data['nameConsistent']
        self.basicComponent.setName(
            addr=self.basicComponent.addr,
            name=name,
            nameLogPrinting=nameLogPrinting,
            nameConsistent=nameConsistent,
            componentID=componentID,
            setIsRegistered=True)
        self.containerManager.tryRenamingContainerName(
            newName=self.basicComponent.nameLogPrinting)
        if self.containerManager.isContainerMode and self.containerManager.enableOverlay:
            try:
                self.basicComponent.debugLogger.info(
                    'Joining swarm at %s', source.addr[0])
                self.containerManager.dockerClient.swarm.join(
                    remote_addrs=[f'{source.addr[0]}:2377'],
                    join_token=data['swarmJoinToken'])
            except Exception as e:
                self.basicComponent.debugLogger.error(
                    'Ignoring error: cannot join swarm at %s: %s',
                    source.addr[0],
                    str(e))
        self.basicComponent.debugLogger.info("Registered, running...")

    def _check_launch_security_and_memory(self, data: dict) -> str | None:
        """Return a rejection reason if wire-transit security or fused RSS fails."""
        local_sec, sec_load_failed = _load_local_security_json()
        dispatch_token = data.get('dispatchSecurityToken')
        dispatch_meta = data.get('dispatchSecurityMeta')

        if sec_load_failed:
            return 'wire_toctou_security_denied'

        secret_env = os.environ.get('ACTOR_DISPATCH_TOKEN_SECRET', '').strip()
        require_token = _env_flag('ACTOR_REQUIRE_DISPATCH_TOKEN') or bool(
            secret_env
        )

        if (
            require_token
            or local_sec is not None
            or dispatch_token is not None
            or dispatch_meta is not None
        ):
            if require_token and (not secret_env or not isinstance(dispatch_token, dict)):
                return 'wire_toctou_security_denied'

            sec = local_sec if isinstance(local_sec, dict) else {}
            meta = dispatch_meta if isinstance(dispatch_meta, dict) else {}

            base_eps_raw = sec.get('epsilon_sec', DEFAULT_ACTOR_EPSILON_SEC)
            if isinstance(base_eps_raw, bool):
                return 'wire_toctou_security_denied'
            try:
                base_epsilon_sec = float(base_eps_raw)
            except (TypeError, ValueError):
                return 'wire_toctou_security_denied'
            if not math.isfinite(base_epsilon_sec) or base_epsilon_sec < 0.0:
                return 'wire_toctou_security_denied'

            epsilon_sec = base_epsilon_sec
            meta_eps_raw = (
                meta['epsilon_sec']
                if 'epsilon_sec' in meta
                else meta.get('epsilonSec')
            )
            if meta_eps_raw is not None:
                if isinstance(meta_eps_raw, bool):
                    return 'wire_toctou_security_denied'
                try:
                    meta_eps = float(meta_eps_raw)
                except (TypeError, ValueError):
                    return 'wire_toctou_security_denied'
                if not math.isfinite(meta_eps) or meta_eps < 0.0:
                    return 'wire_toctou_security_denied'
                # Unsigned metadata may only tighten the local risk budget.
                epsilon_sec = min(epsilon_sec, meta_eps)

            quarantined = bool(sec.get('quarantined', False)) or bool(
                meta.get('quarantined', False)
            )
            meta_sig = meta.get(
                'signature_valid', meta.get('signatureValid', True)
            )
            signature_valid = bool(sec.get('signature_valid', True)) and bool(
                meta_sig
            )
            sec_risk_raw = sec.get('risk_score', 0.0)
            meta_risk_raw = meta.get('risk_score', meta.get('riskScore', 0.0))
            if isinstance(sec_risk_raw, bool) or isinstance(meta_risk_raw, bool):
                return 'wire_toctou_security_denied'
            try:
                sec_risk = float(sec_risk_raw)
                meta_risk = float(meta_risk_raw)
            except (TypeError, ValueError):
                return 'wire_toctou_security_denied'
            if not (math.isfinite(sec_risk) and math.isfinite(meta_risk)):
                return 'wire_toctou_security_denied'
            risk_score = max(sec_risk, meta_risk)

            local_tier = os.environ.get('ACTOR_TIER', '').strip() or (
                sec.get('tier').strip() if isinstance(sec.get('tier'), str) else ''
            )
            validated_token_epoch: int | None = None

            if dispatch_token is not None:
                if not isinstance(dispatch_token, dict):
                    return 'wire_toctou_security_denied'
                secret = (
                    secret_env.encode('utf-8')
                    if secret_env
                    else DEFAULT_DISPATCH_TOKEN_SECRET
                )
                if not _verify_dispatch_token_mac(dispatch_token, secret):
                    return 'wire_toctou_security_denied'

                tok_eps_raw = dispatch_token.get('epsilon_sec')
                if isinstance(tok_eps_raw, bool):
                    return 'wire_toctou_security_denied'
                try:
                    tok_eps = float(tok_eps_raw)
                except (TypeError, ValueError):
                    return 'wire_toctou_security_denied'
                if not math.isfinite(tok_eps) or tok_eps < 0.0:
                    return 'wire_toctou_security_denied'
                epsilon_sec = tok_eps

                token_epoch = dispatch_token.get('siem_epoch')
                if (
                    isinstance(token_epoch, bool)
                    or not isinstance(token_epoch, int)
                    or token_epoch < 0
                ):
                    return 'wire_toctou_security_denied'
                sec_epoch = sec.get('siem_epoch')
                if (
                    sec_epoch is not None
                    and not isinstance(sec_epoch, bool)
                    and isinstance(sec_epoch, int)
                    and token_epoch < sec_epoch
                ):
                    return 'wire_toctou_security_denied'
                min_epoch = getattr(self, '_min_siem_epoch', 0)
                if token_epoch < min_epoch:
                    return 'wire_toctou_security_denied'

                raw_host_id = getattr(self.basicComponent, 'hostID', None)
                has_host_id = isinstance(raw_host_id, str) and bool(
                    raw_host_id.strip()
                )
                if require_token and not has_host_id:
                    return 'wire_toctou_security_denied'
                if has_host_id and str(dispatch_token.get('host_id')) != raw_host_id:
                    return 'wire_toctou_security_denied'

                if require_token and not local_tier:
                    return 'wire_toctou_security_denied'
                if local_tier:
                    if local_tier != str(dispatch_token.get('actor_tier')):
                        return 'wire_toctou_security_denied'
                    allowed_tiers = dispatch_token.get('allowed_tiers')
                    if allowed_tiers is not None and local_tier not in allowed_tiers:
                        return 'wire_toctou_security_denied'
                validated_token_epoch = token_epoch
            else:
                meta_allowed = meta.get(
                    'allowed_tiers', meta.get('allowedTiers')
                )
                if meta_allowed is not None and local_tier:
                    if local_tier not in meta_allowed:
                        return 'wire_toctou_security_denied'

            if (
                quarantined
                or not signature_valid
                or risk_score >= DEFAULT_ACTOR_QUARANTINE_THRESHOLD
                or risk_score > epsilon_sec
            ):
                return 'wire_toctou_security_denied'

            if validated_token_epoch is not None:
                prev_epoch = getattr(self, '_min_siem_epoch', 0)
                self._min_siem_epoch = max(prev_epoch, validated_token_epoch)

        task_name = data.get('taskName')
        if isinstance(task_name, str) and task_name.startswith('Fused'):
            memory_max_mb = _parse_finite_memory_mb(
                os.environ.get('ACTOR_MEMORY_MAX_MB')
            )
            if memory_max_mb is None and isinstance(local_sec, dict):
                memory_max_mb = _parse_finite_memory_mb(
                    local_sec.get('memory_max_mb')
                )
            if memory_max_mb is None:
                memory_max_mb = _read_cgroup_memory_max_mb()
            if memory_max_mb is not None:
                est_rss_mb = _fused_estimated_rss_mb(task_name)
                token_rss = (
                    _parse_finite_memory_mb(dispatch_token.get('max_fused_rss_mb'))
                    if isinstance(dispatch_token, dict)
                    else None
                )
                required_mb = max(
                    est_rss_mb * FUSED_RSS_SAFETY_FACTOR,
                    token_rss if token_rss is not None else 0.0,
                )
                if memory_max_mb <= 0.0 or memory_max_mb < required_mb:
                    return 'fused_rss_exceeds_memory_max'
        return None

    def _resolve_total_memory_bytes(self) -> int | float | None:
        mem = getattr(
            getattr(getattr(self, 'profiler', None), 'resources', None),
            'memory',
            None,
        )
        if mem is not None:
            for attr in ('total', 'maximum', 'max', 'size'):
                val = (
                    mem.get(attr)
                    if isinstance(mem, dict)
                    else getattr(mem, attr, None)
                )
                if (
                    isinstance(val, (int, float))
                    and not isinstance(val, bool)
                    and math.isfinite(val)
                    and val > 0
                ):
                    return val
        try:
            vm_total = psutil.virtual_memory().total
        except Exception:
            return None
        if (
            isinstance(vm_total, (int, float))
            and not isinstance(vm_total, bool)
            and math.isfinite(vm_total)
            and vm_total > 0
        ):
            return vm_total
        return None

    def _check_executor_admission(self) -> str | None:
        """Check utilization, live active cap, cold-import burst, and projected RAM."""
        if not self.canInitComponent():
            return 'busy'

        initiator = getattr(self, 'initiator', None)
        active_fn = getattr(initiator, 'activeExecutorCount', None)
        if not callable(active_fn):
            return None
        active_count = active_fn()
        if isinstance(active_count, bool) or not isinstance(active_count, int):
            return None

        total_mem = self._resolve_total_memory_bytes()

        max_active_fn = getattr(initiator, 'maxActiveExecutors', None)
        if callable(max_active_fn):
            max_active = max_active_fn(total_mem)
            if (
                isinstance(max_active, int)
                and not isinstance(max_active, bool)
                and active_count >= max_active
            ):
                return 'actor_executor_capacity_full'

        recent_fn = getattr(initiator, 'recentSpawnCount', None)
        max_burst_fn = getattr(initiator, 'maxBurstSpawns', None)
        if callable(recent_fn) and callable(max_burst_fn):
            recent_6s = recent_fn(EXECUTOR_BURST_WINDOW_S)
            max_burst = max_burst_fn(total_mem)
            if (
                isinstance(recent_6s, int)
                and not isinstance(recent_6s, bool)
                and isinstance(max_burst, int)
                and not isinstance(max_burst, bool)
                and recent_6s >= max_burst
            ):
                return 'actor_spawn_burst_limit'

        raw_min_free = os.environ.get('FB6_ACTOR_MIN_FREE_MB')
        env_explicit = raw_min_free is not None and bool(raw_min_free.strip())
        if env_explicit:
            try:
                parsed = float(raw_min_free.strip())
            except ValueError:
                min_free_mb = float(DEFAULT_ACTOR_MIN_FREE_MB)
                env_explicit = False
            else:
                if math.isfinite(parsed):
                    min_free_mb = parsed
                else:
                    min_free_mb = float(DEFAULT_ACTOR_MIN_FREE_MB)
                    env_explicit = False
        else:
            min_free_mb = float(DEFAULT_ACTOR_MIN_FREE_MB)

        if min_free_mb > 0.0 and (active_count > 0 or env_explicit):
            try:
                vm = psutil.virtual_memory()
                vm_avail = vm.available
            except Exception:
                vm_avail = None
            if (
                isinstance(vm_avail, (int, float))
                and not isinstance(vm_avail, bool)
                and math.isfinite(vm_avail)
            ):
                recent_4s = 0
                if callable(recent_fn):
                    val_4s = recent_fn(EXECUTOR_RAM_PROJECTION_WINDOW_S)
                    if (
                        isinstance(val_4s, int)
                        and not isinstance(val_4s, bool)
                    ):
                        recent_4s = max(0, val_4s)
                projected_avail = (
                    float(vm_avail)
                    - recent_4s * EXECUTOR_COLD_IMPORT_EST_MB * 1024 * 1024
                )
                if projected_avail < min_free_mb * 1024 * 1024:
                    return 'actor_low_memory'

        return None

    def handleInitTaskExecutor(self,
                               message: MessageReceived):
        data = message.data
        admission_denial = self._check_executor_admission()
        if admission_denial is not None:
            # The master placed this task here and is waiting for an executor to
            # register. Dropping it silently cost the request its whole in-flight
            # placement timeout before the task went anywhere else, and on a
            # pinned placement it never went anywhere else at all.
            self.rejectInitTaskExecutor(message, reason=admission_denial)
            return

        gate_denial = self._check_launch_security_and_memory(data)
        if gate_denial is not None:
            self.rejectInitTaskExecutor(message, reason=gate_denial)
            return

        userID = data['userID']
        userName = data['userName']
        taskName = data['taskName']
        taskToken = data['taskToken']
        childTaskTokens = data['childrenTaskTokens']
        networkName = data['networkName'] if self.containerManager.enableOverlay else None
        signedAttributes = data['signedAttributes']
        signature = data['signature']
        try:
            self.initiator.initTaskExecutor(
                userID=userID,
                userName=userName,
                taskName=taskName,
                taskToken=taskToken,
                childTaskTokens=childTaskTokens,
                isContainerMode=self.containerManager.isContainerMode,
                networkName=networkName,
                signedAttributes=signedAttributes,
                signature=signature)
        except Exception as error:
            # A spawn that raised used to be indistinguishable from a lost
            # placement: the master waited out the whole in-flight deadline and
            # then placed the task again, leaving the failed attempt unknown.
            self.basicComponent.debugLogger.error(
                'Could not start an executor for %s: %s', taskName, error)
            self.rejectInitTaskExecutor(
                message, reason='spawn failed: {}'.format(error))

    def rejectInitTaskExecutor(self, message: MessageReceived,
                               reason: str = 'busy') -> None:
        """Tell the master this host refused the placement, and why."""
        data = message.data
        payload = {
            'userID': data.get('userID'),
            'taskName': data.get('taskName'),
            'taskToken': data.get('taskToken'),
            'placementID': data.get('placementID'),
            'reason': reason,
            'cpuUtilization': self.profiler.resources.cpu.utilization,
            'memoryUtilization': self.profiler.resources.memory.utilization,
        }
        self.basicComponent.sendMessage(
            messageType=MessageType.ACKNOWLEDGEMENT,
            messageSubType=MessageSubType.PLACEMENT_REJECTED,
            data=payload,
            destination=self.basicComponent.master)
        self.basicComponent.debugLogger.warning(
            'Declined placement of %s (%s): utilisation cpu=%.2f memory=%.2f',
            data.get('taskName'), reason, payload['cpuUtilization'],
            payload['memoryUtilization'])

    def canInitComponent(
            self,
            cpuUtilizationThreshold: float = .8,
            memoryUtilizationThreshold: float = .8) -> bool:
        cpuUtilization = self.profiler.resources.cpu.utilization
        if cpuUtilization > cpuUtilizationThreshold:
            self.basicComponent.debugLogger.debug(
                'CPU utilization is high: %f', cpuUtilization)
            return False
        memoryUtilization = self.profiler.resources.memory.utilization
        if memoryUtilization > memoryUtilizationThreshold:
            self.basicComponent.debugLogger.debug(
                'Memory utilization is high: %f', memoryUtilization)
            return False
        return True

    def handleInitMaster(self,
                         message: MessageReceived):
        self.basicComponent.debugLogger.debug('Received init master msg')
        if not self.canInitComponent():
            self.basicComponent.debugLogger.info(
                'Cannot create another actor for {}'.format(str(message.source.addr)))
            return
        self.initiator.initMaster(
            me=self.basicComponent.me,
            createdBy=message.source,
            message=message,
            isContainerMode=self.containerManager.isContainerMode)
        return

    def handleAdvertise(self,
                        message: MessageReceived):
        if not self.canInitComponent():
            self.basicComponent.debugLogger.info(
                'Ignore advertisement from {}'.format(str(message.source.addr)))
            return
        source = message.source
        self.initiator.initActor(
            me=self.basicComponent.me,
            master=source,
            isContainerMode=self.containerManager.isContainerMode)
        return

    def handleDataRateTestReceive(self,
                                  message: MessageReceived):
        data = message.data
        sourceAddr = data['sourceAddr']
        sourceHostID = data['sourceHostID']
        messageDest = Component(addr=sourceAddr, hostID=sourceHostID)
        data = {'targetHostID': self.basicComponent.hostID}
        self.basicComponent.sendMessage(
            messageType=MessageType.PROFILING,
            messageSubType=MessageSubType.DATA_RATE_TEST,
            messageSubSubType=MessageSubSubType.SEND,
            data=data,
            destination=messageDest)
        self.basicComponent.debugLogger.info(
            'Running net profiling from %s to %s as target',
            sourceAddr[0],
            self.basicComponent.addr[0])
        self.runDataRateTestServer(sourceHostID)

    def runDataRateTestServer(
            self,
            sourceHostID: str):
        with self._runningIperfServer:
            server = NetProfServer()
            server.bind_address = '0.0.0.0'
            server.port = int(os.environ.get('FOGBUS_IPERF_PORT', '60000'))
            while True:
                try:
                    self.basicComponent.debugLogger.debug('Run iperf server')
                    dataRateResult = server.run()
                    if 'error' in dataRateResult.json:
                        self.basicComponent.debugLogger.warning(dataRateResult)
                        sleep(1)
                        continue
                    data = {
                        'sourceHostID': sourceHostID,
                        'targetHostID': self.basicComponent.hostID,
                        'dataRateResult': dataRateResult.received_bps}
                    self.basicComponent.sendMessage(
                        messageType=MessageType.PROFILING,
                        messageSubType=MessageSubType.DATA_RATE_TEST,
                        messageSubSubType=MessageSubSubType.RESULT,
                        data=data,
                        destination=self.basicComponent.master)
                    self.basicComponent.debugLogger.info(
                        'Uploaded net profiling log from %s to %s ',
                        sourceHostID,
                        self.basicComponent.hostID)
                    break
                except (AttributeError, IndexError, JSONDecodeError):
                    self.basicComponent.debugLogger.warning('Retry receiving')
                    sleep(1)
                    continue

    def handleDataRateTestSend(self,
                               message: MessageReceived):
        with self._runningIperfClient:
            data = message.data
            source = message.source
            client = NetProfClient()
            client.bind_address = '0.0.0.0'
            client.server_hostname = source.addr[0]
            client.port = int(os.environ.get('FOGBUS_IPERF_PORT', '60000'))
            client.duration = 2
            maxRound = 1000
            while maxRound > 0:
                maxRound -= 1
                try:
                    self.basicComponent.debugLogger.debug('Run iperf client')
                    sleep(3)
                    res = client.run()
                    if 'error' in res.json:
                        self.basicComponent.debugLogger.warning(res)
                        sleep(1)
                        continue
                    break
                except (AttributeError, IndexError, JSONDecodeError, OSError):
                    self.basicComponent.debugLogger.warning(
                        'Retry connecting %s',
                        source.addr[0])
                    sleep(1)
                    continue
            sleep(3)
            self.basicComponent.debugLogger.info(
                'Done net profiling from %s to %s as source',
                self.basicComponent.addr[0],
                source.addr[0])
            latencyResponseList = testLatency(
                source.addr[0],
                size=40,
                count=10)
            latencyResult = latencyResponseList.rtt_avg_ms

            data = {
                'sourceHostID': self.basicComponent.hostID,
                'targetHostID': data['targetHostID'],
                'latencyResult': latencyResult}
            self.basicComponent.sendMessage(
                messageType=MessageType.PROFILING,
                messageSubType=MessageSubType.LATENCY_TEST,
                messageSubSubType=MessageSubSubType.RESULT,
                data=data,
                destination=self.basicComponent.master)
            self.basicComponent.debugLogger.info(
                'Uploaded ping from %s to %s',
                self.basicComponent.addr[0],
                source.addr[0])

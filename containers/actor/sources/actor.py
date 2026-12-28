import argparse
import logging
import os

from utils import (
    BasicComponent,
    ComponentRole,
    ConfigActor,
    ContainerManager,
    MessageSubType,
    MessageType,
    PeriodicTaskRunner,
    PeriodicTasks,
    ResourcesDiscovery,
    terminate,
)
from utils.actor import ActorMessageHandler, ActorProfiler, Initiator


def _read_cgroup_v2_stats() -> dict:
    """Read Linux cgroup v2 CPU throttling and memory counters for this Actor.

    Gracefully returns defaults when cgroup v2 files are unavailable (e.g.
    non-Linux hosts, cgroup v1, or restricted unit tests).
    """
    stats: dict[str, object] = {
        'path': '',
        'usage_usec': 0,
        'nr_throttled': 0,
        'throttled_usec': 0,
        'memory_current_bytes': None,
        'memory_max_bytes': None,
    }
    relpath = ''
    try:
        with open('/proc/self/cgroup', 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split(':', 2)
                if len(parts) == 3 and parts[0] == '0' and parts[1] == '':
                    relpath = parts[2].lstrip('/')
                    break
    except OSError:
        return stats
    stats['path'] = '/' + relpath if relpath else '/'
    cg_dir = os.path.join('/sys/fs/cgroup', relpath) if relpath else '/sys/fs/cgroup'

    cpu_stat = os.path.join(cg_dir, 'cpu.stat')
    try:
        with open(cpu_stat, 'r', encoding='utf-8') as f:
            for line in f:
                tokens = line.strip().split()
                if len(tokens) == 2 and tokens[0] in (
                    'usage_usec', 'nr_throttled', 'throttled_usec'
                ):
                    try:
                        stats[tokens[0]] = int(tokens[1])
                    except ValueError:
                        pass
    except OSError:
        pass

    for filename, key in (
        ('memory.current', 'memory_current_bytes'),
        ('memory.max', 'memory_max_bytes'),
    ):
        try:
            with open(os.path.join(cg_dir, filename), 'r', encoding='utf-8') as f:
                raw = f.read().strip()
            if raw.isdigit():
                stats[key] = int(raw)
            elif raw:
                stats[key] = raw
        except OSError:
            pass
    return stats


def _count_local_active_executors(actor_id: str | None = None) -> int:
    """Count live non-zombie local ``taskExecutor.py`` processes owned by this Actor."""
    actor_token = (
        actor_id
        if isinstance(actor_id, str) and actor_id and actor_id != '?'
        else None
    )
    count = 0
    try:
        entries = os.listdir('/proc')
    except OSError:
        return 0
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f'/proc/{entry}/cmdline', 'rb') as f:
                raw_cmd = f.read()
        except OSError:
            continue
        if b'taskExecutor.py' not in raw_cmd:
            continue
        parts = [p.decode('utf-8', errors='ignore') for p in raw_cmd.split(b'\x00') if p]
        if actor_token is not None and '--actorID' in parts:
            idx = parts.index('--actorID')
            if idx + 1 < len(parts) and parts[idx + 1] != actor_token:
                continue
        try:
            with open(f'/proc/{entry}/stat', 'r', encoding='utf-8') as f:
                stat_text = f.read()
            rparen = stat_text.rfind(')')
            if rparen != -1:
                fields = stat_text[rparen + 2:].split()
                if fields and fields[0] == 'Z':
                    continue
        except OSError:
            continue
        count += 1
    return count


class Actor:
    def __init__(
            self,
            addr,
            masterAddr,
            logLevel=logging.DEBUG,
            containerName='',
            enableTLS: bool = False,
            certFile: str = '',
            keyFile: str = '',
            domainName: str = '',
            enableOverlay: bool = False):
        self.basicComponent = BasicComponent(
            ignoreSocketError=True,
            role=ComponentRole.ACTOR,
            addr=addr,
            logLevel=logLevel,
            masterAddr=masterAddr,
            portRange=ConfigActor.portRange,
            enableTLS=enableTLS,
            certFile=certFile,
            keyFile=keyFile,
            domainName=domainName)
        self.resourcesDiscovery = ResourcesDiscovery(
            basicComponent=self.basicComponent)
        self.discoverIfUnset()
        self.containerManager = ContainerManager(
            basicComponent=self.basicComponent,
            containerName=containerName,
            enableOverlay=enableOverlay)
        self.profiler = ActorProfiler(
            basicComponent=self.basicComponent,
            dockerClient=self.containerManager.dockerClient)
        self.initiator: Initiator = Initiator(
            basicComponent=self.basicComponent,
            isContainerMode=self.containerManager.isContainerMode,
            dockerClient=self.containerManager.dockerClient,
            cpu=self.profiler.resources.cpu)
        self.messageHandler = ActorMessageHandler(
            resourcesDiscovery=self.resourcesDiscovery,
            containerManager=self.containerManager,
            basicComponent=self.basicComponent,
            initiator=self.initiator,
            profiler=self.profiler)
        periodicTasks = self.preparePeriodTasks()
        self.periodicTaskRunner = PeriodicTaskRunner(
            basicComponent=self.basicComponent,
            periodicTasks=periodicTasks)

        self.currPath = os.path.abspath(os.path.curdir)

    def discoverIfUnset(self):
        master = self.basicComponent.master
        if master.addr[0] == '' or master.addr[1] == 0:
            self.resourcesDiscovery.discoverAndCommunicate(
                targetRole=ComponentRole.MASTER,
                isNotSetInArgs=True)
        self.resourcesDiscovery.checkPorts()

    def run(self):
        self.register()

    def preparePeriodTasks(self) -> PeriodicTasks:
        try:
            heartbeat_sec = float(os.environ.get('FB6_HEARTBEAT_SEC', '2.0'))
        except ValueError:
            heartbeat_sec = 2.0
        if heartbeat_sec <= 0:
            heartbeat_sec = 2.0
        periodicTasks = [
            (self.uploadResources, heartbeat_sec),
            (self.uploadImages, 1800)]
        return periodicTasks

    def _countLocalActiveExecutors(self) -> int:
        actor_id = getattr(self.basicComponent, 'componentID', None)
        return _count_local_active_executors(actor_id)

    def uploadResources(self):
        initiator = getattr(self, 'initiator', None)
        reap = getattr(initiator, 'reapExitedExecutors', None)
        if callable(reap):
            try:
                reap()
            except Exception:
                pass
        self.profiler.profileAll()
        data = {
            'actorResources': self.profiler.resources.toDict(),
            'cgroupV2': _read_cgroup_v2_stats(),
            'localActiveExecutors': self._countLocalActiveExecutors(),
        }
        self.basicComponent.sendMessage(
            messageType=MessageType.LOG,
            messageSubType=MessageSubType.HOST_RESOURCES,
            data=data,
            destination=self.basicComponent.master)

    def uploadImages(self):

        data = {
            'images': list(self.profiler.resources.images),
            'runningContainers': list(
                self.profiler.resources.runningContainers)}
        self.basicComponent.sendMessage(
            messageType=MessageType.LOG,
            messageSubType=MessageSubType.CONTAINER_IMAGES_AND_RUNNING_CONTAINERS,
            data=data,
            destination=self.basicComponent.master)

    def register(self):
        self.basicComponent.debugLogger.info('Profiling...')
        self.profiler.profileAll()
        data = {'actorResources': self.profiler.resources.toDict(),
                'domainName': self.basicComponent.domainName,
                # The tier this host belongs to, so the master's residency
                # masks can match it (see utils/master/scheduler/tierMask.py).
                'tier': ConfigActor.tier}
        self.basicComponent.debugLogger.info('Registering...')
        try:
            self.basicComponent.sendMessage(
                messageType=MessageType.REGISTRATION,
                messageSubType=MessageSubType.REGISTER,
                destination=self.basicComponent.master,
                data=data)
        except OSError:
            self.basicComponent.debugLogger.error(
                'Cannot access Master at %s',
                str(self.basicComponent.master.addr))
            terminate()


def parseArg():
    parser = argparse.ArgumentParser(
        description='Actor')
    parser.add_argument(
        '--bindIP',
        metavar='BindIP',
        type=str,
        help='User ip.')
    parser.add_argument(
        '--bindPort',
        metavar='BindPort',
        nargs='?',
        default=0,
        type=int,
        help='Bind port')
    parser.add_argument(
        '--masterIP',
        metavar='MasterIP',
        type=str,
        help='Master ip.')
    parser.add_argument(
        '--masterPort',
        metavar='MasterPort',
        nargs='?',
        default=0,
        type=int,
        help='Master port')
    parser.add_argument(
        '--containerName',
        metavar='ContainerName',
        nargs='?',
        default='',
        type=str,
        help='container name')
    parser.add_argument(
        '--verbose',
        metavar='Verbose',
        nargs='?',
        default=10,
        type=int,
        help='Reference python logging level, from 0 to 50 integer to show log')
    parser.add_argument(
        '--enableTLS',
        metavar='EnableTLS',
        nargs='?',
        default='',
        type=bool,
        help='enable TLS or not')
    parser.add_argument(
        '--certFile',
        metavar='CertFile',
        nargs='?',
        default='',
        type=str,
        help='Cert file: openssl req -new -x509 -days 365 -nodes -out server.crt -keyout server.key -subj "/C=US/ST=State/L=City/O=Organization/OU=Department/CN=example.com" ')
    parser.add_argument(
        '--keyFile',
        metavar='keyFile',
        nargs='?',
        default='',
        type=str,
        help='Key file: openssl req -new -x509 -days 365 -nodes -out server.crt -keyout server.key -subj "/C=US/ST=State/L=City/O=Organization/OU=Department/CN=example.com"')
    parser.add_argument(
        '--domainName',
        metavar='domainName',
        nargs='?',
        default='fogbus2',
        type=str,
        help='Domain Name')
    parser.add_argument(
        '--enableOverlay',
        metavar='enableOverlay',
        nargs='?',
        default=False,
        type=bool,
        help='Enable docker overlay or not')

    return parser.parse_args()


if __name__ == '__main__':
    args = parseArg()
    actor_ = Actor(
        addr=(args.bindIP, args.bindPort),
        masterAddr=(args.masterIP, args.masterPort),
        containerName=args.containerName,
        logLevel=args.verbose,
        enableTLS=args.enableTLS,
        certFile=args.certFile,
        keyFile=args.keyFile,
        domainName=args.domainName,
        enableOverlay=args.enableOverlay)
    actor_.run()

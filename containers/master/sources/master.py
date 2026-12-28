import argparse
import atexit
import logging
from time import sleep

from utils import (
    BasicComponent,
    ComponentRole,
    ConfigMaster,
    ContainerManager,
    DiscoveredMasters,
    MessageSubSubType,
    MessageSubType,
    MessageType,
    PeriodicTaskRunner,
    PeriodicTasks,
    terminate,
)
from utils.master import (
    ApplicationManager,
    LoggerManager,
    MasterMessageHandler,
    MasterProfiler,
    MasterResourcesDiscovery,
    Registry,
    initSchedulerByName,
)
from utils.master.networkController.networks import NetworkController

#: The scheduler this master runs when neither ``--schedulerName`` nor
#: ``MASTER_SCHEDULER_NAME`` names one. It is applied by
#: :func:`resolveSchedulerName`, never as an argparse default: a default string
#: is indistinguishable from an explicit flag and would allow the environment
#: variable to overwrite an explicit ``--schedulerName OHNSGA``.
DEFAULT_SCHEDULER_NAME = 'OHNSGA'


def resolveSchedulerName(
        cliName: str | None,
        envName: str | None) -> tuple[str, str]:
    """Resolve the effective scheduler name and where it came from.

    Precedence is explicit CLI > ``MASTER_SCHEDULER_NAME`` env > default, and
    it is decided on presence, not on a value that happens to equal the
    default. Returns ``(name, source)`` with ``source`` one of ``'cli'``,
    ``'env'`` and ``'default'`` so the caller can log the decision once.

    ``cliName`` is ``None`` when argparse saw no ``--schedulerName`` (the flag's
    default), so an explicit ``--schedulerName OHNSGA`` survives an environment
    that names another scheduler; before this, the env silently won that case
    and the paper's OHNSGA arm ran Random.
    """
    if cliName is not None and str(cliName).strip():
        return str(cliName).strip(), 'cli'
    if envName is not None and str(envName).strip():
        return str(envName).strip(), 'env'
    return DEFAULT_SCHEDULER_NAME, 'default'


class Master:

    def __init__(
            self,
            addr,
            masterAddr,
            remoteLoggerAddr,
            schedulerName: str,
            createdByIP: str,
            createdByPort: int,
            minActors: int,
            netGateway: str = '',
            subnetMask: str = '255.255.255.0',
            databaseType: str = 'MariaDB',
            logLevel=logging.DEBUG,
            containerName: str = '',
            parsedArgs=None,
            waitTimeout: int = 0,
            enableTLS: bool = False,
            certFile: str = '',
            keyFile: str = '',
            domainName: str = '',
            enableOverlay: bool = False):
        self.parsedArgs = parsedArgs

        self.basicComponent = BasicComponent(
            role=ComponentRole.MASTER,
            addr=addr,
            masterAddr=masterAddr,
            remoteLoggerAddr=remoteLoggerAddr,
            logLevel=logLevel,
            ignoreSocketError=True,
            portRange=ConfigMaster.portRange,
            enableTLS=enableTLS,
            certFile=certFile,
            keyFile=keyFile,
            domainName=domainName)

        self.loggerManager = LoggerManager(
            basicComponent=self.basicComponent,
            databaseType=databaseType)
        self.containerManager = ContainerManager(
            basicComponent=self.basicComponent,
            containerName=containerName,
            enableOverlay=enableOverlay)
        self.applicationManager = ApplicationManager(
            databaseType=databaseType
        )
        self.profiler = MasterProfiler(
            basicComponent=self.basicComponent,
            loggerManager=self.loggerManager,
            minActors=minActors)
        # Scheduler-name precedence: explicit --schedulerName (CLI) >
        # MASTER_SCHEDULER_NAME env > DEFAULT_SCHEDULER_NAME. The CLI default
        # is a None sentinel precisely so an explicit ``--schedulerName
        # OHNSGA`` is indistinguishable from no flag only if we made that
        # mistake: the old code compared against the default string 'OHNSGA',
        # so an explicit OHNSGA was overwritten by the env and the fleet's
        # metaheuristic arm silently ran whatever the env named (Random).
        schedulerName, schedulerSource = resolveSchedulerName(
            schedulerName, ConfigMaster.schedulerName)
        discoveredMasters = DiscoveredMasters()
        self.scheduler = initSchedulerByName(
            knownMasters=discoveredMasters,
            minimumActors=minActors,
            schedulerName=schedulerName,
            populationSize=ConfigMaster.populationSize,
            generationNum=ConfigMaster.generationNum,
            basicComponent=self.basicComponent,
            parsedArgs=parsedArgs,
            isContainerMode=self.containerManager.isContainerMode)
        if self.scheduler is not None:
            atexit.register(self.scheduler.close)
        if self.scheduler is None:
            self.basicComponent.debugLogger.error(
                'Scheduler name is invalid: %s (from %s)',
                schedulerName, schedulerSource)
            terminate()
        # Log once, at startup, which scheduler this master will actually use
        # and where the name came from so CLI vs. environment precedence is
        # always observable in logs.
        cliArgument = getattr(parsedArgs, 'schedulerName', None)
        self.basicComponent.debugLogger.info(
            'Effective scheduler: %s (source: %s; cli=%r env=%r default=%r)',
            schedulerName, schedulerSource, cliArgument,
            ConfigMaster.schedulerName or None, DEFAULT_SCHEDULER_NAME)
        if self.containerManager.isContainerMode and self.containerManager.enableOverlay:
            docker_client = self.containerManager.dockerClient
            self.networkController = NetworkController(docker_client)
        else:
            self.networkController = None
        self.registry = Registry(
            basicComponent=self.basicComponent,
            applicationManager=self.applicationManager,
            scheduler=self.scheduler,
            systemPerformance=self.loggerManager.systemPerformance,
            profiler=self.profiler,
            waitTimeout=waitTimeout,
            networkController=self.networkController,
            container_name=self.containerManager.containerName,
            enableOverlay=self.containerManager.enableOverlay)
        self.resourcesDiscovery = MasterResourcesDiscovery(
            registry=self.registry,
            basicComponent=self.basicComponent,
            subnetMask=subnetMask,
            netGateway=netGateway,
            createdByIP=createdByIP,
            createdByPort=createdByPort)
        self.resourcesDiscovery.discovered.masters = discoveredMasters
        self.discoverIfUnset()
        self.messageHandler = MasterMessageHandler(
            basicComponent=self.basicComponent,
            registry=self.registry,
            loggerManager=self.loggerManager,
            profiler=self.profiler,
            resourcesDiscovery=self.resourcesDiscovery)
        periodicTasks = self.preparePeriodTasks()
        self.periodicTaskRunner = PeriodicTaskRunner(
            basicComponent=self.basicComponent,
            periodicTasks=periodicTasks)

    def discoverIfUnset(self):
        remoteLogger = self.basicComponent.remoteLogger
        if remoteLogger.addr[0] == '' or remoteLogger.addr[1] == 0:
            self.resourcesDiscovery.discoverAndCommunicate(
                targetRole=ComponentRole.REMOTE_LOGGER)

    def run(self):
        self.containerManager.tryRenamingContainerName(
            newName=self.basicComponent.nameLogPrinting)
        # if this Master was created by another
        if self.resourcesDiscovery.isScaled:
            createdBy = self.resourcesDiscovery.createdBy
            self.basicComponent.debugLogger.info(
                'Was created by %s', str(createdBy.addr))
            self.resourcesDiscovery.requestLoggerFrom(createdBy)
            self.basicComponent.sendMessage(
                messageType=MessageType.RESOURCE_DISCOVERY,
                messageSubType=MessageSubType.PROBE,
                messageSubSubType=MessageSubSubType.RESULT,
                data={'role': ComponentRole.MASTER.value},
                destination=createdBy)
            self.profiler.dataRateTestEvent.set()
        else:
            self.basicComponent.debugLogger.debug(
                'Waiting for %s actors', self.profiler.minHosts)
            while len(self.registry.registeredManager.actors) < \
                    self.profiler.minHosts:
                sleep(1)
            self.profiler.gotEnoughActors.set()
            self.basicComponent.debugLogger.debug(
                'There are %s actors registered',
                len(self.registry.registeredManager.actors))
        self.basicComponent.debugLogger.info("Serving...")

    def preparePeriodTasks(self) -> PeriodicTasks:
        periodicTasks = [
            (self.uploadDataRate, 30),
            (self.profiler.periodicallyProfileDataRate,
             self.parsedArgs.profileDataRatePeriod),
            (self.uploadLatency, 30),
            (self.updateResources, 30),
            (self.profiler.loggerManager.saveAll, 60),
            (self.profiler.loggerManager.retrieveAll, 60),
            (self.uploadProfiles, 60),
            (self.requestProfiler, 300),
            # (self.resourcesDiscovery.discoverMasters, 3600 * 3),
            # (self.resourcesDiscovery.discoverActors, 3600 * 3),
            # (self.resourcesDiscovery.getActorAddrFromOtherMasters, 3200),
            (self.resourcesDiscovery.advertiseMeToActors, 12 * 3600)]
        return periodicTasks

    def uploadDataRate(self):
        data = {
            'dataRate': self.profiler.loggerManager.systemPerformance.dataRate}
        self.basicComponent.sendMessage(
            messageType=MessageType.LOG,
            messageSubType=MessageSubType.DATA_RATE_TEST,
            messageSubSubType=MessageSubSubType.RESULT,
            data=data,
            destination=self.basicComponent.remoteLogger)
        self.profiler.registeredActors = self.registry.registeredManager.actors

    def uploadLatency(self):
        data = {
            'latency': self.profiler.loggerManager.systemPerformance.latency}
        self.basicComponent.sendMessage(
            messageType=MessageType.LOG,
            messageSubType=MessageSubType.LATENCY,
            messageSubSubType=MessageSubSubType.RESULT,
            data=data,
            destination=self.basicComponent.remoteLogger)

    def uploadProfiles(self):
        data = {'profiles': self.profiler.loggerManager.toDict()}
        self.basicComponent.sendMessage(
            messageType=MessageType.LOG,
            messageSubType=MessageSubType.PROFILES,
            data=data,
            destination=self.basicComponent.remoteLogger)

    def updateResources(self):
        self.profiler.me.profileResources()

    def requestProfiler(self):
        self.basicComponent.sendMessage(
            messageType=MessageType.LOG,
            messageSubType=MessageSubType.REQUEST_PROFILES,
            data={},
            destination=self.basicComponent.remoteLogger)


def parseArg():
    parser = argparse.ArgumentParser(
        description='Master')
    parser.add_argument(
        '--advertiseIP',
        metavar='advertiseIP',
        type=str,
        help='Master ip.')
    parser.add_argument(
        '--bindPort',
        metavar='ListenPort',
        nargs='?',
        default=0,
        type=int,
        help='Master port.')
    parser.add_argument(
        '--remoteLoggerIP',
        metavar='RemoteLoggerIP',
        nargs='?',
        default='',
        type=str,
        help='Remote logger ip.')
    parser.add_argument(
        '--remoteLoggerPort',
        metavar='RemoteLoggerPort',
        nargs='?',
        type=int,
        default=0,
        help='Remote logger port')
    parser.add_argument(
        '--schedulerName',
        metavar='SchedulerName',
        nargs='?',
        # None means "the flag was not given". resolveSchedulerName() then
        # falls back to MASTER_SCHEDULER_NAME and finally
        # DEFAULT_SCHEDULER_NAME; a default string here would be
        # indistinguishable from an explicit --schedulerName OHNSGA.
        default=None,
        type=str,
        help='Scheduler name (default: MASTER_SCHEDULER_NAME or '
             + DEFAULT_SCHEDULER_NAME + ')')
    parser.add_argument(
        '--createdByIP',
        metavar='CreatedByIP',
        nargs='?',
        default='',
        type=str,
        help='IP of the Master who asked to create this new Master')
    parser.add_argument(
        '--createdByPort',
        metavar='CreatedByPort',
        nargs='?',
        default=0,
        type=int,
        help='Port of the Master who asked to create this new Master')
    parser.add_argument(
        '--minimumActors',
        metavar='MinimumActors',
        default=1,
        type=int,
        help='minimum actors needed')
    parser.add_argument(
        '--estimationThreadNum',
        metavar='EstimationThreadNumber',
        nargs='?',
        default=4,
        type=int,
        help='Estimation thread number')
    parser.add_argument(
        '--databaseType',
        metavar='DatabaseType',
        nargs='?',
        default='MariaDB',
        type=str,
        help='Database type, e.g., MariaDB')
    parser.add_argument(
        '--verbose',
        metavar='Verbose',
        nargs='?',
        default=10,
        type=int,
        help='Reference python logging level, from 0 to 50 integer to show log')
    parser.add_argument(
        '--profileDataRatePeriod',
        metavar='ProfileDataRatePeriod',
        nargs='?',
        default=5 * 60,
        type=int,
        help='Period for Master to profile data rate and latency. In seconds. '
             'Set to 0 to disable')
    parser.add_argument(
        '--taskExecutorCoolPeriod',
        metavar='TaskExecutorCoolPeriod (Reusability)',
        nargs='?',
        default=0,
        type=int,
        help='How many seconds an idle task executor waits to be reused before '
             'it exits. 0 disables reuse, and every request then pays a fresh '
             'interpreter, its imports and a new registration per task: the '
             'measured setup of a distributed request is 6.8 to 15.7 s at 0 '
             'against 2.5 to 3.1 s when the same stages are fused into one '
             'process.')
    parser.add_argument(
        '--containerName',
        metavar='ContainerName',
        nargs='?',
        default='',
        type=str,
        help='container name')
    parser.add_argument(
        '--enableTLS',
        metavar='EnableTLS',
        nargs='?',
        default=False,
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
    parser.add_argument(
        '--drlAlgorithm',
        default=None,
        choices=['PPO', 'A2C', 'A3C', 'DQN', 'IMPALA', 'APPO'],
        help='Algorithm used when --schedulerName DRL is selected')
    parser.add_argument(
        '--drlCheckpoint',
        default=None,
        help='Online checkpoint path; missing files start a fresh policy')
    parser.add_argument(
        '--drlDevice',
        default=None,
        help='PyTorch device for online learning, e.g. cpu or cuda:0')
    parser.add_argument(
        '--drlLearningRate',
        default=None,
        type=float,
        help='Online learner learning rate')
    parser.add_argument(
        '--drlBatchEpisodes',
        default=None,
        type=int,
        help='Completed real placements per learner update')
    parser.add_argument(
        '--drlBatchMode',
        default=None,
        type=str,
        choices=['episodes', 'wallclock'],
        help='Batch completion rule: "episodes" waits for a count (deterministic), '
             '"wallclock" stops at a wall-clock deadline instead of waiting for fixed request counts')
    parser.add_argument(
        '--drlLearnerWorkers',
        default=None,
        type=int,
        help='Asynchronous learner workers used by A3C')
    parser.add_argument(
        '--drlFeedbackSamples',
        default=None,
        type=int,
        help='Real final results aggregated before learning a placement')
    parser.add_argument(
        '--drlAdvantageNormalization',
        default=None,
        type=str,
        choices=['auto', 'on', 'off'],
        help='Advantage normalisation: "auto" keeps each algorithm shipped '
             'behaviour (PPO/APPO normalise, A2C/A3C/IMPALA do not), "on"/'
             '"off" apply it to every arm so an algorithm comparison is made '
             'at one scale')
    parser.add_argument(
        '--drlCheckpointInterval',
        default=None,
        type=int,
        help='Save the evolving policy every N learner updates')
    parser.add_argument(
        '--drlDeterministic',
        default=None,
        action=argparse.BooleanOptionalAction,
        help='Disable/enable exploration during online scheduling')
    parser.add_argument(
        '--drlTwinEnabled',
        default=None,
        action=argparse.BooleanOptionalAction,
        help='Enable/disable Digital Twin virtual rollout augmentation')
    parser.add_argument(
        '--drlTwinWarmup',
        default=None,
        type=int,
        help='Real completed applications required before Twin rollouts')
    parser.add_argument(
        '--drlTwinMinConfidence',
        default=None,
        type=float,
        help='Minimum calibrated Twin confidence for virtual experience')
    parser.add_argument(
        '--drlTwinMaxRollouts',
        default=None,
        type=int,
        help='Maximum Twin trajectories generated per real application')

    return parser.parse_args()


def buildMaster(args_):
    """Construct the master from parsed arguments.

    Split out of the ``__main__`` block so a test can assert what the entry
    point passes on: ``--taskExecutorCoolPeriod`` was parsed, documented and
    tested for years while its value never reached the registry, which left the
    cool-and-reuse path dead in every deployment.
    """
    return Master(
        containerName=args_.containerName,
        addr=(args_.advertiseIP, args_.bindPort),
        masterAddr=(args_.advertiseIP, args_.bindPort),
        remoteLoggerAddr=(args_.remoteLoggerIP, args_.remoteLoggerPort),
        schedulerName=args_.schedulerName,
        createdByIP=args_.createdByIP,
        createdByPort=args_.createdByPort,
        minActors=args_.minimumActors,
        databaseType=args_.databaseType,
        # The flag was parsed and documented but never reached the registry, so
        # the whole cool-and-reuse path was dead in every deployment: executors
        # were terminated when their user deregistered, and every request paid
        # a new interpreter per task.
        waitTimeout=args_.taskExecutorCoolPeriod,
        parsedArgs=args_,
        logLevel=args_.verbose,
        enableTLS=args_.enableTLS,
        certFile=args_.certFile,
        keyFile=args_.keyFile,
        domainName=args_.domainName,
        enableOverlay=args_.enableOverlay)


if __name__ == '__main__':
    buildMaster(parseArg()).run()

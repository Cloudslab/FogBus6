from os import system
from time import time

try:
    from docker.client import DockerClient
    from docker.errors import APIError, DockerException
except ImportError:
    class DockerException(Exception):  # type: ignore[no-redef]
        pass

    class APIError(DockerException):  # type: ignore[no-redef]
        pass

    def DockerClient(*args, **kwargs):  # type: ignore[no-redef]
        raise DockerException("Optional 'docker' package is not installed")

from ...component.basic import BasicComponent
from ...tools import filterIllegalCharacter
from ...types import Component
from .base import BaseInitiator


class ActorInitiator(BaseInitiator):

    def __init__(
            self,
            basicComponent: BasicComponent,
            isContainerMode: bool,
            dockerClient: DockerClient):
        BaseInitiator.__init__(
            self,
            basicComponent=basicComponent,
            dockerClient=dockerClient,
            isContainerMode=isContainerMode)

    def initActor(
            self,
            me: Component,
            master: Component,
            isContainerMode: bool):
        args = ' --bindIP {}'.format(me.addr[0]) + \
               ' --masterIP {}'.format(master.addr[0]) + \
               ' --masterPort %d' % master.addr[1] + \
               ' --verbose %d' % self.basicComponent.debugLogger.level
        if not isContainerMode:
            self.initActorOnHost(args=args)
            return
        containerName = filterIllegalCharacter(string='Actor_{:f}'.format(time()))
        args += ' --containerName {}'.format(containerName)
        imageName = 'fogbus2-actor'
        self.initActorInContainer(
            imageName=imageName, containerName=containerName, args=args)
        return

    def initActorOnHost(self, args: str):
        system('cd ../../actor/sources/ && python actor.py {} &'.format(args))
        self.basicComponent.debugLogger.debug('Init Actor on host:\n%s', args)

    def initActorInContainer(
            self, args: str, imageName: str, containerName: str):
        try:
            self.dockerClient.containers.run(
                name=containerName,
                detach=True,
                auto_remove=True,
                image=imageName,
                network_mode='host',
                working_dir='/workplace',
                volumes={
                    '/var/run/docker.sock':
                        {
                            'bind': '/var/run/docker.sock',
                            'mode': 'rw'}},
                command=args)
            self.basicComponent.debugLogger.debug(
                'Init Actor in container:\n%s', args)
        except APIError as e:
            self.basicComponent.debugLogger.warning(str(e))

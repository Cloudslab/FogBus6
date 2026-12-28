try:
    from docker import from_env as initDockerClient
    from docker.errors import DockerException
except ImportError:
    class DockerException(Exception):  # type: ignore[no-redef]
        pass

    def initDockerClient(*args, **kwargs):  # type: ignore[no-redef]
        raise DockerException("Optional 'docker' package is not installed")

from ...component.basic import BasicComponent
from ...types.hostProfiles import ActorResources
from .resources import ResourcesProfiler


def _default_docker_client():
    try:
        return initDockerClient()
    except (DockerException, OSError):
        return None


class ImagesProfiler(ResourcesProfiler):

    def __init__(
            self,
            basicComponent: BasicComponent,
            resources: ActorResources = ActorResources(),
            dockerClient=None):
        ResourcesProfiler.__init__(
            self, basicComponent=basicComponent, resources=resources)
        self.dockerClient = _default_docker_client() if dockerClient is None else dockerClient

    def profileImages(self):
        if self.dockerClient is None:
            self.resources.images = set()
            return
        try:
            imageObjList = self.dockerClient.images.list()
        except (DockerException, OSError):
            self.resources.images = set()
            return
        images = set()
        for image in imageObjList:
            tags = image.tags
            if not len(tags):
                continue
            images.update(tags)
        self.resources.images = images

    def profileRunningContainers(self):
        if self.dockerClient is None:
            self.resources.runningContainers = set()
            return
        try:
            containerList = self.dockerClient.containers.list()
        except (DockerException, OSError):
            self.resources.runningContainers = set()
            return
        runningContainers = set()
        for container in containerList:
            containerName = container.name
            if not len(containerName):
                continue
            runningContainers.add(containerName)
        self.resources.runningContainers = runningContainers

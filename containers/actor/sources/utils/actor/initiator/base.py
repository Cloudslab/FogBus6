try:
    from docker.client import DockerClient
except ImportError:
    DockerClient = object  # type: ignore[misc,assignment]

from ...component.basic import BasicComponent


class BaseInitiator:

    def __init__(
            self,
            basicComponent: BasicComponent,
            isContainerMode: bool,
            dockerClient: DockerClient = None):
        self.basicComponent = basicComponent
        if dockerClient is not None:
            isContainerMode = True
        if not isContainerMode:
            return
        self.dockerClient = dockerClient
        self.me = self.basicComponent.me

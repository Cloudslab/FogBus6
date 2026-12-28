import os

from .camelToSnake import camelToSnake


def runCommand(command: str) -> int:
    """Run ``command`` and raise if it failed.

    ``os.system`` returns the child's wait status; every build path goes
    through this helper so a non-zero exit status raises immediately rather
    than returning silently to callers.
    """
    print('[*] ' + command)
    status = os.system(command)
    if status != 0:
        raise RuntimeError(
            'Failed to build: %s (exit code %s)' % (command, status))
    return status


def crossCompileBase(
        image_tag,
        composeFolder: str,
        proxy: str = None,
        platforms: str = 'linux/amd64,'
                         'linux/arm64,'
                         'linux/arm/v7,'
                         'linux/arm/v6',
        dockerHubUsername: str = '',
        push: bool = False):
    # Build from the repo root so the module Dockerfile's symlinks into
    # shared/sources/utils resolve (they point outside the module dir).
    moduleName = os.path.basename(composeFolder)
    repoRoot = os.path.dirname(os.path.dirname(composeFolder))
    command = 'cd %s ' % repoRoot + \
              ' && docker buildx build ' + \
              ' -f containers/%s/Dockerfile ' % moduleName + \
              ' --platform %s ' % platforms
    if proxy is not None:
        command += ' --build-arg http_proxy=%s' % proxy + \
                   ' --build-arg https_proxy=%s' % proxy
    basename = camelToSnake(moduleName)
    if len(dockerHubUsername):
        command += ' -t %s/fogbus2-%s:%s' % (dockerHubUsername,
                                          basename, image_tag)
    if push:
        command += ' --push'
    command += ' .'
    return runCommand(command)

class ImageBuilder:

    def __init__(self, composeFilePath: str):
        currAbsPath = os.path.abspath(
            __file__[:-len(os.path.basename(__file__))])
        self.composeFilePath = os.path.join(
            currAbsPath,
            '..%s..%s..%scontainers' % (os.sep, os.sep, os.sep),
            composeFilePath,
            'docker-compose.yml')
        if not os.path.exists(self.composeFilePath):
            raise Exception('Not exist: %s' % self.composeFilePath)
        self.composeFolder = os.path.dirname(self.composeFilePath)

    def build(
            self,
            image_tag,
            composeFolder: str = None,
            proxy: str = None,
            platforms: str = '',
            dockerHubUsername: str = '',
            push: bool = False) -> int:

        if composeFolder is None:
            composeFolder = self.composeFolder

        if platforms:
            return self.crossCompile(
                image_tag=image_tag,
                composeFolder=composeFolder,
                proxy=proxy,
                platforms=platforms,
                dockerHubUsername=dockerHubUsername,
                push=push)
        command = 'cd %s && docker compose build' % composeFolder
        if proxy is not None:
            command += ' --build-arg http_proxy=%s' % proxy + \
                       ' --build-arg https_proxy=%s' % proxy
        return runCommand(command)

    def crossCompile(
            self,
            image_tag: str,
            composeFolder: str,
            proxy: str = None,
            platforms: str = 'linux/amd64,'
                             'linux/arm64,'
                             'linux/arm/v7,'
                             'linux/arm/v6',
            dockerHubUsername: str = '',
            push: bool = False):
        if composeFolder is None:
            composeFolder = self.composeFolder
        return crossCompileBase(
            image_tag=image_tag,
            composeFolder=composeFolder,
            proxy=proxy,
            platforms=platforms,
            dockerHubUsername=dockerHubUsername,
            push=push)


if __name__ == '__main__':
    builder = ImageBuilder(composeFilePath='actor')
    builder.build()

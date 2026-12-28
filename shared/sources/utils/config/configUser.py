from .base import Config, load_config_environment

environment = load_config_environment(__file__)

portRangeStr = environment["USER_PORT_RANGE"]
portRange = portRangeStr.split("-")


class ConfigUser(Config):
    portRange: tuple[int, int] = (int(portRange[0]), int(portRange[1]) + 1)

from ...config.base import load_config_environment

mysqlEnv = load_config_environment(__file__)


class MySQLEnvironment:
    user: str = mysqlEnv['USER']
    host: str = mysqlEnv['HOST']
    port: int = int(mysqlEnv['PORT'])
    password: str = mysqlEnv['PASSWORD']

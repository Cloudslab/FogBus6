# MariaDB

MariaDB (a fork of MySQL) is supported and implemented in
[containers/remoteLogger/sources/utils/remoteLogger/logger/database/mysqlDB.py](../containers/remoteLogger/sources/utils/remoteLogger/logger/database/mysqlDB.py)
(the master's logger uses the byte-identical copy under its own
`logger/database/`).

You can extend to another database or persistent storage with the abstract
class [containers/remoteLogger/sources/utils/remoteLogger/logger/database/base.py](../containers/remoteLogger/sources/utils/remoteLogger/logger/database/base.py)
— see [docs/policies/Database.md](policies/Database.md) for a worked example,
and `database/memoryDB.py` for a no-server implementation.

## Quick Start

The demo and the test suite use the in-memory database (`--databaseType
Memory`) and do **not** need MariaDB. To run the components against a real
MariaDB server instead:

```
$ cd containers/database/mariadb/
$ python configure.py --create --init

[MariaDBSetup] Creating MariaDB: fogbus2-mariadb
...
```

`configure.py` runs MariaDB in a Docker container (see
`containers/database/mariadb/docker-compose.yml`), waits for it, then loads
`sqlFiles/allDatabases.sql`. `--backup` dumps the current schema. The root
password defaults to `passwordForRoot` and can be changed in
`containers/database/mariadb/.env`.

Then start the components with the MariaDB connection keys in each component's
`.env` (`USER`, `HOST`, `PORT`, `PASSWORD`) — see [Configs.md](Configs.md).

## Usage

```
$ python configure.py -h
usage: configure.py [-h] [--create | --no-create] [--init | --no-init] [--backup | --no-backup]

MariaDB Setup

optional arguments:
  -h, --help            show this help message and exit
  --create, --no-create
                        Create MariaDB container (default: False)
  --init, --no-init     Initialize MariaDB databases (default: False)
  --backup, --no-backup
                        Backup MariaDB databases (default: False)
```

# Configs

Most components share the same port-range keys. Live `.env` files are
git-ignored and created locally under `containers/<component>/sources/.env`
from the committed `.env.example` templates (for example
`containers/master/sources/.env.example`,
`containers/remoteLogger/sources/.env.example`,
`containers/SIEM/sources/.env.example`, and
`containers/database/mariadb/.env.example`); the demo and test suite write
local defaults only when a `.env` file is absent, so existing local config is
respected.

## Common port ranges

Every component's `.env` carries the same port-range keys (a component's
`utils/__init__` imports all config modules, so each file needs them all).
For example, `containers/master/sources/.env`:

```
MASTER_PORT_RANGE=5001-5010
ACTOR_PORT_RANGE=50000-50100
USER_PORT_RANGE=50101-50200
TASK_EXECUTOR_PORT_RANGE=50201-60000
REMOTE_LOGGER_PORT_RANGE=5000-5000
```

The same five keys appear in `containers/actor/sources/.env`,
`containers/user/sources/.env`, `containers/taskExecutor/sources/.env`, and
`containers/remoteLogger/sources/.env`.

## Database

The MariaDB connection keys live in the master's and remoteLogger's `.env`
files (there is no separate `.mysql.env` anymore). For example,
`containers/master/sources/.env` and
`containers/remoteLogger/sources/.env`:

```
USER=demo
HOST=127.0.0.1
PORT=3306
PASSWORD=demo
```

## Scheduler selection

`containers/master/sources/.env` may set `MASTER_SCHEDULER_NAME` to pick a
registered scheduler policy by name (e.g. `HEFT`, `PPO`, `DRL`, `Random`,
`RoundRobin`, `OHNSGA`, `NSGA2`, `NSGA3`). Precedence: an explicit
`--schedulerName` on the command line **>** `MASTER_SCHEDULER_NAME` **>** the
built-in default (`OHNSGA`).

## Multi-Host Fleet Inventories

For multi-host Edge-Fog-Cloud deployments, copy
[experiments/hosts/hosts.example.tsv](../experiments/hosts/hosts.example.tsv)
and
[experiments/hosts/actors-3site.example.tsv](../experiments/hosts/actors-3site.example.tsv)
to git-ignored `.local.tsv` files and replace the RFC 5737 documentation
addresses (`198.51.100.*`) with your Cloud, Fog, and Edge hosts before running
[experiments/hosts/deploy_cluster.sh](../experiments/hosts/deploy_cluster.sh)
and [experiments/hosts/netem_wan.sh](../experiments/hosts/netem_wan.sh).

## Optional WireGuard Overlay

Helper scripts for configuring an optional WireGuard overlay network live under
[scripts/wireguard/](../scripts/wireguard/) and read `WG_NET` and `WG_PORT`
environment variables (for example `WG_NET=192.0.0.0/24` and `WG_PORT=4999`).

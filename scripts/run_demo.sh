#!/usr/bin/env bash
#
# run_demo.sh — unified single-machine FogBus6 demo.
#
# Launches master + actor(s) + user (and optionally remoteLogger) as local
# processes using the in-memory database (--databaseType Memory), so NO
# MariaDB and NO docker images are required. It:
#   1. picks a python (repo .venv > uv > system) and puts the venv on PATH so
#      the actor's locally-spawned taskExecutors use the same interpreter
#   2. writes per-component sources/.env files (only if missing — existing
#      config is respected)
#   3. generates server.key/server.crt for master's Registry Singer/Verifier
#   4. launches the components and prints their interleaved logs
#   5. kills everything on Ctrl-C
#
# Usage:
#   scripts/run_demo.sh [--host 127.0.0.1] [--scheduler Random]
#                       [--application NaiveFormulaParallelized]
#                       [--actors 1] [--remote-logger]
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

HOST="${HOST:-127.0.0.1}"
SCHEDULER="${SCHEDULER:-Random}"
APPLICATION="${APPLICATION:-NaiveFormulaParallelized}"
NUM_ACTORS="${NUM_ACTORS:-1}"
# remoteLogger is ON by default: master's single messageSender thread gets
# stuck retrying an unreachable remoteLogger, which blocks registration ACKs.
RUN_REMOTE_LOGGER=1

usage() {
    sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    echo "  --host <ip>          advertise IP (default 127.0.0.1)"
    echo "  --scheduler <name>   scheduler policy (default Random)"
    echo "  --application <name> seeded app to run (default NaiveFormulaParallelized)"
    echo "  --actors <n>         number of actors to start (default 1)"
    echo "  --no-remote-logger   do NOT start a remoteLogger (default: on)"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --host) HOST="$2"; shift 2 ;;
        --scheduler) SCHEDULER="$2"; shift 2 ;;
        --application) APPLICATION="$2"; shift 2 ;;
        --actors) NUM_ACTORS="$2"; shift 2 ;;
        --remote-logger) RUN_REMOTE_LOGGER=1; shift ;;
        --no-remote-logger) RUN_REMOTE_LOGGER=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1"; usage; exit 1 ;;
    esac
done

# --- pick a python and put the venv on PATH for spawned taskExecutors ----
if [ -x "$REPO/.venv/bin/python" ]; then
    PY_CMD=("$REPO/.venv/bin/python")
    export PATH="$REPO/.venv/bin:$PATH"
elif command -v uv >/dev/null 2>&1; then
    PY_CMD=(uv run python)
elif command -v python3 >/dev/null 2>&1; then
    PY_CMD=(python3)
elif command -v python >/dev/null 2>&1; then
    PY_CMD=(python)
else
    echo "[demo] ERROR: no python3 or python interpreter found on PATH" >&2
    exit 1
fi
export PYTHONPATH="$REPO:$REPO/tests/stubs${PYTHONPATH:+:$PYTHONPATH}"
echo "[demo] python: ${PY_CMD[*]}"
echo "[demo] host=$HOST scheduler=$SCHEDULER application=$APPLICATION actors=$NUM_ACTORS"

# --- write per-component sources/.env files if missing --------------------
# Every component's utils/__init__ imports ALL config modules, so each .env
# must carry every PORT_RANGE key (not just its own).
COMMON_ENV=(
    "MASTER_PORT_RANGE=5001-5010"
    "ACTOR_PORT_RANGE=50000-50100"
    "USER_PORT_RANGE=50101-50200"
    "TASK_EXECUTOR_PORT_RANGE=50201-60000"
    "REMOTE_LOGGER_PORT_RANGE=5000-5000"
)
DB_ENV=("USER=demo" "HOST=127.0.0.1" "PORT=3306" "PASSWORD=demo")

write_env_if_missing() {
    local dir="$1"; shift
    local f="$REPO/$dir/.env"
    if [ -f "$f" ]; then
        echo "[demo] keep existing $f"
        return
    fi
    for kv in "$@"; do printf '%s\n' "$kv"; done > "$f"
    echo "[demo] wrote $f"
}

write_env_if_missing containers/master/sources \
    "${COMMON_ENV[@]}" "MASTER_SCHEDULER_NAME=$SCHEDULER" "${DB_ENV[@]}"
write_env_if_missing containers/actor/sources "${COMMON_ENV[@]}"
write_env_if_missing containers/user/sources "${COMMON_ENV[@]}"
write_env_if_missing containers/taskExecutor/sources "${COMMON_ENV[@]}"
if [ "$RUN_REMOTE_LOGGER" = "1" ]; then
    write_env_if_missing containers/remoteLogger/sources \
        "${COMMON_ENV[@]}" "${DB_ENV[@]}"
fi

# master.py precedence is CLI > env > default, but an explicit --schedulerName
# equal to the default ('OHNSGA') is indistinguishable from the default — so
# the env key wins. Keep the .env in sync with the requested scheduler.
MASTER_ENV="$REPO/containers/master/sources/.env"
if grep -q "^MASTER_SCHEDULER_NAME=" "$MASTER_ENV"; then
    sed "s/^MASTER_SCHEDULER_NAME=.*/MASTER_SCHEDULER_NAME=$SCHEDULER/" "$MASTER_ENV" > "$MASTER_ENV.tmp"
    mv "$MASTER_ENV.tmp" "$MASTER_ENV"
else
    printf 'MASTER_SCHEDULER_NAME=%s\n' "$SCHEDULER" >> "$MASTER_ENV"
fi
echo "[demo] master scheduler: $SCHEDULER"

# --- master's Registry Singer/Verifier needs a real key + cert -------------
CERT_DIR="$REPO/containers/master/sources"
if [ ! -f "$CERT_DIR/server.key" ] || [ ! -f "$CERT_DIR/server.crt" ]; then
    echo "[demo] generating server.key/server.crt (openssl)..."
    openssl req -new -x509 -days 365 -nodes \
        -out "$CERT_DIR/server.crt" -keyout "$CERT_DIR/server.key" \
        -subj "/CN=fogbus6-demo" >/dev/null 2>&1
fi
CERT_FILE="$CERT_DIR/server.crt"
KEY_FILE="$CERT_DIR/server.key"

# --- launch components ------------------------------------------------------
pids=()

cleanup() {
    echo ""
    echo "[demo] stopping components..."
    for pid in "${pids[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
    sleep 2   # let components exit cleanly, then force-kill stragglers
    for pid in "${pids[@]:-}"; do
        kill -9 "$pid" 2>/dev/null || true
    done
    # safety net: any leftover component/taskExecutor from this or prior runs
    pkill -9 -f "[m]aster.py --advertiseIP" 2>/dev/null || true
    pkill -9 -f "[a]ctor.py --bindIP" 2>/dev/null || true
    pkill -9 -f "[u]ser.py --bindIP" 2>/dev/null || true
    pkill -9 -f "[r]emoteLogger.py --bindIP" 2>/dev/null || true
    pkill -9 -f "[t]askExecutor.py" 2>/dev/null || true
    wait 2>/dev/null || true
    echo "[demo] stopped."
}
trap cleanup INT TERM EXIT

start_component() {
    local name="$1"; local dir="$2"; shift 2
    echo "[demo] starting $name ..."
    ( cd "$REPO/$dir" && exec "${PY_CMD[@]}" "$@" ) &
    pids+=("$!")
}

if [ "$RUN_REMOTE_LOGGER" = "1" ]; then
    start_component remote-logger containers/remoteLogger/sources \
        remoteLogger.py --bindIP "$HOST" --bindPort 5000 \
        --databaseType Memory --domainName fogbus2 \
        --certFile "$CERT_FILE" --keyFile "$KEY_FILE"
fi

start_component master containers/master/sources \
    master.py --advertiseIP "$HOST" --bindPort 5001 \
    --remoteLoggerIP "$HOST" --remoteLoggerPort 5000 \
    --databaseType Memory --schedulerName "$SCHEDULER" \
    --minimumActors "$NUM_ACTORS" --domainName fogbus2 \
    --certFile "$CERT_FILE" --keyFile "$KEY_FILE"

# PyTorch policy construction takes longer than the classic schedulers.  If an
# Actor registers while Master is still initializing, the original protocol can
# drop that first registration message.  Give DRL schedulers a longer local-demo
# readiness window; production deployments should use a real service supervisor.
verify_daemons_alive() {
    local stage="$1"
    for pid in "${pids[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[demo] ERROR: background component (pid=$pid) exited prematurely during $stage" >&2
            exit 1
        fi
    done
}

MASTER_STARTUP_DELAY="${MASTER_STARTUP_DELAY:-3}"
SCHEDULER_UPPER="$(printf '%s' "$SCHEDULER" | tr '[:lower:]' '[:upper:]')"
case "$SCHEDULER_UPPER" in
    DRL|PPO|A2C|A3C|DQN|IMPALA|APPO)
        MASTER_STARTUP_DELAY="${MASTER_STARTUP_DELAY_DRL:-6}"
        ;;
esac
sleep "$MASTER_STARTUP_DELAY"
verify_daemons_alive "master startup"

for i in $(seq 1 "$NUM_ACTORS"); do
    start_component "actor-$i" containers/actor/sources \
        actor.py --bindIP "$HOST" --bindPort "$((50000 + i - 1))" \
        --masterIP "$HOST" --masterPort 5001 --domainName fogbus2
done

sleep 3   # let actors register with the master
verify_daemons_alive "actor registration"

echo "[demo] starting user (application: $APPLICATION) ..."
printf '1\n2\n3\n' | (
    cd "$REPO/containers/user/sources" && exec "${PY_CMD[@]}" user.py \
        --bindIP "$HOST" --bindPort 50101 --masterIP "$HOST" \
        --masterPort 5001 --domainName fogbus2 \
        --certFile "$CERT_FILE" --keyFile "$KEY_FILE" \
        --applicationName "$APPLICATION"
) &
pids+=("$!")

echo ""
echo "[demo] all components launched — logs are interleaved below."
echo "[demo] press Ctrl-C to stop everything."
echo ""
wait

from __future__ import annotations

import os
from pathlib import Path

try:
    import dotenv
except ImportError:
    class _DotenvFallback:
        @staticmethod
        def dotenv_values(dotenv_path=None, *args, **kwargs):
            values: dict[str, str] = {}
            if not dotenv_path:
                return values
            p = Path(dotenv_path)
            if not p.is_file():
                return values
            for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                if key:
                    values[key] = val
            return values

    dotenv = _DotenvFallback()  # type: ignore[assignment]

DEFAULT_CONFIG_ENV: dict[str, str] = {
    "REMOTE_LOGGER_PORT_RANGE": "5000-5000",
    "MASTER_PORT_RANGE": "5001-5010",
    "ACTOR_PORT_RANGE": "50000-50100",
    "USER_PORT_RANGE": "50101-50200",
    "TASK_EXECUTOR_PORT_RANGE": "50201-60000",
    "HOST": "127.0.0.1",
    "PORT": "3306",
    "USER": "root",
    "PASSWORD": "",
}

_EXAMPLE_ALLOWED_KEYS: frozenset[str] = frozenset(DEFAULT_CONFIG_ENV)
_PROCESS_ENV_KEYS: frozenset[str] = frozenset(
    {
        "REMOTE_LOGGER_PORT_RANGE",
        "MASTER_PORT_RANGE",
        "ACTOR_PORT_RANGE",
        "USER_PORT_RANGE",
        "TASK_EXECUTOR_PORT_RANGE",
        "MASTER_SCHEDULER_NAME",
        "MASTER_POPULATION_SIZE",
        "MASTER_GENERATION_NUM",
        "ACTOR_TIER",
        "TASK_TIER_MASK",
    }
)


def _find_sources_dir(
    anchor_file: str | os.PathLike[str] | None,
) -> Path | None:
    if anchor_file is None:
        return None
    cur = Path(anchor_file).resolve().parent
    for candidate in (cur, *cur.parents):
        if candidate.name == "sources":
            return candidate
    return None


def load_config_environment(
    anchor_file: str | os.PathLike[str] | None = None,
) -> dict[str, str]:
    """Load component configuration with clean-room fallbacks.

    Precedence (lowest to highest):
    1. Built-in safe defaults (``DEFAULT_CONFIG_ENV``) so headless imports and
       offline twin benchmarks work in a fresh checkout without ``.env``.
    2. Port/DB keys from the component's ``sources/.env.example`` when no
       active ``.env`` file was loaded.
    3. ``dotenv.dotenv_values()`` (including test monkeypatches) or the
       component's ``sources/.env`` when importing from outside ``sources/``.
    4. Explicit FogBus6 process environment variables when ``dotenv_values()``
       did not provide an active ``.env``.
    """
    merged: dict[str, str] = dict(DEFAULT_CONFIG_ENV)
    primary = {
        str(k): str(v)
        for k, v in dotenv.dotenv_values().items()
        if v is not None
    }
    sources_dir = _find_sources_dir(anchor_file)
    if not primary and sources_dir is not None:
        example_path = sources_dir / ".env.example"
        if example_path.is_file():
            for key, value in dotenv.dotenv_values(example_path).items():
                k = str(key)
                if k in _EXAMPLE_ALLOWED_KEYS and value is not None and str(value) != "":
                    merged[k] = str(value)
        env_path = sources_dir / ".env"
        if env_path.is_file():
            primary = {
                str(k): str(v)
                for k, v in dotenv.dotenv_values(env_path).items()
                if v is not None
            }
    if primary:
        merged.update(primary)
    else:
        for key in _PROCESS_ENV_KEYS:
            env_val = os.environ.get(key)
            if env_val is not None and env_val != "":
                merged[key] = env_val
    return merged


class Config:
    pass

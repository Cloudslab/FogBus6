import json
import os

from .base import Config, load_config_environment

environment = load_config_environment(__file__)

portRangeStr = environment["MASTER_PORT_RANGE"]
portRange = portRangeStr.split("-")


def _parseTierMask(raw: str) -> dict[str, tuple[str, ...]]:
    """``TASK_TIER_MASK`` as ``{task class: tiers}``, lower-cased.

    Unset or empty means no mask: every task may run on every actor, which is
    the behaviour before the live schedulers enforced residency. A malformed
    value raises rather than silently running mask-free --- a deployment that
    believes it is enforcing ``camera -> {edge, fog}`` must not discover
    otherwise from a trace.
    """
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"TASK_TIER_MASK is not valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError(
            "TASK_TIER_MASK must be a JSON object mapping a task class to a "
            "list of tiers")
    mask: dict[str, tuple[str, ...]] = {}
    for key, value in parsed.items():
        if isinstance(value, str):
            value = [value]
        mask[str(key).strip().lower()] = tuple(
            str(tier).strip().lower() for tier in value)
    return mask


class ConfigMaster(Config):
    portRange: tuple[int, int] = (int(portRange[0]), int(portRange[1]))
    # Scheduler selection / tuning (env-overridable; defaults match master.py's
    # historical hardcoded values). Precedence for the scheduler name is
    # handled in master.py: explicit --schedulerName > MASTER_SCHEDULER_NAME
    # > default.
    #: Task class -> tiers it may execute on, threaded into every application
    #: the master admits (see ``utils.master.scheduler.tierMask``). Empty means
    #: mask-free, the behaviour before the live schedulers enforced residency.
    tierMask: dict[str, tuple[str, ...]] = _parseTierMask(
        os.environ.get("TASK_TIER_MASK")
        or environment.get("TASK_TIER_MASK", ""))
    schedulerName: str = environment.get("MASTER_SCHEDULER_NAME", "")
    populationSize: int = int(environment.get("MASTER_POPULATION_SIZE", "200"))
    generationNum: int = int(environment.get("MASTER_GENERATION_NUM", "100"))

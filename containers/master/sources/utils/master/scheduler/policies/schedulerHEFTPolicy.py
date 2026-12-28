"""HEFT (Heterogeneous Earliest Finish Time) scheduler policy, live.

The policy computes the standard HEFT upward rank over the application DAG and
places tasks in descending rank order on the candidate actor with the smallest
Earliest Finish Time. Candidate actors come from :func:`placementIndices`, so
the application's residency ``tierMask`` (and fused stage intersection) is
enforced before any cost is computed.

Costs use an optional calibrated task profile (``FB6_HEFT_PROFILE_JSON``),
otherwise measured ``systemPerformance`` records when present, and finally
finite defaults: Actor CPU rates with tier fallbacks (cloud=4, fog=2, edge=1)
and inter-tier communication estimates in milliseconds.
"""

from __future__ import annotations

import json
import math
import os
from numbers import Real
from random import randint
from time import time

from sec_conec_policy.registry import register_scheduler

from ....types import Component
from ...registry.roles.actor import Actor
from ...registry.roles.user import User
from ..base import BaseScheduler as SchedulerPolicy
from ..baseScaler.base import Scaler
from ..baseScaler.policies.scalerRandomPolicy import ScalerRandomPolicy
from ..tierMask import actorTier, placementIndices
from ..types import Decision

#: Environment variable naming an optional calibrated task profile (file path
#: or inline JSON object).
HEFT_PROFILE_ENV = "FB6_HEFT_PROFILE_JSON"

#: Relative execution-rate defaults when the Actor has no usable CPU profile.
DEFAULT_TIER_SPEEDS = {
    "cloud": 4.0,
    "fog": 2.0,
    "edge": 1.0,
}
DEFAULT_SPEED = 1.0

#: Communication-time fallbacks, in milliseconds, when the master has not yet
#: profiled a host-to-host link.
DEFAULT_COMM_MS = {
    "same_host": 0.0,
    "same_tier": 2.0,
    "edge_fog": 2.0,
    "cloud": 30.0,
}

#: Reference CPU capacity (one core at 2400 MHz) used to turn a recorded
#: processing time into reference-core milliseconds.
REFERENCE_FREQUENCY_MHZ = 2400.0

#: Compute cost assumed for a task with neither a calibrated profile entry nor
#: a measured processing-time record, in reference-speed milliseconds.
DEFAULT_TASK_COMPUTE_MS = 50.0


def _number(value, default=None):
    """A finite float from a real numeric value, or ``default``."""
    if isinstance(value, bool):
        return default
    if isinstance(value, Real):
        result = float(value)
        return result if math.isfinite(result) else default
    if isinstance(value, str):
        try:
            result = float(value.strip())
        except (TypeError, ValueError):
            return default
        return result if math.isfinite(result) else default
    return default


def _loadProfile() -> dict:
    """Read the optional calibrated profile; malformed/missing data is ignored."""
    raw = str(os.environ.get(HEFT_PROFILE_ENV, "") or "").strip()
    if not raw:
        return {}
    payload = None
    if raw.startswith(("{", "[")):
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            payload = None
    if payload is None:
        try:
            with open(raw, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, TypeError, ValueError):
            return {}
    return payload if isinstance(payload, dict) else {}


def _profileSettings(profile: dict) -> tuple[dict, dict]:
    tier_speeds = dict(DEFAULT_TIER_SPEEDS)
    comm_ms = dict(DEFAULT_COMM_MS)
    if not isinstance(profile, dict):
        return tier_speeds, comm_ms

    sources = [profile]
    defaults = profile.get("defaults")
    if isinstance(defaults, dict):
        sources.append(defaults)

    for source in sources:
        for key in ("tier_speed", "tier_speeds", "tierSpeeds"):
            mapping = source.get(key)
            if not isinstance(mapping, dict):
                continue
            for tier, value in mapping.items():
                speed = _number(value)
                if speed is not None and speed > 0.0:
                    tier_speeds[str(tier).strip().lower()] = speed
        for key in ("rtt_ms", "comm_ms", "communication_ms", "latency_ms"):
            mapping = source.get(key)
            if not isinstance(mapping, dict):
                continue
            for link, value in mapping.items():
                cost = _number(value)
                name = str(link).strip().lower()
                if cost is not None and cost >= 0.0 and name in comm_ms:
                    comm_ms[name] = cost
    return tier_speeds, comm_ms


def _workloadValue(value):
    if isinstance(value, dict):
        for key in (
            "mean_comp", "mean_comp_ms", "compute_ms", "compute", "comp",
            "comp_ms", "workload", "workload_ms", "work_ms", "processingTime",
            "processing_time", "time_ms", "duration_ms", "duration", "cost",
            "median_ms", "p50_ms", "mean", "ms", "value",
        ):
            if key in value:
                parsed = _workloadValue(value[key])
                if parsed is not None and parsed > 0.0:
                    return parsed
        if "seconds" in value:
            parsed = _number(value["seconds"])
            if parsed is not None and parsed > 0.0:
                return parsed * 1000.0
        return None
    parsed = _number(value)
    if parsed is not None and parsed > 0.0:
        return parsed
    return None


def _profileWorkloads(profile: dict, taskNameList: list[str],
                      label: str) -> dict[str, float]:
    if not isinstance(profile, dict):
        return {}
    container = None
    for key in (
        "tasks", "workloads", "processingTime", "processing_time",
        "task_costs", "taskCosts",
    ):
        candidate = profile.get(key)
        if isinstance(candidate, dict):
            container = candidate
            break
    if container is None:
        container = profile

    lowered = {
        str(key).strip().lower(): value
        for key, value in container.items()
    }
    workloads: dict[str, float] = {}
    for taskName in taskNameList:
        bare = _bareName(taskName, label)
        value = None
        for key in (taskName, bare):
            if key in container:
                value = _workloadValue(container[key])
                if value is not None:
                    break
            lowered_value = lowered.get(str(key).strip().lower())
            if lowered_value is not None:
                value = _workloadValue(lowered_value)
                if value is not None:
                    break
        if value is not None and value > 0.0:
            workloads[taskName] = value
    return workloads


def _bareName(taskName: str, label: str | None = None) -> str:
    if label:
        suffix = "-{}".format(label)
        if taskName.endswith(suffix):
            return taskName[: -len(suffix)]
    return taskName


def _measuredTaskWorkload(taskName: str, bareName: str,
                          systemPerformance) -> float | None:
    if systemPerformance is None:
        return None
    records = getattr(systemPerformance, "processingTime", None)
    if not isinstance(records, dict) or not records:
        return None
    samples: list[float] = []
    for key, record in records.items():
        record_name = str(getattr(record, "taskExecutorName", key))
        key_text = str(key)
        if (taskName not in key_text and taskName not in record_name and
                bareName not in key_text and bareName not in record_name):
            continue
        processing = _number(getattr(record, "processingTime", 0.0))
        if processing is None or processing <= 0.0:
            continue
        resources = getattr(record, "resources", None)
        cpu = getattr(resources, "cpu", None) if resources is not None else None
        cores = _number(getattr(cpu, "cores", 0.0), 0.0)
        frequency = _number(getattr(cpu, "frequency", 0.0), 0.0)
        reference = (
            cores * frequency
            if cores > 0.0 and frequency > 0.0
            else REFERENCE_FREQUENCY_MHZ
        )
        samples.append(processing * reference / REFERENCE_FREQUENCY_MHZ)
    if not samples:
        return None
    return sum(samples) / len(samples)


def _actorSpeed(actor, tier_speeds: dict) -> float:
    tier = actorTier(actor)
    base = tier_speeds.get(tier, DEFAULT_SPEED) if tier else DEFAULT_SPEED

    factor = 1.0
    resources = getattr(actor, "actorResources", None)
    cpu = getattr(resources, "cpu", None) if resources is not None else None
    if cpu is not None:
        total = _number(getattr(cpu, "total", None))
        if total is not None and total > 0.0:
            factor = total
        else:
            cores = _number(getattr(cpu, "cores", None))
            frequency = _number(getattr(cpu, "frequency", None))
            if (cores is not None and cores > 0.0 and
                    frequency is not None and frequency > 0.0):
                factor = cores * frequency / REFERENCE_FREQUENCY_MHZ
    return max(1e-9, base * factor)


def _countValue(value) -> float | None:
    if value is None:
        return None
    number = _number(value)
    if number is not None:
        return max(0.0, number)
    try:
        return float(max(0, len(value)))
    except TypeError:
        return None


def _activeTaskCount(actor) -> float:
    if hasattr(actor, "runningTasks"):
        value = getattr(actor, "runningTasks", None)
        if value is not None:
            count = _countValue(value)
            if count is not None:
                return count
    containers = getattr(actor, "runningContainers", None)
    if containers is None:
        resources = getattr(actor, "actorResources", None)
        if resources is not None:
            containers = getattr(resources, "runningContainers", None)
    count = _countValue(containers)
    return count if count is not None else 0.0


def _cpuUtilization(actor) -> float:
    resources = getattr(actor, "actorResources", None)
    cpu = getattr(resources, "cpu", None) if resources is not None else None
    utilization = _number(getattr(cpu, "utilization", None), 0.0)
    if utilization is None:
        return 0.0
    if utilization > 1.0:
        utilization /= 100.0
    return max(0.0, min(1.0, utilization))


def _measuredLatency(systemPerformance, source, destination) -> float | None:
    if systemPerformance is None:
        return None
    latency = getattr(systemPerformance, "latency", None)
    if not isinstance(latency, dict) or not latency:
        return None

    def keys(component):
        return [
            value for value in (
                getattr(component, "hostID", None),
                getattr(component, "nameConsistent", None),
                getattr(component, "name", None),
            ) if isinstance(value, str) and value
        ]

    source_keys = keys(source)
    destination_keys = keys(destination)
    for source_key in source_keys:
        row = latency.get(source_key)
        if not isinstance(row, dict):
            continue
        for destination_key in destination_keys:
            if destination_key not in row:
                continue
            value = _number(row[destination_key])
            if value is not None and value >= 0.0:
                return value
    return None


def _commCost(sourceIndex: int, destinationIndex: int, allActors,
              systemPerformance, comm_ms: dict, cache: dict) -> float:
    if sourceIndex == destinationIndex:
        return 0.0
    key = (sourceIndex, destinationIndex)
    if key in cache:
        return cache[key]
    source = allActors[sourceIndex]
    destination = allActors[destinationIndex]
    sourceHost = str(getattr(source, "hostID", "") or "")
    destinationHost = str(getattr(destination, "hostID", "") or "")
    if sourceHost and destinationHost and sourceHost == destinationHost:
        cache[key] = comm_ms.get("same_host", 0.0)
        return cache[key]

    measured = _measuredLatency(systemPerformance, source, destination)
    if measured is None:
        sourceTier = actorTier(source)
        destinationTier = actorTier(destination)
        if sourceTier and destinationTier:
            if sourceTier == destinationTier:
                measured = comm_ms.get("same_tier", 2.0)
            elif sourceTier == "cloud" or destinationTier == "cloud":
                measured = comm_ms.get("cloud", 30.0)
            elif {sourceTier, destinationTier} == {"edge", "fog"}:
                measured = comm_ms.get("edge_fog", 2.0)
            else:
                measured = comm_ms.get("edge_fog", 2.0)
        else:
            measured = comm_ms.get("same_tier", 2.0)
    cache[key] = max(0.0, measured)
    return cache[key]


def _extractEdges(application, taskNameList: list[str]):
    """Return (successors, predecessors) as lists of index sets.

    Graph edges come from ``tasksWithDependency`` (bare names or child/parent
    ``Task.name`` values, resolved through the application's optional label).
    When the application carries no matching graph metadata the tasks are
    treated as the sequential chain their declaration order describes.
    """
    count = len(taskNameList)
    label = getattr(application, "label", "") or ""
    exact = {name: index for index, name in enumerate(taskNameList)}
    bare = {}
    for index, name in enumerate(taskNameList):
        bare.setdefault(_bareName(name, label), index)

    def resolve(name) -> int | None:
        text = str(getattr(name, "name", name))
        if text in exact:
            return exact[text]
        stripped = _bareName(text, label)
        if stripped in exact:
            return exact[stripped]
        if stripped in bare:
            return bare[stripped]
        if text in bare:
            return bare[text]
        matches = [
            index for index, labeled in enumerate(taskNameList)
            if labeled.startswith(text + "-")
        ]
        return matches[0] if len(matches) == 1 else None

    successors = [set() for _ in range(count)]
    predecessors = [set() for _ in range(count)]
    matched = 0

    def addEdge(source, destination):
        if source is None or destination is None or source == destination:
            return
        successors[source].add(destination)
        predecessors[destination].add(source)

    tasksWithDependency = getattr(application, "tasksWithDependency", None)
    if isinstance(tasksWithDependency, dict) and tasksWithDependency:
        for taskName, task in tasksWithDependency.items():
            index = resolve(taskName)
            if index is None:
                continue
            matched += 1
            if isinstance(task, dict):
                children = task.get("children", ()) or ()
                parents = task.get("parents", ()) or ()
            else:
                children = getattr(task, "children", ()) or ()
                parents = getattr(task, "parents", ()) or ()
            for child in children:
                addEdge(index, resolve(child))
            for parent in parents:
                addEdge(resolve(parent), index)

    tasksWithChildren = getattr(application, "tasksWithChildren", None)
    if matched == 0 and not isinstance(tasksWithChildren, dict):
        tasksWithChildren = getattr(application, "children", None)
    if matched == 0 and isinstance(tasksWithChildren, dict) and tasksWithChildren:
        for taskName, children in tasksWithChildren.items():
            index = resolve(taskName)
            if index is None:
                continue
            matched += 1
            for child in children or ():
                addEdge(index, resolve(child))

    if matched == 0 and count > 1:
        for index in range(count - 1):
            addEdge(index, index + 1)

    return successors, predecessors


def _topologicalOrder(successors, predecessors, count: int) -> list[int]:
    indegree = [len(predecessors[index]) for index in range(count)]
    ready = [index for index in range(count) if indegree[index] == 0]
    order: list[int] = []
    while ready:
        ready.sort()
        current = ready.pop(0)
        order.append(current)
        for child in sorted(successors[current]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if len(order) != count:
        seen = set(order)
        order.extend(index for index in range(count) if index not in seen)
    return order


@register_scheduler('HEFT')
class SchedulerHEFTPolicy(SchedulerPolicy):
    def __init__(
            self,
            isContainerMode: bool,
            *args,
            **kwargs):
        """
        :param isContainerMode: Whether this component is running in container
        :param args:
        :param kwargs:
        """
        super().__init__('HEFT', isContainerMode, *args, **kwargs)

    def _schedule(self, *args, **kwargs) -> Decision:
        """
        :param args:
        :param kwargs:
        :return: A decision object
        """
        user: User = kwargs['user']
        allActors: list[Actor] = kwargs['allActors']
        systemPerformance = kwargs.get('systemPerformance')
        application = user.application
        taskNameList = list(application.taskNameList)

        startTime = time()
        tierMask = getattr(application, 'tierMask', None) or {}
        stageTaskNames = list(
            getattr(application, 'stageTaskNames', None) or [])
        count = len(taskNameList)
        if count == 0:
            return Decision(
                user=user,
                indexSequence=[],
                indexToHostID={},
                schedulingTime=(time() - startTime) * 1000)

        # Residency mask first: every task's candidate set is fixed before the
        # cost model looks at actor speed or links, so HEFT cannot place a task
        # outside its permitted tiers.
        candidates = [
            placementIndices(allActors, taskName, tierMask, stageTaskNames)
            for taskName in taskNameList
        ]

        profile = _loadProfile()
        tierSpeeds, commMs = _profileSettings(profile)
        label = getattr(application, 'label', '') or ''
        profileWorkloads = _profileWorkloads(profile, taskNameList, label)

        workloads: list[float] = []
        for taskName in taskNameList:
            bare = _bareName(taskName, label)
            workload = profileWorkloads.get(taskName)
            if workload is None:
                workload = _measuredTaskWorkload(
                    taskName, bare, systemPerformance)
            if workload is None or workload <= 0.0:
                workload = DEFAULT_TASK_COMPUTE_MS
            workloads.append(max(1e-6, float(workload)))

        speeds = [_actorSpeed(actor, tierSpeeds) for actor in allActors]
        meanWorkload = sum(workloads) / count

        commCache: dict = {}

        def comm(source: int, destination: int) -> float:
            return _commCost(
                source, destination, allActors, systemPerformance, commMs,
                commCache)

        # Standard HEFT upward rank: mean computation over the candidate
        # actors plus the largest child path through mean communication.
        successors, predecessors = _extractEdges(application, taskNameList)
        meanComp = [
            sum(workloads[u] / speeds[h] for h in candidates[u]) /
            len(candidates[u])
            for u in range(count)
        ]

        def meanComm(source: int, destination: int) -> float:
            total = 0.0
            pairs = 0
            for sourceHost in candidates[source]:
                for destinationHost in candidates[destination]:
                    total += comm(sourceHost, destinationHost)
                    pairs += 1
            return total / pairs if pairs else 0.0

        rank = [0.0] * count
        for task in reversed(_topologicalOrder(successors, predecessors,
                                               count)):
            childRank = 0.0
            for child in successors[task]:
                candidateRank = meanComm(task, child) + rank[child]
                if candidateRank > childRank:
                    childRank = candidateRank
            rank[task] = meanComp[task] + childRank

        priority = sorted(
            range(count), key=lambda task: (-rank[task], task))

        # Existing actor load raises that host's initial availability, so
        # equally fast hosts spread consecutive requests instead of both
        # choosing index 0.
        available = [
            (_activeTaskCount(actor) + _cpuUtilization(actor)) *
            (meanWorkload / speeds[index])
            for index, actor in enumerate(allActors)
        ]

        hostOf = [-1] * count
        finishTime = [0.0] * count
        for task in priority:
            bestHost = None
            bestFinish = None
            bestStart = 0.0
            for host in candidates[task]:
                start = available[host]
                for parent in predecessors[task]:
                    parentHost = hostOf[parent]
                    if parentHost < 0:
                        continue
                    arrival = finishTime[parent] + comm(parentHost, host)
                    if arrival > start:
                        start = arrival
                finish = start + workloads[task] / speeds[host]
                if (bestHost is None or finish < bestFinish or
                        (finish == bestFinish and host < bestHost)):
                    bestHost = host
                    bestFinish = finish
                    bestStart = start
            hostOf[task] = bestHost
            finishTime[task] = bestFinish
            available[bestHost] = bestFinish

        indexSequence = [str(hostOf[task]) for task in range(count)]
        indexToHostID = {}
        for task in range(count):
            actorIndex = hostOf[task]
            indexToHostID[str(actorIndex)] = allActors[actorIndex].hostID
        schedulingTime = (time() - startTime) * 1000

        return Decision(
            user=user,
            indexSequence=indexSequence,
            indexToHostID=indexToHostID,
            schedulingTime=schedulingTime
        )

    @staticmethod
    def estimateCost(decision: Decision, **kwargs) -> float:
        # We use estimator in NSGA as an Example
        from ..estimator.estimator import Estimator
        user = kwargs['user']
        master = kwargs['master']
        systemPerformance = kwargs['systemPerformance']
        allActors = kwargs['allActors']
        isContainerMode = kwargs['isContainerMode']
        estimator = Estimator(
            user=user,
            master=master,
            systemPerformance=systemPerformance,
            allActors=allActors,
            isContainerMode=isContainerMode)
        indexSequence = [int(i) for i in decision.indexSequence]
        estimatedCost = estimator.estimateCost(indexSequence)
        return estimatedCost

    def getBestMaster(self, *args, **kwargs) -> Component | None:
        """

        :param args:
        :param kwargs:
        :return: A Master used to ask user to request when this Master is busy
        """
        user: User = kwargs['user']
        knownMasters: list[Component] = kwargs['knownMasters']
        mastersNum = len(knownMasters)
        if mastersNum == 0:
            return None
        return knownMasters[randint(0, mastersNum - 1)]

    def prepareScaler(self, *args, **kwargs) -> Scaler:
        scaler = ScalerRandomPolicy(*args, **kwargs)
        return scaler

"""Force each task of a request onto a named actor, from a mapping file.

``FixedHost`` pins a whole request to one actor, which answers what one host
costs for one request. The tier grid asks a different question: what does *this
vector of tiers*, one per task, cost? A request whose four stages sit on edge,
cloud, fog and edge is a different cold path from one that sits on fog four
times, and only a per-task knob can put it there.

The mapping is a JSON object from task name to actor ``hostID`` (the address the
actor registered with), read again for every decision rather than cached, so one
long-lived master can run a whole sweep: the driver rewrites the file between
requests. The policy fails closed in every direction, because a fallback would
report a forced cell that was not forced:

* the file is missing or is not a JSON object;
* the request has a task the mapping does not name;
* the named host is not registered;
* the request's residency mask does not admit the named host for that task.

The last check is the same ``placementIndices`` call the mask arm and
``FixedHost`` use, so a grid cell and a mask run cannot disagree about what the
mask allows.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import time

from utils.master.scheduler.tierMask import placementIndices

from sec_conec_policy.base import Decision, SchedulerPolicy
from sec_conec_policy.registry import register_scheduler

#: Environment variable naming the JSON file with the task to host mapping.
FORCED_PLACEMENT_ENV = "FORCED_PLACEMENT_FILE"

#: Where the driver writes the mapping when the environment does not say.
DEFAULT_FORCED_PLACEMENT_FILE = "/tmp/fb6-forced-placement.json"


class ForcedPlacementUnavailable(RuntimeError):
    """The mapping cannot be honoured for the request the scheduler was given."""


def forced_host(mapping: dict[str, str], taskName: str, label: str) -> str | None:
    """The host for a task, allowing for the request's label.

    The master copies an application with the client's label before scheduling,
    and that copy renames every task with it ("NaiveFormula0-N/A"), so the names
    this policy is handed carry a suffix the mapping, written against the
    application's own task names, does not. A policy that looked up only the
    bare name would refuse every task; the suffix is a master-side artifact, so
    it is stripped here rather than pushed into the driver's file.
    """
    hostID = mapping.get(taskName)
    if hostID is not None:
        return hostID
    if label:
        suffix = "-{}".format(label)
        if taskName.endswith(suffix):
            return mapping.get(taskName[: -len(suffix)])
    return None


@register_scheduler("ForcedPlacement")
class ForcedPlacementScheduler(SchedulerPolicy):
    """Every task goes where the mapping file says, after the residency mask."""

    def __init__(
            self,
            isContainerMode: bool = False,
            *args,
            forcedPlacementFile: str | None = None,
            **kwargs) -> None:
        super().__init__("ForcedPlacement", isContainerMode, *args, **kwargs)
        path = forcedPlacementFile
        if path is None:
            path = os.environ.get(FORCED_PLACEMENT_ENV, "")
        path = str(path).strip() or DEFAULT_FORCED_PLACEMENT_FILE
        self.forcedPlacementFile = path

    def mapping(self) -> dict[str, str]:
        """The task to host mapping the last decision will be built from."""
        path = Path(self.forcedPlacementFile)
        try:
            payload = json.loads(path.read_text())
        except FileNotFoundError:
            raise ForcedPlacementUnavailable(
                "no forced placement at {}: the sweep driver writes it before "
                "each request".format(path)) from None
        except (OSError, json.JSONDecodeError) as error:
            raise ForcedPlacementUnavailable(
                "cannot read forced placement {}: {}".format(path, error)
            ) from None
        if not isinstance(payload, dict) or not payload:
            raise ForcedPlacementUnavailable(
                "forced placement {} must be a non-empty JSON object from task "
                "name to actor hostID".format(path))
        mapping = {}
        for taskName, hostID in payload.items():
            if not isinstance(hostID, str) or not hostID.strip():
                raise ForcedPlacementUnavailable(
                    "forced placement for task {!r} is not an actor hostID: "
                    "{!r}".format(taskName, hostID))
            mapping[str(taskName)] = hostID.strip()
        return mapping

    def _schedule(self, *args, **kwargs) -> Decision:
        user = kwargs["user"]
        allActors = kwargs["allActors"]
        taskNameList = list(user.application.taskNameList)
        mapping = self.mapping()

        hostIndex = {
            str(getattr(actor, "hostID", "")): index
            for index, actor in enumerate(allActors)
        }
        registered = sorted(hostIndex)
        mask = getattr(user.application, "tierMask", None) or {}
        stageTaskNames = list(
            getattr(user.application, "stageTaskNames", None) or [])

        startTime = time()
        indexSequence = []
        indexToHostID: dict[str, str] = {}
        label = str(getattr(user.application, "label", "") or "")
        for taskName in taskNameList:
            hostID = forced_host(mapping, taskName, label)
            if hostID is None:
                raise ForcedPlacementUnavailable(
                    "the mapping at {} does not name task {!r} (label {!r}); "
                    "it names {}".format(self.forcedPlacementFile, taskName,
                                         label, sorted(mapping)))
            index = hostIndex.get(hostID)
            if index is None:
                raise ForcedPlacementUnavailable(
                    "forced host {!r} for task {!r} is not registered; the "
                    "registered hosts are {}".format(hostID, taskName,
                                                     registered))
            candidates = placementIndices(
                allActors, taskName, mask, stageTaskNames)
            if index not in candidates:
                raise ForcedPlacementUnavailable(
                    "forced host {!r} is not admissible for task {!r}: the "
                    "residency mask admits actor indices {}".format(
                        hostID, taskName, candidates))
            indexSequence.append(str(index))
            indexToHostID[str(index)] = hostID
        schedulingTime = (time() - startTime) * 1000

        return Decision(
            user=user,
            indexSequence=indexSequence,
            indexToHostID=indexToHostID,
            schedulingTime=schedulingTime)

    def getBestMaster(self, *args, **kwargs):
        return None

    def prepareScaler(self, *args, **kwargs):
        return None

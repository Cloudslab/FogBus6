"""Your first FogBus6 scheduler — complete, ~25 lines.

Copy this file to ``containers/master/sources/sec_conec_policy/policies/
my_first_scheduler.py`` (name the file after the policy), then set
``MASTER_SCHEDULER_NAME=my_first_scheduler``.

The registry auto-discovers it; no other framework code changes.
"""

from __future__ import annotations

import sys
from pathlib import Path

_MASTER_SRC = Path(__file__).resolve().parents[1] / "containers" / "master" / "sources"
if _MASTER_SRC.is_dir() and str(_MASTER_SRC) not in sys.path:
    sys.path.insert(0, str(_MASTER_SRC))

from sec_conec_policy.base import Decision, SchedulerPolicy  # noqa: E402
from sec_conec_policy.registry import register_scheduler  # noqa: E402


@register_scheduler("my_first_scheduler")
class MyFirstScheduler(SchedulerPolicy):
    def _schedule(self, *args, **kwargs) -> Decision:
        user = kwargs["user"]
        allActors = kwargs["allActors"]
        tasks = user.application.taskNameList

        indexToHostID = {
            str(i): allActors[i % len(allActors)].hostID
            for i in range(len(tasks))
        }
        return Decision(
            user=user,
            indexSequence=[str(i) for i in range(len(tasks))],
            indexToHostID=indexToHostID,
            schedulingTime=0.0,
        )

    def getBestMaster(self, *args, **kwargs):
        return None

    def prepareScaler(self, *args, **kwargs):
        return None


if __name__ == "__main__":
    from types import SimpleNamespace

    demo_user = SimpleNamespace(
        userID="demo-user-1",
        application=SimpleNamespace(taskNameList=["ingest", "infer", "emit"]),
    )
    demo_actors = [
        SimpleNamespace(hostID="edge-0"),
        SimpleNamespace(hostID="fog-0"),
    ]
    scheduler = MyFirstScheduler.__new__(MyFirstScheduler)
    decision = scheduler._schedule(user=demo_user, allActors=demo_actors)
    print("Scheduled tasks -> hosts:", decision.indexToHostID)

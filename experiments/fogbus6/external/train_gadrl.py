"""Train and save the GA-DRL arm for the testbed campaign.

The smoke driver can train in-sample, which is enough to prove the code paths.
The manuscript comparison must not do that: the learned arm has to be trained on
one set of workloads and evaluated on another, with the training budget stated.
This driver is the reproducible training step.

    python experiments/fogbus6/external/train_gadrl.py \
        --workloads W1,W2,W3 --episodes 400 --seed 7 \
        --out experiments/fogbus6/external/checkpoints/gadrl-400.pt

The checkpoint carries the network, the config, the episode count and the
training history, so an evaluation row can say exactly which policy it ran.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RUNTIME = REPO / "fogbus6" if (REPO / "fogbus6" / "fogbus6_core").is_dir() else REPO
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(RUNTIME))

from external.base import spec_for_workload, task_classes_for  # noqa: E402
from external.gadrl import GADRLConfig, GADRLPolicy  # noqa: E402
from fogbus6_core.continuum import (  # noqa: E402
    ContinuumProfile,
    build_state,
    get_workload,
    make_snapshot,
)
from fogbus6_core.intelligence.symbolic_advisor import (  # noqa: E402
    SymbolicAutoTunerPlugin,
)


def _parse_csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", default="W1,W2,W3")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=24)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", default=None, help="optional JSON history")
    args = parser.parse_args(argv)

    keys = _parse_csv(args.workloads)
    if not keys:
        raise SystemExit("no workloads selected")
    if args.episodes < 1:
        raise SystemExit("episodes must be positive")

    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    base_spec = SymbolicAutoTunerPlugin().default_spec()
    training = []
    for key in keys:
        workload = get_workload(key)
        training.append(
            (
                workload.graph,
                snapshot,
                spec_for_workload(base_spec, workload),
                task_classes_for(workload),
            )
        )
    policy = GADRLPolicy(
        GADRLConfig(
            hidden=args.hidden,
            heads=args.heads,
            layers=args.layers,
            seed=args.seed,
        )
    )
    history = policy.train(training, episodes=args.episodes, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    policy.save(str(out))
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(
                {
                    "workloads": list(keys),
                    "episodes": args.episodes,
                    "seed": args.seed,
                    "config": {
                        "hidden": args.hidden,
                        "heads": args.heads,
                        "layers": args.layers,
                    },
                    "history": history,
                },
                indent=2,
            )
        )
    first = history[0]["makespan_ms"] if history else None
    last = history[-1]["makespan_ms"] if history else None
    print(f"wrote {out}")
    print(f"episodes {len(history)}  first ms {first}  last ms {last}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

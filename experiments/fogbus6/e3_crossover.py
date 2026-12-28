"""E3: where does placement become identifiable?

Micro-scale single-host benchmarks cannot resolve whether placement matters because their
deployment gave placement almost no mechanism: a 4-task, 8-microsecond chain on
three loopback actors of one host, where the measured cross-host penalty was
negative and per-task execution spread was 0.10 +/- 0.4 microseconds. Its
placement range was bracketed between 0.0025 ms and 0.32 ms and never resolved.

The hypothesis this experiment tests is that the resolving variable is **task
size**, not the network and not the scheduler. Two model forms fit the same
placement data and disagree by two orders of magnitude -- multiplicative rates
applied to execution time, and additive host effects on per-task overhead -- and
they are separated by varying how much work a task does, which is the one axis
placement alone cannot move.

Design (pre-declared in README.md):

* shapes: serial, independent, diamond, layered;
* tasks: 4 and 6 (3^4 = 81 and 3^6 = 729 placements, both enumerable, so no
  sampled range enters this experiment);
* compute: 0.008, 0.1, 1, 10, 100 ms per task -- spanning from five orders below
  the 0.885 ms dispatch cost to two above it;
* two candidate families: the full feasible set (a distributed controller) and
  the fused set (the online gate), because D1's answer legitimately differs;
* one fixed design (sigma_ep = 0.7354 ms, n_s = 4, two policies) so the detection
  floor is comparable across points.

Reported per point: Delta as an interval over the two forms, MDD, separability,
kappa, rho. The crossover is the smallest compute at which the interval's *lower*
bound clears the floor, which is the conservative reading.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import ResultSet  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    make_snapshot,
)
from fogbus6_core.intelligence.symbolic_advisor import (
    SymbolicAutoTunerPlugin,  # noqa: E402
)
from fogbus6_core.pramana import build_workload, certify  # noqa: E402

SHAPES = ("serial", "independent", "diamond", "layered")
TASKS = (4, 6)
#: From five orders of magnitude below the 0.885 ms dispatch cost to two above.
COMPUTE_MS = (0.008, 0.1, 1.0, 10.0, 100.0)
FAMILIES = ("all", "fused")
SIGMA_EP_MS = 0.7354
N_SAMPLES = 4


def main() -> int:
    spec = SymbolicAutoTunerPlugin().default_spec()

    result = ResultSet(
        experiment="e3_crossover",
        design={
            "shapes": list(SHAPES),
            "tasks": list(TASKS),
            "compute_ms": list(COMPUTE_MS),
            "families": list(FAMILIES),
            "actors_per_tier": 1,
            "heterogeneity": 6.0,
            "transfer_bytes": 0.0,
            "sigma_ep_ms": SIGMA_EP_MS,
            "n_samples": N_SAMPLES,
            "profile": "emulated",
            "note": (
                "3^4 = 81 and 3^6 = 729 placements, both enumerated exactly; no "
                "sampled range enters this experiment"
            ),
        },
    )

    for shape in SHAPES:
        for tasks in TASKS:
            for compute in COMPUTE_MS:
                try:
                    point = build_workload(
                        shape=shape,
                        tasks=tasks,
                        actors_per_tier=1,
                        heterogeneity=6.0,
                        transfer_bytes=0.0,
                        compute_ms=compute,
                    )
                    # Certify against the workload's OWN continuum. Using a single
                    # shared six-actor profile here would evaluate a three-actor
                    # graph over six hosts and silently raise the placement space
                    # by 6^T.
                    point_snapshot = make_snapshot(point.state)
                except Exception as error:
                    result.fail(
                        {"shape": shape, "tasks": tasks, "compute_ms": compute}, error
                    )
                    continue

                for family in FAMILIES:
                    cell = {
                        "shape": shape,
                        "tasks": tasks,
                        "compute_ms": compute,
                        "family": family,
                    }
                    try:
                        report = certify(
                            point.graph,
                            point_snapshot,
                            spec,
                            sigma_ep_ms=SIGMA_EP_MS,
                            n_samples=N_SAMPLES,
                            candidate_family=family,
                            require_separable=False,
                        )
                    except Exception as error:
                        result.fail(cell, error)
                        continue
                    result.add(
                        {
                            **cell,
                            "placements": report.samples,
                            "delta_lower_ms": report.delta_lower_ms,
                            "delta_upper_ms": report.delta_upper_ms,
                            "delta_basis": report.delta_basis,
                            "mdd_ms": report.mdd_ms,
                            "separable": report.separable,
                            "kappa": report.kappa,
                            "rho": report.rho,
                            "delta_forms": report.detail["delta"].get("forms"),
                        }
                    )

    # The crossover: smallest compute at which the lower bound clears the floor.
    crossovers = []
    for shape in SHAPES:
        for tasks in TASKS:
            for family in FAMILIES:
                cells = [
                    row
                    for row in result.rows
                    if row["shape"] == shape
                    and row["tasks"] == tasks
                    and row["family"] == family
                ]
                cells.sort(key=lambda row: row["compute_ms"])
                first = next((row for row in cells if row["separable"]), None)
                crossovers.append(
                    {
                        "shape": shape,
                        "tasks": tasks,
                        "family": family,
                        "crossover_compute_ms": first["compute_ms"] if first else None,
                        "crossover_mdd_ms": first["mdd_ms"] if first else None,
                        "evaluated": len(cells),
                    }
                )
    result.header["crossovers"] = crossovers

    path = result.write()
    print(f"wrote {path}")
    print(f"rows {len(result.rows)}  failures {len(result.failures)}")
    print()
    print(f"{'shape':12s} {'T':>2s} {'family':6s} {'compute':>9s} {'Delta lower':>12s} "
          f"{'Delta upper':>12s} {'MDD':>8s} {'separable':>9s}")
    for row in result.rows:
        print(
            f"{row['shape']:12s} {row['tasks']:2d} {row['family']:6s} "
            f"{row['compute_ms']:9.3f} {row['delta_lower_ms']:12.4f} "
            f"{row['delta_upper_ms']:12.4f} {row['mdd_ms']:8.3f} "
            f"{str(row['separable']):>9s}"
        )
    print()
    print("crossovers (smallest compute whose lower bound clears the floor):")
    for row in crossovers:
        value = row["crossover_compute_ms"]
        print(
            f"  {row['shape']:12s} T={row['tasks']} {row['family']:6s} -> "
            f"{'never in range' if value is None else f'{value:g} ms/task'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

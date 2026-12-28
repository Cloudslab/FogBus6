"""Two worked certificates, so a reader can see what the interface returns.

The paper argues about a certificate in the abstract: a range, an interval, a
detection floor, a dominance ratio, an alignment, a yield. None of that means
much without one concrete report on each side of the verdict, which is what this
driver produces. It is an *example*, not an experiment --- there is no hypothesis
and no decision rule --- but it is still written to a results file so the numbers
in the paper remain traceable to code.

The two instances are chosen to bracket the answer: the micro workload, which the
certificate refuses, and the video pipeline, which it accepts. The pair is what
makes the report legible.
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
sys.path.insert(0, os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2])))

from common import ResultSet  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    ContinuumProfile,
    build_state,
    get_workload,
    make_snapshot,
)
from fogbus6_core.intelligence.symbolic_advisor import (  # noqa: E402
    SymbolicAutoTunerPlugin,
)
from fogbus6_core.pramana import certify  # noqa: E402

SIGMA_EP_MS = 0.7354
N_SAMPLES = 4
PLACEMENT_SAMPLE_LIMIT = 1500


def main() -> int:
    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    physical = SymbolicAutoTunerPlugin().default_spec()
    shaped = replace(
        physical,
        spec_id="shipped-reward",
        weights_shaping={"imbalance": 0.25, "overload": 0.5},
    )
    micro = get_workload("W1")
    video = get_workload("W2")

    cases = (
        # The same workload under the two candidate families: the pair is the
        # paper's argument that D1's answer depends on the action set.
        ("W1_micro", micro.graph, physical, "physical", "fused"),
        ("W1_micro", micro.graph, physical, "physical", "all"),
        ("W1_micro", micro.graph, shaped, "shipped", "all"),
        ("W2_video", video.graph, physical, "physical", "all"),
        ("W2_video", video.graph, shaped, "shipped", "all"),
    )

    result = ResultSet(
        experiment="certificate_examples",
        design={
            "purpose": "worked examples, not an experiment",
            "sigma_ep_ms": SIGMA_EP_MS,
            "n_samples": N_SAMPLES,
            "placement_sample_limit": PLACEMENT_SAMPLE_LIMIT,
            "profile": "emulated",
        },
    )
    for workload, graph, spec, spec_label, family in cases:
        cell = {"workload": workload, "spec": spec_label, "family": family}
        try:
            report = certify(
                graph, snapshot, spec,
                sigma_ep_ms=SIGMA_EP_MS,
                n_samples=N_SAMPLES,
                placement_sample_limit=PLACEMENT_SAMPLE_LIMIT,
                candidate_family=family,
                shield_yield_rule="normalised",
                require_separable=True,
            )
        except Exception as error:
            result.fail(cell, error)
            continue
        result.add(
            {
                **cell,
                "passed": report.passed,
                "imbalance_scale": report.detail["objective"]["imbalance_scale"],
                "kappa": report.kappa,
                "rho": report.rho,
                "shield_yield": report.shield_yield,
                "delta_lower_ms": report.delta_lower_ms,
                "delta_upper_ms": report.delta_upper_ms,
                "delta_basis": report.delta_basis,
                "mdd_ms": report.mdd_ms,
                "mdd_statistic": report.mdd_statistic,
                "separable": report.separable,
                "placements": report.samples,
                "failures": list(report.failures),
            }
        )

    path = result.write()
    print(f"wrote {path}")
    print(f"rows {len(result.rows)}  failures {len(result.failures)}")
    print()
    print(f"{'workload':10s} {'spec':9s} {'family':6s} {'kappa':>9s} {'rho':>6s} "
          f"{'yield':>6s} {'delta ms':>18s} {'mdd':>7s} {'passed':>7s}")
    for row in result.rows:
        print(
            f"{row['workload']:10s} {row['spec']:9s} {row['family']:6s} "
            f"{row['kappa']:9.4g} {row['rho']:6.3f} {row['shield_yield']:6.3f} "
            f"[{row['delta_lower_ms']:7.3f}, {row['delta_upper_ms']:7.3f}] "
            f"{row['mdd_ms']:7.3f} {str(row['passed']):>7s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Data-driven application catalogue: several real applications, one definition.

S08 was written by hand, and that is right for a flagship application whose
per-stage code has to be read and trusted. The next applications do not need that
treatment: they are the same few primitives --- a capture, a convolution, a matrix
product, a hash, a parse, a filter, a reduction --- arranged differently, with
different sizes, dependencies and tier masks. Writing nine task classes per
application would produce a thousand lines of near-duplicate code and a bug in
every copy.

So an application is a table row: its stages (name, kind, declared compute,
payload it hands on), its classes, and its tier mask. :func:`build_spec` turns a
row into a :class:`WorkloadSpec` for the twin; :mod:`fogbus6_core.executor.catalogue`
turns the same row into runnable tasks; and the container-side table in
``containers/taskExecutor/.../catalogueApps.py`` is checked against this one by a
test, so the twin and the fleet cannot drift apart silently.

The declared compute is the design parameter. The runnable code sizes its work
from that number using a rate measured on this machine (see
``fogbus6_core.executor.catalogue.WORK_RATES``), which is what keeps a stage
declared at 12 ms from being implemented as 0.2 ms of work.
"""

from __future__ import annotations

from .workloads import (
    Edge,
    Task,
    TaskGraph,
    WorkloadSpec,
)

__all__ = ["CATALOGUE", "build_spec", "register_catalogue"]

ALL_TIERS = ("edge", "fog", "cloud")
PREMISE = ("edge", "fog")

#: stage = (task name, kind, declared compute ms, payload handed to the next stage)
#: ``edges`` overrides the chain with an explicit list of (src, dst, bytes).
CATALOGUE: dict[str, dict] = {
    "S33": {
        "name": "ParallelWide8",
        "shape": "fan_out",
        "description": (
            "routing probe: eight independent 700 ms branches, large enough that "
            "spreading them over the two fastest actors beats fusing them on one. "
            "It exists because every chain-shaped workload in the suite favours the "
            "fused arm, so a router can only be shown to beat both constant "
            "policies on a population that contains a case where fusing loses."
        ),
        "stages": [
            ("branch_a", "matmul", 700.0, 65_536),
            ("branch_b", "matmul", 700.0, 65_536),
            ("branch_c", "matmul", 700.0, 65_536),
            ("branch_d", "matmul", 700.0, 65_536),
            ("branch_e", "matmul", 700.0, 65_536),
            ("branch_f", "matmul", 700.0, 65_536),
            ("branch_g", "matmul", 700.0, 65_536),
            ("branch_h", "matmul", 700.0, 65_536),
        ],
        "edges": [],
        "classes": {f"branch_{suffix}": "public" for suffix in "abcdefgh"},
        "tiers": {"public": ALL_TIERS},
        "compute_range": (700.0, 700.0),
        # No edges, so no payload crosses the network: the branches are
        # independent and the twin charges only their compute.
        "payload_range": (0.0, 0.0),
    },
    "S09": {
        "name": "CameraCapturePipeline6",
        "shape": "serial",
        "description": (
            "camera image-signal pipeline: capture, demosaic, denoise, tone map, "
            "encode, store (Halide's 'Camera pipeline' benchmark, abstracted to "
            "six stages from its 32 functions)"
        ),
        "stages": [
            ("capture", "capture", 0.93, 12_000_000),
            ("demosaic", "conv", 12.023, 12_000_000),
            ("denoise", "conv", 17.289, 12_000_000),
            ("tone_map", "filter", 3.906, 6_000_000),
            ("encode", "hash", 3.736, 2_000_000),
            ("store", "copy", 0.229, 1_024),
        ],
        "classes": {
            "capture": "raw_frame",
            "demosaic": "raw_frame",
            "denoise": "raw_frame",
            "tone_map": "processed",
            "encode": "processed",
            "store": "processed",
        },
        "tiers": {"raw_frame": PREMISE, "processed": ALL_TIERS},
        "compute_range": (0.229, 17.289),
        "payload_range": (1_024, 12_000_000),
    },
    "S15": {
        "name": "CloudGameLoop6",
        "shape": "serial",
        "description": (
            "cloud gaming: the frame is rendered remotely, encoded, packetised and "
            "streamed back (Outatime, MobiSys 2015), so the round trip is the "
            "latency budget rather than the compute"
        ),
        "stages": [
            ("input", "capture", 0.356, 65_536),
            ("render", "matmul", 39.722, 8_000_000),
            ("encode", "conv", 20.594, 2_000_000),
            ("packetise", "json", 1.635, 1_500_000),
            ("stream", "copy", 0.212, 1_500_000),
            ("ack", "hash", 0.238, 64),
        ],
        "classes": {
            "input": "session",
            "render": "session",
            "encode": "session",
            "packetise": "frame",
            "stream": "frame",
            "ack": "frame",
        },
        "tiers": {"session": PREMISE, "frame": ALL_TIERS},
        "compute_range": (0.212, 39.722),
        "payload_range": (64, 8_000_000),
    },
    "S46": {
        "name": "UAVSurveyFlight6",
        "shape": "serial",
        "description": (
            "UAV survey: tiles are captured and geotagged in flight and stitched "
            "into an orthomosaic on the gateway (FarmBeats, NSDI 2017, section 7.3), "
            "so the long stage tolerates the cloud and the capture does not"
        ),
        "stages": [
            ("capture_tile", "capture", 0.542, 6_000_000),
            ("geotag", "json", 2.43, 6_000_000),
            ("stitch", "conv", 86.772, 6_000_000),
            ("orthomosaic", "filter", 29.258, 4_000_000),
            ("index", "json", 3.925, 262_144),
            ("publish", "hash", 0.417, 512),
        ],
        "classes": {
            "capture_tile": "raw_imagery",
            "geotag": "raw_imagery",
            "stitch": "processed",
            "orthomosaic": "processed",
            "index": "product",
            "publish": "product",
        },
        "tiers": {"raw_imagery": PREMISE, "processed": ALL_TIERS, "product": ALL_TIERS},
        "compute_range": (0.417, 86.772),
        "payload_range": (512, 6_000_000),
    },
    "S47": {
        "name": "SurtracTraffic5",
        "shape": "serial",
        "description": (
            "adaptive signal control: sense the approach, predict arrivals, schedule "
            "the intersection, emit a signal plan (SURTRAC, ICAPS 2013), whose "
            "published rolling horizon is about one second per cycle"
        ),
        "stages": [
            ("sense", "filter", 29.053, 32_768),
            ("predict", "matmul", 36.765, 8_192),
            ("schedule", "matmul", 37.332, 4_096),
            ("plan", "json", 9.771, 1_024),
            ("dispatch", "hash", 0.734, 256),
        ],
        "classes": {
            "sense": "roadside",
            "predict": "roadside",
            "schedule": "roadside",
            "plan": "control",
            "dispatch": "control",
        },
        "tiers": {"roadside": PREMISE, "control": ALL_TIERS},
        "compute_range": (0.734, 37.332),
        "payload_range": (256, 32_768),
    },
    "S10": {
        "name": "SplitInference5",
        "shape": "serial",
        "description": (
            "split inference: one activation crosses the network, so the split "
            "point is the only placement decision that matters"
        ),
        "stages": [
            ("ingest", "capture", 0.431, 802_816),
            ("encode", "conv", 20.064, 802_816),
            ("cross", "copy", 0.227, 802_816),
            ("infer", "matmul", 50.758, 4_096),
            ("decode", "reduce", 2.049, 1_024),
        ],
        "classes": {
            "ingest": "raw_sensor",
            "encode": "raw_sensor",
            "cross": "derived",
            "infer": "derived",
            "decode": "derived",
        },
        "tiers": {"raw_sensor": PREMISE, "derived": ALL_TIERS},
        "compute_range": (0.227, 50.758),
        "payload_range": (1_024, 802_816),
    },
    "S19": {
        "name": "BlobAudit5",
        "shape": "serial",
        "description": (
            "blob audit: a 5 MB object digested, parsed, filtered and sealed, "
            "where the bytes decide the placement rather than the compute"
        ),
        "stages": [
            ("ingest", "capture", 0.239, 5_242_880),
            ("digest", "hash", 1.686, 5_242_880),
            ("parse", "json", 11.636, 2_097_152),
            ("filter", "filter", 1.995, 209_715),
            ("seal", "hash", 0.183, 1_024),
        ],
        "classes": {
            "ingest": "public",
            "digest": "public",
            "parse": "public",
            "filter": "public",
            "seal": "public",
        },
        "tiers": {"public": ALL_TIERS},
        "compute_range": (0.157, 11.636),
        "payload_range": (1_024, 5_242_880),
    },
    "S36": {
        "name": "FedAvgRound8",
        "shape": "fork_join",
        "description": (
            "federated averaging: six client rounds fan into one aggregate; the "
            "updates are private, the published model is not"
        ),
        "stages": [
            ("client_a", "matmul", 32.947, 4_194_304),
            ("client_b", "matmul", 33.019, 4_194_304),
            ("client_c", "matmul", 33.005, 4_194_304),
            ("client_d", "matmul", 33.845, 4_194_304),
            ("client_e", "matmul", 33.246, 4_194_304),
            ("client_f", "matmul", 33.018, 4_194_304),
            ("aggregate", "reduce", 10.219, 4_096),
            ("publish", "hash", 0.426, 512),
        ],
        "edges": [
            *(("client_" + suffix, "aggregate", 4_194_304)
              for suffix in "abcdef"),
            ("aggregate", "publish", 4_096),
        ],
        "classes": {
            **{f"client_{s}": "client_update" for s in "abcdef"},
            "aggregate": "model",
            "publish": "model",
        },
        "tiers": {"client_update": PREMISE, "model": ALL_TIERS},
        "compute_range": (0.426, 33.845),
        "payload_range": (512, 4_194_304),
    },
    "S41": {
        "name": "WearableECG6",
        "shape": "serial",
        "description": (
            "wearable ECG: a 0.5 ms capture feeding a 12 ms classifier, with "
            "cardiac data confined to the premise"
        ),
        "stages": [
            ("read", "capture", 0.227, 40_960),
            ("filter", "filter", 2.0, 40_960),
            ("features", "reduce", 2.736, 8_192),
            ("classify", "matmul", 24.007, 1_024),
            ("summarize", "json", 0.823, 512),
            ("alert", "hash", 0.267, 64),
        ],
        "classes": {
            "read": "phi",
            "filter": "phi",
            "features": "phi",
            "classify": "phi",
            "summarize": "phi",
            "alert": "alert",
        },
        "tiers": {"phi": PREMISE, "alert": ALL_TIERS},
        "compute_range": (0.227, 24.007),
        "payload_range": (64, 40_960),
    },
}


def build_spec(application_id: str) -> WorkloadSpec:
    """Turn one catalogue row into a :class:`WorkloadSpec` the twin can evaluate."""
    if application_id not in CATALOGUE:
        raise KeyError(f"unknown application {application_id!r}; known: {sorted(CATALOGUE)}")
    row = CATALOGUE[application_id]
    stages = row["stages"]
    graph = TaskGraph(
        tasks=tuple(Task(name, compute) for name, _, compute, _ in stages),
        edges=(
            tuple(Edge(src, dst, float(size)) for src, dst, size in row["edges"])
            if "edges" in row
            else tuple(
                Edge(stages[index][0], stages[index + 1][0], float(stages[index][3]))
                for index in range(len(stages) - 1)
            )
        ),
    )
    return WorkloadSpec(
        name=row["name"],
        graph=graph,
        task_classes=dict(row["classes"]),
        tier_constraints=dict(row["tiers"]),
        expected_compute_range_ms=tuple(row["compute_range"]),
        expected_payload_range_bytes=tuple(row["payload_range"]),
        shape=row["shape"],
        description=row["description"],
    )


#: Built once at import, like the anchors.
SPECS: dict[str, WorkloadSpec] = {
    application_id: build_spec(application_id) for application_id in CATALOGUE
}


def register_catalogue() -> None:
    """Add every catalogue application to :data:`workloads.WORKLOADS`, idempotent."""
    from .workloads import WORKLOADS

    for application_id, spec in SPECS.items():
        WORKLOADS.setdefault(application_id, spec)

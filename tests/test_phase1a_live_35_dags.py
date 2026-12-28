"""Phase 1A verification suite: 35 live continuum DAGs, bounded <= 24 MiB buffers,
multi-branch fan-in / multi-entry / multi-sink runtime execution, and sharded
multi-port SOCKS5 tunneling with intra-site bypass.
"""

from __future__ import annotations

import ast
import io
import json
import socket
import struct
import threading
import time
import tracemalloc
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fogbus6_core.continuum import (
    ALIBABA_LIVE_JSON_PATH,
    ALIBABA_LIVE_WORKLOAD_IDS,
    ALIBABA_LIVE_WORKLOADS,
    ALL_LIVE_35_WORKLOAD_IDS,
    CATALOGUE,
    LIVE_APP_BY_WORKLOAD_ID,
    LIVE_CATALOG_WORKLOAD_IDS,
    get_live_workload,
    get_workload,
)
from fogbus6_core.executor.catalogue import (
    _BASE as CORE_BUFFER_CACHE,
)
from fogbus6_core.executor.catalogue import (
    KIND_CAPS,
    WORK_RATES,
    catalogue_registry,
    work_plan,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_24_MIB_BYTES = 24 * 1024 * 1024

S08_NAME_MAP = {
    "capture": "SurveillanceCapture",
    "downscale": "SurveillanceDownscale",
    "motion_gate": "SurveillanceMotionGate",
    "detect": "SurveillanceDetect",
    "scene_stats": "SurveillanceSceneStats",
    "nms": "SurveillanceNms",
    "track": "SurveillanceTrack",
    "classify": "SurveillanceClassify",
    "alert": "SurveillanceAlert",
}
W1_NAME_MAP = {
    "telemetry_capture": "NaiveFormula0",
    "telemetry_parse": "NaiveFormula1",
    "telemetry_validate": "NaiveFormula2",
    "telemetry_forward": "NaiveFormula3",
}


def _qualify_task_name(wid: str, task_name: str) -> str:
    if wid == "W1":
        return W1_NAME_MAP[task_name]
    if wid == "S08":
        return S08_NAME_MAP[task_name]
    if wid in ("S50", "S51") or wid in ALIBABA_LIVE_WORKLOAD_IDS:
        return task_name
    return f"{wid}_{task_name}"


# ===========================================================================
# 1. Alibaba v2018 20-DAG stratification, provenance & 35-DAG exports
# ===========================================================================


def test_all_35_live_workload_exports_and_lookup():
    assert len(LIVE_CATALOG_WORKLOAD_IDS) == 15
    assert len(ALIBABA_LIVE_WORKLOAD_IDS) == 20
    assert len(ALL_LIVE_35_WORKLOAD_IDS) == 35
    assert ALL_LIVE_35_WORKLOAD_IDS == (
        LIVE_CATALOG_WORKLOAD_IDS + ALIBABA_LIVE_WORKLOAD_IDS
    )
    assert set(LIVE_APP_BY_WORKLOAD_ID) == set(ALL_LIVE_35_WORKLOAD_IDS)
    assert len(set(LIVE_APP_BY_WORKLOAD_ID.values())) == 35

    for wid in ALL_LIVE_35_WORKLOAD_IDS:
        app_name = LIVE_APP_BY_WORKLOAD_ID[wid]
        spec = get_live_workload(wid)
        assert get_live_workload(wid.lower()) is spec
        assert get_live_workload(app_name) is spec
        assert get_live_workload(f"Fused{app_name}") is spec
        assert get_workload(wid) is spec


def test_alibaba_20_stratification_bounds_and_residency():
    raw_doc = json.loads(ALIBABA_LIVE_JSON_PATH.read_text(encoding="utf-8"))
    assert raw_doc["workload_count"] == 20
    rows = raw_doc["workloads"]
    assert len(rows) == 20

    bucket_counts = {"B1_2_3": 0, "B2_4_5": 0, "B3_6_8": 0, "B4_9_plus": 0}
    topo_classes_seen = set()

    for idx, row in enumerate(rows, start=1):
        wid = f"A{idx:02d}"
        assert row["id"] == wid
        assert row["name"] == f"AlibabaLive{idx:02d}"
        assert row["source_job_name"].startswith("j_")
        spec = ALIBABA_LIVE_WORKLOADS[wid]
        assert spec.name == f"AlibabaLive{idx:02d}"

        n = spec.task_count
        m = len(spec.graph.edges)
        assert 5 <= n <= 18, f"{wid}: |V|={n} outside [5, 18]"
        assert m >= 4, f"{wid}: |E|={m} < 4"
        assert n == row["num_tasks"]
        assert m == row["num_edges"]

        # Verify weak connectivity and acyclicity + exact longest vertex depth.
        topo = spec.graph.topological_order()
        assert len(topo) == n
        undir = {t: set() for t in topo}
        level = {t: 1 for t in topo}
        for edge in spec.graph.edges:
            undir[edge.src].add(edge.dst)
            undir[edge.dst].add(edge.src)
        q = deque([topo[0]])
        vis = {topo[0]}
        while q:
            cur = q.popleft()
            for nb in undir[cur]:
                if nb not in vis:
                    vis.add(nb)
                    q.append(nb)
        assert len(vis) == n, f"{wid} is disconnected"

        for u in topo:
            for v in spec.graph.children(u):
                level[v] = max(level[v], level[u] + 1)
        depth = max(level.values())
        off_cp = n - depth
        assert depth == row["depth"]
        assert off_cp == row["off_cp_stages"]
        assert off_cp >= 2

        if 1 <= idx <= 5:
            assert off_cp in (2, 3)
            bucket_counts["B1_2_3"] += 1
        elif 6 <= idx <= 10:
            assert off_cp in (4, 5)
            bucket_counts["B2_4_5"] += 1
        elif 11 <= idx <= 15:
            assert 6 <= off_cp <= 8
            bucket_counts["B3_6_8"] += 1
        else:
            assert off_cp >= 9
            bucket_counts["B4_9_plus"] += 1

        topo_classes_seen.add(row["topology_class"])

        # Scaling bounds: compute_ms in [6.0, 180.0], sum <= 1600.0, bytes_uv in [1024, 262144].
        assert spec.total_compute_ms <= 1600.0
        for t_name, cms in spec.graph.compute_ms.items():
            assert t_name.startswith(f"{wid}_t")
            assert 6.0 <= cms <= 180.0
        for edge in spec.graph.edges:
            assert 1024.0 <= edge.bytes_uv <= 262144.0

        # Odd IDs have Edge/Fog residency on entry tasks; Even IDs allow all tiers.
        roots = {t for t in topo if not spec.graph.parents(t)}
        if idx % 2 == 1:
            for t in topo:
                if t in roots:
                    assert spec.allowed_tiers(t) == ("edge", "fog")
                else:
                    assert spec.allowed_tiers(t) == ("edge", "fog", "cloud")
        else:
            for t in topo:
                assert spec.allowed_tiers(t) == ("edge", "fog", "cloud")

    assert bucket_counts == {
        "B1_2_3": 5,
        "B2_4_5": 5,
        "B3_6_8": 5,
        "B4_9_plus": 5,
    }
    assert {
        "fork_join",
        "fan_out",
        "layered_multi_sink",
        "layered_diamond",
        "fan_in",
    } <= topo_classes_seen


# ===========================================================================
# 2. Zero-drift audit across fogbus6_core, Master MemoryDatabase, TaskExecutor,
#    FUSED_CHAINS, FUSED_WAVES, Actor RSS table, and User initActuator
# ===========================================================================


def test_zero_drift_across_all_35_workloads_and_containers(
    fake_env, utils_importer
):
    # 1. Inspect Master MemoryDatabase
    utils_importer("master")
    from utils.master.application.database.memoryDB import MemoryDatabase

    db = MemoryDatabase()
    master_apps = db.readApplications()
    master_tasks = db.readTasks()

    master_snapshot = {}
    for wid in ALL_LIVE_35_WORKLOAD_IDS:
        app_name = LIVE_APP_BY_WORKLOAD_ID[wid]
        fused_name = f"Fused{app_name}"
        assert app_name in master_apps, f"Master missing {app_name}"
        assert fused_name in master_apps, f"Master missing {fused_name}"
        dist_app = master_apps[app_name]
        fused_app = master_apps[fused_name]
        assert list(fused_app.tasksWithDependency) == [fused_name]
        assert set(fused_app.stageTaskNames) == set(dist_app.tasksWithDependency)
        assert len(fused_app.stageTaskNames) == len(dist_app.tasksWithDependency)
        for t_name in dist_app.tasksWithDependency:
            assert t_name in master_tasks
        assert fused_name in master_tasks
        master_snapshot[wid] = {
            "app_name": app_name,
            "tasks": set(dist_app.tasksWithDependency),
            "entries": {t.name for t in dist_app.entryTasks},
            "edges": {
                (src, child.name, dist_app.edgePayloads.get(src, {}).get(child.name, 0))
                for src, twd in dist_app.tasksWithDependency.items()
                for child in twd.children
            },
            "parents": {
                dst: {p.name for p in twd.parents}
                for dst, twd in dist_app.tasksWithDependency.items()
            },
            "fused_stages": list(fused_app.stageTaskNames),
        }

    # 2. Check against fogbus6_core WorkloadSpecs (0 task-name / edge-byte / compute-ms drift)
    cat_tasks_path = (
        REPO_ROOT
        / "containers/taskExecutor/sources/utils/taskExecutor/tasks/catalogueTasks.py"
    )
    parsed = ast.parse(cat_tasks_path.read_text(encoding="utf-8"))
    ast_tables = {}
    for node in parsed.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"TASK_TABLE", "TASK_SPEC_TABLE", "APP_TABLE", "APP_EDGES_TABLE"}:
                ast_tables[node.targets[0].id] = ast.literal_eval(node.value)

    for wid in ALL_LIVE_35_WORKLOAD_IDS:
        spec = get_live_workload(wid)
        snap = master_snapshot[wid]
        expected_tasks = {_qualify_task_name(wid, t) for t in spec.tasks}
        assert snap["tasks"] == expected_tasks, f"{wid}: Master tasks mismatch"
        expected_entries = {
            _qualify_task_name(wid, t)
            for t in spec.tasks
            if not spec.graph.parents(t)
        }
        assert snap["entries"] == expected_entries, f"{wid}: Master entries mismatch"
        expected_edges = {
            (
                _qualify_task_name(wid, e.src),
                _qualify_task_name(wid, e.dst),
                int(round(e.bytes_uv)),
            )
            for e in spec.graph.edges
        }
        assert snap["edges"] == expected_edges, f"{wid}: Master edges/bytes mismatch"

        if wid not in ("W1", "S08", "S50", "S51"):
            app_name = LIVE_APP_BY_WORKLOAD_ID[wid]
            assert app_name in ast_tables["APP_TABLE"]
            assert set(ast_tables["APP_EDGES_TABLE"][app_name]) == expected_edges
            for t in spec.graph.tasks:
                qname = _qualify_task_name(wid, t.name)
                kind, decl_ms, out_b = ast_tables["TASK_SPEC_TABLE"][qname]
                assert decl_ms == pytest.approx(float(t.compute_ms), abs=0.0)
                out_edges = [int(round(e.bytes_uv)) for e in spec.graph.edges if e.src == t.name]
                expected_ob = max(out_edges) if out_edges else 0
                assert out_b == expected_ob
                assert ast_tables["TASK_TABLE"][qname] == (
                    kind,
                    *work_plan(kind, float(t.compute_ms)),
                )

    # 3. Inspect TaskExecutor initTask, FUSED_CHAINS, FUSED_WAVES, ESTIMATED_FUSED_RSS_MB
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks import fusedApplications
    from utils.taskExecutor.tools.initTask import initTask

    expected_multi_branch_apps = {
        "SurveillanceCascade9",
        "VideoOcrPipeline6",
        "MedicalStreamAnalytics8",
        "ParallelWide8",
        "FedAvgRound8",
        *{f"AlibabaLive{idx:02d}" for idx in range(1, 21)},
    }
    assert expected_multi_branch_apps <= set(fusedApplications.FUSED_WAVES)

    for wid in ALL_LIVE_35_WORKLOAD_IDS:
        app_name = LIVE_APP_BY_WORKLOAD_ID[wid]
        fused_name = f"Fused{app_name}"
        snap = master_snapshot[wid]
        for t_name in snap["tasks"]:
            t_inst = initTask(t_name)
            assert t_inst is not None, f"initTask failed for {t_name}"
            assert t_inst.taskName == t_name
        f_inst = initTask(fused_name)
        assert f_inst is not None, f"initTask failed for {fused_name}"
        assert f_inst.taskName == fused_name

        if wid != "W1":
            assert app_name in fusedApplications.FUSED_CHAINS
            assert app_name in fusedApplications.ESTIMATED_FUSED_RSS_MB
            if app_name not in ("SurveillanceCascade9", "DeFogTrafficONNX5"):
                assert fusedApplications.ESTIMATED_FUSED_RSS_MB[app_name] <= 192.0
            chain_names = [m().taskName for m in fusedApplications.FUSED_CHAINS[app_name]]
            assert set(chain_names) == snap["tasks"]
            pos = {n: i for i, n in enumerate(chain_names)}
            for dst, parents in snap["parents"].items():
                for p in parents:
                    assert pos[p] < pos[dst], f"{app_name}: {dst} before parent {p}"

    # Verify wave_workers=2 matches wave_workers=1 on multi-branch apps
    for sample_app in (
        "VideoOcrPipeline6",
        "MedicalStreamAnalytics8",
        "FedAvgRound8",
        "AlibabaLive01",
        "AlibabaLive13",
    ):
        seq_f = fusedApplications.FusedApplication(sample_app, wave_workers=1)
        par_f = fusedApplications.FusedApplication(sample_app, wave_workers=2)
        try:
            r1 = seq_f.exec({"seed": 5})
            r2 = par_f.exec({"seed": 5})
        finally:
            par_f.close()
        assert r1["fused_stage_count"] == r2["fused_stage_count"]
        meta = {"fused_stages_ms", "fused_stage_count", "fused_wave_workers"}
        assert {k: v for k, v in r1.items() if k not in meta} == {
            k: v for k, v in r2.items() if k not in meta
        }

    executor_rss_table = dict(fusedApplications.ESTIMATED_FUSED_RSS_MB)

    # 4. Actor ESTIMATED_FUSED_RSS_MB parity
    utils_importer("actor")
    from utils.actor.messageHandler.handler import (
        ESTIMATED_FUSED_RSS_MB as actor_rss_table,
    )

    assert actor_rss_table == executor_rss_table

    # 5. User initActuator resolves all 35 distributed and 35 Fused* applications
    utils_importer("user")
    from utils.user.tools.initActuator import initActuator

    for wid in ALL_LIVE_35_WORKLOAD_IDS:
        app_name = LIVE_APP_BY_WORKLOAD_ID[wid]
        assert initActuator(app_name, MagicMock()) is not None, app_name
        assert initActuator(f"Fused{app_name}", MagicMock()) is not None, f"Fused{app_name}"


# ===========================================================================
# 3. Generalized (kind, size, repeats) <= 24 MiB peak buffer allocation & linear scaling
# ===========================================================================


def test_peak_buffer_allocation_under_24_mib_across_all_35_workloads():
    from fogbus6_core.executor.catalogue import CatalogueTask

    # 1. Verify W3_deidentify_phi (hash, 80 ms -> 148 MB raw) repeats at <= 24 MiB
    size_phi, rep_phi = work_plan("hash", 80.0)
    assert rep_phi >= 7
    assert size_phi <= KIND_CAPS["hash"] <= MAX_24_MIB_BYTES
    assert size_phi * rep_phi == pytest.approx(80.0 * WORK_RATES["hash"], rel=1e-4)

    # 2. Check every stage of all 31 catalogue-backed workloads stays <= KIND_CAPS
    #    and delivers 100% of declared work within 1% rounding tolerance; collect
    #    the worst-case (largest size) stage for each of the 8 work kinds.
    max_task_by_kind: dict[str, CatalogueTask] = {}
    for wid in ("W2", "W3", *CATALOGUE.keys(), *ALIBABA_LIVE_WORKLOAD_IDS):
        spec = get_live_workload(wid)
        reg = catalogue_registry(wid)
        for t_name, task in reg.items():
            assert task.size <= KIND_CAPS[task.kind]
            units = task.size**3 if task.kind == "matmul" else task.size
            decl_ms = spec.graph.compute_ms[t_name]
            impl_ms = (units * task.repeats) / WORK_RATES[task.kind]
            assert impl_ms == pytest.approx(decl_ms, rel=0.01)
            prev = max_task_by_kind.get(task.kind)
            if prev is None or task.size > prev.size:
                max_task_by_kind[task.kind] = task

    assert set(max_task_by_kind) == set(WORK_RATES)

    # 3. Measure actual tracemalloc peak heap allocation on the worst-case stage
    #    of each of the 8 work kinds (with repeats=2 to prove repeats do not
    #    accumulate buffers across iterations!).
    for kind, worst_task in max_task_by_kind.items():
        probe = CatalogueTask(
            worst_task.name, kind, worst_task.size, repeats=min(2, max(1, worst_task.repeats))
        )
        CORE_BUFFER_CACHE.clear()
        tracemalloc.start(1)
        out = probe.execute({"seed": 3})
        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert isinstance(out, dict) and out
        assert peak <= MAX_24_MIB_BYTES, (
            f"{probe.name} ({kind}, size={probe.size}, repeats={probe.repeats}) "
            f"allocated {peak / (1024 * 1024):.2f} MiB > 24.00 MiB"
        )

    # 4. Verify _BASE cache eviction stays <= 24 MiB across 20 distinct seeds
    CORE_BUFFER_CACHE.clear()
    cap_task = CatalogueTask("W2_video_ingest", "capture", KIND_CAPS["capture"], repeats=1)
    for seed in range(20):
        cap_task.execute({"seed": seed})
        cached_bytes = sum(int(arr.nbytes) for arr in CORE_BUFFER_CACHE.values())
        assert cached_bytes <= MAX_24_MIB_BYTES


def test_work_plan_repeats_scale_cpu_time_linearly():
    from fogbus6_core.executor.catalogue import CatalogueTask

    single = CatalogueTask("h1", "hash", 4_000_000, repeats=1)
    quad = CatalogueTask("h4", "hash", 4_000_000, repeats=4)
    single.execute({"seed": 1})
    quad.execute({"seed": 1})

    t0 = time.process_time()
    for _ in range(5):
        single.execute({"seed": 1})
    t_single = (time.process_time() - t0) / 5.0

    t0 = time.process_time()
    for _ in range(5):
        quad.execute({"seed": 1})
    t_quad = (time.process_time() - t0) / 5.0

    ratio = t_quad / max(t_single, 1e-9)
    assert 2.4 <= ratio <= 6.0, f"expected ~4x CPU scaling, observed {ratio:.2f}x"


# ===========================================================================
# 4. Master TASK_TIER_MASK qualified / unqualified / alias / Fused* intersection
# ===========================================================================


def test_tier_mask_qualified_unqualified_and_fused_intersection(
    fake_env, utils_importer
):
    utils_importer("master")
    from utils.master.application.database.memoryDB import MemoryDatabase
    from utils.master.scheduler.tierMask import placementIndices

    actors = [
        SimpleNamespace(hostID="edge0", tier="edge"),
        SimpleNamespace(hostID="fog0", tier="fog"),
        SimpleNamespace(hostID="cloud0", tier="cloud"),
    ]
    apps = MemoryDatabase().readApplications()

    # 1. Unqualified "t1" matches "A01_t1" and "A01_t1-9", NEVER "A01_t10" or "A11_t10"
    mask_t1 = {"t1": ("edge", "fog")}
    assert placementIndices(actors, "A01_t1-9", mask_t1) == [0, 1]
    assert placementIndices(actors, "A11_t10-9", mask_t1) == [0, 1, 2]

    # 2. Qualified and unqualified and numeric alias resolution
    mask_mixed = {
        "W3_ingest_vitals": ("edge",),
        "deidentify_phi": ("edge", "fog"),
        "S36_client_0": ("edge", "fog"),
        "client_5": ("edge", "fog"),
        "A03_t1": ("edge", "fog"),
    }
    assert placementIndices(actors, "W3_ingest_vitals-1", mask_mixed) == [0]
    assert placementIndices(actors, "W3_deidentify_phi-1", mask_mixed) == [0, 1]
    assert placementIndices(actors, "W3_stream_aggregate-1", mask_mixed) == [0, 1, 2]
    assert placementIndices(actors, "S36_client_a-1", mask_mixed) == [0, 1]
    assert placementIndices(actors, "S36_client_f-1", mask_mixed) == [0, 1]
    assert placementIndices(actors, "S36_publish-1", mask_mixed) == [0, 1, 2]
    assert placementIndices(actors, "A03_t1-1", mask_mixed) == [0, 1]

    # 3. Canonical WorkloadSpec class mask ("entry_sensor", "phi_raw") + Fused* intersection
    class_mask = {
        "phi_raw": ("edge", "fog"),
        "phi_derived": ("edge", "fog"),
        "entry_sensor": ("edge", "fog"),
    }
    fused_w3 = apps["FusedMedicalStreamAnalytics8"]
    assert placementIndices(
        actors,
        "FusedMedicalStreamAnalytics8",
        class_mask,
        fused_w3.stageTaskNames,
    ) == [0, 1]

    fused_a01 = apps["FusedAlibabaLive01"]
    assert placementIndices(
        actors,
        "FusedAlibabaLive01",
        class_mask,
        fused_a01.stageTaskNames,
    ) == [0, 1]

    fused_a02 = apps["FusedAlibabaLive02"]
    assert placementIndices(
        actors,
        "FusedAlibabaLive02",
        class_mask,
        fused_a02.stageTaskNames,
    ) == [0, 1, 2]


# ===========================================================================
# 5. Sharded Multi-Port FB6_SOCKS5_PROXY round-robin, failover & FB6_SOCKS5_BYPASS
# ===========================================================================


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF")
        buf.extend(chunk)
    return bytes(buf)


def _start_echo_server():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(32)
    srv.settimeout(0.05)
    stop = threading.Event()
    port = srv.getsockname()[1]

    def handle(conn: socket.socket):
        try:
            while not stop.is_set():
                data = conn.recv(4096)
                if not data:
                    break
                conn.sendall(data)
        except OSError:
            pass
        finally:
            conn.close()

    def serve():
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=handle, args=(conn,), daemon=True).start()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    return srv, port, stop, t


def _start_mini_socks5_shard():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(32)
    srv.settimeout(0.05)
    stop = threading.Event()
    port = srv.getsockname()[1]
    hits = []
    lock = threading.Lock()

    def pipe(a: socket.socket, b: socket.socket):
        try:
            while True:
                data = a.recv(4096)
                if not data:
                    break
                b.sendall(data)
        except OSError:
            pass
        finally:
            try:
                b.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def handle(client: socket.socket):
        upstream = None
        try:
            ver, nm = _recv_exact(client, 2)
            assert ver == 5
            _recv_exact(client, nm)
            client.sendall(b"\x05\x00")
            ver, cmd, _rsv, atyp = _recv_exact(client, 4)
            assert ver == 5 and cmd == 1
            if atyp == 1:
                host = socket.inet_ntoa(_recv_exact(client, 4))
            elif atyp == 3:
                ln = _recv_exact(client, 1)[0]
                host = _recv_exact(client, ln).decode("utf-8")
            else:
                raise AssertionError(atyp)
            dport = struct.unpack("!H", _recv_exact(client, 2))[0]
            with lock:
                hits.append((host, dport))
            upstream = socket.create_connection(("127.0.0.1", dport), timeout=5.0)
            upstream.settimeout(None)
            client.sendall(
                b"\x05\x00\x00\x01"
                + socket.inet_aton("127.0.0.1")
                + struct.pack("!H", dport)
            )
            t1 = threading.Thread(target=pipe, args=(client, upstream), daemon=True)
            t2 = threading.Thread(target=pipe, args=(upstream, client), daemon=True)
            t1.start()
            t2.start()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
        except (EOFError, OSError):
            pass
        finally:
            client.close()
            if upstream is not None:
                upstream.close()

    def serve():
        while not stop.is_set():
            try:
                c, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=handle, args=(c,), daemon=True).start()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    return srv, port, hits, stop, t


def test_sharded_socks5_round_robin_failover_and_bypass(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("taskExecutor")
    from utils.connection.messageSender import (
        _reset_socks5_shard_counter,
        _should_bypass_socks5,
        create_socket,
    )

    echo_srv, target_port, echo_stop, echo_t = _start_echo_server()
    shards = [_start_mini_socks5_shard() for _ in range(4)]
    try:
        shard_ports = [s[1] for s in shards]
        proxy_csv = ",".join(f"127.0.0.1:{p}" for p in shard_ports)
        monkeypatch.setenv("FB6_SOCKS5_PROXY", proxy_csv)
        monkeypatch.delenv("FB6_SOCKS5_BYPASS", raising=False)
        _reset_socks5_shard_counter()

        # 8 concurrent/sequential streams distribute 2-2-2-2 across all 4 shards
        for idx in range(8):
            s = create_socket(
                tls_enabled=False, dest_addr=("198.51.100.77", target_port)
            )
            try:
                assert (
                    s.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1
                )
                msg = f"stream-{idx}".encode()
                s.sendall(msg)
                assert _recv_exact(s, len(msg)) == msg
            finally:
                s.close()

        assert [len(s[2]) for s in shards] == [2, 2, 2, 2]

        # Direct (host, port, timeout=...) calling convention also works & shards
        s_direct_sig = create_socket("198.51.100.77", target_port, timeout=5.0)
        try:
            s_direct_sig.sendall(b"ok")
            assert _recv_exact(s_direct_sig, 2) == b"ok"
        finally:
            s_direct_sig.close()

        # Failover: allocate a closed port as shard 0 and shard 2; connections
        # automatically fail over to healthy shard 1 and shard 3!
        dead_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        dead_sock.bind(("127.0.0.1", 0))
        dead_port = dead_sock.getsockname()[1]
        dead_sock.close()

        mixed_csv = (
            f"127.0.0.1:{dead_port},127.0.0.1:{shard_ports[1]},"
            f"127.0.0.1:{dead_port},127.0.0.1:{shard_ports[3]}"
        )
        monkeypatch.setenv("FB6_SOCKS5_PROXY", mixed_csv)
        _reset_socks5_shard_counter()
        before_1, before_3 = len(shards[1][2]), len(shards[3][2])
        for _idx in range(4):
            s = create_socket(
                tls_enabled=False, dest_addr=("198.51.100.88", target_port)
            )
            try:
                s.sendall(b"failover")
                assert _recv_exact(s, 8) == b"failover"
            finally:
                s.close()
        assert len(shards[1][2]) + len(shards[3][2]) == before_1 + before_3 + 4

        # FB6_SOCKS5_BYPASS: default 127.0.0.1,localhost + CIDR + host substring
        assert _should_bypass_socks5("127.0.0.1") is True
        assert _should_bypass_socks5("localhost") is True
        monkeypatch.setenv(
            "FB6_SOCKS5_BYPASS",
            "127.0.0.1,localhost,10.240.0.0/16,172.16.10.5,.cluster.hpc,cloud-bm-",
        )
        assert _should_bypass_socks5("10.240.12.34") is True
        assert _should_bypass_socks5("172.16.10.5") is True
        assert _should_bypass_socks5("172.16.10.50") is False
        assert _should_bypass_socks5("node04.cluster.hpc") is True
        assert _should_bypass_socks5("cloud-bm-02") is True
        assert _should_bypass_socks5("203.0.113.9") is False
    finally:
        for srv, _p, _hits, st, th in shards:
            st.set()
            srv.close()
            th.join(timeout=2.0)
        echo_stop.set()
        echo_srv.close()
        echo_t.join(timeout=2.0)


# ===========================================================================
# 6. End-to-End Multi-Branch Fork-Join & Multi-Sink Execution (One-Shot &
#    --persistentSession) Over Real Message Framing & Loopback Harness
# ===========================================================================


def _run_live_dag_e2e_harness(
    app_name: str,
    utils_importer,
    monkeypatch,
    *,
    persistent_requests: list[str] | None = None,
    fast_stub: bool = True,
):
    """Drive real Master DataHandler + real TaskExecutorMessageHandlers + real
    UserMessageHandler over pickled TCP-equivalent wire frames for ``app_name``.
    """
    # 0. Inspect DAG task names from Master MemoryDatabase first, then build
    # TaskExecutor tasks while taskExecutor's `utils` is active in sys.modules!
    utils_importer("master")
    from utils.master.application.database.memoryDB import (
        MemoryDatabase as _ProbeDB,
    )

    probe_app = _ProbeDB().readApplications()[app_name]
    bare_task_names = list(probe_app.tasksWithDependency.keys())

    # 1. Build real TaskExecutor handlers & tasks from taskExecutor package
    utils_importer("taskExecutor")
    from utils.connection.message.received import (
        MessageReceived as TEMessageReceived,
    )
    from utils.connection.messageSender import receive_message, send_message
    from utils.taskExecutor.messageHandler.handler import (
        TaskExecutorMessageHandler,
    )
    from utils.taskExecutor.registration.manager import (
        RegistrationManager as TERegManager,
    )
    from utils.taskExecutor.tools.initTask import initTask
    from utils.types import (
        Component as TEComponent,
    )
    from utils.types import (
        ComponentRole as TERole,
    )
    from utils.types import (
        MessageSubSubType as TESubSub,
    )
    from utils.types import (
        MessageSubType as TESub,
    )
    from utils.types import (
        MessageType as TEType,
    )

    pre_initialized_tasks = {}
    for bname in bare_task_names:
        t_obj = initTask(bname)
        assert t_obj is not None, bname
        pre_initialized_tasks[bname] = t_obj

    # Verify wire serialization through real send_message/receive_message over socketpair!
    def _wire_roundtrip(payload_dict: dict) -> tuple[dict, int]:
        left, right = socket.socketpair()
        try:
            t = threading.Thread(
                target=send_message, args=(left, payload_dict), daemon=True
            )
            t.start()
            decoded, pkt_len, _rest = receive_message(b"", right)
            t.join(timeout=5.0)
            return decoded, pkt_len
        finally:
            left.close()
            right.close()

    te_classes = (
        TaskExecutorMessageHandler,
        TERegManager,
        pre_initialized_tasks,
        TEComponent,
        TERole,
        TESubSub,
        TESub,
        TEType,
        TEMessageReceived,
    )

    # 2. Build real UserMessageHandler & CatalogueApplication from user package
    utils_importer("user")
    import utils.user.messageHandler.handler as user_handler_mod
    from utils.connection.message.received import (
        MessageReceived as UserMessageReceived,
    )
    from utils.types import (
        Component as UserComponent,
    )
    from utils.types import (
        ComponentRole as UserRole,
    )
    from utils.types import (
        MessageSubSubType as UserSubSub,
    )
    from utils.types import (
        MessageSubType as UserSub,
    )
    from utils.types import (
        MessageType as UserType,
    )
    from utils.user.messageHandler.handler import UserMessageHandler
    from utils.user.registration.manager import (
        RegistrationManager as UserRegManager,
    )
    from utils.user.tools.initActuator import initActuator

    user_classes = (
        user_handler_mod,
        UserMessageHandler,
        UserRegManager,
        initActuator,
        UserComponent,
        UserRole,
        UserSubSub,
        UserSub,
        UserType,
        UserMessageReceived,
    )

    # 3. Build real Master MemoryDatabase + DataHandler from master package
    utils_importer("master")
    from utils.connection.message.received import (
        MessageReceived as MasterMessageReceived,
    )
    from utils.master.application.database.memoryDB import MemoryDatabase
    from utils.master.messageHandler.dataHandler import DataHandler
    from utils.master.registry.registered.manager import RegisteredManager
    from utils.master.registry.roles.taskExecutor import (
        TaskExecutor as MasterTERecord,
    )
    from utils.master.registry.roles.user import User as MasterUserRecord
    from utils.master.registry.types.taskLabeled import TaskLabeled
    from utils.types import (
        Component as MasterComponent,
    )
    from utils.types import (
        ComponentRole as MasterRole,
    )
    from utils.types import (
        MessageSubSubType as MasterSubSub,
    )
    from utils.types import (
        MessageSubType as MasterSub,
    )
    from utils.types import (
        MessageType as MasterType,
    )

    db = MemoryDatabase()
    application = db.readApplications()[app_name].copy(withLabel="e2e")
    master_addr = ("127.0.0.1", 5001)
    user_addr = ("127.0.0.1", 50105)

    reg_mgr = RegisteredManager()
    master_user = MasterUserRecord(
        application=application,
        addr=user_addr,
        hostID="127.0.0.1",
        componentID="1",
        name="User-1",
        nameLogPrinting="User-1",
        nameConsistent="User_127.0.0.1",
    )
    master_user.keepSessionOpen = bool(persistent_requests)
    reg_mgr.users[master_user] = master_user

    # Instantiate one real TaskExecutorMessageHandler per task in the DAG
    (
        TEHandlerCls,
        TERegCls,
        pre_tasks_map,
        TECompCls,
        TERoleCls,
        TESubSubCls,
        TESubCls,
        TETypeCls,
        TEMsgRecvCls,
    ) = te_classes

    executors = {}
    te_addr_to_id = {}
    exec_call_counts = {}
    wire_bytes_observed = []

    for idx, labeled_name in enumerate(application.taskNameList):
        bare_name = labeled_name[: -len("-e2e")]
        token = master_user.taskNameToToken[labeled_name]
        te_id = str(10 + idx)
        te_addr = ("127.0.0.1", 50201 + idx)
        te_addr_to_id[te_addr] = te_id

        twd = application.tasksWithDependency[bare_name]
        child_tokens = [
            master_user.taskNameToToken[f"{c.name}-e2e"] for c in twd.children
        ]
        expected_parents = max(1, len(twd.parents))
        src_edges = application.edgePayloads.get(bare_name, {})
        child_edge_bytes = {
            master_user.taskNameToToken[f"{dst}-e2e"]: int(eb)
            for dst, eb in src_edges.items()
        }

        real_task = pre_tasks_map[bare_name]
        if fast_stub and hasattr(real_task, "size"):
            # Keep exact task class & repeat loop while shrinking matrix/buffer size
            # on huge 8x700ms S33 matmuls so pytest finishes in milliseconds!
            if real_task.kind == "matmul" and real_task.repeats > 2:
                real_task.size = 32
                real_task.repeats = 2
        orig_exec = real_task.exec
        exec_call_counts[bare_name] = 0

        def _counted_exec(inp, _orig=orig_exec, _b=bare_name):
            assert "_fb6_wire_bytes" not in (inp if isinstance(inp, dict) else {})
            exec_call_counts[_b] += 1
            out = _orig(inp)
            if isinstance(out, dict):
                out[f"ran_{_b}"] = exec_call_counts[_b]
            return out

        real_task.exec = _counted_exec

        te_bc = SimpleNamespace(
            addr=te_addr,
            componentID=te_id,
            hostID="host-edge0",
            name=f"TE-{bare_name}",
            nameLogPrinting=f"TE-{bare_name}",
            domainName="fogbus2",
            master=TECompCls(role=TERoleCls.MASTER, addr=master_addr),
            isRegistered=threading.Event(),
            debugLogger=MagicMock(),
            outbox=[],
        )
        te_bc.setName = lambda **kw: None
        te_bc.sendMessage = lambda _bc=te_bc, **kw: _bc.outbox.append(kw)

        te_reg = TERegCls(
            userID="1",
            actorID="1",
            taskName=bare_name,
            taskToken=token,
            childrenTaskTokens=child_tokens,
            basicComponent=te_bc,
            totalCPUCores=4,
            cpuFreq=2400.0,
        )
        te_handler = TEHandlerCls(
            containerManager=SimpleNamespace(tryRenamingContainerName=MagicMock()),
            basicComponent=te_bc,
            task=real_task,
            registrationManager=te_reg,
        )
        executors[te_id] = {
            "bare": bare_name,
            "labeled": labeled_name,
            "token": token,
            "addr": te_addr,
            "bc": te_bc,
            "reg": te_reg,
            "handler": te_handler,
            "expected_parents": expected_parents,
            "child_edge_bytes": child_edge_bytes,
        }

        master_te = MasterTERecord(
            actorID="1",
            userID="1",
            task=TaskLabeled.fromDict(
                {"name": bare_name, "token": token, "label": "e2e"}
            ),
            addr=te_addr,
            componentID=te_id,
            name=f"TE-{bare_name}",
            nameLogPrinting=f"TE-{bare_name}",
            nameConsistent=f"TE_{bare_name}",
            hostID="host-edge0",
            waitTimeout=0,
        )
        reg_mgr.taskExecutors[master_te] = master_te
        master_user.taskNameToExecutor[labeled_name] = master_te

    # Complete REGISTERED + child address resolution for every executor
    token_to_addr = {info["token"]: info["addr"] for info in executors.values()}
    for te_id, info in executors.items():
        info["reg"].childrenAddresses = {
            ctok: token_to_addr[ctok]
            for ctok in info["reg"].childrenTaskTokens
        }
        reg_msg = TEMsgRecvCls(
            messageType=TETypeCls.REGISTRATION,
            messageSubType=TESubCls.REGISTERED,
            messageSubSubType=TESubSubCls.NONE,
            data={
                "taskExecutorID": te_id,
                "actorHostID": "host-edge0",
                "name": f"TE-{info['bare']}",
                "nameConsistent": f"TE_{info['bare']}",
                "nameLogPrinting": f"TE-{info['bare']}",
                "expectedParents": info["expected_parents"],
                "childEdgeBytes": info["child_edge_bytes"],
            },
            source=TECompCls(role=TERoleCls.MASTER, addr=master_addr),
        )
        info["handler"].handleRegistered(reg_msg)
        info["bc"].outbox.clear()

    # Wire Master DataHandler
    master_bc = SimpleNamespace(
        addr=master_addr,
        componentID="0",
        debugLogger=MagicMock(),
        handleMessage=None,
        outbox=[],
    )
    master_bc.sendMessage = lambda **kw: master_bc.outbox.append(kw)
    finish_calls = []
    fake_registry = SimpleNamespace(
        registeredManager=reg_mgr,
        scheduler=None,
        finishRequest=lambda u: finish_calls.append(u.componentID),
    )
    master_data_handler = DataHandler(
        basicComponent=master_bc, registry=fake_registry
    )

    # Wire UserMessageHandler
    (
        user_handler_mod_ref,
        UserHandlerCls,
        UserRegCls,
        user_init_actuator,
        UserCompCls,
        UserRoleCls,
        UserSubSubCls,
        UserSubCls,
        UserTypeCls,
        UserMsgRecvCls,
    ) = user_classes

    user_logs = []
    user_bc = SimpleNamespace(
        addr=user_addr,
        componentID="1",
        nameLogPrinting="User-1",
        domainName="fogbus2",
        master=UserCompCls(role=UserRoleCls.MASTER, addr=master_addr),
        debugLogger=SimpleNamespace(
            info=lambda fmt, *args: user_logs.append(fmt % args if args else str(fmt)),
            warning=MagicMock(),
            error=MagicMock(),
            debug=MagicMock(),
        ),
        handleMessage=None,
        outbox=[],
    )
    user_bc.sendMessage = lambda **kw: user_bc.outbox.append(kw)
    actuator = user_init_actuator(app_name, user_bc)
    assert actuator is not None
    user_reg = UserRegCls(
        basicComponent=user_bc,
        appName=app_name,
        persistent_session=bool(persistent_requests),
    )

    def _pump_network() -> None:
        progressed = True
        while progressed:
            progressed = False
            # 1. User -> Master
            while user_bc.outbox:
                progressed = True
                kw = user_bc.outbox.pop(0)
                if kw.get("messageToSend") is not None:
                    continue
                if (
                    kw["messageType"].value == MasterType.DATA.value
                    and kw["messageSubType"].value == MasterSub.SENSORY_DATA.value
                ):
                    wire_data, _ = _wire_roundtrip(kw["data"])
                    m_msg = MasterMessageReceived(
                        messageType=MasterType.DATA,
                        messageSubType=MasterSub.SENSORY_DATA,
                        messageSubSubType=MasterSubSub.NONE,
                        data=wire_data,
                        source=MasterComponent(
                            role=MasterRole.USER,
                            addr=user_addr,
                            componentID="1",
                        ),
                    )
                    master_data_handler.handleSensoryData(m_msg)

            # 2. Master -> TaskExecutors or User
            while master_bc.outbox:
                progressed = True
                kw = master_bc.outbox.pop(0)
                if kw.get("messageToSend") is not None:
                    continue
                dest_addr = tuple(kw["destination"].addr)
                wire_data, pkt_len = _wire_roundtrip(kw["data"])
                if dest_addr in te_addr_to_id:
                    te_info = executors[te_addr_to_id[dest_addr]]
                    te_msg = TEMsgRecvCls(
                        messageType=TETypeCls.DATA,
                        messageSubType=TESubCls.INTERMEDIATE_DATA,
                        messageSubSubType=TESubSubCls.NONE,
                        data=wire_data,
                        source=TECompCls(role=TERoleCls.MASTER, addr=master_addr),
                    )
                    te_info["handler"].handleData(te_msg)
                elif dest_addr == user_addr:
                    u_msg = UserMsgRecvCls(
                        messageType=UserTypeCls.DATA,
                        messageSubType=UserSubCls.FINAL_RESULT,
                        messageSubSubType=UserSubSubCls.NONE,
                        data=wire_data,
                        source=UserCompCls(
                            role=UserRoleCls.MASTER, addr=master_addr
                        ),
                    )
                    user_handler.handleResult(u_msg)

            # 3. TaskExecutors -> child TaskExecutors or Master
            for te_id, te_info in executors.items():
                while te_info["bc"].outbox:
                    progressed = True
                    kw = te_info["bc"].outbox.pop(0)
                    dest_addr = tuple(kw["destination"].addr)
                    wire_data, pkt_len = _wire_roundtrip(kw["data"])
                    if (
                        kw["messageType"].value == TETypeCls.DATA.value
                        and kw["messageSubType"].value == TESubCls.INTERMEDIATE_DATA.value
                    ):
                        wire_bytes_observed.append(
                            (te_info["bare"], dest_addr, pkt_len)
                        )
                        child_info = executors[te_addr_to_id[dest_addr]]
                        c_msg = TEMsgRecvCls(
                            messageType=TETypeCls.DATA,
                            messageSubType=TESubCls.INTERMEDIATE_DATA,
                            messageSubSubType=TESubSubCls.NONE,
                            data=wire_data,
                            source=TECompCls(
                                role=TERoleCls.TASK_EXECUTOR,
                                addr=te_info["addr"],
                                componentID=te_id,
                            ),
                        )
                        child_info["handler"].handleData(c_msg)
                    elif (
                        kw["messageType"].value == TETypeCls.DATA.value
                        and kw["messageSubType"].value == TESubCls.FINAL_RESULT.value
                    ):
                        m_res = MasterMessageReceived(
                            messageType=MasterType.DATA,
                            messageSubType=MasterSub.FINAL_RESULT,
                            messageSubSubType=MasterSubSub.NONE,
                            data=wire_data,
                            source=MasterComponent(
                                role=MasterRole.TASK_EXECUTOR,
                                addr=te_info["addr"],
                                componentID=te_id,
                            ),
                        )
                        master_data_handler.handleResult(m_res)

    if persistent_requests is None:
        user_handler = UserHandlerCls(
            resourcesDiscovery=MagicMock(),
            containerManager=MagicMock(),
            basicComponent=user_bc,
            actuator=actuator,
            registrationManager=user_reg,
            batch_requests=1,
            persistent_session=False,
        )
        monkeypatch.setattr("builtins.input", lambda prompt="": "7")
        done_evt = threading.Event()
        captured_results = []
        orig_get = actuator.resultForActuator.get

        def _spy_get(*a, **kw):
            val = orig_get(*a, **kw)
            captured_results.append(val)
            return val

        actuator.resultForActuator.get = _spy_get

        def _run_actuator():
            actuator._run()
            done_evt.set()

        t_act = threading.Thread(target=_run_actuator, daemon=True)
        t_act.start()
        sensory_payload = actuator.dataToSubmit.get(timeout=3.0)
        user_bc.sendMessage(
            messageType=UserTypeCls.DATA,
            messageSubType=UserSubCls.SENSORY_DATA,
            data={"userID": "1", "sensoryData": sensory_payload},
            destination=user_bc.master,
        )
        _pump_network()
        assert done_evt.wait(timeout=3.0)
        return {
            "exec_call_counts": exec_call_counts,
            "wire_bytes_observed": wire_bytes_observed,
            "user_logs": user_logs,
            "results": captured_results,
            "finish_calls": finish_calls,
            "session_stdout": [],
        }

    # Persistent session mode
    req_lines = "\n".join(persistent_requests) + "\n"
    monkeypatch.setattr("sys.stdin", io.StringIO(req_lines))
    monkeypatch.setattr(user_handler_mod_ref, "terminate", lambda: None)
    session_stdout = []
    monkeypatch.setattr(
        "builtins.print",
        lambda *args, **kw: session_stdout.append(" ".join(str(a) for a in args)),
    )
    user_handler = UserHandlerCls(
        resourcesDiscovery=MagicMock(),
        containerManager=MagicMock(),
        basicComponent=user_bc,
        actuator=actuator,
        registrationManager=user_reg,
        batch_requests=len(persistent_requests),
        persistent_session=True,
    )

    # Pump network concurrently while _runPersistentSession blocks on reply_queue.get()
    stop_pump = threading.Event()

    def _bg_pump():
        while not stop_pump.is_set():
            _pump_network()
            time.sleep(0.002)

    pump_t = threading.Thread(target=_bg_pump, daemon=True)
    pump_t.start()
    try:
        user_handler._runPersistentSession()
    finally:
        stop_pump.set()
        pump_t.join(timeout=2.0)

    session_events = [
        json.loads(line)
        for line in session_stdout
        if line.strip().startswith("{")
    ]
    return {
        "exec_call_counts": exec_call_counts,
        "wire_bytes_observed": wire_bytes_observed,
        "user_logs": user_logs,
        "results": [],
        "finish_calls": finish_calls,
        "session_events": session_events,
    }


@pytest.mark.parametrize(
    "app_name,expected_tasks,expected_sinks",
    [
        ("MedicalStreamAnalytics8", 8, 1),  # W3: 1 -> 3 -> 3 -> 1 fork-join
        ("FedAvgRound8", 8, 1),             # S36: 6-entry fan-in -> aggregate -> publish
        ("AlibabaLive09", 10, 1),           # A09: 3-entry layered diamond fork-join
        ("ParallelWide8", 8, 8),            # S33: 8-entry, 8-sink fan-out
        ("AlibabaLive02", 5, 4),            # A02: 1-entry, 4-sink fan-out
        ("AlibabaLive13", 12, 4),           # A13: 3-entry, 4-sink layered multi-sink
    ],
)
def test_e2e_oneshot_fork_join_and_multi_sink(
    fake_env, utils_importer, monkeypatch, app_name, expected_tasks, expected_sinks
):
    monkeypatch.setenv("FB6_MAX_WIRE_EDGE_BYTES", "65536")
    out = _run_live_dag_e2e_harness(app_name, utils_importer, monkeypatch)

    # Every stage in the DAG executed ONCE (joins waited for all parents!)
    assert len(out["exec_call_counts"]) == expected_tasks
    assert all(count == 1 for count in out["exec_call_counts"].values()), (
        f"{app_name} stage execution counts: {out['exec_call_counts']}"
    )

    # Master finished the request ONCE (after all sinks reported!)
    assert out["finish_calls"] == ["1"]
    assert len(out["results"]) == 1
    final_res = out["results"][0]
    for bare in out["exec_call_counts"]:
        # For single-sink joins, upstream stage keys travel through merged join dicts;
        # for multi-sink DAGs, every sink's dict is merged into final_res and sink_results.
        if expected_sinks == 1:
            assert final_res.get(f"ran_{bare}") == 1
    if expected_sinks > 1:
        assert final_res["sink_count"] == expected_sinks
        assert len(final_res["sink_results"]) == expected_sinks

    # User logged "The result is:" exactly once after all sinks completed
    result_logs = [ln for ln in out["user_logs"] if "The result is:" in ln]
    assert len(result_logs) == 1

    # Wire edge payload bytes were transmitted on every inter-task edge
    if expected_sinks < expected_tasks:
        assert len(out["wire_bytes_observed"]) > 0
        assert all(pkt_len >= 1024 for _s, _d, pkt_len in out["wire_bytes_observed"])


@pytest.mark.parametrize(
    "app_name,expected_tasks,expected_sinks",
    [
        ("FedAvgRound8", 8, 1),
        ("ParallelWide8", 8, 8),
        ("AlibabaLive13", 12, 4),
    ],
)
def test_e2e_persistent_session_fork_join_and_multi_sink(
    fake_env, utils_importer, monkeypatch, app_name, expected_tasks, expected_sinks
):
    monkeypatch.setenv("FB6_MAX_WIRE_EDGE_BYTES", "32768")
    monkeypatch.setenv("FB6_SESSION_REPLY_TIMEOUT_S", "10.0")
    out = _run_live_dag_e2e_harness(
        app_name,
        utils_importer,
        monkeypatch,
        persistent_requests=["11", '{"seed": 22}'],
    )

    # 2 sequential requests over 1 persistent session -> every stage ran exactly twice!
    assert len(out["exec_call_counts"]) == expected_tasks
    assert all(count == 2 for count in out["exec_call_counts"].values()), (
        f"{app_name} persistent counts: {out['exec_call_counts']}"
    )
    assert len(out["session_events"]) == 2
    assert [ev["seq"] for ev in out["session_events"]] == [0, 1]
    assert all(ev["event"] == "session_result" and ev["ok"] is True for ev in out["session_events"])
    # Session remained open on req 0 and closed cleanly on final req 1
    assert out["finish_calls"] == ["1"]

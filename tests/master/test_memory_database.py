"""In-memory DB backends: application seeding + logger read/write
round-trips."""

from __future__ import annotations

from unittest.mock import MagicMock


def test_application_db_is_seeded(master_utils):
    from utils.master.application.database.memoryDB import MemoryDatabase

    db = MemoryDatabase()
    apps = db.readApplications()
    # FogBus6 adds a fused application per implemented application: one task that
    # performs the whole DAG in-process, which is the execution mode PramanaGate
    # routes unidentifiable requests to. Their presence here is what makes the
    # fused path reachable from a normal user submission, and it is also what lets
    # one fleet campaign measure both modes of one application.
    distributed = {
        # the two NaiveFormula applications (only the serial one has a fused twin
        # here; the parallel one fuses through the shared task)
        "NaiveFormulaSerialized",
        "NaiveFormulaParallelized",
        # W2 and W3 regime-anchor DAGs wired live
        "VideoOcrPipeline6",
        "MedicalStreamAnalytics8",
        # S08: hand-written, nine stages, two parallel branches after the gate
        "SurveillanceCascade9",
        # all nine data-driven catalogue applications
        "CameraCapturePipeline6",
        "SplitInference5",
        "CloudGameLoop6",
        "BlobAudit5",
        "ParallelWide8",
        "FedAvgRound8",
        "WearableECG6",
        "UAVSurveyFlight6",
        "SurtracTraffic5",
        # the two public-dataset applications
        "DeFogTrafficONNX5",
        "PhysioNetMITBIH6",
        # the 20 stratified multi-branch Alibaba v2018 live applications
        *{f"AlibabaLive{idx:02d}" for idx in range(1, 21)},
    }
    fused = {f"Fused{name}" for name in distributed} - {"FusedNaiveFormulaParallelized"}
    assert set(apps) == distributed | fused | {"FusedNaiveFormulaSerialized"}
    tasks = set(db.readTasks())
    # The original FogBus2 chain and the fused variant are unchanged.
    assert {
        "NaiveFormula0", "NaiveFormula1", "NaiveFormula2", "NaiveFormula3",
        "FusedNaiveFormulaSerialized",
    } <= tasks
    # S08's nine stages keep their own names.
    assert {
        "SurveillanceCapture", "SurveillanceDownscale", "SurveillanceMotionGate",
        "SurveillanceDetect", "SurveillanceSceneStats", "SurveillanceNms",
        "SurveillanceTrack", "SurveillanceClassify", "SurveillanceAlert",
    } <= tasks
    for application_id, stage_count in (
        ("W2", 6), ("W3", 8),
        ("S09", 6), ("S10", 5), ("S15", 6), ("S19", 5), ("S33", 8), ("S36", 8),
        ("S41", 6), ("S46", 6), ("S47", 5),
    ):
        owned = {name for name in tasks if name.startswith(f"{application_id}_")}
        assert len(owned) == stage_count, (
            f"{application_id} registered {sorted(owned)}, expected {stage_count} stages"
        )
    alibaba_tasks = {
        name for name in tasks
        if len(name) >= 5 and name[0] == "A" and name[1:3].isdigit() and name[3] == "_"
    }
    fused_apps = {name for name in apps if name.startswith("Fused")}
    assert len(tasks) == 4 + 9 + (6 + 8 + 34 + 5 + 8 + 8) + 5 + 6 + len(alibaba_tasks) + len(fused_apps)

    serialized = apps["NaiveFormulaSerialized"]
    assert [t.name for t in serialized.entryTasks] == ["NaiveFormula0"]
    assert [
        t.name for t in serialized.tasksWithDependency["NaiveFormula0"].children
    ] == ["NaiveFormula1"]
    assert {
        t.name for t in serialized.tasksWithDependency["NaiveFormula3"].parents
    } == {"NaiveFormula2"}

    parallelized = apps["NaiveFormulaParallelized"]
    assert [t.name for t in parallelized.entryTasks] == [
        "NaiveFormula0",
        "NaiveFormula1",
        "NaiveFormula2",
        "NaiveFormula3",
    ]


def test_application_db_write(master_utils):
    from utils.master.application.base import Application
    from utils.master.application.database.memoryDB import MemoryDatabase
    from utils.master.application.task.base import Task

    db = MemoryDatabase()
    db.writeTask(Task("CustomTask"))
    assert "CustomTask" in db.readTasks()
    db.writeApplication(Application("CustomApp", {}, entryTasks=[]))
    assert "CustomApp" in db.readApplications()


def test_application_manager_selects_memory(master_utils):
    from utils.master.application.database.memoryDB import MemoryDatabase
    from utils.master.application.manager import ApplicationManager

    am = ApplicationManager(databaseType="Memory")
    assert "NaiveFormulaSerialized" in am.applications
    assert isinstance(am.database, MemoryDatabase)


def test_logger_db_roundtrips(master_utils):
    from utils.master.logger.database.memoryDB import MemoryDatabase
    from utils.types import CPU, Memory, ProcessingTime

    db = MemoryDatabase()
    db.writeDataRate("s", "d", 1.5)
    assert db.readDataRate("s", "d") == 1.5
    db.writeDelay("s", "d", 2.0)
    assert db.readDelay("s", "d") == 2.0
    db.writeLatency("s", "d", 3.0)
    assert db.readLatency("s", "d") == 3.0
    db.writePacketSize("s", "d", 100)
    assert db.readPacketSize("s", "d") == 100

    db.writeCPU("h1", CPU(cores=4, frequency=2400.0))
    assert db.readCPU("h1").cores == 4
    db.writeMemory("h1", Memory(maximum=8000, utilization=0.25))
    assert db.readMemory("h1").maximum == 8000
    db.writeProcessingTime(
        "h1", ProcessingTime(taskExecutorName="h1", processingTime=10)
    )
    assert db.readProcessingTime("h1").processingTime == 10
    db.writeResponseTime("h1", 42.0)
    assert db.readResponseTime("h1") == 42.0

    db.writeImages("h1", {"img1"})
    assert db.readImages("h1") == {"img1"}
    db.writeRunningContainers("h1", {"c1"})
    assert db.readRunningContainers("h1") == {"c1"}


def test_logger_db_empty_defaults(master_utils):
    from utils.master.logger.database.memoryDB import MemoryDatabase

    db = MemoryDatabase()
    assert db.readAllImages() == {}
    assert db.readAllRunningContainers() == {}
    assert db.readAllResources() == {}
    assert db.readAllDataRate() == {}
    assert db.readCPU("none").cores == 1
    assert db.readProcessingTime("x").taskExecutorName == "x"
    assert db.readResponseTime("x") == 0.0
    sp = db.readAllSystemPerformance()
    assert sp.dataRate == {}
    assert sp.delay == {}


def test_logger_manager_save_retrieve(master_utils):
    from utils.master.logger.manager import LoggerManager

    lm = LoggerManager(basicComponent=MagicMock(), databaseType="Memory")
    lm.images = {"h1": {"img1"}}
    lm.systemPerformance.dataRate["s"] = {"d": 1.5}
    lm.systemPerformance.responseTime["h1"] = 42.0
    lm.saveAll()

    db = lm.database
    assert db.readImages("h1") == {"img1"}
    assert db.readAllDataRate() == {"s": {"d": 1.5}}
    assert db.readAllResponseTime() == {"h1": 42.0}
    assert db.readAllSystemPerformance().dataRate == {"s": {"d": 1.5}}

"""Unit tests for PersistentSessionClient SSH ControlMaster multiplexing and pre-warming."""

from __future__ import annotations

import argparse
import io
import sys
import types
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
FOG = REPO / "experiments" / "fogbus6"
if str(FOG) not in sys.path:
    sys.path.insert(0, str(FOG))

import e21_concurrent_load as e21  # noqa: E402


class _FakeProc:
    def __init__(self, cmd: list[str], events: list[tuple[str, object]]) -> None:
        self.cmd = list(cmd)
        self._events = events
        self.stdin = io.StringIO()
        self.stdout = io.StringIO()
        self._returncode: int | None = None

    def poll(self) -> int | None:
        return self._returncode

    def wait(self, timeout: float | None = None) -> int:
        self._returncode = 0
        return 0

    def kill(self) -> None:
        self._returncode = -9


def _install_fake_fleet_modules(monkeypatch) -> list[str]:
    fake_fleet_logs = types.ModuleType("fleet_logs")
    fake_fleet_logs.REMOTE_USER = "ubuntu"
    fake_fleet_logs.REMOTE_ROOT = "/opt/fogbus6"
    fake_fleet_logs.SSH_KEY = "/tmp/fake_id_ed25519"
    fake_fleet_logs.master_ip = lambda: "198.51.100.10"

    class _FakeFleet:
        def __init__(self) -> None:
            self.key = "/tmp/fake_id_ed25519"
            self.rid = "test-run"

        def harvest(self) -> dict[str, list[str]]:
            return {}

    fake_fleet_logs.Fleet = _FakeFleet

    fake_harness = types.ModuleType("fleet_harness")
    fake_harness.fused_name = lambda name: f"{name}Fused"
    fake_harness.upload_helper = lambda fleet: None
    fake_harness.one_request = lambda fleet, app, port, timeout: {"ok": True, "data_plane_ms": 10.0}

    monkeypatch.setitem(sys.modules, "fleet_logs", fake_fleet_logs)
    monkeypatch.setitem(sys.modules, "fleet_harness", fake_harness)
    return []


def test_persistent_session_client_ssh_control_master_argv(monkeypatch):
    """ControlMaster options are added iff control_path is set, without mutating base SSH args."""
    _install_fake_fleet_modules(monkeypatch)
    spawned: list[list[str]] = []

    def fake_popen(cmd, **kwargs):
        spawned.append(list(cmd))
        return _FakeProc(cmd, [])

    monkeypatch.setattr(e21.subprocess, "Popen", fake_popen)
    fleet = SimpleNamespace(key="/tmp/fake_id_ed25519")

    c_plain = e21.PersistentSessionClient(fleet, "CameraCapturePipeline6", 50101, timeout=45)
    assert c_plain.control_path is None
    assert "ControlMaster=auto" not in c_plain.ssh_cmd
    assert not any(arg.startswith("ControlPath=") for arg in c_plain.ssh_cmd)
    assert c_plain.ssh_cmd[:3] == ["ssh", "-i", "/tmp/fake_id_ed25519"]
    assert "ubuntu@198.51.100.10" in c_plain.ssh_cmd
    c_plain.close()

    sock_path = "/tmp/fb6-ssh-mux-test/ctrl.sock"
    c_mux = e21.PersistentSessionClient(
        fleet,
        "CameraCapturePipeline6Fused",
        50102,
        timeout=45,
        control_path=sock_path,
    )
    assert c_mux.control_path == sock_path
    cmd = c_mux.ssh_cmd
    assert "ControlMaster=auto" in cmd
    assert f"ControlPath={sock_path}" in cmd
    assert "ControlPersist=120s" in cmd
    # Control options must precede the remote destination host argument.
    assert cmd.index("ControlMaster=auto") < cmd.index("ubuntu@198.51.100.10")
    assert cmd.index(f"ControlPath={sock_path}") < cmd.index("ubuntu@198.51.100.10")
    assert cmd.index("ControlPersist=120s") < cmd.index("ubuntu@198.51.100.10")
    c_mux.close()
    assert len(spawned) == 2


def test_prewarm_sessions_opens_master_and_all_workers_before_timed_window(monkeypatch, tmp_path):
    """All worker PersistentSessionClient tunnels pre-warm strictly before timed submits."""
    _install_fake_fleet_modules(monkeypatch)
    timeline: list[tuple[str, object]] = []
    mux_paths_seen: list[str] = []
    cleaned_master_sockets: list[str] = []

    def fake_run(cmd, **kwargs):
        cmd_list = list(cmd)
        if "-O" in cmd_list and "exit" in cmd_list:
            for item in cmd_list:
                if item.startswith("ControlPath="):
                    cleaned_master_sockets.append(item.split("=", 1)[1])
            timeline.append(("master_exit", cmd_list))
        elif "ControlMaster=auto" in cmd_list:
            for item in cmd_list:
                if item.startswith("ControlPath="):
                    mux_paths_seen.append(item.split("=", 1)[1])
            timeline.append(("master_open", cmd_list))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_popen(cmd, **kwargs):
        cmd_list = list(cmd)
        timeline.append(("session_spawn", cmd_list))
        return _FakeProc(cmd_list, timeline)

    def fake_submit(self, seed: int, timeout: int | None = None) -> dict[str, object]:
        timeline.append(("submit", (self.application, self.port, seed)))
        return {
            "ok": True,
            "request_id": f"p{self.port}-{seed}",
            "data_plane_ms": 12.5,
            "setup_ms": 0.2,
            "total_ms": 12.7,
        }

    class _FakeQueueTracker:
        def __init__(self, **kwargs) -> None:
            pass

        def reset(self) -> None:
            pass

        def snapshot_queues_ms(self):
            return {}, "mock"

        def reserve(self, reserve_map):
            return 1

        def release(self, token) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(e21.subprocess, "run", fake_run)
    monkeypatch.setattr(e21.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(e21.PersistentSessionClient, "submit", fake_submit)
    monkeypatch.setattr(e21, "LiveQueueTracker", _FakeQueueTracker)

    out_path = tmp_path / "e21_live_mock.json"
    args = argparse.Namespace(
        profile=None,
        workload_filter="S09",
        concurrency="4",
        arms="always_fuse",
        requests=8,
        warmup=0,
        live_requests=8,
        live_warmup=0,
        trials=1,
        clean_room=False,
        persistent_session=True,
        queue_gate_ms=5.0,
        mdd_mode="scaled",
        mdd_ms=None,
        always_fuse_policy="least_loaded_n1",
        master_port=5001,
        live_queue_json=None,
        timeout=30,
        settle=0.0,
    )
    payload = e21.run_live(args, out_path)
    assert out_path.is_file()
    assert len(payload["rows"]) == 8
    assert all(row["ok"] for row in payload["rows"])

    kinds = [ev[0] for ev in timeline]
    assert kinds[0] == "master_open"
    first_submit = kinds.index("submit")
    last_spawn = max(i for i, kind in enumerate(kinds) if kind == "session_spawn")
    # Every PersistentSessionClient tunnel must spawn strictly BEFORE any timed submit.
    assert last_spawn < first_submit
    assert kinds.count("session_spawn") == 4  # 4 workers x 1 target fused app
    assert kinds.count("submit") == 8
    assert kinds[-1] == "master_exit"
    assert len(mux_paths_seen) == 1
    assert cleaned_master_sockets == mux_paths_seen
    # Verify temporary mux directory was cleaned up on exit.
    assert not Path(mux_paths_seen[0]).parent.exists()
    # Every spawned worker SSH command shared the exact same ControlPath socket.
    for kind, cmd in timeline:
        if kind == "session_spawn":
            assert "ControlMaster=auto" in cmd
            assert f"ControlPath={mux_paths_seen[0]}" in cmd
            assert "ControlPersist=120s" in cmd

"""Regression tests for the image-build and fleet-rebuild path.

These exercise the scripts as scripts (with a fake ``ssh`` on ``PATH`` for the
fleet ones) and assert the container image carries what the commit-time gate
imports. No container is built and no host is contacted.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# The image must keep fogbus6_core where the /workplace mount cannot hide it
# --------------------------------------------------------------------------- #
def test_master_image_installs_fogbus6_core_outside_the_mount():
    dockerfile = (ROOT / "containers" / "master" / "Dockerfile").read_text()
    assert "COPY fogbus6_core /opt/fogbus6_core" in dockerfile
    assert "ENV PYTHONPATH=/opt" in dockerfile
    # The gate's package must not be installed only under the bind-mounted path.
    assert "COPY fogbus6_core /workplace/fogbus6_core" not in dockerfile


def test_master_image_asserts_the_gate_imports_at_build_time():
    dockerfile = (ROOT / "containers" / "master" / "Dockerfile").read_text()
    smoke = [
        line for line in dockerfile.splitlines()
        if line.startswith("RUN") and "fogbus6_core.security.precommit" in line
    ]
    assert smoke, (
        "the master image must fail its build when it cannot import the check "
        "it is supposed to run"
    )


def test_run_master_asserts_the_gate_import_preflight():
    script = (ROOT / "containers" / "master" / "run-master.sh").read_text()
    assert "import fogbus6_core.security.precommit" in script
    # container mode: assert inside the image; host mode: from the repo root
    assert script.count("import fogbus6_core.security.precommit") >= 2
    assert "PYTHONPATH=$repoRoot" in script


def test_smoke_import_is_reachable_from_the_image_layout():
    """The package the Dockerfile copies imports with no third-party extras."""
    import fogbus6_core
    import fogbus6_core.security.precommit as precommit

    assert fogbus6_core.__version__
    assert callable(precommit.valid_at_dispatch)


# --------------------------------------------------------------------------- #
# A failed image build must fail the run
# --------------------------------------------------------------------------- #
def _demo_module(monkeypatch):
    """Load demo/demo.py with its launcher-only ``utils`` import stubbed."""
    stub = types.ModuleType("utils")
    stub.newDebugLogger = lambda **kwargs: _Log()
    stub.RemoteHost = type("RemoteHost", (), {})
    monkeypatch.setitem(sys.modules, "utils", stub)
    path = ROOT / "demo" / "demo.py"
    spec = importlib.util.spec_from_file_location("demo_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _image_builder_base(monkeypatch):
    """Load demo/utils/imageBuilder/base.py as part of its package."""
    monkeypatch.syspath_prepend(str(ROOT / "demo" / "utils"))
    for name in list(sys.modules):
        if name == "imageBuilder" or name.startswith("imageBuilder."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("imageBuilder.base")


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, *args, **kwargs):
        self.lines.append(("info", args))

    def error(self, *args, **kwargs):
        self.lines.append(("error", args))


def _demo_stub(module):
    demo = module.Demo.__new__(module.Demo)
    demo.debugLogger = _Log()
    demo.args = SimpleNamespace(
        imageTag="0.1", buildProxy=None, platforms="",
        dockerHubUsername="", push=False)
    return demo


class _Builder:
    def __init__(self, status):
        self.status = status
        self.calls = []

    def build(self, **kwargs):
        self.calls.append(kwargs)
        return self.status


def test_demo_aborts_on_a_failed_image_build(monkeypatch):
    module = _demo_module(monkeypatch)
    demo = _demo_stub(module)
    failing = _Builder(7)
    with pytest.raises(SystemExit) as raised:
        demo.buildImage("Master", failing)
    assert raised.value.code == 1
    assert failing.calls and failing.calls[0]["image_tag"] == "0.1"
    assert any(
        level == "error" and "image build failed" in str(args[0])
        for level, args in demo.debugLogger.lines)


def test_demo_continues_after_a_successful_image_build(monkeypatch):
    module = _demo_module(monkeypatch)
    demo = _demo_stub(module)
    assert demo.buildImage("Actor", _Builder(0)) == 0


def test_image_builder_raises_instead_of_returning_the_exit_code(monkeypatch):
    module = _image_builder_base(monkeypatch)

    monkeypatch.setattr(os, "system", lambda command: 256)
    with pytest.raises(RuntimeError, match="Failed to build"):
        module.runCommand("docker compose build")

    monkeypatch.setattr(os, "system", lambda command: 0)
    assert module.runCommand("docker compose build") == 0


# --------------------------------------------------------------------------- #
# rebuild.sh host loop, tree and interpreter
# --------------------------------------------------------------------------- #
FAKE_SSH = """#!/bin/sh
# Fake ssh: -n means "do not touch the caller's stdin".
if [ "$1" = "-n" ]; then
  shift
else
  # The real ssh forwards stdin to the remote command; if rebuild.sh forgot
  # -n, this read consumes one line of the host list.
  read -r drained || true
  printf 'DRAINED:%s\\n' "$drained" >> "$FAKE_SSH_LOG"
fi
host="$1"
shift
printf '%s|%s\\n' "$host" "$*" >> "$FAKE_SSH_LOG"
case "$host" in
  badhost) exit 7 ;;
esac
case "$*" in
  *"demo/demo.py --buildAll"*)
    case "$host" in
      failbuild) exit 9 ;;
    esac
    ;;
esac
exit 0
"""


def _install_fake_ssh(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "ssh"
    script.write_text(FAKE_SSH)
    script.chmod(0o755)
    log = tmp_path / "ssh.log"
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_SSH_LOG", str(log))
    return log


def _run_rebuild(tmp_path, hosts, monkeypatch):
    hosts_file = tmp_path / "hosts"
    hosts_file.write_text("\n".join(hosts) + "\n")
    log = _install_fake_ssh(tmp_path, monkeypatch)
    result = subprocess.run(
        ["sh", str(ROOT / "rebuild.sh"), str(hosts_file)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    records = []
    if log.exists():
        for line in log.read_text().splitlines():
            if line.startswith("DRAINED:"):
                records.append(("drained", line.split(":", 1)[1]))
            else:
                host, _, command = line.partition("|")
                records.append((host, command))
    return result, records


def test_rebuild_visits_every_host(tmp_path, monkeypatch):
    """ssh must not drain the host list from stdin."""
    result, records = _run_rebuild(
        tmp_path, ["alpha", "beta", "gamma"], monkeypatch)
    assert result.returncode == 0, result.stderr
    hosts = [host for host, _ in records if host != "drained"]
    # Two ssh calls per host: the checkout preflight and the build.
    assert hosts == ["alpha", "alpha", "beta", "beta", "gamma", "gamma"]
    assert not [rec for rec in records if rec[0] == "drained"], (
        "rebuild.sh left ssh reading the host list from stdin")


def test_rebuild_uses_the_provisioned_tree_and_interpreter(tmp_path, monkeypatch):
    """rebuild.sh uses ~/fogbus2 + python3, the layout upload.sh provisions."""
    result, records = _run_rebuild(tmp_path, ["alpha"], monkeypatch)
    assert result.returncode == 0, result.stderr
    build_commands = [
        command for host, command in records if "demo/demo.py" in command
    ]
    assert build_commands, records
    command = build_commands[0]
    assert "fogbus2" in command
    assert "python3 demo/demo.py --buildAll" in command
    assert "~/new" not in command
    assert "python3.12" not in command
    assert all("test -d" in item for host, item in records
               if host in {"alpha"} and "demo/demo.py" not in item)


def test_rebuild_fails_when_a_host_has_no_checkout(tmp_path, monkeypatch):
    result, records = _run_rebuild(tmp_path, ["badhost", "beta"], monkeypatch)
    assert result.returncode != 0
    assert "no checkout" in result.stderr
    assert "beta" not in [host for host, _ in records], (
        "the run must stop rather than silently leave later hosts unbuilt")


def test_rebuild_fails_when_a_remote_build_fails(tmp_path, monkeypatch):
    """demo.py's non-zero status must propagate to rebuild.sh's exit code."""
    result, records = _run_rebuild(
        tmp_path, ["failbuild", "beta"], monkeypatch)
    assert result.returncode != 0
    assert "image rebuild failed" in result.stderr
    assert "beta" not in [host for host, _ in records]


def test_rebuild_script_has_no_legacy_tree_or_interpreter():
    lines = [
        line for line in (ROOT / "rebuild.sh").read_text().splitlines()
        if not line.lstrip().startswith("#")
    ]
    script = "\n".join(lines)
    assert "~/new" not in script
    assert "python3.12" not in script
    assert "ssh -n" in script


# --------------------------------------------------------------------------- #
# The build context must not ship secrets
# --------------------------------------------------------------------------- #
def test_root_dockerignore_excludes_secrets_at_any_depth():
    patterns = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for pattern in (".env", "**/.env", "**/*.env", "**/*.key", "**/*.crt"):
        assert pattern in patterns, (
            f"{pattern} must be in .dockerignore: the module build context is "
            "the repo root and the master sources carry an untracked .env and "
            "server keys"
        )


def test_siem_context_has_its_own_dockerignore():
    """The SIEM context is containers/SIEM, so the root ignore does not apply."""
    siem_ignore = (ROOT / "containers" / "SIEM" / ".dockerignore").read_text()
    for pattern in (".env", "**/*.key", "**/*.crt"):
        assert pattern in siem_ignore


def test_siem_dockerfile_does_not_background_its_cleanup():
    dockerfile = (ROOT / "containers" / "SIEM" / "Dockerfile").read_text()
    rm_lines = [
        line for line in dockerfile.splitlines()
        if line.startswith("RUN") and "rm " in line
    ]
    assert rm_lines
    assert not any(line.rstrip().endswith("&") for line in rm_lines)

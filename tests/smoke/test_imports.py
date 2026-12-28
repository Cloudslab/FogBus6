"""Per-module import smoke tests — the shared `utils` package must import.

This is the core safety net for Phase 3 (shared-source dedup): every module's
`utils` package must keep importing after its duplicated files move to
`shared/sources/utils/`.
"""

import pytest

MODULES = ["actor", "master", "remoteLogger", "taskExecutor", "user"]


@pytest.mark.parametrize("module", MODULES)
def test_import_utils_smoke(fake_env, utils_importer, module):
    utils = utils_importer(module)
    assert utils.__name__ == "utils"
    # sanity: the shared core types resolve
    from utils.types import Address  # noqa: F401


@pytest.mark.parametrize("module", MODULES)
def test_import_utils_is_fresh_per_module(fake_env, utils_importer, module):
    # importing again must not reuse a stale sys.modules['utils']
    utils_a = utils_importer(module)
    utils_b = utils_importer(module)
    assert utils_a is not utils_b


@pytest.mark.parametrize("module", MODULES)
def test_import_utils_clean_room_without_dotenv(monkeypatch, utils_importer, module):
    # Simulate a fresh git clone with zero .env files on disk.
    monkeypatch.setattr("dotenv.dotenv_values", lambda *a, **k: {})
    utils = utils_importer(module)
    assert utils.__name__ == "utils"
    assert utils.ConfigActor.portRange == (50000, 50100)
    assert utils.ConfigMaster.portRange == (5001, 5010)

"""SIEM agent container-stats arithmetic (docker-stats math, no daemon).

The agent's `utils` package name collides with the shared framework `utils`,
so the module is loaded under a unique namespace instead of the global one.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

AGENT_UTILS = (
    Path(__file__).resolve().parent.parent.parent
    / "containers"
    / "SIEM"
    / "agent"
    / "sources"
    / "utils"
)


def _load_agent_computation():
    root = types.ModuleType("_siem_agent")
    root.__path__ = [str(AGENT_UTILS)]
    sys.modules["_siem_agent"] = root

    common_spec = importlib.util.spec_from_file_location(
        "_siem_agent.common", AGENT_UTILS / "common.py"
    )
    common = importlib.util.module_from_spec(common_spec)
    sys.modules["_siem_agent.common"] = common
    common_spec.loader.exec_module(common)

    dynamic = types.ModuleType("_siem_agent.dynamic")
    dynamic.__path__ = [str(AGENT_UTILS / "dynamic")]
    sys.modules["_siem_agent.dynamic"] = dynamic

    comp_spec = importlib.util.spec_from_file_location(
        "_siem_agent.dynamic.computation",
        AGENT_UTILS / "dynamic" / "computation.py",
    )
    comp = importlib.util.module_from_spec(comp_spec)
    sys.modules["_siem_agent.dynamic.computation"] = comp
    comp_spec.loader.exec_module(comp)
    return comp


_CPU_STATS = {
    "cpu_stats": {"cpu_usage": {"total_usage": 100}, "system_cpu_usage": 1000},
    "precpu_stats": {
        "cpu_usage": {"total_usage": 50},
        "system_cpu_usage": 800,
        "online_cpus": 2,
    },
}


def test_cpu_deltas():
    comp = _load_agent_computation()
    cr = comp.ContainerResourceUsage
    assert cr.get_cpu_delta(_CPU_STATS) == 50
    assert cr.get_cpu_total(_CPU_STATS) == 200
    assert cr.get_num_cpus(_CPU_STATS) == 2


def test_calculate_cpu_percent():
    comp = _load_agent_computation()
    usage = comp.ContainerResourceUsage.__new__(comp.ContainerResourceUsage)
    # (50/200) * 2 * 100 == 50.0
    assert usage.calculate_cpu_percent(_CPU_STATS) == 50.0


def test_memory_usage_percent():
    comp = _load_agent_computation()
    out = comp.ContainerResourceUsage.calculate_memory_usage(
        {"memory_stats": {"usage": 500, "limit": 1000}}
    )
    assert out == {"usage": 500, "limit": 1000, "percent": 50.0}


def test_network_io_sums_interfaces():
    comp = _load_agent_computation()
    out = comp.ContainerResourceUsage.calculate_network_io(
        {
            "networks": {
                "eth0": {"rx_bytes": 10, "tx_bytes": 20},
                "eth1": {"rx_bytes": 5, "tx_bytes": 5},
            }
        }
    )
    assert out == {"rx_bytes": 15, "tx_bytes": 25}
    assert comp.ContainerResourceUsage.calculate_network_io(
        {"networks": {}}
    ) == {"rx_bytes": 0, "tx_bytes": 0}


def test_block_io_read_write():
    comp = _load_agent_computation()
    out = comp.ContainerResourceUsage.calculate_block_io(
        {
            "blkio_stats": {
                "io_service_bytes_recursive": [
                    {"op": "Read", "value": 5},
                    {"op": "Write", "value": 7},
                ]
            }
        }
    )
    assert out == {"read_bytes": 5, "write_bytes": 7}

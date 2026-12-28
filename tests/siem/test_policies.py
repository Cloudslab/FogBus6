"""SIEM policy helpers: arg formatting, iptables check, computation
thresholds."""

from __future__ import annotations


def test_format_args(siem_path):
    from dynamic.policies.container import format_args

    assert format_args(["--childrenTaskTokens", "None", "--x", "1"]) == {
        "childrenTaskTokens": [],
        "x": "1",
    }
    assert format_args(["--childrenTaskTokens", "a,b", "--t", "2"]) == {
        "childrenTaskTokens": ["a", "b"],
        "t": "2",
    }


def test_is_connection_to_port_80_denied(siem_path):
    from static.policies.network import is_connection_to_port_80_denied

    # characterization: the check looks for the literal tokens 'DROP'
    # and 'dpt:80'
    assert is_connection_to_port_80_denied("-A INPUT -j DROP dpt:80") is True
    # 'dpt:80' is not a substring of '--dport 80'
    assert (
        is_connection_to_port_80_denied("-A INPUT -j DROP --dport 80") is False
    )
    assert is_connection_to_port_80_denied("-A INPUT -j ACCEPT dpt:80") is False


def test_computation_policy_flags_high_cpu(siem_path):
    from dynamic.policies.computation import ComputationPolicy

    policy = ComputationPolicy()
    subject, body = policy.apply(
        {
            "data": [
                {
                    "cpu_percent": 0.9,
                    "memory_utilization": {"percent": 0.5},
                    "id": "c1",
                }
            ]
        }
    )
    assert subject is not None
    assert "c1" in body


def test_computation_policy_ok_when_within_threshold(siem_path):
    from dynamic.policies.computation import ComputationPolicy

    policy = ComputationPolicy()
    subject, body = policy.apply(
        {
            "data": [
                {
                    "cpu_percent": 0.1,
                    "memory_utilization": {"percent": 0.2},
                    "id": "c1",
                }
            ]
        }
    )
    assert subject is None
    assert body is None

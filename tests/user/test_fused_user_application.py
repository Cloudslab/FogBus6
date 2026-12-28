"""The user side must resolve a fused application name, or nothing runs."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

APPLICATIONS = (
    "FusedSurveillanceCascade9",
    "FusedCameraCapturePipeline6",
    "FusedSplitInference5",
    "FusedCloudGameLoop6",
    "FusedWearableECG6",
    "FusedUAVSurveyFlight6",
    "FusedSurtracTraffic5",
    "FusedDeFogTrafficONNX5",
    "FusedPhysioNetMITBIH6",
)


@pytest.mark.parametrize("name", APPLICATIONS)
def test_fused_application_resolves_on_the_user_side(fake_env, utils_importer, name):
    """A fused name must build an actuator, not exit with 'not supported'.

    The master and the task executor know the fused names; the user container has
    its own factory, and if that factory does not, the user process exits before
    registering and the request is recorded as a timeout. That exact failure is why
    this test exists.
    """
    utils_importer("user")
    from utils.user.tools.initActuator import initActuator

    actuator = initActuator(name, MagicMock())
    assert actuator is not None, f"{name} has no user-side application"


def test_distributed_names_still_resolve(fake_env, utils_importer):
    utils_importer("user")
    from utils.user.tools.initActuator import initActuator

    for name in ("SurveillanceCascade9", "CameraCapturePipeline6",
                 "DeFogTrafficONNX5", "PhysioNetMITBIH6",
                 "FusedNaiveFormulaSerialized", "NaiveFormulaSerialized"):
        assert initActuator(name, MagicMock()) is not None, name

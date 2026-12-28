from .base import ApplicationUserSide
from .catalogueApplications import (
    CATALOGUE_APPLICATIONS,
    CatalogueApplication,
    make_application,
)
from .fusedNaiveFormulaSerialized import FusedNaiveFormulaSerialized
from .naiveFormulaParallelized import NaiveFormulaParallelized
from .naiveFormulaSerialized import NaiveFormulaSerialized
from .surveillanceCascade9 import SurveillanceCascade9

__all__ = [
    "ApplicationUserSide",
    "CATALOGUE_APPLICATIONS",
    "CatalogueApplication",
    "FusedNaiveFormulaSerialized",
    "NaiveFormulaParallelized",
    "NaiveFormulaSerialized",
    "ObjectDetection",
    "SurveillanceCascade9",
    "TrafficLightStatus",
    "make_application",
]


def __getattr__(name: str):
    if name == "ObjectDetection":
        from .objectDetection import ObjectDetection

        return ObjectDetection
    if name == "TrafficLightStatus":
        from .trafficLightStatus import TrafficLightStatus

        return TrafficLightStatus
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

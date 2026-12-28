
from ...component.basic import BasicComponent
from ..applications import (
    CATALOGUE_APPLICATIONS,
    ApplicationUserSide,
    FusedNaiveFormulaSerialized,
    NaiveFormulaParallelized,
    NaiveFormulaSerialized,
    SurveillanceCascade9,
    make_application,
)


def initActuator(
        appName: str,
        basicComponent: BasicComponent,
        *args,
        **kwargs,
) -> ApplicationUserSide | None:
    # Fusing is a *backend* execution mode, not a different user-side application:
    # the user submits the same request and waits for the same result typo-for-typo.
    # The fused name is registered on the master and in the task executor, and the
    # user only has to submit under it --- so the name is mapped onto the class it
    # fuses. Without this the user exits with "Application is not supported", the
    # request never reaches the master, and the campaign records 21 timeouts that
    # look like a slow fleet rather than a missing registration.
    #
    # FusedNaiveFormulaSerialized keeps its own class: its *result shape* differs
    # from the four-step chain's (one task reports the same payload, but the class
    # exists to exercise the fused order), so it is not a rename.
    lookupName = appName
    if appName.startswith('Fused') and appName != 'FusedNaiveFormulaSerialized':
        lookupName = appName[len('Fused'):]
    actuator = None
    if lookupName == 'NaiveFormulaSerialized':
        actuator = NaiveFormulaSerialized(
            basicComponent=basicComponent)
    elif appName == 'FusedNaiveFormulaSerialized':
        actuator = FusedNaiveFormulaSerialized(
            basicComponent=basicComponent)
    elif lookupName == 'NaiveFormulaParallelized':
        actuator = NaiveFormulaParallelized(
            basicComponent=basicComponent)
    elif lookupName == 'ObjectDetection':
        from ..applications.objectDetection import ObjectDetection

        actuator = ObjectDetection(
            basicComponent=basicComponent,
            *args, **kwargs)
    elif lookupName in CATALOGUE_APPLICATIONS:
        actuator = make_application(lookupName)(basicComponent)
    elif lookupName == 'SurveillanceCascade9':
        actuator = SurveillanceCascade9(
            basicComponent=basicComponent)
    elif lookupName == 'TrafficLightStatus':
        from ..applications.trafficLightStatus import TrafficLightStatus

        actuator = TrafficLightStatus(
            basicComponent=basicComponent,
            *args, **kwargs)
    return actuator

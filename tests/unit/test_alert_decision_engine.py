from datetime import UTC, datetime, timedelta

from pytest import approx

from occupant_safety.decision.engine import AlertDecisionEngine
from occupant_safety.decision.models import AlertSeverity, AlertType, DecisionOutcome
from occupant_safety.detection.models import OccupantClass, OccupantObservation
from occupant_safety.vehicle.models import VehicleState

NOW = datetime(2026, 6, 5, 12, 0, tzinfo=UTC)


def locked_vehicle_state(
    *,
    ignition_on: bool = False,
    locked: bool = True,
    driver_present: bool = False,
    cabin_temperature_celsius: float = 26.0,
    timestamp: datetime = NOW,
) -> VehicleState:
    return VehicleState(
        ignition_on=ignition_on,
        locked=locked,
        driver_present=driver_present,
        cabin_temperature_celsius=cabin_temperature_celsius,
        timestamp=timestamp,
    )


def observation(
    occupant_class: OccupantClass,
    confidence: float,
    *,
    observed_at: datetime = NOW,
) -> OccupantObservation:
    return OccupantObservation(
        occupant_class=occupant_class,
        confidence=confidence,
        observed_at=observed_at,
        source="unit-test",
    )


def test_ut_001_child_detection_in_locked_vehicle_creates_high_severity_alert() -> None:
    engine = AlertDecisionEngine()

    decision = engine.evaluate(
        observation(OccupantClass.CHILD, 0.91),
        locked_vehicle_state(),
        evaluated_at=NOW,
    )

    assert decision.outcome is DecisionOutcome.ALERT
    assert decision.alert_type is AlertType.CHILD_LEFT_IN_VEHICLE
    assert decision.severity is AlertSeverity.HIGH
    assert decision.reason == "어린이 감지 신뢰도가 임계값 이상이고 차량이 위험 상태입니다."
    assert decision.observation_class is OccupantClass.CHILD
    assert decision.observation_confidence == approx(0.91)
    assert decision.vehicle_locked is True
    assert decision.ignition_on is False
    assert decision.driver_present is False


def test_ut_002_pet_detection_in_hot_locked_vehicle_creates_high_severity_alert() -> None:
    engine = AlertDecisionEngine()

    decision = engine.evaluate(
        observation(OccupantClass.PET, 0.88),
        locked_vehicle_state(cabin_temperature_celsius=35.0),
        evaluated_at=NOW,
    )

    assert decision.outcome is DecisionOutcome.ALERT
    assert decision.alert_type is AlertType.PET_LEFT_IN_VEHICLE
    assert decision.severity is AlertSeverity.HIGH
    assert decision.reason == "애완동물 감지 신뢰도가 임계값 이상이고 실내 온도가 위험 수준입니다."
    assert decision.cabin_temperature_celsius == approx(35.0)


def test_ut_003_unknown_or_low_confidence_observation_is_not_treated_as_safe() -> None:
    engine = AlertDecisionEngine()

    decision = engine.evaluate(
        observation(OccupantClass.UNKNOWN, 0.42),
        locked_vehicle_state(),
        evaluated_at=NOW,
    )

    assert decision.outcome is DecisionOutcome.WARNING
    assert decision.alert_type is AlertType.UNKNOWN_OCCUPANT
    assert decision.severity is AlertSeverity.MEDIUM
    assert decision.reason == "탑승자 분류가 불확실해 확인이 필요합니다."


def test_ut_003_low_confidence_child_observation_requests_confirmation() -> None:
    engine = AlertDecisionEngine()

    decision = engine.evaluate(
        observation(OccupantClass.CHILD, 0.52),
        locked_vehicle_state(),
        evaluated_at=NOW,
    )

    assert decision.outcome is DecisionOutcome.WARNING
    assert decision.alert_type is AlertType.LOW_CONFIDENCE_OCCUPANT
    assert decision.severity is AlertSeverity.MEDIUM
    assert decision.reason == "탑승자 감지 신뢰도가 낮아 안전 상태로 확정할 수 없습니다."


def test_ut_004_stale_sensor_data_creates_health_warning() -> None:
    engine = AlertDecisionEngine(max_observation_age=timedelta(seconds=30))

    decision = engine.evaluate(
        observation(OccupantClass.NONE, 0.98, observed_at=NOW - timedelta(minutes=2)),
        locked_vehicle_state(),
        evaluated_at=NOW,
    )

    assert decision.outcome is DecisionOutcome.WARNING
    assert decision.alert_type is AlertType.SYSTEM_HEALTH
    assert decision.severity is AlertSeverity.MEDIUM
    assert decision.reason == "탑승자 감지 데이터가 오래되어 실내가 비어 있다고 판단할 수 없습니다."


def test_no_occupant_detected_with_fresh_high_confidence_data_is_safe() -> None:
    engine = AlertDecisionEngine()

    decision = engine.evaluate(
        observation(OccupantClass.NONE, 0.97),
        locked_vehicle_state(),
        evaluated_at=NOW,
    )

    assert decision.outcome is DecisionOutcome.NO_ALERT
    assert decision.alert_type is AlertType.NONE
    assert decision.severity is AlertSeverity.NONE
    assert decision.reason == "신뢰 가능한 최신 감지 결과에서 탑승자가 감지되지 않았습니다."

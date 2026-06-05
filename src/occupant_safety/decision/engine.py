from dataclasses import dataclass
from datetime import datetime, timedelta

from occupant_safety.decision.models import AlertDecision, AlertSeverity, AlertType, DecisionOutcome
from occupant_safety.detection.models import OccupantClass, OccupantObservation
from occupant_safety.vehicle.models import VehicleState


@dataclass(frozen=True, kw_only=True)
class AlertDecisionEngine:
    child_confidence_threshold: float = 0.8
    pet_confidence_threshold: float = 0.75
    low_confidence_threshold: float = 0.6
    hot_cabin_threshold_celsius: float = 32.0
    max_observation_age: timedelta = timedelta(seconds=60)

    def __post_init__(self) -> None:
        for name, value in (
            ("child_confidence_threshold", self.child_confidence_threshold),
            ("pet_confidence_threshold", self.pet_confidence_threshold),
            ("low_confidence_threshold", self.low_confidence_threshold),
        ):
            if not 0.0 <= value <= 1.0:
                msg = f"{name} must be between 0.0 and 1.0"
                raise ValueError(msg)
        if self.max_observation_age <= timedelta(0):
            msg = "max_observation_age must be positive"
            raise ValueError(msg)

    def evaluate(
        self,
        observation: OccupantObservation,
        vehicle_state: VehicleState,
        *,
        evaluated_at: datetime,
    ) -> AlertDecision:
        if self._is_stale(observation, evaluated_at):
            return self._decision(
                outcome=DecisionOutcome.WARNING,
                alert_type=AlertType.SYSTEM_HEALTH,
                severity=AlertSeverity.MEDIUM,
                reason="탑승자 감지 데이터가 오래되어 실내가 비어 있다고 판단할 수 없습니다.",
                observation=observation,
                vehicle_state=vehicle_state,
                evaluated_at=evaluated_at,
            )

        if not vehicle_state.is_risky_unattended_state:
            return self._decision(
                outcome=DecisionOutcome.NO_ALERT,
                alert_type=AlertType.NONE,
                severity=AlertSeverity.NONE,
                reason="차량이 무인 잠금 위험 상태가 아니므로 알림을 생성하지 않습니다.",
                observation=observation,
                vehicle_state=vehicle_state,
                evaluated_at=evaluated_at,
            )

        if observation.occupant_class is OccupantClass.CHILD:
            return self._evaluate_child(observation, vehicle_state, evaluated_at)

        if observation.occupant_class is OccupantClass.PET:
            return self._evaluate_pet(observation, vehicle_state, evaluated_at)

        if observation.occupant_class is OccupantClass.UNKNOWN:
            return self._decision(
                outcome=DecisionOutcome.WARNING,
                alert_type=AlertType.UNKNOWN_OCCUPANT,
                severity=AlertSeverity.MEDIUM,
                reason="탑승자 분류가 불확실해 확인이 필요합니다.",
                observation=observation,
                vehicle_state=vehicle_state,
                evaluated_at=evaluated_at,
            )

        if observation.occupant_class is OccupantClass.NONE:
            return self._evaluate_empty_cabin(observation, vehicle_state, evaluated_at)

        return self._decision(
            outcome=DecisionOutcome.NO_ALERT,
            alert_type=AlertType.NONE,
            severity=AlertSeverity.NONE,
            reason="알림 대상 탑승자가 감지되지 않았습니다.",
            observation=observation,
            vehicle_state=vehicle_state,
            evaluated_at=evaluated_at,
        )

    def _evaluate_child(
        self,
        observation: OccupantObservation,
        vehicle_state: VehicleState,
        evaluated_at: datetime,
    ) -> AlertDecision:
        if observation.confidence >= self.child_confidence_threshold:
            return self._decision(
                outcome=DecisionOutcome.ALERT,
                alert_type=AlertType.CHILD_LEFT_IN_VEHICLE,
                severity=AlertSeverity.HIGH,
                reason="어린이 감지 신뢰도가 임계값 이상이고 차량이 위험 상태입니다.",
                observation=observation,
                vehicle_state=vehicle_state,
                evaluated_at=evaluated_at,
            )
        return self._low_confidence_decision(observation, vehicle_state, evaluated_at)

    def _evaluate_pet(
        self,
        observation: OccupantObservation,
        vehicle_state: VehicleState,
        evaluated_at: datetime,
    ) -> AlertDecision:
        if (
            observation.confidence >= self.pet_confidence_threshold
            and vehicle_state.cabin_temperature_celsius >= self.hot_cabin_threshold_celsius
        ):
            return self._decision(
                outcome=DecisionOutcome.ALERT,
                alert_type=AlertType.PET_LEFT_IN_VEHICLE,
                severity=AlertSeverity.HIGH,
                reason="애완동물 감지 신뢰도가 임계값 이상이고 실내 온도가 위험 수준입니다.",
                observation=observation,
                vehicle_state=vehicle_state,
                evaluated_at=evaluated_at,
            )
        if observation.confidence < self.pet_confidence_threshold:
            return self._low_confidence_decision(observation, vehicle_state, evaluated_at)
        return self._decision(
            outcome=DecisionOutcome.WARNING,
            alert_type=AlertType.PET_LEFT_IN_VEHICLE,
            severity=AlertSeverity.MEDIUM,
            reason="애완동물이 감지되었지만 실내 온도 위험 기준에는 도달하지 않았습니다.",
            observation=observation,
            vehicle_state=vehicle_state,
            evaluated_at=evaluated_at,
        )

    def _evaluate_empty_cabin(
        self,
        observation: OccupantObservation,
        vehicle_state: VehicleState,
        evaluated_at: datetime,
    ) -> AlertDecision:
        if observation.confidence < self.low_confidence_threshold:
            return self._low_confidence_decision(observation, vehicle_state, evaluated_at)
        return self._decision(
            outcome=DecisionOutcome.NO_ALERT,
            alert_type=AlertType.NONE,
            severity=AlertSeverity.NONE,
            reason="신뢰 가능한 최신 감지 결과에서 탑승자가 감지되지 않았습니다.",
            observation=observation,
            vehicle_state=vehicle_state,
            evaluated_at=evaluated_at,
        )

    def _low_confidence_decision(
        self,
        observation: OccupantObservation,
        vehicle_state: VehicleState,
        evaluated_at: datetime,
    ) -> AlertDecision:
        return self._decision(
            outcome=DecisionOutcome.WARNING,
            alert_type=AlertType.LOW_CONFIDENCE_OCCUPANT,
            severity=AlertSeverity.MEDIUM,
            reason="탑승자 감지 신뢰도가 낮아 안전 상태로 확정할 수 없습니다.",
            observation=observation,
            vehicle_state=vehicle_state,
            evaluated_at=evaluated_at,
        )

    def _is_stale(self, observation: OccupantObservation, evaluated_at: datetime) -> bool:
        return evaluated_at - observation.observed_at > self.max_observation_age

    def _decision(
        self,
        *,
        outcome: DecisionOutcome,
        alert_type: AlertType,
        severity: AlertSeverity,
        reason: str,
        observation: OccupantObservation,
        vehicle_state: VehicleState,
        evaluated_at: datetime,
    ) -> AlertDecision:
        return AlertDecision(
            outcome=outcome,
            alert_type=alert_type,
            severity=severity,
            reason=reason,
            evaluated_at=evaluated_at,
            observation_class=observation.occupant_class,
            observation_confidence=observation.confidence,
            vehicle_locked=vehicle_state.locked,
            ignition_on=vehicle_state.ignition_on,
            driver_present=vehicle_state.driver_present,
            cabin_temperature_celsius=vehicle_state.cabin_temperature_celsius,
        )

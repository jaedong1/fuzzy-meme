from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from occupant_safety.detection.models import OccupantClass


class DecisionOutcome(StrEnum):
    ALERT = "alert"
    WARNING = "warning"
    NO_ALERT = "no_alert"


class AlertType(StrEnum):
    CHILD_LEFT_IN_VEHICLE = "child_left_in_vehicle"
    PET_LEFT_IN_VEHICLE = "pet_left_in_vehicle"
    UNKNOWN_OCCUPANT = "unknown_occupant"
    LOW_CONFIDENCE_OCCUPANT = "low_confidence_occupant"
    SYSTEM_HEALTH = "system_health"
    NONE = "none"


class AlertSeverity(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    NONE = "none"


@dataclass(frozen=True, kw_only=True)
class AlertDecision:
    outcome: DecisionOutcome
    alert_type: AlertType
    severity: AlertSeverity
    reason: str
    evaluated_at: datetime
    observation_class: OccupantClass
    observation_confidence: float
    vehicle_locked: bool
    ignition_on: bool
    driver_present: bool
    cabin_temperature_celsius: float

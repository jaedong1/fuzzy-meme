from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class OccupantClass(StrEnum):
    CHILD = "child"
    PET = "pet"
    ADULT = "adult"
    UNKNOWN = "unknown"
    NONE = "none"


@dataclass(frozen=True, kw_only=True)
class OccupantObservation:
    occupant_class: OccupantClass
    confidence: float
    observed_at: datetime
    source: str

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            msg = "confidence must be between 0.0 and 1.0"
            raise ValueError(msg)
        if not self.source:
            msg = "source must not be empty"
            raise ValueError(msg)

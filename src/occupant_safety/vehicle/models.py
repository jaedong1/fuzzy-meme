from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, kw_only=True)
class VehicleState:
    ignition_on: bool
    locked: bool
    driver_present: bool
    cabin_temperature_celsius: float
    timestamp: datetime

    @property
    def is_risky_unattended_state(self) -> bool:
        return self.locked and not self.ignition_on and not self.driver_present

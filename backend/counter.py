"""Hysteresis Finite State Machine for robust repetition counting.
Report reference: §5.1.6 Deterministic Repetition Counting and Hysteresis
"""
from dataclasses import dataclass, field
from enum import Enum


class RepState(Enum):
    UP = "UP"
    DOWN = "DOWN"


@dataclass
class HysteresisFSM:
    """Dual-threshold FSM to count reps while ignoring jitter.
    
    A rep is counted only when:
      1. Angle drops below `down_thresh` (entering DOWN state)
      2. Angle rises above `up_thresh`   (returning to UP state)
    
    This prevents false counts from small oscillations near a threshold.
    """
    up_thresh: float = 160.0
    down_thresh: float = 90.0
    state: RepState = field(default=RepState.UP)
    reps: int = 0
    min_angle: float = 180.0
    max_angle: float = 0.0

    def __post_init__(self):
        if self.down_thresh >= self.up_thresh:
            raise ValueError(
                f"down_thresh ({self.down_thresh}) must be < up_thresh ({self.up_thresh})"
            )

    def update(self, angle: float) -> int:
        """Feed one joint angle. Returns current rep count."""
        self.min_angle = min(self.min_angle, angle)
        self.max_angle = max(self.max_angle, angle)

        if self.state == RepState.UP and angle < self.down_thresh:
            self.state = RepState.DOWN
        elif self.state == RepState.DOWN and angle > self.up_thresh:
            self.state = RepState.UP
            self.reps += 1

        return self.reps

    def reset(self):
        self.state = RepState.UP
        self.reps = 0
        self.min_angle = 180.0
        self.max_angle = 0.0

    @property
    def range_of_motion(self) -> float:
        """ROM = max_angle - min_angle observed so far."""
        return self.max_angle - self.min_angle
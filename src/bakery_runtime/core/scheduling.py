"""
Scheduling policies for inference orchestration.

Uses structural typing (Protocol) — any object with a should_run(frame_id) → bool
method is a valid schedule. Consistent with the LensStrategy protocol pattern.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class SchedulePolicy(Protocol):
    """
    Determines whether a model should run on a given frame.

    Think of this as a gate: the ScheduledModel proxy asks the policy
    before deciding to run inference or return cached results.
    """

    def should_run(self, frame_id: int) -> bool:
        """Return True if inference should run for this frame."""
        ...


@dataclass(frozen=True)
class FixedInterval:
    """
    Run inference every N frames.

    This is the default scheduling policy. frame_id 0 always runs.

    Example:
        >>> schedule = FixedInterval(interval=5)
        >>> [schedule.should_run(i) for i in range(11)]
        [True, False, False, False, False, True, False, False, False, False, True]
    """

    interval: int = 5

    def __post_init__(self) -> None:
        if self.interval < 1:
            raise ValueError(f"Interval must be >= 1, got {self.interval}")

    def should_run(self, frame_id: int) -> bool:
        return frame_id % self.interval == 0

    def manifest_params(self) -> dict[str, Any]:
        """Serializable params for manifest export."""
        return {"interval": self.interval}


@dataclass(frozen=True)
class AlwaysRun:
    """
    Run inference on every frame. No caching.

    Useful for pose estimation which needs every-frame results,
    or for debugging/benchmarking.
    """

    def should_run(self, frame_id: int) -> bool:
        return True

    def manifest_params(self) -> dict[str, Any]:
        """Serializable params for manifest export."""
        return {}

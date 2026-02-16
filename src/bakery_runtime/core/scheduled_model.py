"""
ScheduledModel — Transparent caching proxy for model inference.

Implements the Proxy pattern: wraps a ProcessingBackend and transparently
caches postprocessed results based on a SchedulePolicy. The caller
never knows if inference actually ran — like a JPA lazy-loaded entity.

Accepts any ProcessingBackend (has infer_tensor + postprocess + get_input_shape).
ModelInstance satisfies this protocol. So does any MockModelInstance in tests.

Usage:
    >>> scheduled = ScheduledModel(seg_engine, FixedInterval(5))
    >>> result = scheduled.infer(tensor, metadata, frame_id=0)  # runs; result.did_run is True
    >>> result = scheduled.infer(tensor, metadata, frame_id=1)  # cached; result.did_run is False
    >>> result = scheduled.infer(tensor, metadata, frame_id=5)  # runs; result.did_run is True
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, TYPE_CHECKING

import numpy as np

from bakery_runtime.core.protocols import ProcessingBackend
from bakery_runtime.processing.image import PreprocessMetadata
from bakery_runtime.processing.postprocessors import SegmentationDecoded, PoseDecoded

if TYPE_CHECKING:
    from bakery_runtime.core.scheduling import SchedulePolicy

DecodedOutput = SegmentationDecoded | PoseDecoded
PreprocessMetadataLike = PreprocessMetadata | dict[str, object]


@dataclass(frozen=True)
class ScheduledInferResult:
    """
    Value object returned by ScheduledModel.infer().

    Carries the postprocessed output alongside provenance metadata:
    - `output`: Postprocessed model result (SegmentationDecoded, PoseDecoded, or any backend output).
    - `source_frame_id`: The frame at which this output was computed. May differ from the
      current frame_id when returning a cached result.
    - `did_run`: True if fresh inference ran this call; False if cached result was returned.
      Prefer `did_run` over `(source_frame_id == frame_id)` — the latter breaks for
      non-monotonic frame sequences (loops, replays).
    """

    output: DecodedOutput
    source_frame_id: int
    did_run: bool


class ScheduledModel:
    """
    Transparent caching proxy over a ProcessingBackend.

    Wraps the infer cycle with a SchedulePolicy.
    When the policy says "skip", returns the last cached output.
    When the policy says "run" (or no cache exists), runs fresh inference.

    The caller never checks the schedule — it just calls .infer() and
    gets results. The proxy is invisible.
    """

    __slots__ = ("_instance", "_schedule", "_cached_output", "_cached_frame_id")

    def __init__(self, instance: ProcessingBackend, schedule: SchedulePolicy) -> None:
        self._instance = instance
        self._schedule = schedule
        self._cached_output: Optional[DecodedOutput] = None
        self._cached_frame_id: int = -1

    def infer(
        self,
        tensor: np.ndarray,
        metadata: PreprocessMetadataLike,
        frame_id: int,
    ) -> ScheduledInferResult:
        """
        Run inference or return cached results.

        Calls instance.infer_tensor() then instance.postprocess().
        No hasattr checks — ProcessingBackend guarantees both methods.

        Args:
            tensor: Preprocessed tensor [1, 3, H, W]
            metadata: PreprocessMetadata (ratio, pad_w, pad_h, ...)
            frame_id: Current frame number

        Returns:
            ScheduledInferResult with output, source_frame_id, and did_run flag.
            Use result.did_run to determine if fresh inference ran — do not compare
            source_frame_id == frame_id, which breaks for non-monotonic frame sequences.
        """
        if self._cached_output is None or self._schedule.should_run(frame_id):
            raw_outputs = self._instance.infer_tensor(tensor)
            self._cached_output = self._instance.postprocess(raw_outputs, metadata)
            self._cached_frame_id = frame_id
            return ScheduledInferResult(
                output=self._cached_output,
                source_frame_id=self._cached_frame_id,
                did_run=True,
            )

        return ScheduledInferResult(
            output=self._cached_output,
            source_frame_id=self._cached_frame_id,
            did_run=False,
        )

    def get_input_shape(self) -> Tuple[int, int]:
        """Return the model's input resolution (H, W).

        Preferred over .instance.get_input_shape() in orchestration code —
        keeps the proxy opaque for routine configuration queries.
        """
        return self._instance.get_input_shape()

    def reset(self) -> None:
        """Clear cached output. Useful for scene changes."""
        self._cached_output = None
        self._cached_frame_id = -1

    @property
    def instance(self) -> ProcessingBackend:
        """Access the underlying model backend.

        Retained for advanced use cases (benchmarking, introspection).
        Prefer get_input_shape() over .instance.get_input_shape() in
        orchestration code.
        """
        return self._instance

    @property
    def schedule(self) -> SchedulePolicy:
        """Current scheduling policy."""
        return self._schedule

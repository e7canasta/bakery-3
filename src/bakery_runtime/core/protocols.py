"""
Protocols for inference backends and processing backends.

Two explicit tiers replace the old hasattr duck-typing:

  InferenceBackend  — raw engine contract (OpenVINOEngine, future ONNX/TRT)
                      Only knows about tensors. No postprocessing.

  ProcessingBackend — full-cycle model contract (ModelInstance)
                      Extends InferenceBackend with postprocessing.
                      ScheduledModel wraps this tier exclusively.

Both are @runtime_checkable so isinstance() works in tests.
"""

from __future__ import annotations

from typing import Dict, Protocol, Tuple, runtime_checkable, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from bakery_runtime.processing.image import PreprocessMetadata
    from bakery_runtime.processing.postprocessors import SegmentationDecoded, PoseDecoded


@runtime_checkable
class InferenceBackend(Protocol):
    """
    Raw engine contract.

    Implemented by: OpenVINOEngine, future ONNXEngine, TRTEngine.
    NOT the right type for ScheduledModel — use ProcessingBackend for that.
    """

    def infer_tensor(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """Run inference on preprocessed tensor [1, 3, H, W]."""
        ...

    def get_input_shape(self) -> Tuple[int, int]:
        """Get model input resolution (H, W)."""
        ...


@runtime_checkable
class ProcessingBackend(Protocol):
    """
    Full-cycle model contract.

    Implemented by: ModelInstance.
    Wrapped by: ScheduledModel.

    Any object with these three methods satisfies this protocol —
    including test doubles (MockModelInstance).
    """

    def infer_tensor(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """Run raw inference on preprocessed tensor [1, 3, H, W]."""
        ...

    def postprocess(
        self,
        raw_outputs: Dict[str, np.ndarray],
        metadata: "PreprocessMetadata | dict",
    ) -> "SegmentationDecoded | PoseDecoded":
        """Decode raw outputs into typed decoded output."""
        ...

    def get_input_shape(self) -> Tuple[int, int]:
        """Get model input resolution (H, W)."""
        ...

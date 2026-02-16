"""
Bakery Runtime - Model Inference Abstraction Layer.
====================================================

The "mecánico" (mechanic) — takes model artifacts from the catalog,
compiles them for the target device, and delivers ready-to-use instances.

Usage:
    from bakery_runtime import ModelInstance, Device
    from bakery_runtime import DualModelInference
    from bakery_runtime.filtering import FilterPolicy

    # Single model
    instance = ModelInstance.from_info(model_info, device=Device.GPU)
    outputs = instance.infer(tensor)

    # Dual-model orchestration
    inference = DualModelInference.from_instances(seg_instance, pose_instance)
    output = inference.process(image, frame_id=0)
"""

import warnings

from bakery_runtime.model_instance import ModelInstance, Device
from bakery_runtime.benchmark import BenchmarkRunner, BenchmarkResult, CPUMonitor
from bakery_runtime.filtering import FilterPolicy
from bakery_runtime.core import (
    DualModelInference,
    ScheduledModel,
    ScheduledInferResult,
    SegmentationOutput,
    PoseOutput,
    DualInferenceOutput,
    InferenceMetadata,
    FixedInterval,
    AlwaysRun,
    InferenceBackend,
    ProcessingBackend,
    PipelineManifest,
    ModelManifest,
    # ScheduledStage and StageDecoded are intentionally NOT exported here.
    # They are internal foundations for NModelInference (see NMODEL-DESIGN.md).
    # Import directly from bakery_runtime.core.stages when needed.
)
from bakery_runtime.processing.image import PreprocessResult, PreprocessMetadata
from bakery_runtime.processing.postprocessors import (
    Postprocessor,
    OutputSpec,
    SegmentationPostprocessor,
    PosePostprocessor,
)

__all__ = [
    "ModelInstance",
    "Device",
    "FilterPolicy",
    "BenchmarkRunner",
    "BenchmarkResult",
    "CPUMonitor",
    # Core orchestration
    "DualModelInference",
    "ScheduledModel",
    "ScheduledInferResult",
    "SegmentationOutput",
    "PoseOutput",
    "DualInferenceOutput",
    "InferenceMetadata",
    "FixedInterval",
    "AlwaysRun",
    # Protocols
    "InferenceBackend",
    "ProcessingBackend",
    # Manifest (pipeline introspection)
    "PipelineManifest",
    # Preprocessing
    "PreprocessResult",
    "PreprocessMetadata",
    # Postprocessors
    "Postprocessor",
    "OutputSpec",
    "SegmentationPostprocessor",
    "PosePostprocessor",
    # NOTE: ScheduledStage and StageDecoded are NOT in __all__.
    # They live in bakery_runtime.core.stages and are internal until
    # NModelInference is ready. See ADR-006.
]

STABILITY_MATRIX = {
    "stable": tuple(__all__),
    "experimental": (
        "NModelInference",  # internal module path: bakery_runtime.core.nmodel_inference
    ),
    "internal": (
        "ScheduledStage",  # bakery_runtime.core.stages
        "StageDecoded",  # bakery_runtime.core.stages
        "SegmentationDecoded",  # deprecated legacy root import
        "PoseDecoded",  # deprecated legacy root import
    ),
}

_DEPRECATION_WARNING_RELEASE = "2026.02"
_DEPRECATION_REMOVAL_TARGET_RELEASE = "2026.06"
_DEPRECATED_ROOT_IMPORTS = {
    "SegmentationDecoded": (
        "bakery_runtime.processing.postprocessors",
        "SegmentationDecoded",
    ),
    "PoseDecoded": (
        "bakery_runtime.processing.postprocessors",
        "PoseDecoded",
    ),
}


def _warn_deprecated_root_import(name: str, target_module: str, target_symbol: str) -> None:
    warnings.warn(
        f"Importing {name} from bakery_runtime is deprecated since {_DEPRECATION_WARNING_RELEASE} "
        f"and will be removed no earlier than {_DEPRECATION_REMOVAL_TARGET_RELEASE}. "
        f"Use: from {target_module} import {target_symbol}",
        DeprecationWarning,
        stacklevel=3,
    )


def __getattr__(name: str):
    """Provide deprecation path for legacy root-level internal DTO imports."""
    if name in _DEPRECATED_ROOT_IMPORTS:
        target_module, target_symbol = _DEPRECATED_ROOT_IMPORTS[name]
        _warn_deprecated_root_import(name, target_module, target_symbol)
        module = __import__(target_module, fromlist=[target_symbol])
        return getattr(module, target_symbol)

    raise AttributeError(f"module 'bakery_runtime' has no attribute '{name}'")

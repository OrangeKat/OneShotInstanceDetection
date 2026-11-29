"""The one-shot instance pipeline: detect, describe, and match."""

from osid.model.descriptor import DinoV3Descriptor
from osid.model.detector import (
    Detections,
    KeypointDetector,
    LightGlueDetector,
    make_detector,
)
from osid.model.matcher import (
    Association,
    CosineMatcher,
    Geometry,
    MatcherResult,
    RejectionDecision,
    RejectionPolicy,
    detection_confidence,
)
from osid.model.pipeline import ImageFeatures, InstancePipeline, PipelineResult

__all__ = [
    "Association",
    "CosineMatcher",
    "Detections",
    "DinoV3Descriptor",
    "Geometry",
    "ImageFeatures",
    "InstancePipeline",
    "KeypointDetector",
    "LightGlueDetector",
    "MatcherResult",
    "PipelineResult",
    "RejectionDecision",
    "RejectionPolicy",
    "detection_confidence",
    "make_detector",
]

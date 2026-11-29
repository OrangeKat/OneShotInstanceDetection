"""End-to-end one-shot instance pipeline.

The pipeline composes three independently testable stages:

1. :mod:`osid.model.detector` detects keypoints per image.
2. :mod:`osid.model.descriptor` describes those keypoints with frozen DINOv3.
3. :mod:`osid.model.matcher` associates descriptors and estimates a homography.

Only the pipeline knows how the stages fit together. This keeps each component
replaceable and measurable on its own.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from osid.model.descriptor import DinoV3Descriptor
from osid.model.detector import KeypointDetector, make_detector
from osid.model.matcher import (
    CosineMatcher,
    MatcherResult,
    RejectionPolicy,
    detection_confidence,
)

__all__ = ["ImageFeatures", "InstancePipeline", "PipelineResult"]


@dataclass(frozen=True)
class ImageFeatures:
    """Per-image detector and descriptor output.

    Attributes:
        keypoints: ``(N, 2)`` keypoints in original pixels.
        keypoint_scores: ``(N,)`` detector confidence.
        descriptors: ``(N, D)`` L2-normalized descriptors.
        image_shape: ``(height, width)`` of the source image.
        detect_ms: Detector time in milliseconds.
        describe_ms: Descriptor time in milliseconds.
    """

    keypoints: np.ndarray
    keypoint_scores: np.ndarray
    descriptors: np.ndarray
    image_shape: tuple[int, int]
    detect_ms: float = 0.0
    describe_ms: float = 0.0


@dataclass(frozen=True)
class PipelineResult:
    """Full reference-to-query pipeline result.

    Attributes:
        keypoints0: Reference keypoints, shape ``(N, 2)``.
        keypoints1: Query keypoints, shape ``(M, 2)``.
        keypoint_scores0: Reference detector scores.
        keypoint_scores1: Query detector scores.
        matches: Matched ``(reference_index, query_index)`` pairs.
        scores: Descriptor similarity per match.
        homography: Reference-to-query homography, or ``None``.
        inlier_mask: Boolean RANSAC mask aligned with ``matches``.
        match_count: Number of descriptor-space matches.
        inlier_count: Number of RANSAC inliers.
        predicted_box: Axis-aligned query box, or ``None``.
        accepted: Whether the rejection policy accepted the prediction.
        rejection_reason: Rejection reason, or ``None`` when accepted.
        confidence: Detection ranking score.
        telemetry: Per-sample stage timings and configuration for analysis.
    """

    keypoints0: np.ndarray
    keypoints1: np.ndarray
    keypoint_scores0: np.ndarray
    keypoint_scores1: np.ndarray
    matches: tuple[tuple[int, int], ...]
    scores: tuple[float, ...]
    homography: np.ndarray | None
    inlier_mask: np.ndarray | None
    match_count: int
    inlier_count: int
    predicted_box: tuple[float, float, float, float] | None
    accepted: bool = True
    rejection_reason: str | None = None
    confidence: float = 0.0
    telemetry: dict[str, object] = field(default_factory=dict)


class InstancePipeline:
    """Compose detection, description, matching, and box prediction.

    Attributes:
        name: Pipeline name.
        detector: Keypoint detector.
        descriptor: DINOv3 descriptor extractor.
        matcher: Cosine matcher and robust geometry estimator.
    """

    def __init__(
        self,
        *,
        detector: str = "superpoint",
        max_keypoints: int = 2048,
        detector_resize: int = 1024,
        descriptor_model: str = "vit_base_patch16_dinov3",
        descriptor_image_size: int = 1280,
        descriptor_layers: Sequence[int] | int = (6, 9),
        debias_components: int = 4,
        descriptor_fusion: str = "mean",
        descriptor_channel_standardize: bool = False,
        descriptor_context_radius: int = 0,
        descriptor_context_mode: str = "mean",
        descriptor_autocast: bool = True,
        matcher_mode: str = "many",
        matcher_top_k: int = 5,
        matcher_ratio: float | None = None,
        matcher_margin: float = 0.0,
        matcher_min_similarity: float = 0.4,
        ransac_threshold: float = 3.0,
        ransac_method: str = "usac_magsac",
        local_optimization: bool = True,
        local_optimization_iters: int = 3,
        max_candidates: int | None = None,
        rejection: RejectionPolicy | None = RejectionPolicy(),
        reference_cache_size: int = 32,
        device: str | None = None,
        pretrained: bool = True,
        seed: int = 0,
    ) -> None:
        """Build the full pipeline.

        Args:
            detector: ``"superpoint"`` or ``"aliked"``. SuperPoint is the default.
            max_keypoints: Keypoint budget per image.
            detector_resize: Long-side size for learned detectors.
            descriptor_model: timm DINOv3 model name.
            descriptor_image_size: Long-side DINOv3 input size.
            descriptor_layers: Transformer blocks to fuse.
            debias_components: Positional PCA components to remove.
            descriptor_fusion: ``"mean"`` or ``"concat"`` across layers.
            descriptor_channel_standardize: Standardize each feature channel
                spatially before token normalization.
            descriptor_context_radius: Token-neighborhood radius per keypoint.
            descriptor_context_mode: ``"mean"`` or ``"center_mean"``.
            descriptor_autocast: Use bfloat16 autocast on CUDA for DINOv3.
            matcher_mode: ``"mutual"`` or ``"many"``.
            matcher_top_k: Candidate count per keypoint in ``"many"`` mode.
            matcher_ratio: Optional cosine best/second threshold.
            matcher_margin: Optional minimum cosine gap.
            matcher_min_similarity: Minimum accepted cosine similarity.
            ransac_threshold: RANSAC reprojection threshold in pixels.
            ransac_method: Robust estimator name.
            local_optimization: Refit and reclassify inliers after RANSAC.
            local_optimization_iters: Maximum local-refinement iterations.
            max_candidates: Maximum many-to-many candidate matches passed to
                RANSAC, or ``None`` for no cap.
            rejection: Post-RANSAC acceptance policy, or ``None`` to disable.
            reference_cache_size: Maximum number of reference feature sets to
                cache; 0 disables caching.
            device: Torch device, or ``None`` for automatic selection.
            pretrained: Load pretrained DINOv3 weights.
            seed: Deterministic seed for descriptor debiasing.
        """
        self.detector: KeypointDetector = make_detector(
            detector,
            max_keypoints=max_keypoints,
            detector_resize=detector_resize,
            device=device,
        )
        self.descriptor = DinoV3Descriptor(
            model_name=descriptor_model,
            pretrained=pretrained,
            image_size=descriptor_image_size,
            layers=descriptor_layers,
            debias_components=debias_components,
            fusion=descriptor_fusion,
            channel_standardize=descriptor_channel_standardize,
            context_radius=descriptor_context_radius,
            context_mode=descriptor_context_mode,
            autocast=descriptor_autocast,
            device=device,
            seed=seed,
        )
        self.matcher = CosineMatcher(
            mode=matcher_mode,
            top_k=matcher_top_k,
            ratio=matcher_ratio,
            min_margin=matcher_margin,
            min_similarity=matcher_min_similarity,
            ransac_threshold=ransac_threshold,
            ransac_method=ransac_method,
            local_optimization=local_optimization,
            local_optimization_iters=local_optimization_iters,
            max_candidates=max_candidates,
        )
        self.rejection = rejection
        self.reference_cache_size = reference_cache_size
        self._reference_cache: OrderedDict[str, ImageFeatures] = OrderedDict()
        self.name = f"osid_dinov3_{detector}"

    def extract(self, image: np.ndarray) -> ImageFeatures:
        """Detect and describe one image.

        Args:
            image: RGB image.

        Returns:
            Keypoints, detector scores, descriptors, and stage timings.
        """
        start = time.perf_counter()
        detections = self.detector.detect(image)
        detect_ms = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        descriptors = self.descriptor.describe(image, detections.keypoints)
        describe_ms = (time.perf_counter() - start) * 1000.0

        return ImageFeatures(
            keypoints=detections.keypoints,
            keypoint_scores=detections.scores,
            descriptors=descriptors,
            image_shape=image.shape[:2],
            detect_ms=detect_ms,
            describe_ms=describe_ms,
        )

    def match(self, reference: np.ndarray, query: np.ndarray) -> PipelineResult:
        """Match a reference crop against a query image.

        Args:
            reference: RGB reference crop.
            query: RGB query image.

        Returns:
            Matches, homography, rejection decision, and the projected box.
        """
        reference_features, cache_hit = self._get_reference_features(reference)
        query_features = self.extract(query)
        return self.match_features(
            reference_features,
            query_features,
            reference_cache_hit=cache_hit,
        )

    def clear_reference_cache(self) -> None:
        """Clear cached reference feature sets."""
        self._reference_cache.clear()

    def _get_reference_features(
        self,
        reference: np.ndarray,
    ) -> tuple[ImageFeatures, bool]:
        """Return reference features and whether the LRU cache was hit.

        Args:
            reference: RGB reference crop.

        Returns:
            Reference features and a cache-hit flag.
        """
        if self.reference_cache_size <= 0:
            return self.extract(reference), False
        key = self._image_key(reference)
        cached = self._reference_cache.get(key)
        if cached is not None:
            self._reference_cache.move_to_end(key)
            return cached, True

        features = self.extract(reference)
        self._reference_cache[key] = features
        self._reference_cache.move_to_end(key)
        if len(self._reference_cache) > self.reference_cache_size:
            self._reference_cache.popitem(last=False)
        return features, False

    def _image_key(self, image: np.ndarray) -> str:
        """Build a cheap content fingerprint for reference caching.

        Args:
            image: RGB image.

        Returns:
            A string key containing image shape, dtype, and a BLAKE2 digest.
        """
        digest = hashlib.blake2b(image.tobytes(), digest_size=16).hexdigest()
        return f"{image.shape}:{image.dtype}:{digest}"

    def match_features(
        self,
        reference_features: ImageFeatures,
        query_features: ImageFeatures,
        reference_shape: tuple[int, int] | None = None,
        reference_cache_hit: bool = False,
    ) -> PipelineResult:
        """Match precomputed image features.

        This entry point lets a caller cache the reference features across many
        queries instead of running detection and description again.

        Args:
            reference_features: Precomputed reference features.
            query_features: Precomputed query features.
            reference_shape: Optional ``(height, width)`` override for the
                reference crop.
            reference_cache_hit: Whether the reference features came from cache.

        Returns:
            Matches, homography, rejection decision, telemetry, and the box.
        """
        reference_shape = reference_shape or reference_features.image_shape

        start = time.perf_counter()
        association = self.matcher.associate(
            reference_features.descriptors,
            query_features.descriptors,
        )
        associate_ms = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        geometry = self.matcher.verify(
            reference_features.keypoints,
            query_features.keypoints,
            association,
        )
        verify_ms = (time.perf_counter() - start) * 1000.0
        matching = MatcherResult(
            pairs=association.pairs,
            scores=association.scores,
            homography=geometry.homography,
            inlier_mask=geometry.inlier_mask,
            inlier_count=geometry.inlier_count,
        )

        start = time.perf_counter()
        raw_box = self._predict_box(reference_shape, matching)
        if self.rejection is None:
            accepted = raw_box is not None
            reason = None if accepted else "no_box"
            confidence = detection_confidence(
                matching,
                raw_box,
                query_features.image_shape,
            )
            box_area_ratio = 0.0
        else:
            decision = self.rejection.evaluate(
                matching,
                raw_box,
                query_features.image_shape,
            )
            accepted = decision.accepted
            reason = decision.reason
            confidence = decision.confidence
            box_area_ratio = decision.box_area_ratio
        rejection_ms = (time.perf_counter() - start) * 1000.0

        scores = np.asarray(matching.scores, dtype=np.float32)
        if matching.inlier_mask is None or len(scores) != len(matching.inlier_mask):
            inlier_scores = np.zeros((0,), dtype=np.float32)
        else:
            inlier_scores = scores[np.asarray(matching.inlier_mask, dtype=bool)]
        mean_inlier_similarity = (
            float(inlier_scores.mean()) if len(inlier_scores) else 0.0
        )
        telemetry = {
            "detector": self.detector.name,
            "descriptor_model": self.descriptor.model_name,
            "descriptor_image_size": self.descriptor.image_size,
            "descriptor_layers": list(self.descriptor.layers),
            "debias_components": self.descriptor.debias_components,
            "descriptor_fusion": self.descriptor.fusion,
            "descriptor_autocast": self.descriptor.autocast,
            "matcher_mode": self.matcher.mode,
            "matcher_top_k": self.matcher.top_k,
            "matcher_min_similarity": self.matcher.min_similarity,
            "ransac_method": self.matcher.ransac_method,
            "local_optimization": self.matcher.local_optimization,
            "local_optimization_iters": self.matcher.local_optimization_iters,
            "max_candidates": self.matcher.max_candidates,
            "reference_cache_hit": reference_cache_hit,
            "detect_ref_ms": (
                0.0 if reference_cache_hit else reference_features.detect_ms
            ),
            "describe_ref_ms": (
                0.0 if reference_cache_hit else reference_features.describe_ms
            ),
            "detect_query_ms": query_features.detect_ms,
            "describe_query_ms": query_features.describe_ms,
            "associate_ms": associate_ms,
            "verify_ms": verify_ms,
            "rejection_ms": rejection_ms,
            "keypoints_ref": int(len(reference_features.keypoints)),
            "keypoints_query": int(len(query_features.keypoints)),
            "candidate_count": int(len(matching.pairs)),
            "inlier_count": int(matching.inlier_count),
            "mean_similarity": float(scores.mean()) if len(scores) else 0.0,
            "mean_inlier_similarity": mean_inlier_similarity,
            "min_inlier_similarity": (
                float(inlier_scores.min()) if len(inlier_scores) else 0.0
            ),
            "box_area_ratio": box_area_ratio,
            "confidence": confidence,
            "accepted": accepted,
            "rejection_reason": reason,
        }
        telemetry["total_ms"] = (
            telemetry["detect_ref_ms"]
            + telemetry["describe_ref_ms"]
            + telemetry["detect_query_ms"]
            + telemetry["describe_query_ms"]
            + associate_ms
            + verify_ms
            + rejection_ms
        )
        return PipelineResult(
            keypoints0=reference_features.keypoints,
            keypoints1=query_features.keypoints,
            keypoint_scores0=reference_features.keypoint_scores,
            keypoint_scores1=query_features.keypoint_scores,
            matches=matching.pairs,
            scores=matching.scores,
            homography=matching.homography,
            inlier_mask=matching.inlier_mask,
            match_count=len(matching.pairs),
            inlier_count=matching.inlier_count,
            predicted_box=raw_box if accepted else None,
            accepted=accepted,
            rejection_reason=reason,
            confidence=confidence,
            telemetry=telemetry,
        )

    def _predict_box(
        self,
        reference_shape: tuple[int, int],
        matching: MatcherResult,
    ) -> tuple[float, float, float, float] | None:
        """Project the reference-crop corners into the query image.

        Args:
            reference_shape: ``(height, width)`` of the reference crop.
            matching: Matcher output with an optional homography.

        Returns:
            Axis-aligned ``(x1, y1, x2, y2)`` box, or ``None``.
        """
        if matching.homography is None:
            return None
        height, width = reference_shape
        corners = np.asarray(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )
        projected = cv2.perspectiveTransform(
            corners.reshape(1, -1, 2),
            matching.homography,
        ).reshape(-1, 2)
        if not np.isfinite(projected).all():
            return None
        x1, y1 = projected.min(axis=0)
        x2, y2 = projected.max(axis=0)
        if x2 <= x1 or y2 <= y1:
            return None
        return (float(x1), float(y1), float(x2), float(y2))

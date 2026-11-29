"""Benchmark adapter for the one-shot instance pipeline."""

from __future__ import annotations

import numpy as np

from osid.benchmark.matchers.base import FeatureMatcher, MatchResult
from osid.model.pipeline import InstancePipeline

__all__ = ["BenchmarkAdapter"]


class BenchmarkAdapter(FeatureMatcher):
    """Adapt :class:`InstancePipeline` to the benchmark matcher contract.

    Attributes:
        name: Benchmark model name.
        pipeline: Underlying one-shot instance pipeline.
    """

    name = "osid_dinov3"

    def __init__(
        self,
        *,
        max_keypoints: int = 2048,
        ratio: float = 0.75,
        ransac_threshold: float = 3.0,
        device: str | None = None,
        **pipeline_kwargs: object,
    ) -> None:
        """Build the pipeline behind the benchmark interface.

        Args:
            max_keypoints: Keypoint budget per image.
            ratio: Accepted for interface compatibility; the pipeline uses its
                own cosine-similarity threshold.
            ransac_threshold: RANSAC reprojection threshold in pixels.
            device: Torch device, or ``None`` for automatic selection.
            **pipeline_kwargs: Additional :class:`InstancePipeline` options.
        """
        super().__init__(
            max_keypoints=max_keypoints,
            ratio=ratio,
            ransac_threshold=ransac_threshold,
        )
        self.pipeline = InstancePipeline(
            max_keypoints=max_keypoints,
            ransac_threshold=ransac_threshold,
            device=device,
            **pipeline_kwargs,
        )
        # Expose torch modules so the benchmark parameter counter can find them.
        self._extractor = getattr(self.pipeline.detector, "_extractor", None)
        self._descriptor_model = self.pipeline.descriptor.model

    def match(self, reference: np.ndarray, query: np.ndarray) -> MatchResult:
        """Match a reference crop against a query image.

        Args:
            reference: RGB reference image.
            query: RGB query image.

        Returns:
            Benchmark match result with pipeline telemetry attached.
        """
        result = self.pipeline.match(reference, query)
        if result.inlier_mask is None:
            matches: tuple[tuple[int, int], ...] = ()
            scores: tuple[float, ...] = ()
            inlier_mask = None
        else:
            keep = np.flatnonzero(np.asarray(result.inlier_mask, dtype=bool))
            matches = tuple(result.matches[int(index)] for index in keep)
            scores = tuple(result.scores[int(index)] for index in keep)
            inlier_mask = np.ones(len(matches), dtype=bool)
        return MatchResult(
            keypoints0=result.keypoints0,
            keypoints1=result.keypoints1,
            matches=matches,
            scores=scores,
            keypoint_scores0=tuple(float(value) for value in result.keypoint_scores0),
            keypoint_scores1=tuple(float(value) for value in result.keypoint_scores1),
            homography=result.homography,
            inlier_mask=inlier_mask,
            match_count=len(matches),
            inlier_count=result.inlier_count,
            telemetry=result.telemetry,
        )

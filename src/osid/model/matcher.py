"""Descriptor association and robust geometry for the instance pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

__all__ = [
    "Association",
    "CosineMatcher",
    "Geometry",
    "MatcherResult",
    "RejectionDecision",
    "RejectionPolicy",
    "detection_confidence",
]

_RANSAC_METHODS = {
    "ransac": cv2.RANSAC,
    "usac_default": cv2.USAC_DEFAULT,
    "usac_parallel": cv2.USAC_PARALLEL,
    "usac_fast": cv2.USAC_FAST,
    "usac_accurate": cv2.USAC_ACCURATE,
    "usac_prosac": cv2.USAC_PROSAC,
    "usac_magsac": cv2.USAC_MAGSAC,
}


@dataclass(frozen=True)
class Association:
    """Descriptor-space correspondences.

    Attributes:
        pairs: ``(reference_index, query_index)`` pairs.
        scores: Cosine similarity for each pair.
    """

    pairs: tuple[tuple[int, int], ...]
    scores: tuple[float, ...]


@dataclass(frozen=True)
class Geometry:
    """Robust geometric verification result.

    Attributes:
        homography: Reference-to-query homography, or ``None``.
        inlier_mask: Boolean mask aligned with the association pairs.
        inlier_count: Number of RANSAC inliers.
    """

    homography: np.ndarray | None
    inlier_mask: np.ndarray | None
    inlier_count: int


@dataclass(frozen=True)
class MatcherResult:
    """Complete output of descriptor association plus geometry.

    Attributes:
        pairs: Matched ``(reference_index, query_index)`` pairs.
        scores: Cosine similarity for each pair.
        homography: Reference-to-query homography, or ``None``.
        inlier_mask: Boolean mask aligned with ``pairs``.
        inlier_count: Number of RANSAC inliers.
    """

    pairs: tuple[tuple[int, int], ...]
    scores: tuple[float, ...]
    homography: np.ndarray | None
    inlier_mask: np.ndarray | None
    inlier_count: int


@dataclass(frozen=True)
class RejectionDecision:
    """Post-RANSAC acceptance decision.

    Attributes:
        accepted: Whether the match should produce a detection.
        reason: Rejection reason, or ``None`` when accepted.
        inlier_count: Number of RANSAC inliers.
        mean_inlier_similarity: Mean cosine score of inlier matches.
        box_area_ratio: Predicted box area divided by the query image area.
        confidence: Ranking score for accepted detections.
    """

    accepted: bool
    reason: str | None
    inlier_count: int
    mean_inlier_similarity: float
    box_area_ratio: float
    confidence: float


def detection_confidence(
    matching: MatcherResult,
    box: tuple[float, float, float, float] | None,
    query_shape: tuple[int, int],
) -> float:
    """Score a detection by support, similarity, and box plausibility.

    Args:
        matching: Descriptor association and geometry.
        box: Predicted query box, or ``None``.
        query_shape: ``(height, width)`` of the query image.

    Returns:
        A non-negative ranking score; zero when no usable box exists.
    """
    if box is None:
        return 0.0
    similarity = max(0.0, _mean_inlier_similarity(matching))
    area_ratio = _box_area_ratio(box, query_shape)
    plausibility = max(0.0, 1.0 - min(area_ratio, 1.0))
    return float(matching.inlier_count * similarity * plausibility)


def _mean_inlier_similarity(matching: MatcherResult) -> float:
    """Return the mean cosine score among RANSAC inliers.

    Args:
        matching: Descriptor association and geometry.

    Returns:
        Mean inlier similarity, or zero when no inliers exist.
    """
    scores = np.asarray(matching.scores, dtype=np.float32)
    if matching.inlier_mask is None or len(scores) != len(matching.inlier_mask):
        return 0.0
    inlier_scores = scores[np.asarray(matching.inlier_mask, dtype=bool)]
    return float(inlier_scores.mean()) if len(inlier_scores) else 0.0


def _box_area_ratio(
    box: tuple[float, float, float, float] | None,
    query_shape: tuple[int, int],
) -> float:
    """Return predicted box area divided by query image area.

    Args:
        box: Predicted query box, or ``None``.
        query_shape: ``(height, width)`` of the query image.

    Returns:
        Box area ratio, or zero when no box exists.
    """
    if box is None:
        return 0.0
    query_area = max(1.0, float(query_shape[0] * query_shape[1]))
    box_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    return box_area / query_area


@dataclass(frozen=True)
class RejectionPolicy:
    """Training-free confidence gate for one-shot detection.

    Attributes:
        min_inliers: Minimum number of RANSAC inliers.
        min_mean_inlier_similarity: Minimum mean cosine score among inliers.
        max_box_area_ratio: Maximum predicted box area divided by query area.
        min_confidence: Minimum detection confidence after the other checks.
    """

    min_inliers: int = 7
    min_mean_inlier_similarity: float = 0.45
    max_box_area_ratio: float = 1.0
    min_confidence: float = 10.0

    def __post_init__(self) -> None:
        """Validate threshold values.

        Raises:
            ValueError: If a threshold is invalid.
        """
        if self.min_inliers < 0:
            raise ValueError("min_inliers must be non-negative")
        if not 0.0 <= self.min_mean_inlier_similarity <= 1.0:
            raise ValueError("min_mean_inlier_similarity must be in [0, 1]")
        if self.max_box_area_ratio <= 0.0:
            raise ValueError("max_box_area_ratio must be positive")
        if self.min_confidence < 0.0:
            raise ValueError("min_confidence must be non-negative")

    def evaluate(
        self,
        matching: MatcherResult,
        box: tuple[float, float, float, float] | None,
        query_shape: tuple[int, int],
    ) -> RejectionDecision:
        """Decide whether a match is trustworthy enough to report.

        Args:
            matching: Descriptor association and geometry.
            box: Predicted query box, or ``None``.
            query_shape: ``(height, width)`` of the query image.

        Returns:
            Acceptance decision and the features used to make it.
        """
        mean_similarity = _mean_inlier_similarity(matching)
        box_area_ratio = _box_area_ratio(box, query_shape)
        confidence = detection_confidence(matching, box, query_shape)

        if box is None:
            return RejectionDecision(
                accepted=False,
                reason="no_box",
                inlier_count=matching.inlier_count,
                mean_inlier_similarity=mean_similarity,
                box_area_ratio=box_area_ratio,
                confidence=confidence,
            )
        if matching.inlier_count < self.min_inliers:
            return RejectionDecision(
                accepted=False,
                reason="too_few_inliers",
                inlier_count=matching.inlier_count,
                mean_inlier_similarity=mean_similarity,
                box_area_ratio=box_area_ratio,
                confidence=confidence,
            )
        if mean_similarity < self.min_mean_inlier_similarity:
            return RejectionDecision(
                accepted=False,
                reason="low_inlier_similarity",
                inlier_count=matching.inlier_count,
                mean_inlier_similarity=mean_similarity,
                box_area_ratio=box_area_ratio,
                confidence=confidence,
            )
        if box_area_ratio > self.max_box_area_ratio:
            return RejectionDecision(
                accepted=False,
                reason="implausible_box",
                inlier_count=matching.inlier_count,
                mean_inlier_similarity=mean_similarity,
                box_area_ratio=box_area_ratio,
                confidence=confidence,
            )
        if confidence < self.min_confidence:
            return RejectionDecision(
                accepted=False,
                reason="low_confidence",
                inlier_count=matching.inlier_count,
                mean_inlier_similarity=mean_similarity,
                box_area_ratio=box_area_ratio,
                confidence=confidence,
            )
        return RejectionDecision(
            accepted=True,
            reason=None,
            inlier_count=matching.inlier_count,
            mean_inlier_similarity=mean_similarity,
            box_area_ratio=box_area_ratio,
            confidence=confidence,
        )


class CosineMatcher:
    """Match normalized descriptors and estimate a homography.

    Attributes:
        mode: ``"mutual"`` for one-to-one mutual nearest neighbours or
            ``"many"`` for mutual top-k candidates.
        top_k: Candidate count per keypoint in ``"many"`` mode.
        ratio: Optional cosine best/second threshold.
        min_margin: Optional minimum best-minus-second cosine gap.
        min_similarity: Minimum accepted cosine similarity.
        ransac_threshold: RANSAC reprojection threshold in pixels.
        ransac_iters: Maximum RANSAC iterations.
        ransac_confidence: RANSAC confidence.
        ransac_method: Robust estimator name.
        local_optimization: Whether to refine inliers after RANSAC.
        local_optimization_iters: Maximum local-refinement iterations.
        max_candidates: Maximum number of candidate matches passed to RANSAC
            in ``"many"`` mode, or ``None`` for no cap.
    """

    def __init__(
        self,
        *,
        mode: str = "mutual",
        top_k: int = 5,
        ratio: float | None = None,
        min_margin: float = 0.0,
        min_similarity: float = 0.0,
        ransac_threshold: float = 3.0,
        ransac_iters: int = 2000,
        ransac_confidence: float = 0.999,
        ransac_method: str = "ransac",
        local_optimization: bool = True,
        local_optimization_iters: int = 3,
        max_candidates: int | None = None,
    ) -> None:
        """Initialize the matcher.

        Args:
            mode: ``"mutual"`` or ``"many"``.
            top_k: Candidate count per keypoint in ``"many"`` mode.
            ratio: Optional cosine best/second threshold.
            min_margin: Optional minimum best-minus-second cosine gap.
            min_similarity: Minimum accepted cosine similarity.
            ransac_threshold: RANSAC reprojection threshold in pixels.
            ransac_iters: Maximum RANSAC iterations.
            ransac_confidence: RANSAC confidence.
            ransac_method: Robust estimator name.
            local_optimization: Refit and reclassify inliers after RANSAC.
            local_optimization_iters: Maximum local-refinement iterations.
            max_candidates: Maximum number of candidate matches passed to
                RANSAC in ``"many"`` mode, or ``None`` for no cap.

        Raises:
            ValueError: If the mode, estimator, or threshold is invalid.
        """
        if mode not in {"mutual", "many"}:
            raise ValueError(f"unknown matching mode: {mode}")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if ratio is not None and ratio <= 0.0:
            raise ValueError("ratio must be positive or None")
        if min_margin < 0.0:
            raise ValueError("min_margin must be non-negative")
        if ransac_method not in _RANSAC_METHODS:
            raise ValueError(f"unknown RANSAC method: {ransac_method}")
        if local_optimization_iters < 0:
            raise ValueError("local_optimization_iters must be non-negative")
        if max_candidates is not None and max_candidates < 1:
            raise ValueError("max_candidates must be positive or None")
        self.mode = mode
        self.top_k = top_k
        self.ratio = ratio
        self.min_margin = min_margin
        self.min_similarity = min_similarity
        self.ransac_threshold = ransac_threshold
        self.ransac_iters = ransac_iters
        self.ransac_confidence = ransac_confidence
        self.ransac_method = ransac_method
        self.local_optimization = local_optimization
        self.local_optimization_iters = local_optimization_iters
        self.max_candidates = max_candidates

    def match(
        self,
        points0: np.ndarray,
        points1: np.ndarray,
        descriptors0: np.ndarray,
        descriptors1: np.ndarray,
    ) -> MatcherResult:
        """Associate descriptors and verify the resulting geometry.

        Args:
            points0: Reference keypoints, shape ``(N, 2)``.
            points1: Query keypoints, shape ``(M, 2)``.
            descriptors0: Reference descriptors, shape ``(N, D)``.
            descriptors1: Query descriptors, shape ``(M, D)``.

        Returns:
            Association pairs, scores, and the estimated homography.
        """
        association = self.associate(descriptors0, descriptors1)
        geometry = self.verify(points0, points1, association)
        return MatcherResult(
            pairs=association.pairs,
            scores=association.scores,
            homography=geometry.homography,
            inlier_mask=geometry.inlier_mask,
            inlier_count=geometry.inlier_count,
        )

    def associate(
        self,
        descriptors0: np.ndarray,
        descriptors1: np.ndarray,
    ) -> Association:
        """Match normalized descriptors without geometric verification.

        Args:
            descriptors0: Reference descriptors, shape ``(N, D)``.
            descriptors1: Query descriptors, shape ``(M, D)``.

        Returns:
            Descriptor-space correspondences.

        Raises:
            ValueError: If descriptor matrices have incompatible shapes.
        """
        desc0 = np.asarray(descriptors0, dtype=np.float32)
        desc1 = np.asarray(descriptors1, dtype=np.float32)
        if desc0.ndim != 2 or desc1.ndim != 2:
            raise ValueError("descriptors must be two-dimensional")
        if desc0.shape[1] != desc1.shape[1]:
            raise ValueError("descriptor dimensions do not match")
        if len(desc0) == 0 or len(desc1) == 0:
            return Association(pairs=(), scores=())

        similarity = desc0 @ desc1.transpose(1, 0)
        if self.mode == "mutual":
            pairs, scores = self._mutual(similarity)
        else:
            pairs, scores = self._many(similarity)
        return Association(pairs=tuple(pairs), scores=tuple(scores))

    def verify(
        self,
        points0: np.ndarray,
        points1: np.ndarray,
        association: Association,
    ) -> Geometry:
        """Estimate a homography from the association pairs.

        Args:
            points0: Reference keypoints, shape ``(N, 2)``.
            points1: Query keypoints, shape ``(M, 2)``.
            association: Descriptor-space correspondences.

        Returns:
            Homography and inlier information.
        """
        if len(association.pairs) < 4:
            return Geometry(homography=None, inlier_mask=None, inlier_count=0)

        source = np.asarray(
            [points0[index0] for index0, _ in association.pairs],
            dtype=np.float32,
        )
        target = np.asarray(
            [points1[index1] for _, index1 in association.pairs],
            dtype=np.float32,
        )
        homography, mask = cv2.findHomography(
            source,
            target,
            method=_RANSAC_METHODS[self.ransac_method],
            ransacReprojThreshold=self.ransac_threshold,
            maxIters=self.ransac_iters,
            confidence=self.ransac_confidence,
        )
        if homography is None or mask is None or not np.isfinite(homography).all():
            return Geometry(homography=None, inlier_mask=None, inlier_count=0)

        inlier_mask = mask.ravel().astype(bool)
        if self.local_optimization and self.local_optimization_iters > 0:
            homography, inlier_mask = self._refine_homography(
                source,
                target,
                homography,
                inlier_mask,
            )
        return Geometry(
            homography=homography,
            inlier_mask=inlier_mask,
            inlier_count=int(inlier_mask.sum()),
        )

    def _refine_homography(
        self,
        source: np.ndarray,
        target: np.ndarray,
        homography: np.ndarray,
        inlier_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Locally optimize a homography by refitting and reclassifying inliers.

        Args:
            source: Reference points, shape ``(N, 2)``.
            target: Query points, shape ``(N, 2)``.
            homography: Initial homography.
            inlier_mask: Initial boolean inlier mask.

        Returns:
            The best homography and aligned inlier mask found during refinement.
        """
        best_homography = homography
        best_mask = inlier_mask.astype(bool, copy=True)
        best_count = int(best_mask.sum())
        best_errors = self._reprojection_errors(source, target, best_homography)

        for _ in range(self.local_optimization_iters):
            if best_count < 4:
                break
            refined, _ = cv2.findHomography(
                source[best_mask],
                target[best_mask],
                method=0,
            )
            if refined is None or not np.isfinite(refined).all():
                break
            errors = self._reprojection_errors(source, target, refined)
            if errors is None:
                break

            candidate_mask = errors <= self.ransac_threshold
            candidate_count = int(candidate_mask.sum())
            candidate_error = (
                float(np.median(errors[candidate_mask]))
                if candidate_count
                else float("inf")
            )
            best_error = (
                float(np.median(best_errors[best_mask]))
                if best_errors is not None
                else 0.0
            )
            if candidate_count < best_count:
                break
            if candidate_count == best_count and candidate_error >= best_error:
                break

            best_homography = refined
            best_mask = candidate_mask
            best_count = candidate_count
            best_errors = errors

        return best_homography, best_mask

    def _reprojection_errors(
        self,
        source: np.ndarray,
        target: np.ndarray,
        homography: np.ndarray,
    ) -> np.ndarray | None:
        """Compute per-point reprojection errors.

        Args:
            source: Reference points, shape ``(N, 2)``.
            target: Query points, shape ``(N, 2)``.
            homography: Reference-to-query homography.

        Returns:
            ``(N,)`` errors, or ``None`` when projection is invalid.
        """
        projected = cv2.perspectiveTransform(
            source.reshape(1, -1, 2),
            homography,
        ).reshape(-1, 2)
        if not np.isfinite(projected).all():
            return None
        return np.linalg.norm(projected - target, axis=1)

    def _mutual(
        self,
        similarity: np.ndarray,
    ) -> tuple[list[tuple[int, int]], list[float]]:
        """Return mutual nearest neighbours with optional ratio and margin tests.

        Args:
            similarity: Reference-by-query cosine similarity matrix.

        Returns:
            Matched pairs and their cosine scores.
        """
        best_query = similarity.argmax(axis=1)
        best_reference = similarity.argmax(axis=0)
        rows = np.arange(len(similarity))
        best_scores = similarity[rows, best_query]

        keep = best_scores >= self.min_similarity
        if similarity.shape[1] > 1:
            second_scores = np.partition(similarity, -2, axis=1)[:, -2]
            if self.ratio is not None:
                keep &= best_scores >= self.ratio * second_scores
            if self.min_margin > 0.0:
                keep &= (best_scores - second_scores) >= self.min_margin

        pairs: list[tuple[int, int]] = []
        scores: list[float] = []
        for index0 in np.flatnonzero(keep):
            index1 = int(best_query[index0])
            if int(best_reference[index1]) != int(index0):
                continue
            pairs.append((int(index0), index1))
            scores.append(float(best_scores[index0]))
        return pairs, scores

    def _many(
        self,
        similarity: np.ndarray,
    ) -> tuple[list[tuple[int, int]], list[float]]:
        """Return mutual top-k candidates from both directions.

        Args:
            similarity: Reference-by-query cosine similarity matrix.

        Returns:
            Candidate pairs sorted by descending cosine similarity.
        """
        reference_count, query_count = similarity.shape
        k = min(self.top_k, query_count)

        reference_top = np.zeros_like(similarity, dtype=bool)
        top_query = np.argpartition(similarity, -k, axis=1)[:, -k:]
        reference_top[np.arange(reference_count)[:, None], top_query] = True

        query_top = np.zeros_like(similarity, dtype=bool)
        top_reference = np.argpartition(similarity, -k, axis=0)[-k:, :]
        query_top[top_reference, np.arange(query_count)[None, :]] = True

        rows, columns = np.nonzero(reference_top & query_top)
        keep = similarity[rows, columns] >= self.min_similarity
        rows = rows[keep]
        columns = columns[keep]
        if len(rows) == 0:
            return [], []

        order = np.argsort(similarity[rows, columns])[::-1]
        pairs = [(int(rows[index]), int(columns[index])) for index in order]
        scores = [float(similarity[index0, index1]) for index0, index1 in pairs]
        if self.max_candidates is not None:
            pairs = pairs[: self.max_candidates]
            scores = scores[: self.max_candidates]
        return pairs, scores

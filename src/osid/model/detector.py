"""Keypoint detection for the one-shot instance pipeline.

Detectors return keypoints in original-image pixel coordinates. The detector is
deliberately independent of description and matching: SuperPoint and ALIKED are
stand-ins for the learned detector this project will train later.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
import torch

__all__ = [
    "Detections",
    "KeypointDetector",
    "LightGlueDetector",
    "SIFTDetector",
    "make_detector",
]


@dataclass(frozen=True)
class Detections:
    """Keypoints and detector confidence for one image.

    Attributes:
        keypoints: ``(N, 2)`` keypoint coordinates in original pixels.
        scores: ``(N,)`` detector confidence, aligned with ``keypoints``.
    """

    keypoints: np.ndarray
    scores: np.ndarray


class KeypointDetector(Protocol):
    """Interface implemented by every keypoint detector."""

    name: str

    def detect(self, image: np.ndarray) -> Detections:
        """Detect keypoints in one RGB image.

        Args:
            image: RGB image.

        Returns:
            Keypoints and detector scores.
        """
        ...


class SIFTDetector:
    """Classical SIFT detector, useful as a CPU-only smoke-test stand-in.

    Attributes:
        name: Detector name.
        max_keypoints: Maximum number of keypoints kept per image.
    """

    name = "sift"

    def __init__(
        self,
        *,
        max_keypoints: int = 2048,
        contrast_threshold: float = 0.04,
        edge_threshold: float = 10.0,
    ) -> None:
        """Initialize the OpenCV SIFT detector.

        Args:
            max_keypoints: Maximum number of keypoints kept per image.
            contrast_threshold: SIFT contrast threshold.
            edge_threshold: SIFT edge threshold.
        """
        self.max_keypoints = max_keypoints
        self._detector = cv2.SIFT_create(
            nfeatures=max_keypoints,
            contrastThreshold=contrast_threshold,
            edgeThreshold=edge_threshold,
        )

    def detect(self, image: np.ndarray) -> Detections:
        """Detect SIFT keypoints.

        Args:
            image: RGB image.

        Returns:
            Keypoints sorted by SIFT response and their scores.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        keypoints = self._detector.detect(gray, None)
        keypoints = sorted(
            keypoints,
            key=lambda keypoint: keypoint.response,
            reverse=True,
        )[: self.max_keypoints]
        if not keypoints:
            return Detections(
                keypoints=np.zeros((0, 2), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
            )
        points = np.asarray([keypoint.pt for keypoint in keypoints], dtype=np.float32)
        scores = np.asarray(
            [keypoint.response for keypoint in keypoints],
            dtype=np.float32,
        )
        return Detections(keypoints=points, scores=scores)


class LightGlueDetector:
    """SuperPoint or ALIKED keypoint extractor from the LightGlue family.

    Only the keypoint branch is used. LightGlue itself is not run; descriptors
    come from :class:`osid.model.descriptor.DinoV3Descriptor`.

    Attributes:
        name: Detector family, ``"superpoint"`` or ``"aliked"``.
        max_keypoints: Maximum number of keypoints kept per image.
        resize: Long-side size used by the extractor before mapping points back.
    """

    def __init__(
        self,
        *,
        family: str = "superpoint",
        max_keypoints: int = 2048,
        resize: int = 1024,
        device: str | torch.device | None = None,
    ) -> None:
        """Initialize the extractor.

        Args:
            family: ``"superpoint"`` or ``"aliked"``.
            max_keypoints: Maximum number of keypoints kept per image.
            resize: Long-side size used by the extractor.
            device: Torch device, or ``None`` for automatic selection.

        Raises:
            ValueError: If the detector family is unknown.
        """
        if family not in {"superpoint", "aliked"}:
            raise ValueError(f"unknown LightGlue detector family: {family}")

        from osid.benchmark.matchers.lightglue._vendor import ALIKED, SuperPoint

        self.name = family
        self.max_keypoints = max_keypoints
        self.resize = resize
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        extractor_cls = SuperPoint if family == "superpoint" else ALIKED
        self._extractor = extractor_cls(max_num_keypoints=max_keypoints).eval()
        self._extractor = self._extractor.to(self.device)

    def detect(self, image: np.ndarray) -> Detections:
        """Detect keypoints with the frozen extractor.

        Args:
            image: RGB image.

        Returns:
            Keypoints in original pixel coordinates and detector scores.
        """
        tensor = self._to_tensor(image)
        with torch.inference_mode():
            features = self._extractor.extract(tensor, resize=self.resize)
            keypoints = features["keypoints"][0].detach().cpu().numpy()
            scores = features["keypoint_scores"][0].detach().cpu().numpy()

        return Detections(
            keypoints=keypoints.astype(np.float32, copy=False),
            scores=scores.astype(np.float32, copy=False),
        )

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        """Convert an RGB image to a batched float tensor.

        Args:
            image: RGB image.

        Returns:
            A ``(1, 3, H, W)`` float tensor in ``[0, 1]`` on the target device.
        """
        tensor = torch.from_numpy(np.ascontiguousarray(image))
        tensor = tensor.permute(2, 0, 1).float().unsqueeze(0) / 255.0
        return tensor.to(self.device)


def make_detector(
    name: str,
    *,
    max_keypoints: int = 2048,
    detector_resize: int = 1024,
    device: str | torch.device | None = None,
) -> KeypointDetector:
    """Construct a detector by name.

    Args:
        name: ``"superpoint"``, ``"aliked"``, or ``"sift"``.
        max_keypoints: Maximum number of keypoints kept per image.
        detector_resize: Long-side size for SuperPoint/ALIKED.
        device: Torch device for learned detectors.

    Returns:
        A configured detector.

    Raises:
        ValueError: If the detector name is unknown.
    """
    if name == "sift":
        return SIFTDetector(max_keypoints=max_keypoints)
    if name in {"superpoint", "aliked"}:
        return LightGlueDetector(
            family=name,
            max_keypoints=max_keypoints,
            resize=detector_resize,
            device=device,
        )
    raise ValueError(f"unknown detector: {name}")

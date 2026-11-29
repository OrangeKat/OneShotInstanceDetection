"""Frozen DINOv3 descriptors for the one-shot instance pipeline.

The descriptor path follows the zero-shot matching recipe used in the project:
intermediate DINOv3 patch tokens, positional debiasing from a noise-image PCA
basis, spatial centering, L2 normalization, and bilinear sampling at keypoints.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

import numpy as np
import timm
import torch
import torch.nn.functional as functional

__all__ = ["DinoV3Descriptor"]


class DinoV3Descriptor:
    """Frozen DINOv3 feature extractor and keypoint descriptor sampler.

    Attributes:
        model_name: timm model name.
        image_size: Long-side input size passed to the backbone.
        layers: Sorted zero-based transformer block indices to fuse.
        debias_components: Number of noise-PCA components projected out.
        fusion: ``"mean"`` or ``"concat"`` across selected layers.
        channel_standardize: Whether to standardize each channel spatially.
        context_radius: Token-neighborhood radius around each keypoint.
        context_mode: ``"mean"`` or ``"center_mean"`` neighborhood descriptor.
        autocast: Whether to use bfloat16 autocast on CUDA.
        device: Torch device used for feature extraction.
    """

    def __init__(
        self,
        *,
        model_name: str = "vit_base_patch16_dinov3",
        pretrained: bool = True,
        image_size: int = 1280,
        layers: Sequence[int] | int = (6, 9),
        debias_components: int = 4,
        fusion: str = "mean",
        channel_standardize: bool = False,
        context_radius: int = 0,
        context_mode: str = "mean",
        autocast: bool = False,
        device: str | torch.device | None = None,
        seed: int = 0,
    ) -> None:
        """Load the frozen backbone and descriptor settings.

        Args:
            model_name: timm model name.
            pretrained: Load pretrained weights.
            image_size: Long-side input size passed to the backbone.
            layers: Transformer block indices to tap and fuse.
            debias_components: Number of positional PCA components to remove.
            fusion: ``"mean"`` or ``"concat"`` across selected layers.
            channel_standardize: Divide each channel by its spatial standard
                deviation before token normalization.
            context_radius: Token-neighborhood radius around each keypoint.
                Zero samples only the bilinear centre token.
            context_mode: ``"mean"`` to average the neighborhood, or
                ``"center_mean"`` to concatenate the centre with the mean.
            autocast: Use bfloat16 autocast on CUDA for backbone inference.
            device: Torch device, or ``None`` for automatic selection.
            seed: Deterministic seed for the noise-image PCA basis.

        Raises:
            ValueError: If no layers are requested, an index is out of range,
                the fusion mode is unknown, or the context settings are invalid.
        """
        if fusion not in {"mean", "concat"}:
            raise ValueError(f"unknown layer fusion mode: {fusion}")
        if context_radius < 0:
            raise ValueError("context_radius must be non-negative")
        if context_mode not in {"mean", "center_mean"}:
            raise ValueError(f"unknown context mode: {context_mode}")
        self.model_name = model_name
        self.image_size = image_size
        self.layers = (layers,) if isinstance(layers, int) else tuple(sorted(layers))
        self.debias_components = debias_components
        self.fusion = fusion
        self.channel_standardize = channel_standardize
        self.context_radius = context_radius
        self.context_mode = context_mode
        self.autocast = autocast
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.seed = seed

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
        )
        self.model = self.model.eval().to(self.device)
        self.model.requires_grad_(False)

        if not self.layers:
            raise ValueError("at least one DINOv3 layer must be selected")
        if any(layer < 0 or layer >= len(self.model.blocks) for layer in self.layers):
            raise ValueError(
                f"layers must be in [0, {len(self.model.blocks) - 1}], "
                f"got {self.layers}"
            )

        pretrained_cfg = self.model.pretrained_cfg
        mean = torch.tensor(pretrained_cfg["mean"], dtype=torch.float32)
        std = torch.tensor(pretrained_cfg["std"], dtype=torch.float32)
        self._mean = mean.view(1, 3, 1, 1).to(self.device)
        self._std = std.view(1, 3, 1, 1).to(self.device)

        self._basis_cache: OrderedDict[
            tuple[int, int], tuple[torch.Tensor, torch.Tensor]
        ] = OrderedDict()

    @property
    def descriptor_dim(self) -> int:
        """Return the descriptor dimensionality.

        Returns:
            Number of channels in the fused feature map.
        """
        channels = int(self.model.num_features)
        if self.fusion == "concat":
            channels *= len(self.layers)
        if self.context_radius > 0 and self.context_mode == "center_mean":
            channels *= 2
        return channels

    def describe(self, image: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        """Describe keypoints with frozen DINOv3 features.

        Args:
            image: RGB image.
            keypoints: ``(N, 2)`` keypoint coordinates in original pixels.

        Returns:
            ``(N, D)`` L2-normalized descriptors.

        Raises:
            ValueError: If the image is not an RGB array.
        """
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"expected an RGB image, got shape {image.shape}")

        tensor = self._prepare(image)
        with torch.inference_mode():
            intermediates = self._intermediates(tensor)

        fused = self._fuse(intermediates)
        _, _, feature_height, feature_width = fused.shape
        features = self._debias(fused, feature_height, feature_width)

        points = np.asarray(keypoints, dtype=np.float32).reshape(-1, 2)
        if len(points) == 0:
            return np.zeros((0, self.descriptor_dim), dtype=np.float32)

        original_height, original_width = image.shape[:2]
        points[:, 0] = np.clip(points[:, 0], 0.0, original_width - 1.0)
        points[:, 1] = np.clip(points[:, 1], 0.0, original_height - 1.0)
        grid = np.empty((len(points), 2), dtype=np.float32)
        grid[:, 0] = 2.0 * (points[:, 0] + 0.5) / original_width - 1.0
        grid[:, 1] = 2.0 * (points[:, 1] + 0.5) / original_height - 1.0

        descriptors = self._sample(
            features,
            grid,
            feature_height,
            feature_width,
        )
        return descriptors.cpu().numpy().astype(np.float32, copy=False)

    def _sample(
        self,
        features: torch.Tensor,
        grid: np.ndarray,
        feature_height: int,
        feature_width: int,
    ) -> torch.Tensor:
        """Sample centre or neighborhood descriptors at normalized coordinates.

        Args:
            features: Debiased ``(1, C, H, W)`` feature map.
            grid: ``(N, 2)`` normalized centre coordinates.
            feature_height: Feature-map height.
            feature_width: Feature-map width.

        Returns:
            ``(N, D)`` normalized descriptors on the target device.
        """
        offsets = [
            (offset_x, offset_y)
            for offset_y in range(-self.context_radius, self.context_radius + 1)
            for offset_x in range(-self.context_radius, self.context_radius + 1)
        ]
        neighbor_grid = np.empty((len(grid), len(offsets), 2), dtype=np.float32)
        for index, (offset_x, offset_y) in enumerate(offsets):
            neighbor_grid[:, index, 0] = grid[:, 0] + 2.0 * offset_x / feature_width
            neighbor_grid[:, index, 1] = grid[:, 1] + 2.0 * offset_y / feature_height
        sample_grid = torch.from_numpy(neighbor_grid).to(self.device)
        sample_grid = sample_grid.view(1, -1, 1, 2)
        sampled = functional.grid_sample(
            features,
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        sampled = sampled[0, :, :, 0].transpose(0, 1)
        sampled = sampled.reshape(len(grid), len(offsets), -1)
        centre = sampled[:, offsets.index((0, 0)), :]
        if self.context_radius == 0:
            descriptors = centre
        elif self.context_mode == "center_mean":
            descriptors = torch.cat([centre, sampled.mean(dim=1)], dim=1)
        else:
            descriptors = sampled.mean(dim=1)
        return functional.normalize(descriptors, p=2, dim=1)

    def _prepare(self, image: np.ndarray) -> torch.Tensor:
        """Resize, normalize, and move one image to the target device.

        Args:
            image: RGB image.

        Returns:
            A ``(1, 3, H, W)`` normalized float tensor.
        """
        height, width = image.shape[:2]
        scale = self.image_size / max(height, width)
        resized_height = max(16, int(round(height * scale / 16.0)) * 16)
        resized_width = max(16, int(round(width * scale / 16.0)) * 16)

        tensor = torch.from_numpy(np.ascontiguousarray(image))
        tensor = tensor.permute(2, 0, 1).float().unsqueeze(0) / 255.0
        if (resized_height, resized_width) != (height, width):
            tensor = functional.interpolate(
                tensor,
                size=(resized_height, resized_width),
                mode="bilinear",
                align_corners=False,
                antialias=resized_height < height or resized_width < width,
            )
        tensor = (tensor.to(self.device) - self._mean) / self._std
        return tensor

    def _intermediates(self, tensor: torch.Tensor) -> Sequence[torch.Tensor]:
        """Run the frozen backbone, optionally with bfloat16 autocast.

        Args:
            tensor: Normalized ``(1, 3, H, W)`` input tensor.

        Returns:
            Selected intermediate feature maps in float32.
        """
        if self.autocast and tensor.is_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                intermediates = self.model.forward_intermediates(
                    tensor,
                    indices=list(self.layers),
                    output_fmt="NCHW",
                    intermediates_only=True,
                    stop_early=True,
                )
        else:
            intermediates = self.model.forward_intermediates(
                tensor,
                indices=list(self.layers),
                output_fmt="NCHW",
                intermediates_only=True,
                stop_early=True,
            )
        return [intermediate.float() for intermediate in intermediates]

    def _fuse(self, intermediates: Sequence[torch.Tensor]) -> torch.Tensor:
        """Normalize and combine selected DINOv3 layers.

        Args:
            intermediates: Feature maps from the selected transformer blocks.

        Returns:
            A single fused feature map.
        """
        normalized = [
            functional.normalize(feature, p=2, dim=1) for feature in intermediates
        ]
        if self.fusion == "concat":
            return torch.cat(normalized, dim=1)
        return torch.stack(normalized, dim=0).mean(dim=0)

    def _debias(
        self,
        features: torch.Tensor,
        feature_height: int,
        feature_width: int,
    ) -> torch.Tensor:
        """Project out the positional noise subspace and normalize tokens.

        Args:
            features: Fused ``(1, C, H, W)`` feature map.
            feature_height: Feature-map height.
            feature_width: Feature-map width.

        Returns:
            Debiased, spatially centered, L2-normalized feature map.
        """
        tokens = features.flatten(2).transpose(1, 2).squeeze(0)
        mean, basis = self._noise_basis(feature_height, feature_width)
        tokens = tokens - mean
        if basis.shape[0] > 0:
            tokens = tokens - (tokens @ basis.transpose(0, 1)) @ basis
        tokens = tokens - tokens.mean(dim=0, keepdim=True)
        if self.channel_standardize:
            scale = tokens.std(dim=0, unbiased=False).clamp_min(1e-6)
            tokens = tokens / scale
        tokens = functional.normalize(tokens, p=2, dim=1)
        return tokens.transpose(0, 1).reshape(
            1,
            tokens.shape[1],
            feature_height,
            feature_width,
        )

    def _noise_basis(
        self,
        feature_height: int,
        feature_width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the cached noise-PCA mean and components for one grid size.

        Args:
            feature_height: Feature-map height.
            feature_width: Feature-map width.

        Returns:
            Token mean ``(1, C)`` and PCA components ``(K, C)``.
        """
        key = (feature_height, feature_width)
        cached = self._basis_cache.get(key)
        if cached is not None:
            self._basis_cache.move_to_end(key)
            return cached
        if len(self._basis_cache) >= 128:
            self._basis_cache.popitem(last=False)

        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        noise = torch.randn(
            1,
            3,
            feature_height * 16,
            feature_width * 16,
            generator=generator,
        )
        noise = (noise.to(self.device) - self._mean) / self._std
        with torch.inference_mode():
            intermediates = self._intermediates(noise)
        tokens = self._fuse(intermediates).flatten(2).transpose(1, 2).squeeze(0)
        mean = tokens.mean(dim=0, keepdim=True)
        centered = tokens - mean
        if self.debias_components <= 0:
            basis = torch.zeros(
                (0, tokens.shape[1]),
                dtype=tokens.dtype,
                device=tokens.device,
            )
        else:
            _, _, components = torch.pca_lowrank(
                centered,
                q=self.debias_components,
                center=False,
            )
            basis = components.transpose(0, 1).contiguous()

        result = (mean.detach(), basis.detach())
        self._basis_cache[key] = result
        self._basis_cache.move_to_end(key)
        return result

# osid/model

The one-shot instance pipeline: keypoints, frozen DINOv3 descriptors, cosine
association, and robust geometry.

```text
reference crop ─┐
                ├─ detector.py ─► keypoints ─┐
query image ────┘                           ├─ descriptor.py ─► descriptors
                └─ frozen DINOv3 ───────────┘
                                                   │
                                                   ▼
                                            matcher.py
                                  cosine association + RANSAC
                                      + rejection policy
                                                   │
                                                   ▼
                              pipeline.py → box, homography, diagnostics
```

## Files

| File | Responsibility |
|---|---|
| `detector.py` | SuperPoint (default) or ALIKED keypoints in original pixels |
| `descriptor.py` | frozen DINOv3 layers, noise-PCA debiasing, interpolation at keypoints |
| `matcher.py` | cosine association, RANSAC homography, post-RANSAC rejection |
| `pipeline.py` | composes the stages, applies rejection, and projects the box |
| `adapter.py` | benchmark adapter and telemetry handoff |

The components are intentionally independent. A new detector only has to return
`Detections`; a new descriptor only has to sample descriptors at keypoints; a new
matcher only has to return `MatcherResult`.

## Quick use

```python
from osid.model import InstancePipeline

pipeline = InstancePipeline(detector="superpoint")
result = pipeline.match(reference_rgb, query_rgb)

print(result.match_count, result.inlier_count)
print(result.accepted, result.rejection_reason)
print(result.confidence, result.predicted_box)
```

Use `pipeline.extract(image)` and `pipeline.match_features(...)` to cache the
reference side across many queries.

## Benchmark and telemetry

The pipeline is registered as `osid_dinov3`:

```bash
make bench-smoke MODELS="osid_dinov3"
make bench MODELS="osid_dinov3"
make hpatches MODELS="osid_dinov3"
```

The benchmark adapter reports RANSAC inliers as final matches, so HPatches MMA
is not diluted by many-to-many candidates. Each per-sample result also carries a
`telemetry` object containing:

- stage timings: reference detection/description, query detection/description,
  association, robust geometry, rejection, and measured total
- candidate count before RANSAC and final inlier count
- reference cache hit or miss
- mean and minimum inlier cosine similarity
- box area ratio, confidence, acceptance, and rejection reason
- descriptor and matcher configuration

Use this to analyze failures by timing, rejection reason, descriptor quality, or
candidate/inlier conversion before running the full dataset matrix.

## Current defaults

- detector: SuperPoint at 1024 px, 2048 keypoints
- descriptors: DINOv3 ViT-B/16, zero-based blocks 6 and 9, 1280 px,
  bfloat16 autocast on CUDA
- debiasing: 4 noise-PCA components
- sampling: bilinear centre token; neighbor averaging is available but off
- matching: mutual top-5 cosine candidates, minimum similarity 0.4,
  MAGSAC + 3 local refinements at 3 px; optional candidate cap for speed
- rejection: at least 7 inliers, mean inlier cosine ≥ 0.45, box area ≤ query area,
  confidence ≥ 10
- confidence: inlier count × mean inlier cosine × box-area plausibility
- reference cache: 32 reference feature sets

The detector is a frozen stand-in. The next model stage is replacing it with the
project's own keypoint detector once the descriptor and matcher are measured.

## Measured results

The pipeline scores third on FlickrLogos-32 AP@0.5 (0.521), second on HPatches
MMA@3 (0.909) and best on HPatches HEA@3 (0.855), but is not competitive on RPC
or PRW. Rejection is a precision/recall dial: without it Flickr hit rises from
0.529 to 0.566 while the false-positive rate rises from 0.078 to 0.994. The
full tables, ablations, and the no-rejection RPC/PRW runs are in
[`docs/devnotes/week4-devnotes.md`](../../../docs/devnotes/week4-devnotes.md).

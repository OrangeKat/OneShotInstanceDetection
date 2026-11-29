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

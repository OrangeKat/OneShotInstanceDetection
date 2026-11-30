# Week 4 Devnotes: A Training-Free One-Shot Pipeline

Weeks 1–3 built the harness, measured eight released matchers, and fixed the
benchmark inputs. Week 4 asked a different question: can a small pipeline built
around a frozen foundation model compete on the same pairs?

**The short version:** yes on FlickrLogos-32 and HPatches, no on RPC and PRW.
The pipeline is third on Flickr AP@0.5 and much more precise than most
baselines; on HPatches it is second on MMA and best on HEA@3. On RPC and PRW it
is not competitive, and the rejection policy that buys precision on logos
destroys recall on those domains. That trade-off, not another descriptor
setting, is the week-5 problem.

The week also produced a negative result worth keeping. The original plan was a
learned boundary-anchored keypoint model. Its detector learned the boundary
prior, but its descriptor stayed at chance in distribution, and the pivot to
frozen DINOv3 features is what produced the benchmark numbers below.

## Metrics used in these notes

A *reference* is the crop of the instance being searched for; a *query* is the
image being searched; a *GT box* is the annotated instance box in the query. A
prediction is a **hit** when its box reaches IoU ≥ 0.5 with any GT box, and *hit
rate* is the fraction of positive pairs that hit. *AP@0.5* is 11-point
interpolated average precision over all pairs, ranked by RANSAC inlier count,
with predictions on negatives counted as false positives. **FPR** is the share
of negative pairs on which the model returns a box. *IoU* is the mean best IoU
over positive pairs.

HPatches is matcher validation, not detection: **MMA** is match accuracy against
the ground-truth homography, **HEA** is homography estimation accuracy at a
corner-error threshold, and **corner error** is the median transfer error in
pixels. Detection rejection is not applied to HPatches.

## 1. What I built this week

- A four-stage pipeline under `src/osid/model/`: detector, descriptor, matcher,
  and composition. Each stage is replaceable on its own.
- A benchmark adapter registered as `osid_dinov3`, so the pipeline runs through
  the same harness, manifests, and metrics as the eight baselines.
- Per-sample telemetry: stage timings, candidate and inlier counts, inlier
  similarity, box area ratio, confidence, acceptance, rejection reason, cache
  hit, and model configuration. It is written into both box and HPatches
  results.
- A fixed 40-pair probe for fast iteration: 20 Flickr positives that all eight
  baselines miss and 20 that all eight solve, matched by class and object size.
  Every baseline scores 0.500 on this split by construction.
- Reference caching and inference optimization, which took p50 latency from
  about 1.6 s to 172 ms on a 100-pair timing set.

## 2. The pipeline

```text
reference crop ─┐
                ├─ SuperPoint ─► keypoints ─┐
query image ────┘                           ├─ DINOv3 ─► descriptors
                └─ frozen ViT-B/16 ────────┘
                                                   │
                                                   ▼
                                          cosine association
                                                   │
                                                   ▼
                                      MAGSAC + local refinement
                                                   │
                                                   ▼
                                     rejection → box or no box
```

| Stage | Default |
|---|---|
| Detector | SuperPoint at 1024 px, 2,048 keypoints |
| Descriptor | frozen DINOv3 ViT-B/16, blocks 6 and 9, 1280 px, bfloat16 autocast |
| Debiasing | 4 noise-PCA components, bilinear centre-token sampling |
| Association | many-to-many mutual top-5, cosine ≥ 0.4 |
| Geometry | MAGSAC plus three local refinements at 3 px |
| Rejection | ≥ 7 inliers, mean inlier cosine ≥ 0.45, box no larger than query, confidence ≥ 10 |
| Confidence | inliers × mean inlier cosine × box-area plausibility |
| Parameters | 86.9 M, mostly the frozen backbone |

One homography returns the dominant instance; multiple occurrences would need
sequential RANSAC or proposal-then-verify.

## 3. What moved the metric

All probe numbers are hit rate on the fixed 40 pairs. Held-out numbers use 200
positives and 100 negatives, with the probe pairs excluded.

| Change | Probe | Held-out |
|---|---:|---|
| First scaffold, ViT-S 640 px, mutual NN | 0.250 | — |
| SIFT detector instead of SuperPoint | 0.250 | — |
| ViT-S, 1280 px, blocks 6/9 | 0.425 | hit 0.410, AP 0.405, IoU 0.381 |
| ViT-B, same settings | **0.475** | hit 0.485, AP 0.436, IoU 0.414 |
| Many-to-many top-5, then rejection | — | hit 0.490, FPR 0.050 |
| MAGSAC + local optimization | — | hit 0.565, FPR 0.040 |
| Speed-optimized defaults | — | hit 0.505, FPR 0.000, AP 0.530 |

The disjoint test set (another 200 positives and 100 negatives, seed 1) scores
hit 0.545, FPR 0.050, AP 0.534 with the optimized defaults.

What mattered, in order:

- **Resolution.** 640 → 1280 px was the largest single descriptor gain.
- **Backbone size.** ViT-B beat ViT-S by five probe points and 7.5 held-out
  points, at roughly twice the cost.
- **Association.** Many-to-many top-5 beat mutual nearest neighbour. Ratio and
  margin filters did not help because the cosine margins are small.
- **Robust geometry.** MAGSAC + local optimization added 6–7 held-out hit
  points over plain RANSAC and lowered FPR.
- **Detector choice.** SuperPoint and SIFT tied on the probe, so the detector
  was not the bottleneck.

Descriptor-layer choices were less stable: block 11 hurt, 4 debiasing
components suited ViT-B while 8 suited ViT-S, and local token-neighbourhood
descriptors (3×3, 5×5, centre-plus-mean) all scored below the single centre
token.

### Speed

The frozen backbone now stops after block 9, reference features live in a
32-entry LRU cache, positional PCA uses `torch.pca_lowrank`, and DINOv3 runs in
bfloat16 autocast. On the 100-pair timing set: **172 ms p50**, 428 ms p95, about
952 MiB peak GPU. Before optimization it was roughly 1.6 s p50.

## 4. Rejection is a precision/recall dial

The rejection policy is training-free: it reads the RANSAC result and returns no
box when the evidence is weak. The confidence score is separate and is used for
ranking, not as a replacement for the acceptance thresholds.

On the held-out sets it does what it was designed to do:

| Set | Hit | AP@0.5 | FPR |
|---|---:|---:|---:|
| Validation, no rejection | 0.485 | 0.436 | 1.000 |
| Validation, rejection | 0.465 | 0.440 | 0.040 |
| Test, no rejection | 0.440 | 0.425 | 1.000 |
| Test, rejection | 0.420 | 0.430 | 0.060 |

The same trade-off appears on the full FlickrLogos-32 benchmark, computed from
the stored per-sample telemetry:

| FlickrLogos-32 | Hit | AP@0.5 | IoU | FPR |
|---|---:|---:|---:|---:|
| No rejection | 0.566 | 0.514 | 0.495 | 0.994 |
| Rejection | 0.529 | 0.521 | 0.443 | 0.078 |

Rejection removes 293 of 318 false positives and 81 hits. Without rejection,
Flickr hit would be above SIFT and LoFTR and essentially tied with
SuperPoint+LightGlue (0.566 vs 0.568) — but the model would answer on almost
every negative pair.

## 5. Final benchmark

All box numbers below apply the pipeline's rejection policy unless a row says
otherwise. Flickr baselines use the chosen-reference manifest (the same one the
pipeline ran on). HPatches uses the post-fix RoMa balanced-sampling run.

![Week 4 scorecard: OSID against the eight baselines](images/week4/week4_scorecard.png)

*The same pairs and protocol for all nine models. OSID is third on Flickr AP,
second on HPatches MMA and first on HPatches HEA, last on RPC, and fourth on the
PRW subset. The RPC and PRW panels are the honest part of the result.*

### FlickrLogos-32

| Model | Hit | AP@0.5 | IoU | FPR | p50 ms |
|---|---:|---:|---:|---:|---:|
| RoMa | **0.805** | **0.770** | **0.674** | 1.000 | 1723 |
| FlexGlue | 0.686 | 0.585 | 0.569 | **0.028** | 287 |
| **OSID** | 0.529 | 0.521 | 0.443 | 0.078 | 152 |
| SuperPoint + LightGlue | 0.568 | 0.509 | 0.482 | 0.622 | 85 |
| LoFTR | 0.550 | 0.508 | 0.472 | 0.984 | 122 |
| SIFT | 0.546 | 0.482 | 0.463 | 0.341 | 54 |
| ALIKED + LightGlue | 0.489 | 0.424 | 0.412 | 0.706 | 96 |
| AKAZE | 0.323 | 0.315 | 0.289 | 0.153 | 42 |
| ORB | 0.295 | 0.245 | 0.269 | 0.409 | **9** |

Stages over 2,528 pairs: 1,168 hit, 233 wrong box, 807 no prediction, 25 false
positive, 295 true negative.

![OSID on a FlickrLogos-32 pair: reference crop and query with 130 inlier matches](images/week4/week4_match_demo.png)

*A correct pair, not a failure case: 130 RANSAC inlier correspondences and
IoU 0.972 on a Shell logo query. The scorecard above shows where this does not
hold.*

### HPatches

| Model | MMA@3 | HEA@3 | Median corner error | p50 ms |
|---|---:|---:|---:|---:|
| RoMa | **0.915** | 0.841 | **0.729 px** | 1500 |
| **OSID** | **0.909** | **0.855** | **0.997 px** | **197** |
| FlexGlue | 0.881 | 0.791 | 1.246 px | 281 |
| ALIKED + LightGlue | 0.864 | 0.778 | 1.181 px | 147 |
| LoFTR | 0.847 | 0.762 | 1.080 px | 236 |
| SuperPoint + LightGlue | 0.807 | 0.748 | 1.447 px | 135 |
| AKAZE | 0.752 | 0.586 | 2.025 px | 79 |
| SIFT | 0.734 | 0.705 | 1.344 px | 112 |
| ORB | 0.720 | 0.529 | 2.515 px | **20** |

580 pairs. OSID is second on MMA, best on HEA@3, and second on corner error.

### RPC (category-level)

| Model | Hit | AP@0.5 | IoU | FPR | p50 ms |
|---|---:|---:|---:|---:|---:|
| SIFT | 0.451 | **0.371** | 0.410 | 0.777 | 156 |
| FlexGlue | **0.463** | 0.366 | **0.421** | 0.117 | 253 |
| RoMa | 0.427 | 0.361 | 0.415 | 1.000 | 1377 |
| AKAZE | 0.400 | 0.312 | 0.363 | 0.151 | 168 |
| ORB | 0.312 | 0.299 | 0.302 | 0.556 | **16** |
| ALIKED + LightGlue | 0.208 | 0.208 | 0.212 | 0.905 | 106 |
| SuperPoint + LightGlue | 0.199 | 0.175 | 0.213 | 0.916 | 108 |
| LoFTR | 0.086 | 0.091 | 0.122 | 1.000 | 133 |
| **OSID** | 0.068 | 0.091 | 0.057 | **0.000** | 242 |

### PRW, 200-query subset

| Model | Hit | AP@0.5 | IoU | FPR | p50 ms |
|---|---:|---:|---:|---:|---:|
| RoMa | **0.115** | 0.056 | **0.131** | 1.000 | 1499 |
| LoFTR | 0.0115 | 0.034 | 0.028 | 0.826 | 100 |
| SuperPoint + LightGlue | 0.0086 | 0.055 | 0.020 | 0.911 | 75 |
| **OSID** | 0.0039 | 0.091 | 0.006 | **0.022** | 190 |
| FlexGlue | 0.0033 | 0.010 | 0.006 | 0.173 | 291 |
| ALIKED + LightGlue | 0.0025 | 0.014 | 0.009 | 0.635 | 69 |
| SIFT | 0.0008 | 0.003 | 0.003 | 0.230 | 125 |
| AKAZE | 0.0002 | 0.013 | 0.000 | 0.024 | 130 |
| ORB | 0.0000 | 0.000 | 0.001 | 0.068 | **20** |

On the full 73,120-pair PRW manifest OSID scores hit 0.0040, AP 0.0649, IoU
0.0061, FPR 0.021, p50 179 ms; the only full-manifest baselines are SIFT
(hit 0.001, AP 0.005) and ORB (hit 0.000, AP 0.001).

OSID's 0.091 AP in the RPC and PRW tables is the 11-point floor, not a real
score; see §6.

### Without rejection

The RPC and PRW q200 runs were repeated with `rejection=None` to separate the
matcher from the gate:

| Dataset | Setting | Hit | AP@0.5 | IoU | FPR | Hits | False positives |
|---|---|---:|---:|---:|---:|---:|---:|
| RPC | No rejection | 0.093 | 0.091 | 0.127 | 1.000 | 82 | 358 |
| RPC | Rejection | 0.068 | 0.091 | 0.057 | 0.000 | 60 | 0 |
| PRW q200 | No rejection | 0.0117 | 0.091 | 0.042 | 1.000 | 51 | 1,000 |
| PRW q200 | Rejection | 0.0039 | 0.091 | 0.006 | 0.022 | 19 | 22 |

## 6. Reading the results

### FlickrLogos-32

OSID is third on AP, behind RoMa and FlexGlue and ahead of
SuperPoint+LightGlue, LoFTR, and SIFT. It has the second-lowest FPR of the
learned matchers. Its hit rate is lower than five baselines, but the gap is
mostly the gate: without rejection it would reach 0.566 — above SIFT (0.546)
and LoFTR (0.550), and level with SuperPoint+LightGlue (0.568) — at an FPR of
0.994.

The remaining errors are not candidate-generation failures. 807 positive pairs
are rejected and 233 produce a wrong box; only a handful fail to produce
matches. The descriptor and geometry are usable; the acceptance decision is
what separates the two operating points.

### HPatches

This is the pipeline's strongest result and the one that isolates the matcher
from rejection. Second on MMA behind RoMa, best on HEA@3, second on corner
error. The many-to-many candidate stage plus MAGSAC and local refinement is a
strong geometry estimator even though it is not the most accurate per-match
matcher.

### RPC

The domain shift is real. Rejection removes all 358 false positives, but it also
rejects 814 of 886 positives, including 22 of the 82 hits. Even without
rejection the matcher only reaches 0.093 hit and 0.127 IoU, close to LoFTR and
far below SIFT's 0.451 / 0.410. The problem is not only the gate.

### PRW

Without rejection, OSID is at LoFTR level: 0.0117 hit against LoFTR's 0.0115 and
RoMa's 0.1149. A local homography matcher locks onto the background or another
person when the reference person is absent. Full-frame person search is outside
this regime; the fix is retrieval plus verification, not a better local matcher.

### AP is not informative on RPC and PRW

11-point AP is 0.0909 for every OSID RPC/PRW run, with or without rejection.
Recall never reaches the next interpolation threshold, so the curve collapses
to a single early precision point. Hit rate and IoU are the honest numbers
there; AP should not be used to rank these runs.

### Latency and cost

OSID runs at 152 ms p50 on Flickr, 197 ms on HPatches, 179–242 ms on RPC/PRW.
That is between the SIFT/LightGlue-speed methods and FlexGlue/RoMa. Peak GPU
memory is about 950 MiB, far below dense matchers.

![Week 4 cost card: weights, latency, and peak GPU memory](images/week4/week4_cost.png)

*OSID is 348 MB of fp32 weights, 152 ms p50, and 953 MiB peak. It is 39% smaller
and 1.9x faster than FlexGlue, and 11x faster than RoMa at 68% of its AP. It
also has the lowest peak GPU memory of the six learned matchers. The lightweight
sparse models remain smaller and faster; the trade is accuracy and no training.*

## 7. Negative result: the learned boundary model

The week started from the design in [`docs/model-design.md`](../model-design.md):
keypoints on the object outline, a learned descriptor trained contrastively on
synthetic shapes, and a matching head. The detector part worked; the descriptor
did not.

- The boundary detector learned the synthetic task: precision 0.95 and recall
  0.74 at the inference threshold, 56–151 keypoints per image. On real Flickr
  queries its peaks landed on logo edges, and its gradient percentile (0.74) was
  close to SIFT's (0.81), so the boundary prior transferred.
- But only 10% of its keypoints fell inside the annotated instance box in the
  first run, and 6% in the second. On synthetic data the shape was the only edge;
  on real images the detector fires on every strong edge in the frame.
- The learned descriptor stayed at chance in distribution. First run: top-1
  0.047 against 0.008 chance, loss 4.35 against an ln(128) = 4.85 floor. Second
  run with stride 2, centring, and distractors: top-1 0.002–0.003 against 0.002
  chance for the whole run.
- Many-to-many matching produced candidates but degenerate geometry, so the
  candidates were wrong rather than merely sparse.
- Frozen raw DINOv3 tokens were no better as per-keypoint descriptors: zero
  matches with nearest neighbour, and dense dual-softmax correlation hit only
  3–6 of 40 pairs against SIFT's roughly 16 of 40.
- As a global verifier the same backbone was weak: CLS cosine separated
  positives from negatives at AUC 0.646.

The diagnosis is structural. On a flat-coloured shape against a flat background,
every point along a smooth edge has the same local appearance; only curvature
distinguishes them, and a 1×1 head over smooth features cannot represent that.
Training longer would not fix a task that is not learnable from its input.

The pivot was to keep the frozen backbone but give it a strong detector and a
robust geometric estimator. That is the pipeline measured above. The original
boundary hypothesis is not disproved — it was never tested at the operating
point it needs, with object-region filtering and a context-aware descriptor.
Phase 0 of the design (where do keypoints and accepted matches actually land?)
is still open.

![Training curves and the real-data comparison](images/week4/model_eval.png)

## 8. Limitations

- **One reference, one instance.** The pipeline assumes a single reference crop
  and returns one dominant homography. Multiple occurrences need a different
  search procedure.
- **Reference quality still matters.** The Flickr numbers use the chosen
  references from week 3; the default median-area crops are worse for every
  model.
- **Rejection is calibrated on Flickr.** The same thresholds are applied to
  logos, products, and people. The RPC/PRW results show that they do not
  transfer.
- **RPC is category-level**, so its AP is not comparable to instance-level AP.
- **PRW comparison is a 200-query subset.** A full-manifest OSID run exists,
  but not for every baseline, so the table stays on the subset and is not
  comparable to CUHK-SYSU person-search numbers.
- **AP floors.** RPC and PRW AP values are 0.0909 floors, not measurements.
- **Unseeded nondeterminism.** RANSAC and bfloat16 autocast are not seeded, so
  small run-to-run variation remains.

## 9. Next week

The no-rejection ablation sets the agenda:

1. **Adaptive rejection.** Build the calibration table from the stored telemetry
   across Flickr, RPC, and PRW. Measure oracle hit rate at 5% and 10% FPR first.
   Then replace the fixed thresholds with an evidence score calibrated for a
   target FPR, validated leave-one-domain-out. Keep hard safety floors: no
   homography, fewer than four inliers, non-finite or implausible box.
2. **Recall is the next ceiling.** Adaptive rejection can recover precision and
   some recall, but even perfect rejection cannot create hits. With rejection
   off, RPC finds 82 hits out of 886 and PRW q200 finds 51 out of 4,881. If the
   oracle analysis shows that too few hits survive at 5% FPR, the next change
   must be the matcher or the retrieval stage, not the gate.
3. **Re-run the four datasets** with the adaptive policy and compare on the same
   pairs.
4. **Boundary Phase 0 remains open.** If the learned-model direction is revived,
   it starts with pseudo-masks and the measurement of where keypoints and
   accepted matches land, not with another training run.

## 10. Reproduce

```bash
make bench-all MODELS="osid_dinov3" ARGS="--output-root outputs/osid"
make hpatches MODELS="osid_dinov3"
```

The no-rejection RPC/PRW runs use the same adapter with `rejection=None`:

```python
from osid.model.adapter import BenchmarkAdapter

adapter = BenchmarkAdapter(
    max_keypoints=2048, ratio=0.75, ransac_threshold=3.0, rejection=None
)
```

The outputs are under `outputs/osid-noreject/` (gitignored). The stored box
results predate the runner fix that applies acceptance, so the metrics above
were recomputed from their per-sample telemetry; the fix is committed as
`71451e8`.

Artifacts:

- `outputs/osid/{flickrlogos32,rpc,prw,hpatches}/results.{json,md}`
- `outputs/osid-noreject/{rpc,prw-q200}/results.{json,md}`
- `local_files/week4/comparison/osid-full-comparison.md` and
  `local_files/week4/comparison/osid-noreject-rpc-prw.md` (private, not committed)

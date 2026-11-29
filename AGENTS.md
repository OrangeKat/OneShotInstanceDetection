# AGENTS.md

## Project

One-shot instance detection: given a reference image or crop, find that exact
instance in RGB query images. Not category detection, not tracking.

Project arc:

1. Benchmark current solutions.
2. Diagnose failure modes and gaps.
3. Build the final pipeline / full model.
4. Write the final report.

One devlog per week, kept in `docs/devnotes/` and summarized on LinkedIn.

## Hard rules

- Do not write implementation code unless the user explicitly asks.
- Use only these datasets: FlickrLogos-32, PRW, RPC, HPatches.
- HPatches is a matcher-validation dataset: report MMA, HEA, and corner error,
  not detection AP.
- RGB images only.
- Training-free by default. Fine-tuning pretrained models is allowed. Training
  from scratch is out of scope.
- Keep the evaluation protocol fixed across models.
- Do not commit `data/`, `outputs/`, `local_files/`, or `vendor/pytorch-rocm/`.
- Do not add empty-directory `.gitkeep` placeholders.
- Keep files focused and readable. When touching a large file, prefer
  extracting a focused module instead of growing it further.

## Layout

| Path | Contents |
|---|---|
| `main.py` | benchmark CLI entry point; delegates to `src/osid/benchmark/cli.py` |
| `Makefile` | common setup, benchmark, validation, and analysis commands |
| `src/osid/benchmark/` | box-AP and HPatches protocols, registry, runner, reports, CLI |
| `src/osid/benchmark/matchers/` | baseline matchers: classical, LightGlue, LoFTR, RoMa, FlexGlue |
| `src/osid/benchmark/matchers/lightglue/_vendor/` | vendored LightGlue components (Apache 2.0) |
| `src/osid/benchmark/matchers/roma/_vendor/` | vendored RoMa inference code (MIT) |
| `src/osid/benchmark/matchers/flexglue/_vendor/` | vendored FlexGlue inference code (MIT) |
| `src/osid/model/` | reserved for the model under development; currently absent while being rebuilt |
| `src/osid/analysis/` | failure-analysis data, metrics, plots, tables, report |
| `src/osid/ui/` | local pair inspector and reference picker served by `main.py ui` |
| `configs/` | committed review state, e.g. `references.json` |
| `src/osid/benchmark/validation/` | HPatches sequence loading, MMA/HEA/corner-error metrics |
| `src/osid/utils/` | manifest-backed dataset, diagnostics, overlays, logging |
| `scripts/data/prepare_flickrlogos32.py` | FlickrLogos-32 download + manifest |
| `scripts/data/prepare_hpatches.py` | HPatches download + box-AP manifest |
| `scripts/data/prepare_prw.py` | PRW person-search manifest |
| `scripts/data/prepare_rpc.py` | RPC category-level manifest |
| `scripts/analysis/visualize_examples.py` | good/bad/false-positive prediction images |
| `scripts/analysis/diagnose.py` | single-pair overlay, stage, stability, and oracles |
| `scripts/analysis/visualize_matches.py` | match-overlay gallery from a result file |
| `scripts/bench/compare_datasets.py` | model × dataset result matrix |
| `scripts/bench/sweep.py` | one-factor keypoints/RANSAC/size/ratio sweeps |
| `scripts/bench/aggregate_runs.py` | mean/std over repeated runs |
| `scripts/bench/run_all.py` | bench-all orchestration across datasets |
| `scripts/analysis/plot_dataset_summary.py` | per-dataset devlog figures |
| `scripts/analysis/plot_prw_analysis.py` | PRW complexity figures |
| `scripts/analysis/analyze_results.py` | failure-analysis plots, CSVs, and report |
| `scripts/env/prepare_rocm_wheels.py` | vendor/retag AMD ROCm wheels for `uv lock` |
| `scripts/env/gpu_check.py` | ROCm / CUDA / device diagnostics |
| `docs/devnotes/` | weekly devlogs and devlog index |
| `docs/rocm-setup.md` | ROCm / WSL2 setup guide |
| `data/` | datasets (gitignored) |
| `outputs/` | benchmark results (gitignored) |
| `local_files/` | private drafts and notes (gitignored) |

## Setup

```bash
make rocm-wheels   # once on a fresh clone
make sync
make gpu
```

- Python 3.12 is required by the ROCm wheel pins.
- OpenCV 5 moved AKAZE to `cv2.xfeatures2d`; the project depends on
  `opencv-contrib-python`, not `opencv-python`.
- SuperPoint/LightGlue and ALIKED/LightGlue use `kornia` and download weights
  to `~/.cache/torch/hub/checkpoints` on first use.
- LightGlue runs with `flash=False` by default for ROCm compatibility.
- `--ratio` applies to classical matchers; LightGlue uses `filter_threshold=0.1`.
- RoMa and FlexGlue use vendored inference code and download official weights on
  first use. LoFTR uses Kornia's outdoor weights.
- On WSL2, run `bash scripts/env/setup_wsl_rocm.sh` first.

## Benchmarks

### Box protocol — FlickrLogos-32

```bash
make data-flickr
make bench
make bench MODELS="sift"
```

- 32 logo classes, 2,208 positive pairs + 320 cross-class negatives.
- One median-area reference crop per class; 69 positive queries per class.
- The official P1/P2/P3 split and the 3,000 no-logo negatives are not preserved.
- Metrics: hit rate at IoU@0.5, 11-point AP@0.5, mean IoU, match/inlier counts,
  latency mean/p50/p95.
- Outputs: `results.json`, `results.md`.

### HPatches validation

```bash
make data-hpatches
make hpatches
make hpatches MODELS="sift"
```

- 116 sequences, 580 reference/target pairs.
- Metrics: MMA@1/3/5/10, HEA@1/3/5/10, corner error.
- The report includes a literature reference table and per-split results.
- No separate validation script: use the same pipeline and `MODELS` registry.

### Other datasets

- PRW is distributed through Google Drive / Kaggle. Download and extract it
  under `data/prw`, then `make data-prw` builds query/gallery pairs from
  `query_box/`, `annotations/`, and `frame_test.mat`.
- RPC is downloaded from the public Hugging Face mirror by `make data-rpc`.
  It is category-level, so report it separately from instance-level AP.

Run every dataset whose data is present with
`make bench-all MODELS="sift orb"`; missing datasets are skipped.

### Examples and failure analysis

```bash
make examples
make analyze
make ui ARGS="--models sift roma"    # inspector + reference picker, :8765
make ui-smoke ARGS="--url http://127.0.0.1:8765"   # browser checks
make check-refs                       # chosen crops vs manifest
make diagnose MODEL=sift INDEX=0 ARGS="--seeds 5 --oracle"
make compare
make sweep ARGS="--keypoints 512 1024 --ransac 1 3 5"
```

- Examples: `outputs/flickrlogos32/examples/index.md`.
- Analysis: `outputs/flickrlogos32/analysis/analysis.md`, `diagnostics.md`,
  stage/slice CSVs, `pair_agreement.csv`, `hard_pairs.csv`, and plots.
- The benchmark records per-sample stage, inlier ratio, coverage,
  reprojection error, homography validity, and model parameters. Repeated runs
  can be aggregated with `scripts/bench/aggregate_runs.py`.

## Adding a model

1. Implement `FeatureMatcher.match(reference, query) -> MatchResult` in
   `src/osid/benchmark/matchers/` (classical or LightGlue subpackage).
2. Export it from the relevant `__init__.py`.
3. Register it in `MODELS` in `src/osid/benchmark/registry.py`.
4. Run both protocols:

```bash
make bench MODELS="loftr"
make hpatches MODELS="roma"
```

5. Update README/devnotes results if the change is user-visible.

Use the shared helpers in `base.py`: `ratio_test`, `estimate_homography`,
`keypoint_points`, `limit_keypoints`, and `to_gray`. If the matcher exposes a
per-match confidence, set `MatchResult.scores` aligned with `matches`; the
inspector renders it when present.

## Style

- Ruff, line length 88, Python 3.12.
- Lint rules: `E4`, `E7`, `E9`, `F`, `I`, `ANN`, `D`.
- Google-style docstrings and type hints on all function signatures.
- Keep protocol, dataset, and model code separate.
- Prefer small modules over one large file.

```bash
make check
make format
```

## Verification

- Run `make check` after code changes.
- Smoke-test with a subset before a full run: `make bench-smoke`.
- Confirm output JSON/Markdown exists and is well-formed.
- RANSAC is not seeded, so small run-to-run variation is expected.

## Git

- Use Conventional Commits: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`,
  `chore:`.
- One logical change per commit. Imperative subject; body explains what and why.
- Tag the end of each week as `week-N` with `make tag-week WEEK=N`; push the tag.
- Remote fetch uses HTTPS; push uses SSH (`git@github.com:OrangeKat/...`).
- Do not commit datasets, results, or private notes.
- Update the README and the current week devlog when behavior or results change.

## Documentation

- `README.md` — user-facing overview, setup, commands, current results.
- `docs/devnotes/README.md` — devlog index.
- `docs/devnotes/weekN-devnotes.md` — weekly progress, decisions, failures,
  metrics, and next steps.
- `docs/rocm-setup.md` — environment-specific setup and troubleshooting.

---
name: Classical proposals implementation
overview: "Research-grade classical proposal stack for SVHN Format 1: fixed preprocessing + pyramid + MSER + MSER-masked sliding window + geometry + NMS. Centralized YAML + generated GT priors; evaluate_proposals.py vs boxes.jsonl GT; sweep_proposals.py grids hyperparameters, scores every config against GT, and emits proposal_best.yaml. Smoke-test on `--limit N` before full val/test runs. Default: select best config on full val—test for selection is opt-in with methodology warning."
todos:
  - id: deps-opencv
    content: Add opencv-python-headless; create repo-root proposal/ module (Python subpackage next to datasets.py)—types, ProposalConfig YAML loader, no src/ layout
    status: pending
  - id: gt-stats-script
    content: Add script to compute train-split GT percentiles (box area fraction, aspect w/h) for filter bounds—single source of truth for dataset-calibrated thresholds
    status: pending
  - id: preprocess-pyramid
    content: Implement preprocess.py + pyramid.py with scale bookkeeping to original coords (SVHN defaults below)
    status: pending
  - id: mser-filters
    content: Implement mser.py + geometry.py (area/aspect/solidity/extent) + per-level caps
    status: pending
  - id: sw-nms
    content: Implement sliding_window.py (MSER-mask constrained) + nms.py + propose.py orchestration
    status: pending
  - id: eval-cli
    content: evaluate_proposals.py — --config; --limit N for subset (summary.json records limit/n_evaluated); --viz-worst-k
    status: pending
  - id: sweep-tuning
    content: sweep_proposals.py — same as evaluate per trial; --limit N for smoke sweeps; full val sweep for final proposal_best.yaml
    status: pending
  - id: readme-config
    content: README — PYTHONPATH=.; smoke --limit then full val sweep; val/test selection; gitignore outputs/
    status: pending
isProject: false
---

# Classical proposal stage: implementation plan (SVHN research defaults)

## Scope

This is the **localization experiment** for **Stanford SVHN Format 1** (full-frame PNGs in [`data/train/`](data/train/), [`data/test/`](data/test/)): one **fixed** classical pipeline whose hyperparameters are **dataset-calibrated** (train GT statistics) and **metric-refined** (validation IoU/recall). The implementation still uses a **config file** so the report can cite exact numbers—not because multiple optional product modes are required.

## Current baseline

- Ground truth and splits: [`data/gt/boxes.jsonl`](data/gt/boxes.jsonl), [`data/splits/split_train.txt`](data/splits/split_train.txt), [`data/splits/split_val.txt`](data/splits/split_val.txt); [`datasets.py`](datasets.py) [`GroundTruthIndex`](datasets.py) loads boxes by `image_id`.
- [`requirements.txt`](requirements.txt): add **`opencv-python-headless`** for MSER, contours, `cv2.dnn.NMSBoxes`.

## SVHN-specific recommendations (single pipeline to implement)

These are the **default choices** justified for **outdoor house-number crops** (variable illumination, texture, scale). Deviations belong in the **experiments / ablation** section of the report, not as unspecified “optional” branches in core code.

### Preprocessing (fixed chain)

1. **Color denoise:** **Bilateral filter** before luminance (preserves digit edges better than Gaussian on brick/concrete). Default starting point: `d=5`, `sigmaColor=75`, `sigmaSpace=75` (adjust only if eval shows oversmoothing).
2. **Luminance:** **Convert to grayscale**—MSER for stroke-like regions is standard on gray; SVHN color is not reliable for proposal stability.
3. **Lighting:** **CLAHE** on full-resolution gray (`clipLimit=2.0`, `tileGridSize=(8,8)`) as the primary fix for outdoor shadows; this is the main alternative to aggressive blur.

**Research note:** Document in the report that CLAHE can alter MSER behavior versus raw gray—show one failure/success pair in qualitative results.

### Pyramid (fixed policy)

- **Goal:** Multi-scale digits without flooding the budget with redundant tiny regions.
- **Recommendation:** **Three levels**, relative to **shorter side** of the original image (keeps behavior stable across aspect ratios): scales **`1.0`, `0.65`, `0.42`** (approximately half-octave steps), **minimum** edge length floor (e.g. do not go below **320 px** on the longer side for the smallest level—resize cap to avoid useless upsampling noise). Exact numbers live in [`configs/proposal.yaml`](configs/proposal.yaml).
- **Cap:** **`max_mser_regions_per_level`** (e.g. **80–150** range to refine on val): after geometry, keep the largest regions by **contour area** (proxy for salient strokes).

### MSER (fixed policy + dataset-calibrated areas)

- Use `cv2.MSER_create` with **OpenCV-documented** parameters; set `min_area` / `max_area` in **level pixels** consistently by converting **image-relative** area bounds from the calibration step (below).
- **Empirical calibration (recommended for this dataset):** On **`split_train.txt` only**, for each image load PNG size and GT boxes from [`boxes.jsonl`](data/gt/boxes.jsonl), convert each GT digit to **xywh** in **0-based** pixel coords (mirror [`matlab_style_crop_slices`](datasets.py) logic), compute **area fraction** ` (w*h)/(W*H)` and **aspect** `w/h`. Record **margins outside the 1st–99th percentile** (or 5th–95th if you prefer tighter priors) and use those as **`min_area_frac`**, **`max_area_frac`**, **`min_aspect`**, **`max_aspect`** for proposal filtering in **original** image space. This ties priors directly to **SVHN Format 1** in this repo rather than hand-picked constants.

### Geometry (always apply when contour exists)

For each MSER region, compute contour metrics:

| Signal | Rule |
|--------|------|
| Area | Within **calibrated** `[min_area_frac, max_area_frac]` of full image |
| Aspect `w/h` | Within **calibrated** bounds (SVHN single digits tend tall; wide boxes capture multi-digit merges—both appear in GT stats) |
| Solidity | **≥ 0.75** (reject wispy clutter; tune **±0.05** on val if recall drops) |
| Extent | **≥ 0.35** (reject extreme hollow / bar-shaped regions) |

If a region fails contour extraction, **drop** it (do not bypass solidity/extent—keeps behavior defined for the paper).

### Sliding window (restricted; not optional—complement to MSER)

**Multi-scale clarification:** Scale diversity is handled primarily by the **MSER pyramid** (same preprocess, three resized levels—MSER already emits boxes mapped back to full-res coordinates). **Sliding-window scale** here means **multiple window sizes**, **not** a full second pyramid sweep of SW.

- **Default policy (implement first):** Run masked SW **once in original image coordinates** using **several discrete window sizes** derived from train GT height percentiles (below). Do **not** rerun SW on every pyramid level unless a **val-driven ablation** shows a clear recall gap—the cost is large and overlaps what multi-level MSER already searches.
- **Optional ablation (report only if run):** Light **coarse SW** at a single downscaled copy (e.g. **0.5×** short side only) with **larger** strides and **strict caps**, merged after mapping to original coords—only to recover rare misses when digits are huge in the frame.

- Build a **binary mask** from the **union** of **dilated** MSER boxes (kernel ~**15×15** or scale with image short side), then **only** generate windows whose **center** lies inside the mask.
- **Window sizes:** three heights chosen from **train GT height percentiles** (e.g. 25th / 50th / 75th of digit **height** in pixels, clamped to sane range)—**square** `w×h` windows are acceptable for digit-like proposals.
- **Stride:** **~0.4× window side** (coarse enough for CPU; refine on val).
- **Cap:** **`max_sw_boxes_per_image`** after the **same** geometric filters (joint budget with MSER).

### NMS (metric-refined on val)

- Score each box for NMS with **contour area** (or bbox area if needed) so large stable strokes survive ties.
- **Starting point:** IoU threshold **`0.45`** (merge duplicates on the same stroke without killing adjacent digits—SVHN sequences need separation). **Tune on val** in **`[0.35, 0.60]`** using **mean best IoU per GT digit** vs **mean proposals/image** tradeoff curves for the report.

## Target pipeline (logic)

```mermaid
flowchart LR
  subgraph prep [Preprocess]
    Img[BGR_uint8]
    Bilat[bilateral_denoise]
    Gray[grayscale]
    CLAHE[clahe]
    MSER_In[MSER_input_U8]
  end
  subgraph pyr [Pyramid]
    Scales[three_levels_short_side]
    Lev[resized_levels]
  end
  subgraph mser [MSER_track]
    MSER_cv[detectRegions]
    ToBox[points_to_xywh]
    Geom1[geometry_filters]
    Cap1[cap_per_level_by_area]
  end
  subgraph sw [SW_masked]
    Mask[dilated_MSER_union_mask]
    Grid[sparse_centers_in_mask]
    Geom2[geometry_filters]
    Cap2[cap_sw_total]
  end
  subgraph merge [Merge_and_NMS]
    Cat[concat_xywh]
    NMS_cv[NMSBoxes_scored_by_area]
    Out[final_proposals]
  end
  Img --> Bilat --> Gray --> CLAHE --> MSER_In
  MSER_In --> Scales --> Lev
  Lev --> MSER_cv --> ToBox --> Geom1 --> Cap1
  Cap1 --> Mask --> Grid --> Geom2 --> Cap2
  Cap1 --> Cat
  Cap2 --> Cat
  Cat --> NMS_cv --> Out
```

**Coordinates:** All outputs in **original image** space; scale `xywh` from each pyramid level using `orig_size / level_size`.

## Repo layout

**No separate installable package or `src/` tree.** Implement classical proposals as a **repo-root Python subpackage** [`proposal/`](proposal/) (sibling to [`datasets.py`](datasets.py) / [`build_gt.py`](build_gt.py)): normal imports **`from proposal.geometry import …`**, **`from proposal.propose import propose`**. Scripts live under [`scripts/`](scripts/) or stay as **`evaluate_proposals.py`** at root if you prefer zero nesting—prefer **`scripts/`** for clarity. Run everything with **working directory = repo root** and **`PYTHONPATH=.`** (or **`python -m`** for modules).

| Path | Role |
|------|------|
| [`proposal/__init__.py`](proposal/__init__.py) | Re-export public API (`propose`, `ProposalConfig`) if desired |
| [`proposal/types.py`](proposal/types.py) | `BBox` (`xywh`), clipping, GT→xywh helpers consistent with [`datasets.py`](datasets.py) |
| [`proposal/preprocess.py`](proposal/preprocess.py) | Bilateral → gray → CLAHE |
| [`proposal/geometry.py`](proposal/geometry.py) | Filters + contour solidity/extent |
| [`proposal/pyramid.py`](proposal/pyramid.py) | Three-level pyramid + scale metadata |
| [`proposal/mser.py`](proposal/mser.py) | MSER → boxes in original coords |
| [`proposal/sliding_window.py`](proposal/sliding_window.py) | Mask-constrained SW |
| [`proposal/nms.py`](proposal/nms.py) | Scored NMS wrapper |
| [`proposal/propose.py`](proposal/propose.py) | `propose(image_bgr, ProposalConfig) -> list[BBox]` |
| [`proposal/config.py`](proposal/config.py) | **`ProposalConfig`** load / merge **`gt_priors_generated.yaml`** |
| [`proposal/evaluate.py`](proposal/evaluate.py) | Shared **`evaluate_image_list`** used by **`evaluate_proposals.py`** and **`sweep_proposals.py`** |
| [`configs/proposal.yaml`](configs/proposal.yaml) | **Single tuneable pipeline** — preprocess / pyramid / mser / geometry / sw / nms / budgets (see centralized config below) |
| [`configs/gt_priors_generated.yaml`](configs/gt_priors_generated.yaml) | **Written only by** `compute_gt_prior_stats.py` (train split); **merged at load** into `ProposalConfig` — never hand-edit |
| [`scripts/compute_gt_prior_stats.py`](scripts/compute_gt_prior_stats.py) | Train-split empirical percentiles → **`gt_priors_generated.yaml`** |
| [`scripts/evaluate_proposals.py`](scripts/evaluate_proposals.py) | `--config` required → **[`outputs/proposal_eval/<run_id>/`](outputs/proposal_eval/)** `summary.json` + tables |
| [`scripts/visualize_proposals.py`](scripts/visualize_proposals.py) | Same `--config`; writes step panels under [`outputs/pipeline_viz/`](outputs/pipeline_viz/) |
| [`scripts/sweep_proposals.py`](scripts/sweep_proposals.py) | **Required for automated best-config selection:** expands `tuning_sweep` in [`configs/proposal.yaml`](configs/proposal.yaml), runs full pipeline + GT metrics per combo, ranks configs, writes **[`configs/proposal_best.yaml`](configs/proposal_best.yaml)** + **`outputs/proposal_eval/sweep_<run_id>/`** (see sweep section) |

Document in [`README.md`](README.md): **cd to repo root**, `export PYTHONPATH=.` (or Windows equivalent), then `python scripts/evaluate_proposals.py …`. No **`pip install -e .`** required unless you later add a minimal `pyproject.toml`.

### Where preprocess and pipeline visualizations are saved

All generated figures stay **under the repo root**, **gitignored**, so runs do not clutter git history.

| Root | Purpose |
|------|---------|
| [`outputs/pipeline_viz/`](outputs/pipeline_viz/) | Default tree for qualitative debugging and report panels |

**Recommended layout (implement consistently):**

```text
outputs/pipeline_viz/
  runs/
    <run_id>/                          # ISO timestamp or config hash — reproducibility in captions
      <safe_image_id>/                  # e.g. train__404_png (slashes → underscores)
        01_input_bgr.png
        02_bilateral.png
        03_grayscale.png
        04_clahe.png
        pyramid/
          level_00_s1.000.png           # optional: CLAHE or gray per level before MSER
          level_01_s0.650.png
          level_02_s0.420.png
        mser/
          level_00_boxes.png            # overlays on that level or mapped to full-res
        mask_dilated.png                # SW constraint mask on full-res gray
        proposals_final.png             # boxes after SW + NMS on input
```

**Rules:**

- **`run_id`** defaults to **`UTC` timestamp** (`YYYYMMDD_HHmmss`) or **`--run-id`** CLI override when comparing configs side-by-side in the paper.
- **`safe_image_id`** = `image_id` from manifests with **`/` → `__`** and **`..` stripped**—one folder per frame so batches do not overwrite.
- **Convention (fixed):** Numeric **`outputs/proposal_eval/<run_id>/summary.json`** (aggregate metrics + config hash/path copy for reproducibility). Qualitative overlays for worst/best **`k`** images go to **`outputs/pipeline_viz/runs/<run_id>/`** so preprocess debug and eval failures share the same **`run_id`** when both scripts get **`--run-id`** (optional sync).

Add **`outputs/`** (or at least **`outputs/**/*`**) to [`.gitignore`](.gitignore) when implementation lands.

## Centralized configuration and tuning

**Rule:** No proposal hyperparameters live as literals in Python beyond defaults used only when a key is missing. Every stage reads **`ProposalConfig`** built from YAML.

**Load order (implement in one loader function):**

1. Parse **[`configs/proposal.yaml`](configs/proposal.yaml)** (authoritative user/tuned file).
2. If **`configs/gt_priors_generated.yaml`** exists (after running **`compute_gt_prior_stats.py`**), **deep-merge** it under a fixed namespace e.g. **`geometry.gt_priors`** — generated file **only** supplies **`min_area_frac`**, **`max_area_frac`**, **`min_aspect`**, **`max_aspect`** (and optional SW size percentiles).
3. CLI **`--config path/to/other.yaml`** overrides the base path for reproducibility sweeps / paper appendix configs.

**YAML sections (conceptual):** `preprocess`, `pyramid`, `mser`, `geometry` (includes **`solidity_min`**, **`extent_min`** — the knobs you tune on val), `sliding_window`, `nms`, `budgets` (`max_mser_regions_per_level`, `max_sw_boxes_per_image`). Nested **`tuning_sweep`** lists axes (e.g. `nms.iou_threshold: [0.35, 0.45, 0.55]`, `budgets.max_mser_regions_per_level: [80, 120]`) — consumed **only** by **`sweep_proposals.py`**; Cartesian product (document total count in README—cap **`max_configs`** in YAML to avoid accidental factorial blowups).

**Workflow:**

1. **Train split once:** `python scripts/compute_gt_prior_stats.py --config configs/proposal.yaml` → refreshes **`gt_priors_generated.yaml`**.
2. **Automated selection (recommended):** `python scripts/sweep_proposals.py --config configs/proposal.yaml --split val` → scores **every grid point** against **[`data/gt/boxes.jsonl`](data/gt/boxes.jsonl)** on **`split_val.txt`** → writes **`configs/proposal_best.yaml`** + sweep artifacts (below). Use **`proposal_best.yaml`** as the frozen proposal config for downstream CNN + `run.py`.
3. **Manual spot-check:** `evaluate_proposals.py --config configs/proposal_best.yaml --split val` and **`visualize_proposals.py`** on worst-**k** images if metrics look wrong.
4. **Paper / grading:** Report sweep **`grid_results.csv`**, selection rule, and **`proposal_best.yaml`** hash. **Final unbiased localization number:** run **`evaluate_proposals.py --config configs/proposal_best.yaml --split test` exactly once** after locking the YAML (see split discipline below).

## Hyperparameter sweep vs ground truth (best digit-detection config)

**Purpose:** Systematically compare **all combinations** defined in **`tuning_sweep`**, using the **same GT comparison** as [`evaluate_proposals.py`](scripts/evaluate_proposals.py) (per-digit best IoU, hit rate @0.5, proposal counts, optional union metric). **No separate “digit classifier” here**—this sweep optimizes **classical detection / proposals** only; “digit detection” in the sense of **finding digit-shaped regions** aligned with GT boxes.

**Algorithm (implement):**

1. Load base **`proposal.yaml`** (without expanding sweep keys into the live pipeline until merged).
2. Build the Cartesian product of all **`tuning_sweep`** lists; if product size **`> max_configs`**, abort with a clear error (force user to narrow axes).
3. For each combo: **deep-merge** overrides into a **temporary resolved config** (in-memory or **`outputs/proposal_eval/sweep_<run_id>/configs/<trial_id>.yaml`**).
4. Run **`propose()`** on every image in the chosen split; compute metrics vs GT (**identical code path** as single-eval script—shared **`evaluate_image_list(...)`** in **[`proposal/evaluate.py`](proposal/evaluate.py)**, called by both CLI scripts).
5. **Rank trials** by a **fixed rule** documented in YAML (default: maximize **`mean_best_iou_per_gt`**, break ties by higher **`frac_gt_iou_ge_0.5`**, then by **lower** **`p95_num_proposals`** subject to optional **`constraints.max_p95_proposals`** if set).
6. **Emit winner:** copy winning resolved YAML to **[`configs/proposal_best.yaml`](configs/proposal_best.yaml)** and write **`winner.json`** (trial id, metrics, selection rule).

**Outputs under `outputs/proposal_eval/sweep_<run_id>/`:**

| Artifact | Role |
|----------|------|
| `grid_results.csv` | One row per trial: merged hyperparameters + all metrics |
| `winner.json` | Best trial id + metric vector + path to **`proposal_best.yaml`** |
| `configs/*.yaml` | *(Optional)* Saved per-trial YAML for exact replay |

**Split policy (important):**

| Mode | Command | Use case |
|------|---------|----------|
| **Default (recommended)** | `--split val` | Select **`proposal_best.yaml`** without touching **test**—preserves **test** for one honest final eval |
| **Test selection (requested)** | `--split test` **plus** `--allow-test-selection` (or similar explicit flag) | Runs sweep on **`split_test.txt`** and picks the winner there. **Methodology cost:** that **test** score is **no longer an unbiased generalization estimate** because it was used for model selection. **Mitigation for the write-up:** (a) still report the number but label it “test-tuned”; (b) or reserve a **fresh** held-out subset not used in any sweep; (c) or report **val-selected** as primary and **test** only as secondary. The README must print a loud warning when the flag is used.

**Practical note:** Full sweeps over **val** (~4.6k images × many configs) are expensive—support **`--limit`** per trial during development; production sweep runs overnight or on a machine with time budget.

## How you evaluate the pipeline

**Command:** `evaluate_proposals.py` with **`--config`**, **`--split val`** (and **`--data-root`**, **`--gt`**, **`--split-file`** if not default). Writes **`outputs/proposal_eval/<run_id>/summary.json`** containing at least:

| Field | Meaning |
|--------|--------|
| `mean_best_iou_per_gt` | Primary optimization target for localization quality |
| `frac_gt_iou_ge_0.5` | Recall-style hit rate at box level |
| `mean_num_proposals` / `p95_num_proposals` | FP / compute load |
| `mean_best_iou_union` | Optional — vs union of all GT boxes in image |
| `config_path` + `config_sha256` | Reproducibility |

Per-image CSV optional for finding outliers.

### Smoke testing on a smaller subset (required workflow)

Before running **full val** (~4.6k frames) or a large Cartesian sweep, **always** validate code paths and rough hyperparameter ordering on a **truncated split**:

| CLI flag | Behavior |
|----------|-----------|
| **`--limit N`** | Evaluate only the **first `N`** `image_id` lines from the chosen split file (**deterministic**: same order as on disk). **`N`** in the **50–300** range is typical for iteration; **`--limit 30`** for CI-speed smoke. |
| Applies to | Both **`evaluate_proposals.py`** and **`sweep_proposals.py`** (**each trial** respects the same limit). |

**`summary.json` / `winner.json` must record** **`limit`** (nullable) and **`n_images_evaluated`** so logs and paper artifacts clearly distinguish **subset runs** from **full-split runs**.

**Publication / final config rule:** **`configs/proposal_best.yaml` produced under `--limit`** is **development-only** unless you **re-run** **`sweep_proposals.py`** on the **full val split with no limit** (or explicitly document that the reported numbers come from a fixed smoke subset—usually inferior for grading). Workflow: **smoke** → fix bugs / narrow sweep grid → **full val sweep** → optional single **test** eval.

**Optional:** Commit a tiny **[`data/splits/split_val_smoke.txt`](data/splits/split_val_smoke.txt)** (e.g. **200** lines copied from **`split_val.txt`**) only if you want a **frozen** subset for reproducible figures; otherwise **`--limit`** on **`split_val.txt`** is enough.

**Split discipline:** **Train** → generate priors only (**`compute_gt_prior_stats.py`**). **Val** → **`sweep_proposals.py --split val`** (or manual **`evaluate_proposals.py`**) to choose **`proposal_best.yaml`**. **Test** → **`evaluate_proposals.py --config configs/proposal_best.yaml --split test` exactly once** for the reported **unbiased** localization score **if** test was **not** used inside **`sweep_proposals.py`**. If you sweep on test and pick the winner, treat the resulting test metric as **optimistically biased** unless you disclose and defend it (see sweep section).

## How you modify the pipeline when it is not working

Use **`summary.json`** first, then **visuals** for diagnosis.

```mermaid
flowchart TD
  LowRecall[Low_frac_iou_ge_0_5_or_low_mean_best_iou]
  TooMany[High_mean_or_p95_proposals]
  LowRecall --> DiagnoseViz[Open_pipeline_viz_for_worst_k_images]
  DiagnoseViz --> PrepIssue[Preprocess_MSER_starved_or_blurred]
  DiagnoseViz --> PropMissed[GT_digit_no_nearby_proposal]
  PrepIssue --> TunePrep[Adjust_CLAHE_or_bilateral_in_YAML_only]
  PropMissed --> TuneGeom[Relax_geometry_or_area_bounds_in_YAML]
  PropMissed --> TunePyr[Verify_pyramid_scales_and_level_caps]
  TooMany --> TuneNMS[Tighten_nms_iou_or_lower_caps]
  TooMany --> TuneGeomStrict[Tighten_solidity_extent_or_aspect]
```

**Concrete YAML levers (centralized — no code edits for routine tuning):**

| Symptom | Likely cause | Turn first (in `proposal.yaml`) |
|--------|----------------|----------------------------------|
| Almost no proposals | Filters too tight / CLAHE too aggressive | Relax **`geometry.gt_priors`** only after re-checking stats; lower **`solidity_min`** / **`extent_min`** slightly; widen **`min_area_frac`** margin only if stats script re-run supports it |
| Thousands of boxes | MSER/SW flood | Raise **`nms.iou_threshold`**; lower **`budgets.max_*`**; increase **`sliding_window.stride_frac`** |
| Duplicate boxes on one digit | NMS too weak | **`nms.iou_threshold` ↑** toward **0.5–0.6** |
| Adjacent digits merge | NMS too strong | Lower **`nms.iou_threshold`** toward **0.35–0.45**; check SW window sizes not huge |
| SW useless / empty mask | MSER missed regions | Increase **`mask.dilate_kernel`** (YAML); fix MSER side first |
| Good MSER on viz, bad IoU | Coordinate bug | Fix implementation — not YAML |

**Always** regenerate **`outputs/pipeline_viz/`** for the **same `image_id`s** after a config change (`visualize_proposals.py --image-id ...`) to confirm the failure mode moved.

## Evaluation (research metrics)

- **Primary:** Per **GT digit box**, `max IoU` vs any proposal → **mean** over all GT boxes on **val**; fraction with IoU ≥ **0.5**.
- **Efficiency:** Mean and **p95** proposals per image (report both—reviewers care about FP rate).
- **Secondary (aligns with union-box binary CNN research):** IoU of best proposal vs **axis-aligned union** of all GT boxes in the image.
- **Test split:** Run **once** with **`proposal_best.yaml`** after sweep **if** selection was **val-based**. If selection used **test**, report methodology carefully (biased estimate); prefer reporting **val sweep → proposal_best → single test eval** as the primary story.

## Implementation order

1. OpenCV dep + **`proposal/`** module skeleton + YAML loader (**[`configs/proposal.yaml`](configs/proposal.yaml)** + merge **`gt_priors_generated.yaml`**).
2. **`compute_gt_prior_stats.py`** on **train** split → **`gt_priors_generated.yaml`**.
3. Preprocess + pyramid + MSER + geometry + caps.
4. Dilated-mask sliding window + merge + NMS.
5. Shared **`evaluate_image_list`** + **`evaluate_proposals.py`** (single config → **`summary.json`**) — **must exist before sweep**.
6. **`sweep_proposals.py`** with **`--limit`** (smoke) → debug; then **full** **`sweep_proposals.py --split val`** (no limit) → **`proposal_best.yaml`** + **`grid_results.csv`**.
7. **`evaluate_proposals.py --config configs/proposal_best.yaml --split test`** once for the final results table (**preferred**); if sweep used **`--split test --allow-test-selection`**, skip redundant test eval or label numbers per methodology notes above.
8. Qualitative overlays + **`.gitignore`** **`outputs/`**.

## Risks / notes

- **Speed / workflow:** Use **`--limit`** (see **Smoke testing**) until behavior is sane; then full val; **full val × many sweep trials** may need overnight—plan wall time before deadline.
- **Course compliance:** Localization stays classical; CNN stages remain downstream.
- **Write-up:** Every “knob” in YAML should map to either **train GT calibration** or **val sweep / metric tuning**—no unexplained magic numbers.
- **Test leakage:** If **`--split test`** is used in **`sweep_proposals.py`**, the **best config is fit to test**—state this explicitly in the report or prefer **val sweep + one test eval**.

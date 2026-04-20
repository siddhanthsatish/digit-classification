---
name: Digit CNN Pipeline Plan
overview: "CS 6476 digit pipeline: Phase 1 done via flat `build_gt.py` + `datasets.py` (GT JSONL + splits under `data/`); remaining: scratch + VGG16 classifiers, classical proposals (MSER / sliding-window + pyramid + NMS), `run.py` → graded_images—no YOLO-style detectors."
todos:
  - id: env-data
    content: "`build_gt.py` parses digitStruct.mat → data/gt/boxes.jsonl + data/splits/*.txt (75/15/10); `datasets.py` loads PNGs + JSONL only"
    status: completed
  - id: train-scratch
    content: Implement custom CNN + training loop, logging, best checkpoint, test metrics
    status: pending
  - id: train-vgg
    content: Implement VGG16 fine-tuning (11-class head), training curves, checkpoint
    status: pending
  - id: proposal-pipeline
    content: Implement preprocessing, pyramid, MSER/sliding-window, NMS, ROI→classify→sequence
    status: pending
  - id: run-readme
    content: Implement run.py → graded_images/1..5.png; README with relative paths and grader commands
    status: pending
isProject: false
---

# Digit classification and detection pipeline (PDF implementation)

## Context

The repo contains the assignment PDF ([Final Project_Classification and Detection with Convolutional Neural Network.pdf](Final%20Project_Classification%20and%20Convolutional%20Neural%20Network.pdf)) and an extracted SVHN Format 1 **`data/`** tree (see below). The implementation must satisfy Georgia Tech CS 6476 rules: **region proposal is separate from classification**, **both a from-scratch CNN and VGG16-with-pretrained-weights** must be trained on your data, and **one-stage detectors (e.g., YOLO) are explicitly disallowed**.

**Dataset:** [Stanford SVHN](http://ufldl.stanford.edu/housenumbers/) — **Format 1 (full frames)**.

### Observed layout in this repo (`data/`)

- **`data/train/`** and **`data/test/`** each contain many **`*.png`** files (numeric names like `1.png`) plus **`digitStruct.mat`** (standard SVHN name — not `digitsStruct`). Reference helper: [`data/train/see_bboxes.m`](data/train/see_bboxes.m) loads `digitStruct.mat` and iterates `digitStruct(i).name` and `digitStruct(i).bbox(j)` with fields **`top`, `left`, `height`, `width`, `label`** (MATLAB 1-based indices in the script).
- **Approximate counts:** ~**33,402** PNGs under `train/`, ~**13,068** under `test/` (~**46.5k** images total to pool before your 75/15/10 split).
- **Same basename, different files:** **`data/train/1.png`** and **`data/test/1.png`** are unrelated images; only the numeric stem matches. **Do not rename** PNGs on disk unless you deliberately adopt a flat copy workflow (below). Instead give every frame a stable **`image_id`** used everywhere in **`data/gt/`** and **`data/splits/`**.
- **`image_id` convention (recommended):** POSIX-style path relative to **`data/`**, using the **SVHN source folder name** + basename: e.g. **`train/1.png`** and **`test/1.png`**. These strings are **distinct keys** in JSON and in split manifests—no ambiguity. Resolver: `data_dir / parts[0] / parts[1]` → unique file.
- **Optional alternate encoding:** Equivalent structured form `{"source": "train", "name": "1.png"}` or a single string **`train__1.png`** as a key only (still load from `data/train/1.png`). Avoid bare **`1.png`** as a global key.
- **Split manifest naming:** Prefer **`split_train.txt`**, **`split_val.txt`**, **`split_test.txt`** (or `fold_*.txt`) for the **75 / 15 / 10 ML splits**, so filenames are not confused with SVHN folders **`data/train/`** / **`data/test/`**. Each line is one **`image_id`** (e.g. `train/404.png` or `test/404.png`).
- **MAT format:** Files are **MATLAB v7.3 (HDF5)**. `scipy.io.loadmat` will **not** read them; use **`h5py`** (manual dereferencing of `#refs#` / object references) or a helper such as **`mat73`**. Top-level groups expose `digitStruct/name` and `digitStruct/bbox` as `(N, 1)` object datasets whose cells point to **HDF5 references**; bbox groups expose **`height`, `label`, `left`, `top`, `width`** with **variable-length digit lists per image**.
- **Archives present:** `data/train.tar` and `data/test.tar` sit beside the extracted folders (optional for README “extract if missing”).

**Pipeline:** All **ground-truth handling** (pooling, splitting, box/label extraction) is **Phase 1** and **persists under `data/`** (see Phase 1). Later phases **read only** those artifacts—**no** re-parsing `digitStruct.mat` in training scripts. Classifier crops from exported **digit boxes**; **background** sampling uses exported box masks. **Inference** (`run.py`) still does **not** use GT for localization.

**Grading contract:** Graders run **one file**: `run.py`. It must write **`graded_images/1.png` … `graded_images/5.png`** showcasing different **scales, orientations, locations, and lighting**. Include **`README.md`** with relative-path-only usage. Forward pass should remain **reasonable on CPU**.

---

## High-level architecture

```mermaid
flowchart LR
  subgraph prep [Preprocessing]
    I[Input image]
    Denoise[Denoise / normalize / CLAHE optional]
    Pyramid[Image pyramid]
  end
  subgraph propose [Region proposal separate from CNN]
    MSER[MSER candidates]
    SW[Sliding window on pyramid levels]
    NMS[Non-max suppression merge]
  end
  subgraph clf [CNN classifier PyTorch or TF]
    Crop[ROI crops resized to classifier input]
    Model[Scratch CNN or fine-tuned VGG16]
    Pred[Per-box digit logits]
  end
  subgraph post [Postprocess]
    Seq[Left-to-right digit sequence]
    Viz[Annotated output image]
  end
  I --> Denoise --> Pyramid
  Pyramid --> MSER
  Pyramid --> SW
  MSER --> NMS
  SW --> NMS
  NMS --> Crop --> Model --> Pred --> Seq --> Viz
```

**Course requirement:** The **proposal stage** must not be a single neural detector that jointly localizes and classifies; classical MSER and/or sliding window + pyramid satisfies the spec.

---

## Recommended stack (adjust if you prefer TensorFlow)

- **PyTorch** + **torchvision** (VGG16 + weights), **OpenCV** (MSER, pyramid, NMS, geometric ops), **NumPy**, **`h5py`** (or **`mat73`**) for **`digitStruct.mat`**.
- **Relative paths** everywhere; optional `pathlib` rooted at repo directory.

If you strongly prefer TensorFlow/Keras, mirror the same split: OpenCV proposals + Keras/VGG16 fine-tuning + custom CNN in Keras.

---

## Directory layout (suggested)

| Path | Purpose |
|------|---------|
| `run.py` | **Only entry point graders run**; loads best checkpoint, runs pipeline on chosen test images, writes `graded_images/*.png` |
| `README.md` | conda/env note, download SVHN instructions, train + evaluate + run commands |
| `requirements.txt` or `environment.yml` | Match TA versions when you obtain the Canvas file |
| `data/train/`, `data/test/` | **Raw SVHN:** PNG frames + **`digitStruct.mat`** (HDF5 v7.3); optional `train.tar` / `test.tar` at `data/` |
| `data/splits/` | **Phase 1 output:** split manifest(s)—which **qualified** image paths belong to **train / test / validation** (75 / 15 / 10), plus config (seed, version) |
| `data/gt/` (name flexible) | **Phase 1 output:** canonical GT—JSONL/JSON whose **primary key is `image_id`** (`train/...` vs `test/...`), mapping to **ordered** `{top,left,width,height,label}` per digit. Same **`image_id`** strings as in **`data/splits/`**. Optional: checksum of source MAT for cache invalidation. |
| `src/` or modular package | `preprocess.py`, `proposal.py`, `models.py`, `train.py`, `evaluate.py`, `pipeline.py`, `viz.py` |
| `checkpoints/` | Saved weights (gitignored) |
| `experiments/` or `logs/` | Curves, metrics (optional gitignore) |
| `assets/test_images/` | Five (or more) images you own or generate for `run.py` |

---

## Phase 1: All source truth — parse once, persist under `data/`

Phase 1 is the **only** place that touches **`digitStruct.mat`** and **defines every supervised signal**. Training code (Phases 2–3) and optional detection metrics (Phase 6) **only read files under `data/`** (exported GT + splits). **`run.py` / inference never load GT for localization.**

**Deliverables (all relative to repo root, stay under `data/`):**

1. **HDF5 ingestion:** Implement a **one-shot** builder (script or module invoked explicitly, e.g. `python -m ... build_gt`) using **`h5py`** / **`mat73`** that walks **`data/train/digitStruct.mat`** and **`data/test/digitStruct.mat`**, dereferences **`name`** and **`bbox`** (`top`, `left`, `height`, `width`, `label`), clamps to image bounds like [`see_bboxes.m`](data/train/see_bboxes.m), and verifies each **`name`** resolves to an existing PNG under the same folder.
2. **Canonical GT export (`data/gt/`):** Write artifacts (e.g. **`boxes.jsonl`**) where each record has **`image_id`** = `train/7.png` or `test/7.png` (relative to **`data/`**) plus **ordered digit boxes + labels**. **`train/7.png` and `test/7.png` are different records.** Optional secondary field `resolved_path`: `train/7.png` → filesystem path `data/train/7.png`.
3. **Combine and split (`data/splits/`):** Merge lists of **`image_id`** values from both SVHN folders; apply **75% / 15% / 10%** ML splits with fixed **seed**; save **`split_train.txt`**, **`split_val.txt`**, **`split_test.txt`** (one **`image_id` per line**, UTF-8). Names avoid clashing with SVHN **`data/train/`** directory.
4. **Dataset API for later phases:** Define a thin **Dataset** class that reads **`data/splits/`** + **`data/gt/`** + PNG bytes only—**no HDF5**. It yields digit crops (class 0–9), background crops (class 10) sampled using **exported** boxes, and augmentations (**rotation, scale, photometric, Gaussian noise**) on the **training** split only.
5. **Classes:** **11 outputs**—digits **0–9** + **background**; document mapping in README.

**Inference reminder:** **`run.py`** uses **proposal + CNN only**—no `data/gt/` for localization.

---

## Phase 2: Classifier A — custom CNN from scratch

Consume **only** Phase 1 outputs: **`data/splits/`**, **`data/gt/`**, and PNGs—**no MAT / HDF5** in this phase.

- Small CNN (several conv blocks + pooling + FC) appropriate for **32×32** SVHN-style inputs (resize all crops to fixed size).
- Train with **CrossEntropyLoss**, **SGD or Adam**; log **train** and **validation** (10%) loss and accuracy each epoch; use **test** (15%) only for **final** reported metrics after choosing hyperparameters from validation behavior.
- **Early stopping** or fixed epoch budget with justification (learning rate schedule optional).
- Save best checkpoint by **validation** metric (not test).

---

## Phase 3: Classifier B — VGG16 + pretrained weights

Same **Phase 1** data path as Phase 2 (`data/splits/` + `data/gt/` + images).

- Load **ImageNet-pretrained VGG16** (torchvision), **replace final FC** with **11 outputs**, optionally freeze early layers initially then unfreeze for fine-tuning (document what you froze and why).
- Same preprocessing tensor norms as torchvision VGG expects (e.g., ImageNet normalization on resized crops—note in report if this differs from scratch model input stats).
- Train with same split and comparable augmentation; log curves; save best checkpoint.

---

## Phase 4: Detection / proposal pipeline (non-learned core)

1. **Preprocessing for noise and lighting:** e.g., bilateral or mild Gaussian smoothing for noise; **CLAHE** or histogram adjustment for illumination; optional conversion to grayscale for MSER stability (document tradeoffs).
2. **Multi-scale search:** **image pyramid** (scale factors + fixed window or MSER at each level).
3. **MSER:** extract regions; filter by aspect ratio, area, solidity to reduce false positives.
4. **Sliding window (optional complement):** stride and window size per pyramid level; expensive—**mitigate** with coarse stride, size limits, or running only where MSER is weak.
5. **NMS** across scales and methods to merge overlapping boxes.
6. **Per-box inference:** warp each ROI to classifier input size; run **digit classification**; assign confidence; filter low confidence.
7. **Sequence ordering:** sort digit boxes **left-to-right** (and row-aware if needed) to produce a string (e.g., `"123"`).

**Final pipeline model:** Load checkpoints for **both** classifiers if you want internal comparison in code; **prefer the empirically better model on validation** for defaults in `run.py`, and confirm with **test** metrics in the report (config flag or constant).

---

## Phase 5: `run.py` and graded outputs

- **Inputs:** Either bundled images under `assets/test_images/` or generate synthetic composites (addresses on noisy backgrounds)—all via **relative paths**.
- **Output:** Create `graded_images/` if missing; write **`1.png`–`5.png`** with **overlays** (bounding boxes + predicted digit string) such that collectively they show **scale, rotation, position, lighting** variation as required.
- **Determinism:** Fixed random seeds where applicable; document GPU vs CPU in README.

---

## Phase 6: Evaluation artifacts (for code grading + report)

- **Training curves:** train + **validation** (10%); **test** (15%) only in final summary tables for **both** models.
- **Table:** test accuracy (and optionally per-digit confusion) for scratch vs VGG.
- **Ablation hooks (optional but report-friendly):** proposal vs full pipeline on held-out images; compare proposals to **`data/gt/`** boxes (IoU/recall) using **`data/splits/`**—still **no** MAT parsing outside Phase 1.

---

## Report alignment (non-code but tied to implementation)

The PDF asks for **4–6 page PDF**: intro, related work, **method** (each stage: preprocessing, proposal, CNN, postprocess), **experiments** (curves, tables, comparisons), **failure cases** with images. Implement logging and saving figures so you can paste them into the write-up.

---

## Risks and mitigations

| Risk | Mitigation |
|------|------------|
| MSER + sliding window too slow on CPU | Limit pyramid depth, max image size, stride; shrink search to MSER boxes first |
| Too many false ROI | Strong NMS, aspect/area filters, confidence thresholding |
| YOLO-style temptation | Stay with **separate** proposal + classifier per assignment |
| Absolute paths | Use `Path(__file__).resolve().parent` base directory |
| Same basename in train/ and test/ | Merge and manifest on **qualified path** (`train/1.png` ≠ `test/1.png`) |
| `digitStruct.mat` not readable by scipy | Use **h5py** / **mat73** for MATLAB v7.3 HDF5 |

---

## Implementation order (recommended)

1. **Phase 1:** Build **`data/gt/`** + **`data/splits/`** from raw **`digitStruct.mat`**; verify **Dataset** reads only **`data/`**.
2. Baseline training loop for **scratch CNN** on Phase 1 crops (plus background class).
3. Add **VGG16** fine-tuning path and metric comparison.
4. Build **proposal + NMS + crop + classify** full pipeline using the better classifier.
5. Polish **`run.py`** + **README** + checkpoint defaults for graders.

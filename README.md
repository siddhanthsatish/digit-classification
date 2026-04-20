# Digit classification (SVHN)

Georgia Tech **CS 6476–style** digit detection and recognition. Assignment PDF: [`Final Project_Classification and Detection with Convolutional Neural Network.pdf`](Final%20Project_Classification%20and%20Detection%20with%20Convolutional%20Neural%20Network.pdf).

## What’s in this repo

| Item | Role |
|------|------|
| [`build_gt.py`](build_gt.py) | **Run once:** reads `digitStruct.mat` → writes `data/gt/` + `data/splits/` |
| [`datasets.py`](datasets.py) | PyTorch **`DigitCropDataset`** / **`BackgroundCropDataset`** reading those exports only |
| [`requirements.txt`](requirements.txt) | Dependencies (`h5py`, NumPy, Pillow, torch, …) |
| `data/train/`, `data/test/` | SVHN Format 1 PNGs + `digitStruct.mat` |

No package install step: run scripts from the **repository root** so imports like `from datasets import …` work.

## Requirements

- Python **3.10+**

```bash
pip install -r requirements.txt
```

## One-time ground truth (`build_gt.py`)

```bash
python build_gt.py
```

- **`--seed`** (default `42`): controls shuffle before the **75% / 15% / 10%** split (`split_train` / `split_test` / `split_val`).
- **`--repo-root`**: directory that contains **`data/`** (default: folder where `build_gt.py` lives).

Creates:

| Path | Contents |
|------|-----------|
| `data/gt/boxes.jsonl` | One JSON object per line: **`image_id`** (`train/…` or `test/…`), **`boxes`** (`top`, `left`, `height`, `width`, `label`) |
| `data/gt/meta.json` | SHA-256 of MAT files + export metadata |
| `data/splits/split_train.txt`, `split_test.txt`, `split_val.txt` | ML splits (one **`image_id`** per line); `train/1.png` ≠ `test/1.png` |
| `data/splits/meta.json` | Split counts |

Training code should use **`data/gt/`**, **`data/splits/`**, and PNGs only—not HDF5.

## Training loaders (`datasets.py`)

```python
from pathlib import Path
from datasets import DigitCropDataset, GroundTruthIndex

ROOT = Path(__file__).resolve().parent
gt = GroundTruthIndex.load(ROOT / "data/gt/boxes.jsonl")
ds = DigitCropDataset(ROOT / "data", gt, ROOT / "data/splits/split_train.txt")
```

SVHN **`label` 1–10** maps to class indices **`0–9`** via **`label % 10`**. Use class **`10`** for background in an 11-way head (`BackgroundCropDataset`).

## Next steps

Classifier training (**scratch CNN + VGG16**), classical proposals (**MSER / sliding window + pyramid**), and grader **`run.py`** → **`graded_images/`** are outlined in the Cursor implementation plan (`Digit CNN Pipeline Plan`), not implemented here yet.

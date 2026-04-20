#!/usr/bin/env python3
"""
One-shot script: read SVHN digitStruct.mat files and write ``data/gt/`` + ``data/splits/``.
Run once after you have ``data/train/`` and ``data/test/`` PNGs + MAT files::

    pip install -r requirements.txt
    python build_gt.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def _deref_scalar(f: h5py.File, ref: Any) -> float:
    if not isinstance(ref, h5py.h5r.Reference):
        return float(np.squeeze(ref))
    obj = f[ref]
    val = obj[()]
    if isinstance(val, np.ndarray) and val.dtype == object:
        return float(f[val.flat[0]][()])
    return float(np.squeeze(val))


def _deref_filename(f: h5py.File, ref: Any) -> str:
    if not isinstance(ref, h5py.h5r.Reference):
        arr = np.asarray(ref)
    else:
        obj = f[ref]
        arr = obj[()]
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        return _deref_filename(f, arr.flat[0])
    flat = np.asarray(arr).astype(np.uint8).flatten()
    return "".join(chr(int(c)) for c in flat if int(c) > 0)


def _parse_bbox_row(f: h5py.File, bbox_ref: h5py.h5r.Reference) -> list[dict[str, float]]:
    bg = f[bbox_ref]
    height_ds = bg["height"]
    k = height_ds.shape[0]
    boxes: list[dict[str, float]] = []
    for j in range(k):
        boxes.append(
            {
                "top": _deref_scalar(f, height_ds[j, 0]),
                "left": _deref_scalar(f, bg["left"][j, 0]),
                "height": _deref_scalar(f, bg["height"][j, 0]),
                "width": _deref_scalar(f, bg["width"][j, 0]),
                "label": int(_deref_scalar(f, bg["label"][j, 0])),
            }
        )
    return boxes


def parse_digit_struct_mat(mat_path: Path, source_folder: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with h5py.File(mat_path, "r") as f:
        names = f["digitStruct/name"]
        bboxes = f["digitStruct/bbox"]
        for i in range(names.shape[0]):
            fname = _deref_filename(f, names[i, 0])
            boxes = _parse_bbox_row(f, bboxes[i, 0])
            records.append({"image_id": f"{source_folder}/{fname}", "boxes": boxes})
    return records


def record_to_jsonl_line(rec: dict[str, Any]) -> str:
    return json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n"


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            b = fp.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _verify_pngs_exist(data_root: Path, records: list[dict[str, Any]]) -> None:
    missing: list[str] = []
    for rec in records:
        if not (data_root / Path(rec["image_id"])).is_file():
            missing.append(rec["image_id"])
    if missing:
        raise FileNotFoundError(f"{len(missing)} PNGs missing, e.g. {missing[:5]}")


def build(
    repo_root: Path,
    seed: int = 42,
    train_ratio: float = 0.75,
    ml_test_ratio: float = 0.15,
    ml_val_ratio: float = 0.10,
) -> None:
    assert abs(train_ratio + ml_test_ratio + ml_val_ratio - 1.0) < 1e-6

    data_root = repo_root / "data"
    gt_dir = data_root / "gt"
    splits_dir = data_root / "splits"
    gt_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_mat = data_root / "train" / "digitStruct.mat"
    test_mat = data_root / "test" / "digitStruct.mat"
    if not train_mat.is_file():
        raise FileNotFoundError(train_mat)
    if not test_mat.is_file():
        raise FileNotFoundError(test_mat)

    print("Parsing train MAT …")
    rec_train = parse_digit_struct_mat(train_mat, "train")
    print("Parsing test MAT …")
    rec_test = parse_digit_struct_mat(test_mat, "test")
    records = rec_train + rec_test
    print(f"Total images: {len(records)}")

    _verify_pngs_exist(data_root, records)

    boxes_path = gt_dir / "boxes.jsonl"
    with boxes_path.open("w", encoding="utf-8") as out:
        for rec in records:
            out.write(record_to_jsonl_line(rec))

    (gt_dir / "meta.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "train_ratio": train_ratio,
                "ml_test_ratio": ml_test_ratio,
                "ml_val_ratio": ml_val_ratio,
                "train_mat_sha256": _sha256(train_mat),
                "test_mat_sha256": _sha256(test_mat),
                "num_images": len(records),
                "num_from_train_folder": len(rec_train),
                "num_from_test_folder": len(rec_test),
                "boxes_jsonl": "gt/boxes.jsonl",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    ids = [rec["image_id"] for rec in records]
    rng = random.Random(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(n * train_ratio)
    n_test = int(n * ml_test_ratio)
    n_val = n - n_train - n_test
    if n_val < 0:
        raise RuntimeError("split produced negative val count")

    split_train = ids[:n_train]
    split_test = ids[n_train : n_train + n_test]
    split_val = ids[n_train + n_test :]

    (splits_dir / "split_train.txt").write_text("\n".join(split_train) + "\n", encoding="utf-8")
    (splits_dir / "split_test.txt").write_text("\n".join(split_test) + "\n", encoding="utf-8")
    (splits_dir / "split_val.txt").write_text("\n".join(split_val) + "\n", encoding="utf-8")

    (splits_dir / "meta.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "counts": {
                    "split_train": len(split_train),
                    "split_test": len(split_test),
                    "split_val": len(split_val),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Wrote {boxes_path}")
    print(f"Wrote {splits_dir / 'split_train.txt'} ({len(split_train)} ids)")
    print(f"Wrote {splits_dir / 'split_test.txt'} ({len(split_test)} ids)")
    print(f"Wrote {splits_dir / 'split_val.txt'} ({len(split_val)} ids)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build data/gt and data/splits (one-time export)")
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory that contains data/ (default: directory of this script)",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build(args.repo_root, seed=args.seed)


if __name__ == "__main__":
    main()

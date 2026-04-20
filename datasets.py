"""Load exported ``data/gt/boxes.jsonl`` + splits for classifier training (no HDF5)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset
except ImportError as e:  # pragma: no cover
    torch = None  # type: ignore
    Dataset = object  # type: ignore
    _TORCH_ERR = e


def matlab_style_crop_slices(
    top: float,
    left: float,
    height: float,
    width: float,
    image_height: int,
    image_width: int,
) -> tuple[slice, slice]:
    """Same clipping as ``see_bboxes.m`` / ``build_gt.py`` export."""
    aa = max(int(top + 1), 1)
    bb = min(int(top + height), image_height)
    cc = max(int(left + 1), 1)
    dd = min(int(left + width), image_width)
    if aa > bb or cc > dd:
        return slice(0, 0), slice(0, 0)
    return slice(aa - 1, bb), slice(cc - 1, dd)


def svhn_label_to_class_idx(label: int) -> int:
    if label < 1 or label > 10:
        raise ValueError(f"unexpected SVHN label {label}")
    return label % 10


class GroundTruthIndex:
    def __init__(self, by_id: dict[str, list[dict[str, float]]]):
        self.by_id = by_id

    @classmethod
    def load(cls, boxes_jsonl: Path) -> GroundTruthIndex:
        by_id: dict[str, list[dict[str, float]]] = {}
        with boxes_jsonl.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                by_id[rec["image_id"]] = rec["boxes"]
        return cls(by_id)


def _read_split_ids(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class DigitCropDataset(Dataset):  # type: ignore[misc]
    """One sample per digit crop from images listed in a split file."""

    def __init__(
        self,
        data_root: Path,
        gt: GroundTruthIndex,
        split_file: Path,
        crop_size: tuple[int, int] = (32, 32),
        transform: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("Install torch to use DigitCropDataset") from _TORCH_ERR

        self.data_root = data_root
        self.gt = gt
        self.crop_size = crop_size
        self.transform = transform

        self.index: list[tuple[str, int]] = []
        for image_id in _read_split_ids(split_file):
            boxes = gt.by_id.get(image_id)
            if boxes:
                for j in range(len(boxes)):
                    self.index.append((image_id, j))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        image_id, box_i = self.index[idx]
        arr = np.array(Image.open(self.data_root / Path(image_id)).convert("RGB"))
        h, w = arr.shape[0], arr.shape[1]
        box = self.gt.by_id[image_id][box_i]
        rs, cs = matlab_style_crop_slices(
            box["top"], box["left"], box["height"], box["width"], h, w
        )
        patch = arr[rs, cs, :]
        if patch.size == 0:
            patch = np.zeros((1, 1, 3), dtype=np.uint8)
        pil = Image.fromarray(patch.astype(np.uint8), mode="RGB")
        th, tw = self.crop_size[0], self.crop_size[1]
        pil = pil.resize((tw, th), Image.BILINEAR)

        y = svhn_label_to_class_idx(int(box["label"]))
        t = torch.from_numpy(np.array(pil)).permute(2, 0, 1).float() / 255.0
        if self.transform:
            t = self.transform(t)
        return t, y


class BackgroundCropDataset(Dataset):  # type: ignore[misc]
    """Random low-overlap crops labeled as class 10."""

    def __init__(
        self,
        data_root: Path,
        gt: GroundTruthIndex,
        split_file: Path,
        crop_size: tuple[int, int] = (32, 32),
        class_index: int = 10,
        max_tries: int = 40,
        transform: Optional[Callable[[Any], Any]] = None,
        base_seed: int = 0,
        length: Optional[int] = None,
    ) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("Install torch to use BackgroundCropDataset") from _TORCH_ERR

        self.data_root = data_root
        self.gt = gt
        self.image_ids = _read_split_ids(split_file)
        self.crop_size = crop_size
        self.class_index = class_index
        self.max_tries = max_tries
        self.transform = transform
        self.base_seed = base_seed
        self._length = length if length is not None else max(len(self.image_ids) * 200, 1)

    def __len__(self) -> int:
        return self._length

    def _iou(self, a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ay0, ay1, ax0, ax1 = a
        by0, by1, bx0, bx1 = b
        iy0, iy1 = max(ay0, by0), min(ay1, by1)
        ix0, ix1 = max(ax0, bx0), min(ax1, bx1)
        if iy1 <= iy0 or ix1 <= ix0:
            return 0.0
        inter = (iy1 - iy0) * (ix1 - ix0)
        a_area = (ay1 - ay0) * (ax1 - ax0)
        b_area = (by1 - by0) * (bx1 - bx0)
        return inter / float(a_area + b_area - inter + 1e-8)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        rng = random.Random(self.base_seed + idx)
        if not self.image_ids:
            raise RuntimeError("empty split file for BackgroundCropDataset")
        image_id = self.image_ids[idx % len(self.image_ids)]
        arr = np.array(Image.open(self.data_root / Path(image_id)).convert("RGB"))
        h, w = arr.shape[0], arr.shape[1]
        ch, cw = self.crop_size[0], self.crop_size[1]

        digit_rects: list[tuple[int, int, int, int]] = []
        for b in self.gt.by_id.get(image_id, []):
            rs, cs = matlab_style_crop_slices(b["top"], b["left"], b["height"], b["width"], h, w)
            digit_rects.append((rs.start, rs.stop, cs.start, cs.stop))

        crop_box: tuple[int, int, int, int] | None = None
        for _ in range(self.max_tries):
            if h <= ch or w <= cw:
                y0, x0 = 0, 0
            else:
                y0 = rng.randint(0, h - ch)
                x0 = rng.randint(0, w - cw)
            y1, x1 = y0 + ch, x0 + cw
            cand = (y0, y1, x0, x1)
            if not digit_rects:
                crop_box = cand
                break
            if max(self._iou(cand, d) for d in digit_rects) < 0.1:
                crop_box = cand
                break

        if crop_box is None:
            y0, y1, x0, x1 = 0, min(h, ch), 0, min(w, cw)
        else:
            y0, y1, x0, x1 = crop_box

        pil = Image.fromarray(arr[y0:y1, x0:x1, :].astype(np.uint8), mode="RGB")
        pil = pil.resize((cw, ch), Image.BILINEAR)
        t = torch.from_numpy(np.array(pil)).permute(2, 0, 1).float() / 255.0
        if self.transform:
            t = self.transform(t)
        return t, self.class_index

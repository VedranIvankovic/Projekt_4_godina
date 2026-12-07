from __future__ import annotations

import os
import re
import torch
import nibabel as nib
import numpy as np
from torch.utils.data import Dataset
import torch.nn.functional as F

from trivial_augment_wide_seg import TrivialAugmentWideSegmentation


def _parse_info_cfg(path: str) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith(";"):
                continue
            if ":" in line:
                key, _, val = line.partition(":")
            elif "=" in line:
                key, _, val = line.partition("=")
            else:
                continue
            key, val = key.strip(), val.strip()
            if key:
                out[key] = val
    return out


def _norm_key(k: str) -> str:
    return re.sub(r"\s+", "_", k.strip().lower())


def _resolve_info_cfg_path(patient_dir: str, view: str) -> str | None:
    vu = view.upper()
    for name in (
        "info.cfg",
        f"info_{vu}.cfg",
        f"info_{vu.lower()}.cfg",
        f"INFO_{vu}.cfg",
    ):
        cand = os.path.join(patient_dir, name)
        if os.path.isfile(cand):
            return cand
    try:
        for f in sorted(os.listdir(patient_dir)):
            if not f.lower().endswith(".cfg"):
                continue
            low = f.lower()
            if low.startswith("info") and vu.lower() in low:
                return os.path.join(patient_dir, f)
    except OSError:
        pass
    return None


def _phase_from_image_filename(filename: str) -> str | None:
    """ED/ES iz imena (npr. patient0001_4CH_ED.nii.gz). Za half_sequence vraća None."""
    base = os.path.basename(filename).upper()
    if "_ED." in base or re.search(r"_ED_", base):
        return "ED"
    if "_ES." in base or re.search(r"_ES_", base):
        return "ES"
    return None


def _cfg_value_for_sample(
    data: dict[str, str], view: str, phase: str | None
) -> str | None:
   
    vu = view.upper()
    vlow = vu.lower()
    if phase:
        pl = phase.lower()
        for k, v in data.items():
            nk = _norm_key(k)
            if "imagequality" not in nk.replace("_", ""):
                continue
            if not nk.startswith(pl + "imagequality"):
                continue
            if vlow in nk.replace("_", ""):
                return v
    for k, v in data.items():
        nk = _norm_key(k)
        if nk in ("imagequality", "image_quality"):
            return v
    return None


def _find_ef_in_cfg(data: dict[str, str]) -> float | None:
    for k, v in data.items():
        nk = _norm_key(k)
        if nk in ("ef", "ejection_fraction", "lvef", "lv_ef"):
            m = re.search(r"(\d+(?:[.,]\d+)?)", v.replace(",", "."))
            if m:
                return float(m.group(1).replace(",", "."))
    return None


def camus_patient_ef(patient_dir: str, view: str = "4CH") -> float | None:
    cfg_path = _resolve_info_cfg_path(patient_dir, view)
    if not cfg_path:
        return None
    try:
        data = _parse_info_cfg(cfg_path)
    except OSError:
        return None
    return _find_ef_in_cfg(data)


def camus_patient_ef_from_image(img_path: str, view: str = "4CH") -> float | None:
    return camus_patient_ef(os.path.dirname(os.path.abspath(img_path)), view)


def patient_id_from_image_path(img_path: str) -> str:
    return os.path.basename(os.path.dirname(os.path.abspath(img_path)))


def patient_level_train_val_indices(
    samples: list[tuple[str, str]],
    train_frac: float = 0.8,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
   
    from collections import defaultdict

    by_patient: dict[str, list[int]] = defaultdict(list)
    for i, (img_path, _) in enumerate(samples):
        by_patient[patient_id_from_image_path(img_path)].append(i)

    patients = sorted(by_patient.keys())
    if len(patients) < 2:
        return list(range(len(samples))), []

    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(patients), generator=g).tolist()
    shuffled = [patients[i] for i in order]

    n_train = max(1, int(len(shuffled) * train_frac))
    n_train = min(n_train, len(shuffled) - 1)

    train_patients = set(shuffled[:n_train])
    train_idx: list[int] = []
    val_idx: list[int] = []
    for pid in patients:
        idxs = by_patient[pid]
        if pid in train_patients:
            train_idx.extend(idxs)
        else:
            val_idx.extend(idxs)

    train_idx.sort()
    val_idx.sort()
    return train_idx, val_idx


def scalar_iqr_keep_bounds(values: list[float], iqr_factor: float = 1.5) -> tuple[float, float] | None:
    
    arr = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if arr.size < 4:
        return None
    q1, q3 = np.percentile(arr, [25.0, 75.0])
    iqr = float(q3 - q1)
    if iqr < 1e-6:
        return None
    lo = float(q1 - iqr_factor * iqr)
    hi = float(q3 + iqr_factor * iqr)
    if lo >= hi:
        return None
    return lo, hi


def ef_iqr_keep_bounds(efs: list[float], iqr_factor: float = 1.5) -> tuple[float, float] | None:
 
    b = scalar_iqr_keep_bounds(efs, iqr_factor=iqr_factor)
    if b is None:
        return None
    lo, hi = max(0.0, b[0]), min(100.0, b[1])
    if lo >= hi:
        return None
    return lo, hi


def camus_training_slice_mean_intensity(img_path: str, mask_path: str) -> float | None:
  
    try:
        image = nib.load(img_path).get_fdata()
        mask = nib.load(mask_path).get_fdata()
    except (OSError, ValueError, RuntimeError):
        return None
    try:
        if image.ndim == 3 and mask.ndim == 3:
            n_slices = mask.shape[2]
            best_slice_idx = 0
            best_class_count = -1
            best_area = -1.0
            for s in range(n_slices):
                m = mask[:, :, s]
                class_count = int(np.unique(m).size)
                area = float((m > 0).sum())
                if class_count > best_class_count or (class_count == best_class_count and area > best_area):
                    best_slice_idx = s
                    best_class_count = class_count
                    best_area = area
            image = image[:, :, best_slice_idx]
        elif image.ndim == 3:
            image = image[:, :, image.shape[2] // 2]
        image = image.astype(np.float32)
        return float(np.nanmean(image))
    except Exception:
        return None


def scalar_outside_iqr_bounds(value: float | None, bounds: tuple[float, float] | None) -> bool:
    if bounds is None or value is None or not np.isfinite(value):
        return False
    lo, hi = bounds
    return value < lo or value > hi


def camus_patient_ef_is_extreme(
    patient_dir: str,
    view: str,
    bounds: tuple[float, float] | None,
) -> bool:
    if bounds is None:
        return False
    lo, hi = bounds
    ef = camus_patient_ef(patient_dir, view)
    if ef is None:
        return False
    return ef < lo or ef > hi


def camus_image_is_poor_quality(img_path: str, view: str = "4CH") -> bool:
 
    patient_dir = os.path.dirname(os.path.abspath(img_path))
    cfg_path = _resolve_info_cfg_path(patient_dir, view)
    if not cfg_path:
        return False
    try:
        data = _parse_info_cfg(cfg_path)
    except OSError:
        return False
    phase = _phase_from_image_filename(img_path)
    val = _cfg_value_for_sample(data, view, phase)
    if val is None:
        return False
    return val.strip().lower() == "poor"


class CamusDataset(Dataset):

    def __init__(
        self,
        root_dir,
        view: str = "4CH",
        augment: bool = False,
        filter_poor_quality: bool = False,
        ef_bounds: tuple[float, float] | None = None,
        samples: list[tuple[str, str]] | None = None,
        image_size: int | tuple[int, int] = 256,
    ):
   
        self.samples = []
        self.augment = augment
        self._trivial = TrivialAugmentWideSegmentation() if augment else None
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = (int(image_size[0]), int(image_size[1]))

        view = view.upper() if view is not None else None
        self._view = view

        if samples is not None:
            self.samples = list(samples)
            return

        for patient in sorted(os.listdir(root_dir)):
            p = os.path.join(root_dir, patient)

            for file in sorted(os.listdir(p)):
                if not (file.endswith(".nii.gz") and "_gt" not in file):
                    continue

                if view is not None and view not in file.upper():
                    continue

                img_path = os.path.join(p, file)
                mask_path = img_path.replace(".nii.gz", "_gt.nii.gz")

                if not os.path.exists(mask_path):
                    continue
                if filter_poor_quality and camus_image_is_poor_quality(img_path, view):
                    continue
                v_ef = view or "4CH"
                if ef_bounds is not None and camus_patient_ef_is_extreme(
                    os.path.dirname(os.path.abspath(img_path)), v_ef, ef_bounds
                ):
                    continue
                self.samples.append((img_path, mask_path))

    def __len__(self):
        return len(self.samples)

    def _zscore_tensor(self, image_1hw: torch.Tensor) -> torch.Tensor:
        mean = float(image_1hw.mean())
        std = float(image_1hw.std())
        if std > 0:
            return (image_1hw - mean) / std
        return torch.zeros_like(image_1hw)

    def __getitem__(self, idx):

        img_path, mask_path = self.samples[idx]

        image = nib.load(img_path).get_fdata()
        mask = nib.load(mask_path).get_fdata()

        if image.ndim == 3:
            n_slices = mask.shape[2]
            best_slice_idx = 0
            best_class_count = -1
            best_area = -1.0

            for s in range(n_slices):
                m = mask[:, :, s]
                class_count = int(np.unique(m).size)
                area = float((m > 0).sum())
                if class_count > best_class_count or (class_count == best_class_count and area > best_area):
                    best_slice_idx = s
                    best_class_count = class_count
                    best_area = area

            image = image[:, :, best_slice_idx]
            mask = mask[:, :, best_slice_idx]

        image = image.astype(np.float32)
        mask = mask.astype(np.int64)

        p1 = float(np.percentile(image, 1.0))
        p99 = float(np.percentile(image, 99.0))
        image = np.clip(image, p1, p99)

        image = torch.tensor(image).unsqueeze(0)  # (1,H,W)
        mask = torch.tensor(mask).unsqueeze(0).unsqueeze(0).float()  # (1,1,H,W)

        image = F.interpolate(
            image.unsqueeze(0), size=self.image_size, mode="bilinear", align_corners=False
        )
        image = image.squeeze(0)

        mask = F.interpolate(mask, size=self.image_size, mode="nearest")
        mask = mask.squeeze(0).squeeze(0).long()  # (H,W)

        if self.augment and self._trivial is not None:
            imin = float(image.min())
            imax = float(image.max())
            if imax > imin:
                img_u8 = ((image - imin) / (imax - imin) * 255.0).clamp(0, 255).to(torch.uint8)
            else:
                img_u8 = torch.zeros_like(image, dtype=torch.uint8)

            m_u8 = mask.unsqueeze(0).to(torch.uint8)

            img_u8, m_u8 = self._trivial(img_u8, m_u8)

            image = img_u8.float() / 255.0
            mask = m_u8.squeeze(0).long()

            image = self._zscore_tensor(image)
        else:
            image = self._zscore_tensor(image)

        return image, mask

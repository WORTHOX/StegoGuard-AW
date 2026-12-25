"""Classical steganalysis baselines: vectorized RS Analysis and SRM+Linear features."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F

from stegoguard.models.srm_cnn import load_srm_kernels

_KERNELS_CACHE: Tensor | None = None


def _get_srm_weight() -> Tensor:
    global _KERNELS_CACHE
    if _KERNELS_CACHE is None:
        _KERNELS_CACHE = load_srm_kernels().repeat(3, 1, 1, 1)
    return _KERNELS_CACHE


def _rs_discrimination(blocks: np.ndarray) -> np.ndarray:
    return np.sum(np.abs(np.diff(blocks, axis=-1)), axis=-1)


def _flip_mask(arr: np.ndarray, mask: np.ndarray, positive: bool) -> np.ndarray:
    out = arr.copy()
    if positive:
        flipped = arr ^ 1
    else:
        flipped = np.where(arr % 2 == 0, arr - 1, arr + 1)
    out = np.where(mask, np.clip(flipped, 0, 255), out)
    return out


def rs_analysis_score(target: Path | Image.Image | np.ndarray) -> float:
    """Computes RS Analysis score (max estimated embedding ratio in [0, 1]) for sequential LSB."""
    if isinstance(target, np.ndarray):
        arr = target.astype(np.int16)
    elif isinstance(target, Image.Image):
        arr = np.array(target.convert("RGB"), dtype=np.int16)
    else:
        with Image.open(target) as img:
            arr = np.array(img.convert("RGB"), dtype=np.int16)

    flat = arr.flatten()
    n_blocks = len(flat) // 4
    blocks = flat[: n_blocks * 4].reshape(n_blocks, 4)
    mask = np.array([0, 1, 1, 0], dtype=bool)
    f0 = _rs_discrimination(blocks)
    f_pos = _rs_discrimination(_flip_mask(blocks, mask, positive=True))
    f_neg = _rs_discrimination(_flip_mask(blocks, mask, positive=False))

    rm = float(np.mean(f_pos > f0))
    sm = float(np.mean(f_pos < f0))
    rm_n = float(np.mean(f_neg > f0))
    sm_n = float(np.mean(f_neg < f0))
    # Classical RS asymmetry statistic |rm - rm_n| + |sm - sm_n| mapped cleanly to [0, 1]
    asym = abs(rm - rm_n) + abs(sm - sm_n)
    return float(np.clip(asym * 4.0, 0.0, 1.0))


def extract_srm_feature_vector(img_uint8: np.ndarray, trunc_limit: float = 3.0) -> np.ndarray:
    """Extracts 360-dim pooled SRM residual histogram/moment vector from a uint8 RGB array."""
    x = torch.from_numpy(img_uint8.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        res = torch.clamp(F.conv2d(x, _get_srm_weight(), padding=2, groups=3), -trunc_limit, trunc_limit)
        r = res[0]  # (90, H, W)
        mean = r.mean(dim=(-2, -1))
        std = r.std(dim=(-2, -1), unbiased=False)
        abs_mean = r.abs().mean(dim=(-2, -1))
        p_tail = (r.abs() >= 1.0).float().mean(dim=(-2, -1))
    return torch.cat([mean, std, abs_mean, p_tail], dim=0).numpy()


def predict_srm_linear(img_uint8: np.ndarray, model_npz: Path) -> float:
    """Scores a uint8 RGB image using a saved .npz SRM+StandardScaler+LogReg model."""
    data = np.load(model_npz)
    feat = extract_srm_feature_vector(img_uint8)
    scaled = (feat - data["mean"]) / np.maximum(1e-6, data["scale"])
    logit = float(np.dot(scaled, data["coef"]) + data["intercept"])
    return float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))

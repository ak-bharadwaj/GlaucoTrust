"""Shared letterboxing, disc-bbox ONH cropping, inverse transforms, and ImageNet normalization.

Training and serving MUST import from this single module (Master Plan §§5, 5.1, 8; D11).
Pure NumPy + Pillow (no OpenCV/torch dependency) so unit tests run identically in CI.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
LOCALIZER_SIZE = 512
SEGMENTER_SIZE = 512
CLASSIFIER_SIZE = 384
MIN_DISC_AREA_FRACTION = 0.001
DEFAULT_CROP_SCALE = 3.0


def letterbox_image(
    img: Image.Image,
    *,
    size: int = LOCALIZER_SIZE,
    fill: tuple[int, int, int] = (0, 0, 0),
) -> tuple[Image.Image, dict[str, Any]]:
    """Resize RGB image preserving aspect ratio and pad with black (0) to size x size."""
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid image size: {(orig_w, orig_h)}")
    scale = size / float(max(orig_w, orig_h))
    resized_w = max(1, min(size, int(round(orig_w * scale))))
    resized_h = max(1, min(size, int(round(orig_h * scale))))
    pad_x = (size - resized_w) // 2
    pad_y = (size - resized_h) // 2

    resized = rgb.resize((resized_w, resized_h), resample=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, (pad_x, pad_y))
    transform = {
        "op": "letterbox",
        "orig_w": orig_w,
        "orig_h": orig_h,
        "size": size,
        "scale": scale,
        "resized_w": resized_w,
        "resized_h": resized_h,
        "pad_x": pad_x,
        "pad_y": pad_y,
    }
    return canvas, transform


def letterbox_mask(
    mask: np.ndarray,
    *,
    size: int = LOCALIZER_SIZE,
) -> np.ndarray:
    """Letterbox a 2D binary mask (0/1 or 0/255) using nearest-neighbour interpolation (D11)."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape={mask.shape}")
    orig_h, orig_w = mask.shape
    scale = size / float(max(orig_w, orig_h))
    resized_w = max(1, min(size, int(round(orig_w * scale))))
    resized_h = max(1, min(size, int(round(orig_h * scale))))
    pad_x = (size - resized_w) // 2
    pad_y = (size - resized_h) // 2

    m_bin = (mask > 0).astype(np.uint8) * 255
    resized = Image.fromarray(m_bin, mode="L").resize(
        (resized_w, resized_h),
        resample=Image.Resampling.NEAREST,
    )
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(resized, (pad_x, pad_y))
    return (np.asarray(canvas, dtype=np.uint8) > 0).astype(np.uint8)


def invert_letterbox_array(
    arr: np.ndarray,
    transform: dict[str, Any],
    *,
    is_mask: bool = False,
) -> np.ndarray:
    """Invert a letterboxed 2D mask or probability map back to (orig_h, orig_w)."""
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape={arr.shape}")
    pad_x = int(transform["pad_x"])
    pad_y = int(transform["pad_y"])
    rw = int(transform["resized_w"])
    rh = int(transform["resized_h"])
    ow = int(transform["orig_w"])
    oh = int(transform["orig_h"])

    cropped = arr[pad_y : pad_y + rh, pad_x : pad_x + rw]
    if is_mask:
        m = (cropped > 0).astype(np.uint8) * 255
        inv = Image.fromarray(m, mode="L").resize((ow, oh), resample=Image.Resampling.NEAREST)
        return (np.asarray(inv, dtype=np.uint8) > 0).astype(np.uint8)
    inv_f = Image.fromarray(cropped.astype(np.float32), mode="F").resize(
        (ow, oh),
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(inv_f, dtype=np.float32)


def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Return binary uint8 (0/1) mask keeping only the largest 8-connected component (pure NumPy)."""
    bin_mask = mask > 0
    if not bin_mask.any():
        return np.zeros(mask.shape, dtype=np.uint8)

    try:
        from scipy import ndimage

        labeled, num = ndimage.label(bin_mask, structure=np.ones((3, 3), dtype=np.int8))
        if num == 0:
            return np.zeros(mask.shape, dtype=np.uint8)
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        best = int(np.argmax(counts))
        return (labeled == best).astype(np.uint8)
    except ImportError:
        # Pure-Python 8-connected BFS fallback when scipy is absent
        h, w = bin_mask.shape
        visited = np.zeros((h, w), dtype=bool)
        best_pixels: list[tuple[int, int]] = []
        ys, xs = np.nonzero(bin_mask)
        for sy, sx in zip(ys.tolist(), xs.tolist(), strict=True):
            if visited[sy, sx]:
                continue
            stack = [(sy, sx)]
            visited[sy, sx] = True
            comp: list[tuple[int, int]] = []
            while stack:
                cy, cx = stack.pop()
                comp.append((cy, cx))
                for dy in (-1, 0, 1):
                    ny = cy + dy
                    if ny < 0 or ny >= h:
                        continue
                    for dx in (-1, 0, 1):
                        nx = cx + dx
                        if nx < 0 or nx >= w:
                            continue
                        if not visited[ny, nx] and bin_mask[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
            if len(comp) > len(best_pixels):
                best_pixels = comp
        out = np.zeros((h, w), dtype=np.uint8)
        for py, px in best_pixels:
            out[py, px] = 1
        return out


def compute_disc_bbox_and_crop(
    disc_mask: np.ndarray,
    *,
    crop_scale: float = DEFAULT_CROP_SCALE,
    shift_xy_frac: tuple[float, float] = (0.0, 0.0),
    min_disc_area_fraction: float = MIN_DISC_AREA_FRACTION,
) -> tuple[bool, tuple[int, int, int, int] | None, tuple[int, int, int, int] | None, float]:
    """From a full-res binary disc mask, check >=0.1% area rule and compute square crop box.

    Returns (ok, disc_box_xyxy, crop_box_xyxy, disc_area_fraction).
    Boxes use inclusive-min / exclusive-max pixel coords (x0, y0, x1, y1); crop_box may
    extend beyond image boundaries (filled with black padding 0 when cropping).
    """
    h, w = disc_mask.shape
    lcc = largest_connected_component(disc_mask)
    area = int(lcc.sum())
    area_frac = area / float(h * w)
    if area == 0 or area_frac < min_disc_area_fraction:
        return False, None, None, area_frac

    ys, xs = np.nonzero(lcc)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw = x1 - x0
    bh = y1 - y0
    diam = max(bw, bh)
    side = max(1, int(round(diam * crop_scale)))
    cx = (x0 + x1) / 2.0 + shift_xy_frac[0] * diam
    cy = (y0 + y1) / 2.0 + shift_xy_frac[1] * diam
    crop_x0 = int(round(cx - side / 2.0))
    crop_y0 = int(round(cy - side / 2.0))
    crop_x1 = crop_x0 + side
    crop_y1 = crop_y0 + side
    return True, (x0, y0, x1, y1), (crop_x0, crop_y0, crop_x1, crop_y1), area_frac


def extract_square_crop(
    img: Image.Image,
    crop_box_xyxy: tuple[int, int, int, int],
    *,
    out_size: int = SEGMENTER_SIZE,
    fill: tuple[int, int, int] = (0, 0, 0),
) -> tuple[Image.Image, dict[str, Any]]:
    """Extract black-padded square crop and resize bilinearly to out_size x out_size."""
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    cx0, cy0, cx1, cy1 = crop_box_xyxy
    side = cx1 - cx0
    if side <= 0 or (cy1 - cy0) != side:
        raise ValueError(f"Crop box must be positive square, got {crop_box_xyxy}")

    canvas = Image.new("RGB", (side, side), fill)
    src_l = max(0, cx0)
    src_t = max(0, cy0)
    src_r = min(orig_w, cx1)
    src_b = min(orig_h, cy1)
    if src_r > src_l and src_b > src_t:
        patch = rgb.crop((src_l, src_t, src_r, src_b))
        canvas.paste(patch, (src_l - cx0, src_t - cy0))

    resized = canvas.resize((out_size, out_size), resample=Image.Resampling.BILINEAR)
    transform = {
        "op": "square_crop",
        "orig_w": orig_w,
        "orig_h": orig_h,
        "crop_box_xyxy": [cx0, cy0, cx1, cy1],
        "crop_side": side,
        "out_size": out_size,
    }
    return resized, transform


def extract_square_mask_crop(
    mask: np.ndarray,
    crop_box_xyxy: tuple[int, int, int, int],
    *,
    out_size: int = SEGMENTER_SIZE,
) -> np.ndarray:
    """Extract black-padded square mask crop and resize via nearest-neighbour (D11)."""
    orig_h, orig_w = mask.shape
    cx0, cy0, cx1, cy1 = crop_box_xyxy
    side = cx1 - cx0
    if side <= 0 or (cy1 - cy0) != side:
        raise ValueError(f"Crop box must be positive square, got {crop_box_xyxy}")

    canvas = np.zeros((side, side), dtype=np.uint8)
    src_l = max(0, cx0)
    src_t = max(0, cy0)
    src_r = min(orig_w, cx1)
    src_b = min(orig_h, cy1)
    if src_r > src_l and src_b > src_t:
        patch = (mask[src_t:src_b, src_l:src_r] > 0).astype(np.uint8) * 255
        canvas[src_t - cy0 : src_b - cy0, src_l - cx0 : src_r - cx0] = patch

    resized = Image.fromarray(canvas, mode="L").resize(
        (out_size, out_size),
        resample=Image.Resampling.NEAREST,
    )
    return (np.asarray(resized, dtype=np.uint8) > 0).astype(np.uint8)


def invert_crop_array(
    arr: np.ndarray,
    transform: dict[str, Any],
    *,
    is_mask: bool = False,
) -> np.ndarray:
    """Map a square-crop mask or probability map back to (orig_h, orig_w)."""
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape={arr.shape}")
    orig_w = int(transform["orig_w"])
    orig_h = int(transform["orig_h"])
    cx0, cy0, cx1, cy1 = [int(v) for v in transform["crop_box_xyxy"]]
    side = int(transform["crop_side"])

    if is_mask:
        m = (arr > 0).astype(np.uint8) * 255
        patch = np.asarray(
            Image.fromarray(m, mode="L").resize((side, side), resample=Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
        full = np.zeros((orig_h, orig_w), dtype=np.uint8)
    else:
        patch = np.asarray(
            Image.fromarray(arr.astype(np.float32), mode="F").resize(
                (side, side),
                resample=Image.Resampling.BILINEAR,
            ),
            dtype=np.float32,
        )
        full = np.zeros((orig_h, orig_w), dtype=np.float32)

    dst_l = max(0, cx0)
    dst_t = max(0, cy0)
    dst_r = min(orig_w, cx1)
    dst_b = min(orig_h, cy1)
    if dst_r > dst_l and dst_b > dst_t:
        full[dst_t:dst_b, dst_l:dst_r] = patch[dst_t - cy0 : dst_b - cy0, dst_l - cx0 : dst_r - cx0]
    return (full > 0).astype(np.uint8) if is_mask else full


def is_full_mask_inside_box(mask: np.ndarray, crop_box_xyxy: tuple[int, int, int, int]) -> bool:
    """Return True iff every foreground pixel of mask lies strictly inside crop_box_xyxy (G1 check)."""
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return False
    cx0, cy0, cx1, cy1 = crop_box_xyxy
    return bool(
        int(xs.min()) >= cx0
        and int(xs.max()) < cx1
        and int(ys.min()) >= cy0
        and int(ys.max()) < cy1
    )


def imagenet_normalize(img: Image.Image) -> np.ndarray:
    """Convert RGB PIL image to float32 CHW array normalized with ImageNet mean/std (§5.1)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    norm = (arr - mean) / std
    return np.transpose(norm, (2, 0, 1)).astype(np.float32)


def binary_dice_and_iou(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Compute binary Dice and IoU on 2D masks (handles empty prediction per D11 §C)."""
    p = pred > 0
    t = target > 0
    inter = int((p & t).sum())
    p_sum = int(p.sum())
    t_sum = int(t.sum())
    if p_sum == 0 and t_sum == 0:
        return 1.0, 1.0
    if p_sum == 0 or t_sum == 0:
        return 0.0, 0.0
    dice = (2.0 * inter) / float(p_sum + t_sum)
    union = p_sum + t_sum - inter
    iou = inter / float(union) if union > 0 else 0.0
    return dice, iou


def bbox_iou(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    area_a = float(max(0, ax1 - ax0) * max(0, ay1 - ay0))
    area_b = float(max(0, bx1 - bx0) * max(0, by1 - by0))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 and math.isfinite(denom) else 0.0

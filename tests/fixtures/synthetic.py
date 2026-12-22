"""Pure synthetic PNG/JPEG byte builders (NO patient images, NO datasets)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def make_png_bytes(
    width: int = 512,
    height: int = 512,
    *,
    fill: int = 128,
) -> bytes:
    arr = np.full((height, width, 3), fill, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def make_jpeg_with_exif_bytes(
    width: int = 512,
    height: int = 512,
    *,
    fill: int = 128,
) -> bytes:
    arr = np.full((height, width, 3), fill, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    exif = img.getexif()
    exif[0x010F] = "SyntheticCamera"  # Make tag
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()

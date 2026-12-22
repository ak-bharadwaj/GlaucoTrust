"""Pure upload validation, pre-decode pixel cap, and EXIF-stripping re-encode.

Shared by training/offline checks and Flask serving so preprocessing rules stay
in one package (Master Plan §5 & §7). No model or GPU imports.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

PREPROCESS_VERSION = "wp1-stub-1.0.0"
MAX_FILE_BYTES = 10 * 1024 * 1024
MIN_SHORT_SIDE_PX = 512
MAX_TOTAL_PIXELS = 25_000_000

_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class UploadValidationError(ValueError):
    """Typed upload error mapping directly to Master Plan §7 HTTP status codes."""

    def __init__(self, http_status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ValidatedUpload:
    image: Image.Image
    content_type: str
    sha256: str
    width_px: int
    height_px: int
    mean_brightness: float
    contrast_std: float


def sniff_image_type(raw_bytes: bytes) -> str:
    """Sniff JPEG or PNG strictly by content magic bytes (never file extension)."""
    if raw_bytes.startswith(_JPEG_MAGIC):
        return "image/jpeg"
    if raw_bytes.startswith(_PNG_MAGIC):
        return "image/png"
    raise UploadValidationError(
        415,
        "UNSUPPORTED_TYPE",
        "Only JPEG and PNG images are accepted (checked by content).",
    )


def validate_and_reencode_upload(
    raw_bytes: bytes,
    *,
    max_file_bytes: int = MAX_FILE_BYTES,
    min_short_side_px: int = MIN_SHORT_SIDE_PX,
    max_total_pixels: int = MAX_TOTAL_PIXELS,
) -> ValidatedUpload:
    """Validate upload size, content type, pre-decode pixel cap, and strip EXIF."""
    if not raw_bytes:
        raise UploadValidationError(400, "INVALID_IMAGE", "Uploaded file is empty or missing.")
    if len(raw_bytes) > max_file_bytes:
        raise UploadValidationError(
            413,
            "FILE_TOO_LARGE",
            f"Uploaded file exceeds the {max_file_bytes // (1024 * 1024)} MB limit.",
        )

    content_type = sniff_image_type(raw_bytes)

    # Disable Pillow's default decompression-bomb warning/threshold mismatch and
    # enforce our explicit pixel cap BEFORE decoding pixel buffers.
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            width, height = probe.size
            if width <= 0 or height <= 0:
                raise UploadValidationError(400, "INVALID_IMAGE", "Image dimensions are invalid.")
            total_pixels = width * height
            if total_pixels > max_total_pixels or min(width, height) < min_short_side_px:
                raise UploadValidationError(
                    422,
                    "BAD_DIMENSIONS",
                    (
                        f"Image shorter side must be >= {min_short_side_px} px and "
                        f"total pixels <= {max_total_pixels}."
                    ),
                )
            # Load pixels, apply EXIF orientation safely, then re-encode to strip ALL EXIF/metadata.
            probe.load()
            rgb = ImageOps.exif_transpose(probe).convert("RGB")
    except UploadValidationError:
        raise
    except Exception as exc:
        raise UploadValidationError(
            400,
            "INVALID_IMAGE",
            "Uploaded file could not be decoded as a valid image.",
        ) from exc

    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    clean_bytes = buf.getvalue()
    with Image.open(io.BytesIO(clean_bytes)) as reloaded:
        clean_img = reloaded.convert("RGB")
        clean_img.load()

    arr = np.asarray(clean_img, dtype=np.float32)
    gray = arr.mean(axis=2)
    return ValidatedUpload(
        image=clean_img,
        content_type=content_type,
        sha256=hashlib.sha256(clean_bytes).hexdigest().upper(),
        width_px=clean_img.width,
        height_px=clean_img.height,
        mean_brightness=float(gray.mean()),
        contrast_std=float(gray.std()),
    )

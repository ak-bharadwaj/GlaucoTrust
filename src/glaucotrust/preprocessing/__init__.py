"""Shared upload validation and preprocessing boundary (Master Plan §5, §5.4, §7)."""

from glaucotrust.preprocessing.validation import (
    MAX_FILE_BYTES,
    MAX_TOTAL_PIXELS,
    MIN_SHORT_SIDE_PX,
    PREPROCESS_VERSION,
    UploadValidationError,
    ValidatedUpload,
    sniff_image_type,
    validate_and_reencode_upload,
)

__all__ = [
    "MAX_FILE_BYTES",
    "MAX_TOTAL_PIXELS",
    "MIN_SHORT_SIDE_PX",
    "PREPROCESS_VERSION",
    "UploadValidationError",
    "ValidatedUpload",
    "sniff_image_type",
    "validate_and_reencode_upload",
]

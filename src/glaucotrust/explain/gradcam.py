"""WP8 Grad-CAM visual attribution on conv_head of timm efficientnet_b0 (Master Plan §5.5).

Explicitly explains the visual encoder logit ONLY; anatomy regression coefficients
are displayed separately in the UI/API.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image

from glaucotrust.preprocessing.geometry import CLASSIFIER_SIZE, imagenet_normalize

GRADCAM_TARGET_LAYER = "conv_head"


def render_heatmap_overlay_png(crop_rgb: Image.Image, cam_2d: np.ndarray, *, alpha: float = 0.45) -> bytes:
    """Render pure-NumPy jet-like heatmap overlay PNG (lossless, zero EXIF, no matplotlib/cv2)."""
    rgb = np.asarray(crop_rgb.convert("RGB").resize((CLASSIFIER_SIZE, CLASSIFIER_SIZE), Image.Resampling.BILINEAR), dtype=np.float32)
    cam = np.asarray(cam_2d, dtype=np.float32)
    if cam.shape != rgb.shape[:2]:
        cam = np.asarray(
            Image.fromarray(cam, mode="F").resize((CLASSIFIER_SIZE, CLASSIFIER_SIZE), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    lo, hi = float(cam.min()), float(cam.max())
    cam = (cam - lo) / (hi - lo) if hi > lo else np.zeros_like(cam)

    # Smooth jet-style colormap: blue -> cyan -> yellow -> red
    r = np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0.0, 1.0)
    heat = np.stack([r, g, b], axis=-1) * 255.0
    out = (1.0 - alpha) * rgb + alpha * heat
    buf = io.BytesIO()
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


class EfficientNetGradCamExplainer:
    """Master Plan §7 Explainer protocol using pytorch-grad-cam on conv_head."""

    def __init__(self, model: Any, *, device: str = "cpu") -> None:
        self.model = model
        self.device = device
        self.model.eval()
        if not hasattr(self.model, GRADCAM_TARGET_LAYER):
            raise ValueError(f"Classifier model missing required target layer '{GRADCAM_TARGET_LAYER}'")
        self.target_layer = getattr(self.model, GRADCAM_TARGET_LAYER)

    def gradcam(self, crop: Image.Image, class_id: int) -> tuple[bytes, str]:
        import torch
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        crop_384 = crop.convert("RGB").resize((CLASSIFIER_SIZE, CLASSIFIER_SIZE), Image.Resampling.BILINEAR)
        x = torch.from_numpy(imagenet_normalize(crop_384)).unsqueeze(0).to(self.device)
        targets = [ClassifierOutputTarget(int(class_id))]
        with GradCAM(model=self.model, target_layers=[self.target_layer]) as cam:
            grayscale = cam(input_tensor=x, targets=targets)[0]
        return render_heatmap_overlay_png(crop_384, grayscale), GRADCAM_TARGET_LAYER

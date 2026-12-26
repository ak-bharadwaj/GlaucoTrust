"""WP9 real InferenceService & versioned bundle loader (§§5, 7, 8, 9; D14, D23).

Single-process InferenceService executing the complete pipeline:
  validate -> quality gate -> localiser -> ONH crop -> EfficientNet-B0 classifier
  + U-Net K=16 TTA anatomy -> B1 visual-only (or M2 if passed G4) -> temperature
  -> referral -> Grad-CAM (conv_head) -> schema-validated report + SQLite audit.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from glaucotrust.anatomy.vcdr import (
    render_mask_overlay_png,
    render_tta_spread_png,
    summarize_tta_samples,
)
from glaucotrust.contracts.schemas import (
    CANONICAL_CLASS_ORDER,
    AnatomyResult,
    BundleManifest,
    LocalizationResult,
    PolicyConfig,
    PredictionResult,
    PredictResponse,
    QualityResult,
    ReferralReason,
    ReferralResult,
    verify_bundle_manifest,
)
from glaucotrust.explain.gradcam import EfficientNetGradCamExplainer
from glaucotrust.models.classifier import build_effb0_classifier
from glaucotrust.models.segmentation import (
    MASK_THRESHOLD,
    UnetDiscLocalizer,
    build_unet_effb0,
    load_safetensors,
)
from glaucotrust.preprocessing.geometry import (
    CLASSIFIER_SIZE,
    SEGMENTER_SIZE,
    extract_square_crop,
    imagenet_normalize,
)
from glaucotrust.preprocessing.validation import validate_and_reencode_upload
from glaucotrust.quality.fundus_check import check_is_fundus_like
from glaucotrust.quality.gate import FundusQualityService
from glaucotrust.services.stubs import StubArtifactStore, StubReportBuilder
from glaucotrust.uncertainty.tta import UnetTtaSegmenter


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits / max(float(temperature), 1e-6)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class RealInferenceService:
    """Real model-backed InferenceService loading a checksum-verified §7 bundle."""

    def __init__(
        self,
        bundle_dir: Path,
        artifact_store: StubArtifactStore,
        *,
        device: str = "cpu",
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.artifact_store = artifact_store
        self.device = device
        self.manifest: BundleManifest
        self.policy: PolicyConfig
        self.manifest, self.policy = verify_bundle_manifest(self.bundle_dir)
        self.calibration: dict[str, Any] = json.loads(
            (self.bundle_dir / "calibration.json").read_text(encoding="utf-8")
        )
        self.fusion_cfg: dict[str, Any] = json.loads(
            (self.bundle_dir / "fusion.json").read_text(encoding="utf-8")
        )
        self.quality_svc = FundusQualityService(
            config=self.policy.quality_gate,
            min_short_side_px=self.policy.upload_limits.min_short_side_px,
        )
        self.report_builder = StubReportBuilder()
        self._load_lock = threading.Lock()
        self._loc: UnetDiscLocalizer | None = None
        self._seg: UnetTtaSegmenter | None = None
        self._clf: Any = None
        self._explainer: EfficientNetGradCamExplainer | None = None
        self._ensure_models_loaded()

    def _ensure_models_loaded(self) -> None:
        with self._load_lock:
            if self._clf is not None:
                return
            loc_m = build_unet_effb0(classes=1, encoder_weights=None)
            load_safetensors(loc_m, self.bundle_dir / "localizer.safetensors", device=self.device)
            loc_m.to(self.device).eval()
            self._loc = UnetDiscLocalizer(
                loc_m,
                device=self.device,
                crop_scale=self.policy.localization.crop_scale,
                mask_threshold=MASK_THRESHOLD,
                min_disc_area_fraction=self.policy.localization.min_disc_area_fraction,
            )

            seg_m = build_unet_effb0(classes=2, encoder_weights=None)
            load_safetensors(seg_m, self.bundle_dir / "segmenter.safetensors", device=self.device)
            seg_m.to(self.device).eval()
            self._seg = UnetTtaSegmenter(seg_m, device=self.device, mask_threshold=MASK_THRESHOLD)

            clf_m = build_effb0_classifier(num_classes=3, pretrained=False)
            load_safetensors(clf_m, self.bundle_dir / "classifier.safetensors", device=self.device)
            clf_m.to(self.device).eval()
            self._clf = clf_m
            self._explainer = EfficientNetGradCamExplainer(clf_m, device=self.device)

    def predict(self, raw_bytes: bytes, *, request_id: str) -> tuple[PredictResponse, str]:
        import torch

        assert self._loc is not None and self._seg is not None and self._clf is not None and self._explainer is not None
        upload = validate_and_reencode_upload(raw_bytes)
        q_res: QualityResult = self.quality_svc.assess(upload.image)
        if q_res.status != "reject":
            is_fundus, nf_reasons, _ = check_is_fundus_like(upload.image)
            if not is_fundus:
                q_res = QualityResult(status="reject", scores=q_res.scores, reasons=nf_reasons)
        if q_res.status == "reject":
            resp = self.report_builder.build(
                request_id=request_id,
                status="rejected_quality",
                quality=q_res,
                localization=LocalizationResult(status="not_run"),
                referral=ReferralResult(status="review", reasons=["quality_reject"], forced=True),
                prediction=None,
                anatomy=AnatomyResult(status="not_run", n_valid=None, n_total=16),
                artifacts={},
                bundle_version=self.manifest.bundle_version,
            )
            return resp, upload.sha256

        loc_res, _crop512, tfs = self._loc.find_disc(upload.image)
        if loc_res.status != "ok" or loc_res.crop_box_xyxy is None:
            resp = self.report_builder.build(
                request_id=request_id,
                status="completed",
                quality=q_res,
                localization=loc_res,
                referral=ReferralResult(status="review", reasons=["localization_failed"], forced=True),
                prediction=None,
                anatomy=AnatomyResult(status="not_run", n_valid=None, n_total=16),
                artifacts={},
                bundle_version=self.manifest.bundle_version,
            )
            return resp, upload.sha256

        crop_512, _ = extract_square_crop(upload.image, loc_res.crop_box_xyxy, out_size=SEGMENTER_SIZE)
        crop_384, _ = extract_square_crop(upload.image, loc_res.crop_box_xyxy, out_size=CLASSIFIER_SIZE)

        # K=16 TTA segmentation (displayed as anatomy visual aid; B1 bundle does not fuse failed G3 anatomy)
        mask_pairs = self._seg.samples(crop_512, k=16, crop_transform=tfs["crop"])
        anat_res, _ = summarize_tta_samples(
            mask_pairs,
            crop_box_xyxy=loc_res.crop_box_xyxy,
            outside_max_frac=self.policy.anatomy.outside_cup_max_fraction,
            min_valid_rate=self.policy.anatomy.min_valid_rate,
        )

        # Visual-encoder forward pass
        x = torch.from_numpy(imagenet_normalize(crop_384)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self._clf(x)[0].detach().cpu().numpy().astype(np.float64)

        vis_cal = self.calibration.get("visual_only", {})
        temp = float(vis_cal.get("temperature", 1.0))
        thr = vis_cal.get("max_prob_threshold_80pct")
        probs = _softmax(logits, temp)
        pred_idx = int(np.argmax(probs))
        pred_label = CANONICAL_CLASS_ORDER[pred_idx]

        reasons: list[ReferralReason] = []
        forced = False
        if q_res.status == "review":
            reasons.append("quality_review")
            forced = True
        if anat_res.status == "unavailable":
            reasons.append("anatomy_unavailable")
            forced = True
        if thr is not None and float(probs.max()) < float(thr):
            reasons.append("low_confidence")

        pred_res = PredictionResult.model_validate(
            {
                "class": pred_label,
                "probabilities": {c: round(float(probs[i]), 6) for i, c in enumerate(CANONICAL_CLASS_ORDER)},
                "calibrated": True,
                "temperature": round(temp, 6),
                "path": "visual_only",
            }
        )
        referral_res = ReferralResult(
            status="review" if reasons else "auto",
            reasons=reasons,
            forced=forced,
        )

        artifacts: dict[str, str] = {}
        # Render disc, cup, and TTA spread overlays from crop-space union / final sample
        disc_full_union = np.clip(sum(dm for dm, _ in mask_pairs), 0, 1).astype(np.uint8)
        cup_full_union = np.clip(sum(cm for _, cm in mask_pairs), 0, 1).astype(np.uint8)
        # Crop masks back into crop_384 coordinates for clean overlay display
        cx0, cy0, cx1, cy1 = loc_res.crop_box_xyxy
        side = cx1 - cx0
        def _crop_mask(m_full: np.ndarray) -> np.ndarray:
            h, w = m_full.shape
            canvas = np.zeros((side, side), dtype=np.uint8)
            sl, st, sr, sb = max(0, cx0), max(0, cy0), min(w, cx1), min(h, cy1)
            if sr > sl and sb > st:
                canvas[st - cy0 : sb - cy0, sl - cx0 : sr - cx0] = m_full[st:sb, sl:sr]
            return canvas

        artifacts["disc"] = self.artifact_store.save(
            request_id, "disc", render_mask_overlay_png(crop_384, _crop_mask(disc_full_union), color_rgb=(0, 220, 120))
        )
        artifacts["cup"] = self.artifact_store.save(
            request_id, "cup", render_mask_overlay_png(crop_384, _crop_mask(cup_full_union), color_rgb=(60, 130, 255))
        )
        artifacts["spread"] = self.artifact_store.save(
            request_id, "spread", render_tta_spread_png(crop_384, [_crop_mask(cm) for _, cm in mask_pairs])
        )
        gradcam_bytes, _layer = self._explainer.gradcam(crop_384, pred_idx)
        artifacts["gradcam"] = self.artifact_store.save(request_id, "gradcam", gradcam_bytes)

        resp = self.report_builder.build(
            request_id=request_id,
            status="completed",
            quality=q_res,
            localization=loc_res,
            referral=referral_res,
            prediction=pred_res,
            anatomy=anat_res,
            artifacts=artifacts,
            bundle_version=self.manifest.bundle_version,
        )
        return resp, upload.sha256


def load_policy_yaml(path: Path) -> PolicyConfig:
    return PolicyConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

"""Fast, pure-NumPy detector to reject obvious non-fundus images at upload.

Checks retinal chromaticity, white-document dominance, monochrome/X-ray content,
and uniform/blank images without any external ML call or network dependency.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def check_is_fundus_like(img: Image.Image) -> tuple[bool, list[str], dict[str, float]]:
    """Return (is_fundus_like, rejection_reasons, diagnostics).

    Designed strictly to reject *obvious* non-fundus uploads (screenshots, documents,
    landscapes, solid colors, monochrome charts/X-rays, pure noise) while accepting
    real color retinal fundus photographs across camera vendors (Topcon, Remidio,
    Forus, Bosch) including darkened or moderately hazy captures.
    """
    small = img.convert("RGB").resize((256, 256), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    max_ch = np.maximum(np.maximum(r, g), b)
    # Exclude very dark background corners (typical circular fundus aperture)
    fg = max_ch > 18.0
    fg_frac = float(fg.mean())
    white_frac = float(((r > 235) & (g > 235) & (b > 235)).mean())
    global_std = float(arr.std())
    spatial_std = float(max(r.std(), g.std(), b.std()))

    stats: dict[str, float] = {
        "fg_frac": round(fg_frac, 4),
        "white_frac": round(white_frac, 4),
        "global_std": round(global_std, 2),
        "spatial_std": round(spatial_std, 2),
    }

    # Very dark / bright extremes are handled by brightness quality gate (near-black/near-white)
    if fg_frac < 0.05:
        return True, [], stats

    if spatial_std < 4.0:
        return False, ["non_fundus_uniform_image: Image has almost no visual detail (blank or solid color)."], stats

    if white_frac > 0.55:
        return False, ["non_fundus_white_background: Image appears to be a document, chart, or screenshot."], stats

    rf, gf, bf = r[fg], g[fg], b[fg]
    mean_r = float(rf.mean())
    mean_g = float(gf.mean())
    mean_b = float(bf.mean())
    rb_spread = mean_r - mean_b
    rg_spread = mean_r - mean_g
    # Retinal tissue: red >= green, red clearly > blue
    warm_frac = float(((rf > bf + 12.0) & (rf >= gf - 8.0)).mean())
    chroma = float(np.mean(np.maximum(np.maximum(rf, gf), bf) - np.minimum(np.minimum(rf, gf), bf)))
    # Reject high-entropy synthetic RGB noise (uncorrelated channels: |corr(R,G)| near 0)
    if float(rf.std()) > 1e-3 and float(gf.std()) > 1e-3:
        rg_corr = float(np.corrcoef(rf, gf)[0, 1])
    else:
        rg_corr = 0.0

    stats.update(
        {
            "mean_r": round(mean_r, 2),
            "mean_g": round(mean_g, 2),
            "mean_b": round(mean_b, 2),
            "rb_spread": round(rb_spread, 2),
            "rg_spread": round(rg_spread, 2),
            "warm_frac": round(warm_frac, 4),
            "chroma": round(chroma, 2),
            "rg_corr": round(rg_corr, 3),
        }
    )

    if chroma < 10.0:
        return False, ["non_fundus_monochrome: Image appears grayscale or monochrome (color fundus photo required)."], stats
    if rb_spread < 12.0 or warm_frac < 0.35:
        return False, ["non_fundus_color_profile: Image colors do not match a retinal fundus photograph."], stats
    if rg_corr < 0.25 and float(rf.std()) > 40.0 and float(gf.std()) > 40.0:
        return False, ["non_fundus_noise_or_pattern: Image texture resembles random noise or synthetic graphics."], stats

    return True, [], stats

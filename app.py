"""Localhost-only Flask entrypoint for GlaucoTrust.

Set GLAUCOTRUST_BUNDLE_DIR to a checksum-verified §7 model bundle directory to run
real inference (requires the optional `[ml]` dependencies). When unset, starts in
WP1 stub mode for contract verification and fresh-clone checks without weights.

Debug mode is always off and the server binds to 127.0.0.1 only (Master Plan §7).
"""

from __future__ import annotations

import os
from pathlib import Path

from glaucotrust.api.app import create_app

_bundle_env = os.environ.get("GLAUCOTRUST_BUNDLE_DIR")
_work_env = os.environ.get("GLAUCOTRUST_WORK_DIR")
_device_env = os.environ.get("GLAUCOTRUST_DEVICE", "cpu")

app = create_app(
    work_dir=Path(_work_env) if _work_env else None,
    bundle_dir=Path(_bundle_env) if _bundle_env else None,
    use_real_pipeline=bool(_bundle_env),
    strict_bundle_startup=bool(_bundle_env),
    device=_device_env,
)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

"""Human-run downloader for the official PAPILA v2 dataset archive (Figshare).

NOT executed automatically by Antigravity. Per Master Plan §2 Rule 8, the human
must personally inspect the official dataset page licence information before
running this script with --i-verified-official-licence. Passing that flag
records human licence verification only; it does NOT accept click-through legal
terms on anyone's behalf.

Official source:
  https://figshare.com/articles/dataset/PAPILA/14798004/2
  DOI          : 10.6084/m9.figshare.14798004.v2
  Download URL : https://ndownloader.figshare.com/files/35013982
  Expected file: PAPILA.zip
  Expected size: 590,857,635 bytes
  Expected MD5 : 7d73fc5157d44b221a62ed5a4baf3779
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

OFFICIAL_URL = "https://ndownloader.figshare.com/files/35013982"
OFFICIAL_DOI = "10.6084/m9.figshare.14798004.v2"
EXPECTED_NAME = "PAPILA.zip"
EXPECTED_SIZE = 590_857_635
EXPECTED_MD5 = "7d73fc5157d44b221a62ed5a4baf3779"
DEFAULT_DEST_DIR = Path(r"D:\GlaucoTrust\data\raw\papila")
CHUNK_SIZE = 1024 * 1024


def compute_hashes(path: Path) -> tuple[int, str, str]:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_SIZE):
            size += len(chunk)
            md5.update(chunk)
            sha256.update(chunk)
    return size, md5.hexdigest(), sha256.hexdigest().upper()


def _validate_https(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Refusing non-HTTPS URL: {url}")


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download and verify the official PAPILA v2 archive without extracting "
            "or overwriting existing files."
        )
    )
    parser.add_argument(
        "--dest-dir",
        type=Path,
        default=DEFAULT_DEST_DIR,
        help=f"Destination directory (default: {DEFAULT_DEST_DIR})",
    )
    parser.add_argument(
        "--i-verified-official-licence",
        action="store_true",
        help=(
            "Confirms the human personally verified the official PAPILA v2 licence "
            "information at https://figshare.com/articles/dataset/PAPILA/14798004/2. "
            "Does not represent automated acceptance of legal terms."
        ),
    )
    args = parser.parse_args()

    if not args.i_verified_official_licence:
        print(
            "REFUSED: Pass --i-verified-official-licence only after personally "
            "verifying the official PAPILA v2 licence information at "
            "https://figshare.com/articles/dataset/PAPILA/14798004/2 "
            "(this flag records human verification, not automated term acceptance).",
            file=sys.stderr,
        )
        return 2

    _validate_https(OFFICIAL_URL)

    dest_dir: Path = args.dest_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / EXPECTED_NAME
    part = dest_dir / f"{EXPECTED_NAME}.part"

    if target.exists():
        size, md5_hex, sha256_hex = compute_hashes(target)
        ok = (size == EXPECTED_SIZE) and (md5_hex == EXPECTED_MD5)
        print(
            json.dumps(
                {
                    "status": "existing_archive_verified" if ok else "existing_archive_mismatch",
                    "action": "refused_overwrite",
                    "path": str(target),
                    "size_bytes": size,
                    "expected_size_bytes": EXPECTED_SIZE,
                    "md5": md5_hex,
                    "expected_md5": EXPECTED_MD5,
                    "sha256": sha256_hex,
                },
                indent=2,
            )
        )
        return 0 if ok else 1

    if part.exists():
        print(
            f"REFUSED: Temporary file already exists at {part}. "
            "Inspect or remove it manually before retrying.",
            file=sys.stderr,
        )
        return 1

    print(f"Downloading official PAPILA v2 ({OFFICIAL_DOI}) from: {OFFICIAL_URL}")
    print(f"Writing temporary file (exclusive create): {part}")
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler)
    req = urllib.request.Request(
        OFFICIAL_URL,
        headers={"User-Agent": "GlaucoTrust-Human-Verified-Download/1.0"},
    )
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    received = 0
    with opener.open(req, timeout=120) as resp, part.open("xb") as out:
        while chunk := resp.read(CHUNK_SIZE):
            out.write(chunk)
            md5.update(chunk)
            sha256.update(chunk)
            received += len(chunk)
            if received % (50 * CHUNK_SIZE) == 0:
                print(f"  {received / (1024**2):.1f} MiB / {EXPECTED_SIZE / (1024**2):.1f} MiB")
        out.flush()
        os.fsync(out.fileno())

    md5_hex = md5.hexdigest()
    sha256_hex = sha256.hexdigest().upper()
    ok = (received == EXPECTED_SIZE) and (md5_hex == EXPECTED_MD5)

    result = {
        "status": "verified" if ok else "verification_failed",
        "source_url": OFFICIAL_URL,
        "doi": OFFICIAL_DOI,
        "path": str(target if ok else part),
        "size_bytes": received,
        "expected_size_bytes": EXPECTED_SIZE,
        "md5": md5_hex,
        "expected_md5": EXPECTED_MD5,
        "sha256": sha256_hex,
        "size_match": received == EXPECTED_SIZE,
        "md5_match": md5_hex == EXPECTED_MD5,
        "extracted": False,
    }
    if not ok:
        print(json.dumps(result, indent=2), file=sys.stderr)
        print(
            f"ERROR: Integrity mismatch! Temporary file preserved at {part} "
            "(not finalized, not deleted).",
            file=sys.stderr,
        )
        return 1

    # Guard against race condition and finalize atomically on same filesystem.
    if target.exists():
        print(
            f"REFUSED: Target {target} appeared during download; temp file left at {part}.",
            file=sys.stderr,
        )
        return 1
    os.replace(part, target)
    print(json.dumps(result, indent=2))
    print("\nArchive preserved without extraction. Next step: extract manually and run tools/verify_raw_datasets.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

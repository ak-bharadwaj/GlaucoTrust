# GlaucoTrust — Evidence Integrity Report

**Scope:** Evidence integrity correction only (no dataset downloads, no model training, no dependency changes, no WP0/WP1 implementation, no Master Plan or Execution Playbook edits, no deletion or modification of raw evidence files).

- **Active Git repository:** `D:/GlaucoTrust` (`branch: main`)
- **Prior baseline commit:** `073c93ac1bf84ba81af89705b432eed0bcaadefc` (`073c93a`)
- **Evidence integrity fix commit:** `4eda7a4ec5ea2ef3d7210f57604fd19bb5761f93` (`4eda7a4`)

---

## 1. Root Cause & `.gitattributes` Correction

### Before (`073c93a`)
`.gitattributes` applied global text/LF normalization rules:
```gitattributes
* text=auto
*.sh text eol=lf
*.py text eol=lf
*.yml text eol=lf
*.yaml text eol=lf
*.md text eol=lf
*.lock text eol=lf
*.json text eol=lf
*.txt text eol=lf
*.ipynb text eol=lf
```
`git check-attr text eol diff -- env/kaggle/evidence/<file>` showed:
- `*.json`, `*.txt`, `*.lock`: `text: set | eol: lf | diff: unspecified`
- `*.log`: `text: auto | eol: unspecified | diff: unspecified`

Because of `*.json text eol=lf`, Git silently converted CRLF → LF when committing the two locally saved JSON quota snapshots (`kaggle_quota_after.json`, `kaggle_quota_v2_after.json`), causing committed blob SHA-256 hashes to diverge from the working-tree evidence files.

### Override Added (`4eda7a4`)
Appended to `.gitattributes`:
```gitattributes
# Preserve raw evidence files byte-for-byte (no EOL normalization or text conversion)
env/kaggle/evidence/** -text !eol
```

### After (`4eda7a4`)
Verified via `git check-attr text eol diff -- <path>`:
- All **12** existing files under `env/kaggle/evidence/` resolve to:
  `text: unset | eol: unspecified | diff: unspecified`
- Nested test path `env/kaggle/evidence/subdir/raw.json` also resolves to:
  `text: unset | eol: unspecified | diff: unspecified`

---

## 2. Files Inspected & SHA-256 Verification Results

No working-tree evidence file was edited, regenerated, reformatted, overwritten, or deleted. Raw Git blobs were retrieved via `git show <rev>:<path>` as raw bytes and compared with `Path.read_bytes()`.

### Before Fix (`073c93a`) vs Working Files

| File | Work B | `073c93a` Blob B | Match | Work CRLF/LF | Blob CRLF/LF | Working SHA-256 | `073c93a` Blob SHA-256 | Finding |
|---|---:|---:|---:|---:|---:|---|---|---|
| `base_kernel_info.json` | 297 | 297 | YES | 0 / 7 | 0 / 7 | `A8A239FDBE66799296207280F1BA70BE056EEDAAC763EBE29F158A4E06E84E88` | *(same)* | IDENTICAL |
| `env_verification_py312.json` | 7,769 | 7,769 | YES | 0 / 251 | 0 / 251 | `C092E613324B98EB6BF6D3560B43A6D96C73BC4584E3549B225E73E177042D3C` | *(same)* | IDENTICAL |
| `kaggle_quota_after.json` | 378 | 363 | **NO** | 15 / 0 | 0 / 15 | `522E53F3187AB96567CA19DF0983F09CF414D6CD0FF1BB294645792A323DB51C` | `2CC8D404EFA0F97D41373CDF36D7373283980F2BB6243E34079B3000834FAF88` | `EOL_ONLY_CRLF_TO_LF` |
| `kaggle_quota_v2_after.json` | 379 | 364 | **NO** | 15 / 0 | 0 / 15 | `BC2E36831358145D8363F6517C2FE2B5732E10B536E3BFED45E4A4EB1C333159` | `B4747C11C43C66C581478BD15E02BA568104079D40431BA02361C382C9EE5D97` | `EOL_ONLY_CRLF_TO_LF` |
| `kernel_probe_py312.json` | 935 | 935 | YES | 0 / 13 | 0 / 13 | `42B070CC79E0DBA218AC11759CA87749846CD1424208C6ECA5C75546C386202A` | *(same)* | IDENTICAL |
| `opencv_dependency_audit.txt` | 586 | 586 | YES | 0 / 23 | 0 / 23 | `F805B3AFCF85DD5AF9F6AE8100EBE2B4AEDBB068B54938424C82B96465379F13` | *(same)* | IDENTICAL |
| `requirements-kaggle-py312.lock` | 1,948 | 1,948 | YES | 0 / 103 | 0 / 103 | `39F550620FBFB2F2E2E33943FAADCCA48E3FA2CB673CC04A1CE295524ACC3F9F` | *(same)* | IDENTICAL |
| `setup_py312_env.log` | 10,383 | 10,383 | YES | 0 / 286 | 0 / 286 | `FCC947F5857B335512FC92D85F497D183D34EC79E3DECD670006C827B38EC449` | *(same)* | IDENTICAL |
| `torch_constraints.txt` | 46 | 46 | YES | 0 / 2 | 0 / 2 | `7120835868026168FD513E3E6B776C2DB71A626CFC2776135F103687FB26F154` | *(same)* | IDENTICAL |
| `uv_pip_check.txt` | 126 | 126 | YES | 0 / 3 | 0 / 3 | `AF0E9C384B2FE3960B90E8FDEF96821D2BF69F482F87F74A4799175DD1D3C307` | *(same)* | IDENTICAL |
| `uv_pip_check_exit_code.txt` | 2 | 2 | YES | 0 / 1 | 0 / 1 | `9A271F2A916B0B6EE6CECB2426F0B3206EF074578BE55D9BC94F6F3FE3AB86AA` | *(same)* | IDENTICAL |
| `verify_py312_env.log` | 3,200 | 3,200 | YES | 0 / 80 | 0 / 80 | `CC4923EF773219DEB6CD9450080AF8596EBA79453B0DE28F50B858637509B977` | *(same)* | IDENTICAL |

### After Fix (`4eda7a4`) vs Working Files

Ran `git add --renormalize -- env/kaggle/evidence/` after updating `.gitattributes`, verified staged index blobs (`STAGED_MISMATCHES=0`), committed `4eda7a4`, and re-verified committed blobs (`POST_COMMIT_MISMATCHES=0`).

| File | Work B | `4eda7a4` Blob B | Exact Byte Match | Work CRLF / LF | Verified SHA-256 (Work == `4eda7a4` Blob) |
|---|---:|---:|---:|---:|---|
| `base_kernel_info.json` | 297 | 297 | **True** | 0 / 7 | `A8A239FDBE66799296207280F1BA70BE056EEDAAC763EBE29F158A4E06E84E88` |
| `env_verification_py312.json` | 7,769 | 7,769 | **True** | 0 / 251 | `C092E613324B98EB6BF6D3560B43A6D96C73BC4584E3549B225E73E177042D3C` |
| `kaggle_quota_after.json` | 378 | 378 | **True** | 15 / 0 | `522E53F3187AB96567CA19DF0983F09CF414D6CD0FF1BB294645792A323DB51C` |
| `kaggle_quota_v2_after.json` | 379 | 379 | **True** | 15 / 0 | `BC2E36831358145D8363F6517C2FE2B5732E10B536E3BFED45E4A4EB1C333159` |
| `kernel_probe_py312.json` | 935 | 935 | **True** | 0 / 13 | `42B070CC79E0DBA218AC11759CA87749846CD1424208C6ECA5C75546C386202A` |
| `opencv_dependency_audit.txt` | 586 | 586 | **True** | 0 / 23 | `F805B3AFCF85DD5AF9F6AE8100EBE2B4AEDBB068B54938424C82B96465379F13` |
| `requirements-kaggle-py312.lock` | 1,948 | 1,948 | **True** | 0 / 103 | `39F550620FBFB2F2E2E33943FAADCCA48E3FA2CB673CC04A1CE295524ACC3F9F` |
| `setup_py312_env.log` | 10,383 | 10,383 | **True** | 0 / 286 | `FCC947F5857B335512FC92D85F497D183D34EC79E3DECD670006C827B38EC449` |
| `torch_constraints.txt` | 46 | 46 | **True** | 0 / 2 | `7120835868026168FD513E3E6B776C2DB71A626CFC2776135F103687FB26F154` |
| `uv_pip_check.txt` | 126 | 126 | **True** | 0 / 3 | `AF0E9C384B2FE3960B90E8FDEF96821D2BF69F482F87F74A4799175DD1D3C307` |
| `uv_pip_check_exit_code.txt` | 2 | 2 | **True** | 0 / 1 | `9A271F2A916B0B6EE6CECB2426F0B3206EF074578BE55D9BC94F6F3FE3AB86AA` |
| `verify_py312_env.log` | 3,200 | 3,200 | **True** | 0 / 80 | `CC4923EF773219DEB6CD9450080AF8596EBA79453B0DE28F50B858637509B977` |

**`POST_COMMIT_MISMATCHES=0` (12 / 12 exact byte-for-byte matches).**

---

## 3. Exact Discrepancy Explanation

- **Why the 2 quota JSONs had CRLF while the other 10 files had LF:**
  - The 10 remote Kaggle output files were downloaded directly as raw Linux bytes via `urllib.request.urlretrieve(...)`, preserving LF (`\n`).
  - `kaggle_quota_after.json` and `kaggle_quota_v2_after.json` were serialized locally on Windows via `Path.write_text(...)`, which uses Windows default newline translation (`\n` → `\r\n`), producing 15 CRLF line endings each.
- **Proof of zero content alteration:**
  - `assert head_bytes == work_bytes.replace(b"\r\n", b"\n")` passed for both files.
  - Size delta matched exact CRLF count: `378 - 15 = 363` (`kaggle_quota_after.json`) and `379 - 15 = 364` (`kaggle_quota_v2_after.json`).
- **Correction applied:** Instead of modifying the original working-tree evidence files, `.gitattributes` was updated to disable text/EOL normalization under `env/kaggle/evidence/**` and the index blobs were re-stored with the exact raw working-tree bytes via `git add --renormalize -- env/kaggle/evidence/`.

---

## 4. Master Plan & Execution Playbook Integrity

Verified byte-for-byte against baseline commit `073c93a` and current `HEAD` (`4eda7a4`):

| File | Bytes | Match `073c93a` | Match `HEAD` | SHA-256 |
|---|---:|---:|---:|---|
| `docs/GlaucoTrust Master Plan.md` | 17,155 | `True` | `True` | `C6E647394300E218F50857708625857E66F8916061DF829752E66D82B358819E` |
| `GlaucoTrust_Antigravity_Execution_Playbook.md` | 28,973 | `True` | `True` | `E8B6B0865889CD423958BF8BACA905CD97C81F8FFABB6BA9BD1EF9CA6DA0CE43` |

---

## 5. Commit & Final Git Status

- **Integrity fix commit:** `4eda7a4ec5ea2ef3d7210f57604fd19bb5761f93` (`fix(git): disable EOL normalization for env/kaggle/evidence/** and preserve raw blobs`)
  - Files changed: `.gitattributes`, `env/kaggle/evidence/kaggle_quota_after.json`, `env/kaggle/evidence/kaggle_quota_v2_after.json` (`3 files changed, 34 insertions(+), 30 deletions(-)`).
- **This report:** committed immediately after `4eda7a4` in a separate docs-only commit (`reports/EVIDENCE_INTEGRITY_REPORT.md`) so the working tree remains clean and `4eda7a4`'s hash is recorded accurately.
- **Final Git status:** clean (`nothing to commit, working tree clean` on branch `main`; verified in final response command output).

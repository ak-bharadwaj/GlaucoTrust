"""Self-contained, responsive, 100%-offline HTML/CSS/JS UI template for GlaucoTrust.

Zero external CDNs, fonts, or network calls.
No inputs the model does not use (fundus JPG/PNG upload only; optional client-side
vCDR local calibration accepts user-entered reference pairs after inference).
"""

from __future__ import annotations

UI_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GlaucoTrust — Fundus Research Prototype</title>
  <style>
    :root {{
      --bg: #f3f6f7;
      --surface: #ffffff;
      --surface-alt: #f8fafb;
      --border: #d5e0e4;
      --ink: #0f2429;
      --muted: #4b6168;
      --accent: #0d6e6e;
      --accent-hover: #095454;
      --accent-soft: #e6f4f3;
      --warn-bg: #fff8eb;
      --warn-border: #d97706;
      --warn-ink: #92400e;
      --err-bg: #fef2f2;
      --err-border: #dc2626;
      --err-ink: #991b1b;
      --ok-bg: #ecfdf5;
      --ok-border: #059669;
      --ok-ink: #065f46;
      --radius: 10px;
      --shadow: 0 1px 3px rgba(15, 36, 41, 0.06), 0 4px 12px rgba(15, 36, 41, 0.04);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1080px; margin: 0 auto; padding: 1.25rem 1rem 3rem; }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
      margin-bottom: 1rem;
    }}
    .brand {{ display: flex; align-items: baseline; gap: 0.65rem; }}
    h1 {{ margin: 0; font-size: 1.5rem; letter-spacing: -0.02em; color: var(--ink); }}
    .mode-pill {{
      font-size: 0.75rem;
      font-weight: 600;
      padding: 0.2rem 0.6rem;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      border: 1px solid #b5dedb;
    }}
    .notice {{
      background: var(--warn-bg);
      border: 1px solid #f6d59a;
      border-left: 4px solid var(--warn-border);
      color: var(--warn-ink);
      padding: 0.75rem 1rem;
      border-radius: 6px;
      font-size: 0.9rem;
      margin-bottom: 1.25rem;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 1.25rem;
      margin-bottom: 1.15rem;
    }}
    .card h2 {{ margin: 0 0 0.75rem; font-size: 1.05rem; letter-spacing: -0.01em; }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 1.15rem;
    }}
    .grid-4 {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 0.9rem;
    }}
    @media (max-width: 900px) {{
      .grid-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 820px) {{
      .grid-2 {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 540px) {{
      .grid-4 {{ grid-template-columns: 1fr; }}
    }}
    .dropzone {{
      border: 2px dashed #b4c8cf;
      border-radius: 8px;
      background: var(--surface-alt);
      padding: 1.4rem 1rem;
      text-align: center;
      cursor: pointer;
      transition: border-color 0.15s, background 0.15s;
    }}
    .dropzone.drag {{ border-color: var(--accent); background: var(--accent-soft); }}
    .dropzone input[type="file"] {{ margin-top: 0.65rem; max-width: 100%; }}
    .upload-row {{ display: flex; flex-wrap: wrap; gap: 1rem; align-items: center; margin-top: 0.9rem; }}
    .btn {{
      background: var(--accent);
      color: #fff;
      border: 0;
      border-radius: 6px;
      padding: 0.6rem 1.2rem;
      font-size: 0.92rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s;
    }}
    .btn:hover:not(:disabled) {{ background: var(--accent-hover); }}
    .btn:disabled {{ opacity: 0.55; cursor: not-allowed; }}
    .btn-ghost {{
      background: #fff;
      color: var(--ink);
      border: 1px solid var(--border);
    }}
    .btn-ghost:hover:not(:disabled) {{ background: var(--surface-alt); }}
    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      font-size: 0.8rem;
      font-weight: 700;
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .badge-ok {{ background: var(--ok-bg); color: var(--ok-ink); border: 1px solid #a7f3d0; }}
    .badge-review {{ background: var(--warn-bg); color: var(--warn-ink); border: 1px solid #fcd34d; }}
    .badge-reject {{ background: var(--err-bg); color: var(--err-ink); border: 1px solid #fecaca; }}
    .review-banner {{
      background: var(--warn-bg);
      border: 1px solid var(--warn-border);
      color: var(--warn-ink);
      border-radius: 8px;
      padding: 0.65rem 0.9rem;
      font-weight: 600;
      margin: 0.75rem 0;
      font-size: 0.92rem;
    }}
    .err-box {{
      background: var(--err-bg);
      border: 1px solid var(--err-border);
      color: var(--err-ink);
      border-radius: 8px;
      padding: 0.85rem 1rem;
      font-size: 0.92rem;
      margin-top: 0.75rem;
    }}
    .pred-class {{ font-size: 1.5rem; font-weight: 700; text-transform: capitalize; margin: 0.35rem 0 0.75rem; }}
    .prob-row {{ margin-bottom: 0.65rem; }}
    .prob-head {{ display: flex; justify-content: space-between; font-size: 0.88rem; margin-bottom: 0.2rem; font-variant-numeric: tabular-nums; }}
    .bar-bg {{ height: 10px; background: #e6edf0; border-radius: 999px; overflow: hidden; }}
    .bar-fill {{ height: 100%; background: var(--accent); border-radius: 999px; }}
    .bar-fill.glaucoma {{ background: #b45309; }}
    .bar-fill.suspect {{ background: #6366f1; }}
    .metric-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.6rem; margin-top: 0.5rem; }}
    .metric {{ background: var(--surface-alt); border: 1px solid var(--border); border-radius: 6px; padding: 0.55rem 0.7rem; }}
    .metric .label {{ font-size: 0.75rem; color: var(--muted); }}
    .metric .val {{ font-size: 1.05rem; font-weight: 700; font-variant-numeric: tabular-nums; }}
    .tag-uncal {{ font-size: 0.72rem; font-weight: 700; color: var(--warn-ink); background: var(--warn-bg); padding: 0.1rem 0.4rem; border-radius: 4px; border: 1px solid #fcd34d; }}
    figure {{ margin: 0; background: var(--surface-alt); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }}
    figure img {{ width: 100%; display: block; aspect-ratio: 1 / 1; object-fit: contain; background: #091316; }}
    figcaption {{ padding: 0.55rem 0.7rem; font-size: 0.8rem; color: var(--muted); border-top: 1px solid var(--border); }}
    details summary {{ cursor: pointer; font-weight: 600; color: var(--accent); font-size: 0.9rem; }}
    textarea {{
      width: 100%; min-height: 92px; padding: 0.55rem; font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.82rem; border: 1px solid var(--border); border-radius: 6px; margin-top: 0.45rem;
    }}
    .muted {{ color: var(--muted); font-size: 0.83rem; }}
    .preview-box img {{ max-height: 110px; border-radius: 6px; border: 1px solid var(--border); }}
    .hidden {{ display: none !important; }}
    .actions {{ display: flex; flex-wrap: wrap; gap: 0.65rem; margin-top: 0.75rem; }}
    footer {{ text-align: center; font-size: 0.8rem; color: var(--muted); margin-top: 1.5rem; }}
    @media print {{
      .no-print {{ display: none !important; }}
      body {{ background: #fff; }}
      .card {{ box-shadow: none; break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="brand">
        <h1>GlaucoTrust</h1>
        <span class="mode-pill" id="modePill">{mode_label}</span>
      </div>
      <div class="muted">Offline Local Server &middot; 127.0.0.1</div>
    </header>

    <div class="notice">
      <strong>Research prototype, not a clinical diagnosis.</strong>
      Single-site, single-camera research data (PAPILA v2, Topcon TRC-NW400). Do not use for patient care or clinical decisions.
      Uploaded images are EXIF-stripped and deleted after 24 hours.
    </div>

    <section class="card no-print">
      <h2>Upload Retinal Fundus Photograph</h2>
      <form id="uploadForm" action="/api/v1/predict" method="post" enctype="multipart/form-data">
        <input type="hidden" name="csrf_token" value="{csrf_token}">
        <div class="dropzone" id="dropzone">
          <div><strong>Drop a fundus JPG or PNG here</strong>, or choose a file</div>
          <div class="muted">Accepted: JPEG/PNG &middot; &le;10 MB &middot; shorter side &ge;512 px &middot; &le;25 MP</div>
          <input id="imageInput" type="file" name="image" accept="image/jpeg,image/png" required>
        </div>
        <div class="upload-row">
          <div class="preview-box hidden" id="previewBox"><img id="previewImg" alt="Selected fundus preview"></div>
          <button type="submit" class="btn" id="analyzeBtn">Analyze Image</button>
          <span class="muted hidden" id="loadingMsg">Running local pipeline on CPU&hellip; (typically 5&ndash;25 s)</span>
        </div>
      </form>
      <div class="err-box hidden" id="errorBox"></div>
    </section>

    <section id="resultsSection" class="hidden">
      <div class="grid-2">
        <div class="card">
          <h2>Quality Check &amp; Localization</h2>
          <div id="qualityBadgeWrap"></div>
          <ul id="qualityReasons" class="muted" style="margin:0.5rem 0 0;padding-left:1.15rem;"></ul>
          <div class="metric-grid" id="qualityMetrics"></div>
        </div>

        <div class="card">
          <h2>Classification</h2>
          <div id="reviewBanner" class="review-banner hidden">Needs specialist review</div>
          <div id="predContent"></div>
        </div>
      </div>

      <div class="card" id="visualCard">
        <h2>Overlays &amp; Visual Attribution</h2>
        <div class="grid-4" id="artifactGrid"></div>
      </div>

      <div class="card" id="anatomyCard">
        <h2>Optic Nerve Head Anatomy <span class="tag-uncal">uncalibrated, may read high</span></h2>
        <p class="muted" style="margin-top:0;">
          Zero-shot Ch&aacute;k&#x1E63;u segmenter failed gate G3 on PAPILA v2 (systematic +0.182 upward vCDR shift). Displayed as a visual aid only and <strong>not</strong> used by the shipped B1 classifier. q05&ndash;q95 is a TTA perturbation spread, not a confidence interval.
        </p>
        <div class="metric-grid" id="anatomyMetrics"></div>

        <details style="margin-top:1rem;" class="no-print">
          <summary>Optional: local vCDR calibration from your site's reference values</summary>
          <p class="muted" style="margin:0.4rem 0 0;">
            Runs <strong>100% locally in your browser</strong> (nothing is sent to or stored on the server). Enter one pair per line: <code>model_vcdr, site_vcdr</code> (e.g., 20+ pairs recommended for linear calibration).
          </p>
          <textarea id="calPairs" placeholder="0.54, 0.35&#10;0.62, 0.41&#10;0.48, 0.29"></textarea>
          <div class="actions">
            <button type="button" class="btn btn-ghost" id="applyOffsetBtn">Apply Offset</button>
            <button type="button" class="btn btn-ghost" id="applyLinearBtn">Apply Linear (OLS)</button>
            <button type="button" class="btn btn-ghost" id="clearCalBtn">Clear</button>
          </div>
          <div id="calOutput" class="muted" style="margin-top:0.55rem;"></div>
        </details>
      </div>

      <div class="card no-print">
        <h2>Export Report</h2>
        <div class="actions">
          <button type="button" class="btn" id="downloadJsonBtn">Download JSON Report</button>
          <button type="button" class="btn btn-ghost" id="printReportBtn">Print / Save PDF</button>
        </div>
        <div class="muted" style="margin-top:0.5rem;" id="metaLine"></div>
      </div>
    </section>

    <footer>
      GlaucoTrust &middot; Research prototype, not a clinical diagnosis &middot; No data leaves this computer.
    </footer>
  </div>

  <script>
    (function () {{
      const form = document.getElementById('uploadForm');
      const input = document.getElementById('imageInput');
      const dropzone = document.getElementById('dropzone');
      const previewBox = document.getElementById('previewBox');
      const previewImg = document.getElementById('previewImg');
      const btn = document.getElementById('analyzeBtn');
      const loading = document.getElementById('loadingMsg');
      const errorBox = document.getElementById('errorBox');
      const results = document.getElementById('resultsSection');
      let lastReport = null;

      function esc(s) {{
        const d = document.createElement('div');
        d.textContent = String(s ?? '');
        return d.innerHTML;
      }}

      function showPreview(file) {{
        if (!file) return;
        const url = URL.createObjectURL(file);
        previewImg.src = url;
        previewBox.classList.remove('hidden');
      }}

      input.addEventListener('change', () => showPreview(input.files[0]));
      ['dragenter', 'dragover'].forEach(ev => dropzone.addEventListener(ev, e => {{
        e.preventDefault(); dropzone.classList.add('drag');
      }}));
      ['dragleave', 'drop'].forEach(ev => dropzone.addEventListener(ev, e => {{
        e.preventDefault(); dropzone.classList.remove('drag');
      }}));
      dropzone.addEventListener('drop', e => {{
        if (e.dataTransfer.files.length) {{
          input.files = e.dataTransfer.files;
          showPreview(input.files[0]);
        }}
      }});

      form.addEventListener('submit', async (e) => {{
        e.preventDefault();
        if (!input.files.length) return;
        errorBox.classList.add('hidden');
        results.classList.add('hidden');
        btn.disabled = true;
        loading.classList.remove('hidden');
        try {{
          const fd = new FormData(form);
          const resp = await fetch('/api/v1/predict', {{
            method: 'POST',
            body: fd,
            headers: {{ 'X-CSRF-Token': form.querySelector('input[name="csrf_token"]').value }}
          }});
          const data = await resp.json();
          if (!resp.ok) {{
            const msg = (data.error && data.error.message) ? `${{data.error.code}}: ${{data.error.message}}` : `HTTP ${{resp.status}}`;
            errorBox.textContent = msg;
            errorBox.classList.remove('hidden');
            return;
          }}
          lastReport = data;
          renderReport(data);
        }} catch (err) {{
          errorBox.textContent = 'Request failed: ' + err.message;
          errorBox.classList.remove('hidden');
        }} finally {{
          btn.disabled = false;
          loading.classList.add('hidden');
        }}
      }});

      function renderReport(d) {{
        results.classList.remove('hidden');
        const q = d.quality || {{}};
        const qCls = q.status === 'pass' ? 'badge-ok' : (q.status === 'review' ? 'badge-review' : 'badge-reject');
        document.getElementById('qualityBadgeWrap').innerHTML =
          `<span class="badge ${{qCls}}">Quality: ${{esc(q.status)}}</span>` +
          ` <span class="badge ${{d.localization && d.localization.status === 'ok' ? 'badge-ok' : 'badge-review'}}">Disc: ${{esc(d.localization ? d.localization.status : 'not_run')}}</span>`;
        const qReasons = document.getElementById('qualityReasons');
        qReasons.innerHTML = (q.reasons || []).map(r => `<li>${{esc(r)}}</li>`).join('') || '<li>No quality issues flagged.</li>';
        const sc = q.scores || {{}};
        document.getElementById('qualityMetrics').innerHTML = `
          <div class="metric"><div class="label">Dimensions</div><div class="val">${{esc(sc.width_px)}} &times; ${{esc(sc.height_px)}}</div></div>
          <div class="metric"><div class="label">Mean brightness</div><div class="val">${{sc.mean_brightness != null ? Number(sc.mean_brightness).toFixed(1) : '—'}}</div></div>
          <div class="metric"><div class="label">Contrast (std)</div><div class="val">${{sc.contrast_std != null ? Number(sc.contrast_std).toFixed(1) : '—'}}</div></div>
          <div class="metric"><div class="label">Sharpness (Lap. var)</div><div class="val">${{sc.laplacian_var != null ? Number(sc.laplacian_var).toFixed(1) : '—'}}</div></div>`;

        const ref = d.referral || {{}};
        const revBanner = document.getElementById('reviewBanner');
        if (ref.status === 'review' || ref.forced) {{
          revBanner.textContent = 'Needs specialist review — reasons: ' + ((ref.reasons || []).join(', ') || 'flagged');
          revBanner.classList.remove('hidden');
        }} else {{
          revBanner.classList.add('hidden');
        }}

        const predWrap = document.getElementById('predContent');
        if (!d.prediction) {{
          predWrap.innerHTML = `<div class="err-box" style="margin-top:0.25rem;">No prediction generated (<strong>${{esc(d.status)}}</strong>). Review the quality or localization message above.</div>`;
        }} else {{
          const probs = d.prediction.probabilities || {{}};
          const bars = ['healthy', 'glaucoma', 'suspect'].map(c => {{
            const pct = Math.max(0, Math.min(100, (probs[c] || 0) * 100));
            return `<div class="prob-row">
              <div class="prob-head"><span>${{c}}</span><span>${{pct.toFixed(1)}}%</span></div>
              <div class="bar-bg"><div class="bar-fill ${{c}}" style="width:${{pct}}%"></div></div>
            </div>`;
          }}).join('');
          predWrap.innerHTML = `
            <div class="pred-class">${{esc(d.prediction.class)}}</div>
            ${{bars}}
            <div class="muted">Path: <strong>${{esc(d.prediction.path)}}</strong> &middot; Calibrated: ${{d.prediction.calibrated ? 'yes' : 'no'}} (T=${{d.prediction.temperature != null ? Number(d.prediction.temperature).toFixed(3) : '—'}})</div>`;
        }}

        const aGrid = document.getElementById('artifactGrid');
        const arts = d.artifacts || {{}};
        const items = [
          ['disc', 'Optic Disc Overlay', 'Predicted optic disc mask (Chákṣu segmenter).'],
          ['cup', 'Optic Cup Overlay', 'Predicted optic cup mask (uncalibrated; may read high).'],
          ['gradcam', 'Grad-CAM (conv_head)', 'Where the model looked — NOT proof of why it made this decision.'],
          ['spread', 'TTA Disagreement Map', 'K=16 perturbation spread across flip, rotation, and gamma.']
        ];
        const htmlArts = items.filter(([k]) => arts[k]).map(([k, title, cap]) =>
          `<figure><img src="${{esc(arts[k])}}" alt="${{esc(title)}}"><figcaption><strong>${{esc(title)}}:</strong> ${{esc(cap)}}</figcaption></figure>`
        ).join('');
        aGrid.innerHTML = htmlArts || '<div class="muted">No visual overlays available for this upload.</div>';
        document.getElementById('visualCard').classList.toggle('hidden', !htmlArts);

        const an = d.anatomy || {{}};
        document.getElementById('anatomyMetrics').innerHTML = `
          <div class="metric"><div class="label">Status (valid TTA)</div><div class="val">${{esc(an.status)}} (${{an.n_valid ?? 0}}/${{an.n_total ?? 16}})</div></div>
          <div class="metric"><div class="label">vCDR mean <span class="tag-uncal">uncalibrated</span></div><div class="val" id="rawVcdrVal">${{an.vcdr_mean != null ? Number(an.vcdr_mean).toFixed(3) : '—'}}</div></div>
          <div class="metric"><div class="label">vCDR TTA std</div><div class="val">${{an.vcdr_std != null ? Number(an.vcdr_std).toFixed(4) : '—'}}</div></div>
          <div class="metric"><div class="label">TTA spread (q05&ndash;q95)</div><div class="val">${{an.vcdr_tta_q05_q95 ? an.vcdr_tta_q05_q95.map(v => Number(v).toFixed(3)).join(' – ') : '—'}}</div></div>`;

        document.getElementById('calOutput').textContent = '';
        document.getElementById('metaLine').textContent =
          `Request ID: ${{d.request_id}} · Bundle: ${{d.bundle_version}} · Schema: ${{d.schema_version}}`;
      }}

      function parsePairs() {{
        const txt = document.getElementById('calPairs').value.trim();
        const pts = [];
        for (const line of txt.split(/\\r?\\n/)) {{
          const s = line.trim();
          if (!s) continue;
          const parts = s.split(/[,\\s;]+/).map(Number);
          if (parts.length >= 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1])) {{
            pts.push([parts[0], parts[1]]);
          }}
        }}
        return pts;
      }}

      function runLocalCal(mode) {{
        const out = document.getElementById('calOutput');
        const pts = parsePairs();
        const raw = lastReport && lastReport.anatomy ? lastReport.anatomy.vcdr_mean : null;
        if (raw == null) {{ out.textContent = 'No uncalibrated vCDR available on this image.'; return; }}
        if (pts.length < (mode === 'linear' ? 2 : 1)) {{
          out.textContent = `Enter at least ${{mode === 'linear' ? 2 : 1}} valid model_vcdr, site_vcdr pairs.`;
          return;
        }}
        const n = pts.length;
        const mx = pts.reduce((a, p) => a + p[0], 0) / n;
        const my = pts.reduce((a, p) => a + p[1], 0) / n;
        if (mode === 'offset') {{
          const b = my - mx;
          const cal = Math.max(0, Math.min(1, raw + b));
          out.innerHTML = `<strong>Local offset calibration (n=${{n}}):</strong> shift = ${{b >= 0 ? '+' : ''}}${{b.toFixed(4)}} &rarr; calibrated vCDR = <strong>${{cal.toFixed(3)}}</strong> (uncalibrated: ${{raw.toFixed(3)}}).`;
        }} else {{
          let num = 0, den = 0;
          for (const [x, y] of pts) {{ num += (x - mx) * (y - my); den += (x - mx) ** 2; }}
          if (den < 1e-10) {{ out.textContent = 'Input model_vcdr values have zero variance; use Offset.'; return; }}
          const a = num / den;
          const b = my - a * mx;
          const cal = Math.max(0, Math.min(1, a * raw + b));
          out.innerHTML = `<strong>Local linear calibration (n=${{n}}):</strong> y = ${{a.toFixed(3)}}&middot;x ${{b >= 0 ? '+' : ''}} ${{b.toFixed(3)}} &rarr; calibrated vCDR = <strong>${{cal.toFixed(3)}}</strong> (uncalibrated: ${{raw.toFixed(3)}}).`;
        }}
      }}
      document.getElementById('applyOffsetBtn').addEventListener('click', () => runLocalCal('offset'));
      document.getElementById('applyLinearBtn').addEventListener('click', () => runLocalCal('linear'));
      document.getElementById('clearCalBtn').addEventListener('click', () => {{
        document.getElementById('calPairs').value = '';
        document.getElementById('calOutput').textContent = '';
      }});

      document.getElementById('downloadJsonBtn').addEventListener('click', () => {{
        if (!lastReport) return;
        const blob = new Blob([JSON.stringify(lastReport, null, 2)], {{ type: 'application/json' }});
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `glaucotrust_report_${{lastReport.request_id.slice(0, 8)}}.json`;
        a.click();
      }});
      document.getElementById('printReportBtn').addEventListener('click', () => window.print());
    }})();
  </script>
</body>
</html>
"""

#!/usr/bin/env python3
"""D2D-Astro Web Application — 天文图像背景噪声消除系统."""

import io
import os
import sys
import uuid
import base64
from pathlib import Path

import numpy as np
import torch
from flask import Flask, render_template_string, request, jsonify, send_file
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from src.d2d import D2D

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB max upload
UPLOAD_DIR = Path("web_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# ── Load model once at startup ─────────────────────────────────────
print("Loading D2D-Astro model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
d2d = D2D(ffanet_channels=64, amdnet_base_channels=32, freeze_stage1=True)

ckpt_path = Path("checkpoints/best.pth")
if ckpt_path.exists():
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    d2d.stage1.load_state_dict(ckpt["stage1_state"])
    d2d.stage2.load_state_dict(ckpt["stage2_state"])
    print(f"  Loaded checkpoint (iter {ckpt.get('iteration', '?')})")
else:
    print("  No checkpoint found, using random initialization")

d2d.to(device)
d2d.eval()
print(f"  Device: {device}, Ready.")


def process_image(image_bytes: bytes) -> dict:
    """Run D2D denoising on an uploaded image. Returns base64 results."""
    # Load image
    img = Image.open(io.BytesIO(image_bytes)).convert("L")  # grayscale
    original = np.array(img, dtype=np.float32) / 255.0

    # Pad to multiple of 16 for U-Net compatibility
    h, w = original.shape
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16
    padded = np.pad(original, ((0, pad_h), (0, pad_w)), mode="reflect")

    # Run model
    input_t = torch.from_numpy(padded).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        output_t = d2d(input_t)
    denoised = output_t.squeeze().cpu().numpy()[:h, :w]
    denoised = np.clip(denoised, 0, 1)

    # Compute PSNR (between uploaded image and denoised result)
    mse = np.mean((original - denoised) ** 2)
    if mse > 0:
        psnr_val = 10 * np.log10(1.0 / mse)
    else:
        psnr_val = float("inf")

    # Convert to base64 PNG
    def to_b64(arr: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray((arr * 255).astype(np.uint8)).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    return {
        "original_b64": to_b64(original),
        "denoised_b64": to_b64(denoised),
        "psnr": float(round(psnr_val, 2)),
        "original_shape": [h, w],
    }


# ── Routes ─────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/denoise", methods=["POST"])
def api_denoise():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        image_bytes = file.read()
        result = process_image(image_bytes)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Frontend ───────────────────────────────────────────────────────

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>D2D-Astro · 天文图像背景噪声消除</title>
<style>
  :root {
    --bg: #0a0e17;
    --surface: #131a2b;
    --border: #1e2d4a;
    --text: #c8d6e5;
    --accent: #4dabf7;
    --accent-glow: rgba(77, 171, 247, 0.15);
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
  }
  .header {
    text-align: center;
    padding: 48px 24px 32px;
    background: linear-gradient(180deg, var(--surface) 0%, transparent 100%);
  }
  .header h1 {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #4dabf7, #748ffc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .header p { margin-top: 8px; color: #7a8ba3; font-size: 0.95rem; }
  .badge {
    display: inline-block;
    margin-top: 12px;
    padding: 4px 14px;
    border-radius: 99px;
    font-size: 0.78rem;
    background: var(--accent-glow);
    color: var(--accent);
    border: 1px solid rgba(77, 171, 247, 0.2);
  }
  .container { max-width: 1100px; margin: 0 auto; padding: 0 24px 48px; }

  /* Upload */
  .upload-zone {
    border: 2px dashed var(--border);
    border-radius: 16px;
    padding: 48px 24px;
    text-align: center;
    cursor: pointer;
    transition: all 0.25s;
    background: var(--surface);
    position: relative;
  }
  .upload-zone:hover, .upload-zone.drag {
    border-color: var(--accent);
    background: var(--accent-glow);
  }
  .upload-zone input { display: none; }
  .upload-icon { font-size: 3rem; margin-bottom: 12px; opacity: 0.6; }
  .upload-zone h3 { font-size: 1.1rem; margin-bottom: 4px; }
  .upload-zone span { font-size: 0.85rem; color: #7a8ba3; }

  /* Results */
  .results { margin-top: 32px; display: none; }
  .results.show { display: block; }
  .comparison {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
  }
  @media (max-width: 700px) { .comparison { grid-template-columns: 1fr; } }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
  }
  .card-header {
    padding: 14px 20px;
    font-weight: 600;
    font-size: 0.9rem;
    border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center;
  }
  .card-header .label {
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 500;
  }
  .card-header .right { display: flex; gap: 8px; align-items: center; }
  .btn-download {
    padding: 4px 12px; border-radius: 6px; font-size: 0.75rem; font-weight: 500;
    border: 1px solid var(--accent); background: var(--accent-glow);
    color: var(--accent); cursor: pointer; transition: all 0.2s;
  }
  .btn-download:hover { background: rgba(77, 171, 247, 0.3); }
  .label-input { background: rgba(255, 183, 77, 0.12); color: #ffb74d; }
  .label-output { background: rgba(77, 171, 247, 0.12); color: #4dabf7; }
  .card img {
    width: 100%;
    display: block;
    image-rendering: pixelated;
  }
  .metrics {
    margin-top: 24px;
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
  }
  .metric {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 24px;
    flex: 1;
    min-width: 140px;
    text-align: center;
  }
  .metric .value {
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--accent);
  }
  .metric .unit { font-size: 0.8rem; color: #7a8ba3; }

  /* Loading */
  .loading {
    display: none;
    text-align: center;
    padding: 48px 0;
  }
  .loading.show { display: block; }
  .spinner {
    width: 40px; height: 40px;
    border: 3px solid var(--border);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    margin: 0 auto 16px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  .error {
    display: none;
    margin-top: 16px;
    padding: 14px 20px;
    border-radius: 10px;
    background: rgba(255, 107, 107, 0.1);
    border: 1px solid rgba(255, 107, 107, 0.25);
    color: #ff6b6b;
    font-size: 0.9rem;
  }
  .error.show { display: block; }
</style>
</head>
<body>

<div class="header">
  <h1>D2D-Astro</h1>
  <p>少样本场景下天文图像的背景噪声消除系统</p>
  <span class="badge">Dehazing-to-Denoising Cross-Domain Transfer</span>
</div>

<div class="container">
  <div class="upload-zone" id="dropZone">
    <div class="upload-icon">&#127756;</div>
    <h3>拖拽天文图像到此处，或点击上传</h3>
    <span>支持 PNG / JPEG / FITS 格式 · 最大 32MB</span>
    <input type="file" id="fileInput" accept="image/*,.fits,.fit">
  </div>

  <div class="error" id="error"></div>
  <div class="loading" id="loading">
    <div class="spinner"></div>
    <p>D2D-Astro 正在处理...</p>
    <span style="color:#7a8ba3;font-size:0.85rem">Stage 1: 跨域基线噪声消除 → Stage 2: AMDnet 精化</span>
  </div>

  <div class="results" id="results">
    <div class="comparison">
      <div class="card">
        <div class="card-header">
          <span>原始图像</span>
          <span class="label label-input">INPUT</span>
        </div>
        <img id="imgOriginal" alt="原始图像">
      </div>
      <div class="card">
        <div class="card-header">
          <span>去噪结果</span>
          <div class="right">
            <button class="btn-download" id="btnDownload" onclick="downloadResult()">导出 PNG</button>
            <span class="label label-output">OUTPUT</span>
          </div>
        </div>
        <img id="imgDenoised" alt="去噪结果">
      </div>
    </div>
    <div class="metrics">
      <div class="metric">
        <div class="value" id="metricPsnr">—</div>
        <div class="unit">PSNR (dB)</div>
      </div>
      <div class="metric">
        <div class="value" id="metricSize">—</div>
        <div class="unit">图像尺寸</div>
      </div>
    </div>
  </div>
</div>

<script>
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const loading = document.getElementById('loading');
const results = document.getElementById('results');
const error = document.getElementById('error');

	let denoisedB64 = null;
	let currentFileName = 'result';

dropZone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (e) => { if (e.target.files[0]) upload(e.target.files[0]); });

dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('drag'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag');
  if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
});

async function upload(file) {
  error.classList.remove('show');
  results.classList.remove('show');
  loading.classList.add('show');

  const formData = new FormData();
  formData.append('image', file);

  try {
    const resp = await fetch('/api/denoise', { method: 'POST', body: formData });
    const data = await resp.json();

    if (!resp.ok) throw new Error(data.error || 'Unknown error');

    denoisedB64 = data.denoised_b64;
    currentFileName = file.name;
    document.getElementById('imgOriginal').src = 'data:image/png;base64,' + data.original_b64;
    document.getElementById('imgDenoised').src = 'data:image/png;base64,' + data.denoised_b64;
    document.getElementById('metricPsnr').textContent = data.psnr === Infinity ? '∞' : data.psnr;
    document.getElementById('metricSize').textContent = data.original_shape.join(' × ');

    loading.classList.remove('show');
    results.classList.add('show');
  } catch (e) {
    loading.classList.remove('show');
    error.textContent = '处理失败: ' + e.message;
    error.classList.add('show');
  }
}

function downloadResult() {
  if (!denoisedB64) return;
  const a = document.createElement("a");
  a.download = currentFileName.replace(/\.[^.]+$/, "") + "_denoised.png";
  a.href = "data:image/png;base64," + denoisedB64;
  a.click();
}
</script>

</body>
</html>
"""


if __name__ == "__main__":
    print("\n  D2D-Astro Web App")
    port = int(os.environ.get("PORT", 5090))
    print(f"  http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)

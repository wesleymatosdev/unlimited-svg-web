#!/usr/bin/env bash
# Build the static site: the app shell + the ORT-Web runtime into dist/, with a config.json pointing the model
# loader at the hosted weights. The weights themselves are NOT part of the site (Cloudflare Pages caps files at
# 25 MiB; the decoder alone is 5.87 GB in 145 files) — they live on Hugging Face, see README "Hosting".
#
# Usage: scripts/build_site.sh [models-base-url]
#   default base: https://huggingface.co/$HF_REPO/resolve/$HF_REV — pinned to a commit on purpose: the app caches
#   every weight in Cache Storage keyed by URL, so a moving "main" would keep serving stale weights.
# Also copies the ORT-Web runtime into web/ort/ (gitignored) so `python3 web/serve.py` uses the same import path.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HF_REPO="${HF_REPO:-wesleymatosdev/Unlimited-SVG-ONNX}"
HF_REV="${HF_REV:-20e5c231a68a0e4919e00021088ed92198d1dffa}" # decoder + encoder, sizes verified against web/models
MODELS_BASE="${1:-https://huggingface.co/${HF_REPO}/resolve/${HF_REV}}"
ORT="$ROOT/web/node_modules/onnxruntime-web/dist"

mkdir -p "$ROOT/web/ort"
cp "$ORT/ort.webgpu.min.mjs" "$ORT/ort-wasm-simd-threaded.jsep.mjs" "$ORT/ort-wasm-simd-threaded.jsep.wasm" "$ROOT/web/ort/"

DIST="$ROOT/dist"
rm -rf "$DIST"; mkdir -p "$DIST/ort"
cp "$ROOT/web/index.html" "$ROOT/web/app.mjs" "$ROOT/web/svgtools.mjs" "$ROOT/web/modelfetch.mjs" "$ROOT/web/preprocess.mjs" "$ROOT/web/detokenize.mjs" "$ROOT/web/vocab.json" "$DIST/"
cp "$ROOT/web/ort/"* "$DIST/ort/"
printf '{"models": "%s"}\n' "${MODELS_BASE%/}" > "$DIST/config.json"
cat > "$DIST/_headers" <<'EOF'
/*
  Cache-Control: public, max-age=300
/ort/*
  Cache-Control: public, max-age=86400
EOF

echo "dist built: $(du -sh "$DIST" | cut -f1) · models base: ${MODELS_BASE%/}"
ls -la "$DIST" "$DIST/ort"

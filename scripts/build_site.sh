#!/usr/bin/env bash
# Build the static site: the app shell + the ORT-Web runtime into dist/, with a config.json pointing the model
# loader at the hosted weights. The weights themselves are NOT part of the site (Cloudflare Pages caps files at
# 25 MiB; the decoder alone is 5.87 GB in 145 files) — they live on Hugging Face, see README "Hosting".
#
# Usage: scripts/build_site.sh [models-base-url]
#   default base: https://huggingface.co/wesleymatosdev/Unlimited-SVG-ONNX/resolve/main
# Also copies the ORT-Web runtime into web/ort/ (gitignored) so `python3 web/serve.py` uses the same import path.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS_BASE="${1:-https://huggingface.co/${HF_REPO:-wesleymatosdev/Unlimited-SVG-ONNX}/resolve/main}"
ORT="$ROOT/web/node_modules/onnxruntime-web/dist"

mkdir -p "$ROOT/web/ort"
cp "$ORT/ort.webgpu.min.mjs" "$ORT/ort-wasm-simd-threaded.jsep.mjs" "$ORT/ort-wasm-simd-threaded.jsep.wasm" "$ROOT/web/ort/"

DIST="$ROOT/dist"
rm -rf "$DIST"; mkdir -p "$DIST/ort"
cp "$ROOT/web/index.html" "$ROOT/web/app.mjs" "$ROOT/web/svgtools.mjs" "$ROOT/web/preprocess.mjs" "$ROOT/web/detokenize.mjs" "$ROOT/web/vocab.json" "$DIST/"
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

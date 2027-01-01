#!/usr/bin/env bash
# One-time setup (Ubuntu/Debian or WSL): system packages, Python and Node packages, free voice model.
set -euo pipefail; cd "$(dirname "$0")/.."
S=""; [ "$(id -u)" -ne 0 ] && S=sudo
$S apt-get update -qq; $S apt-get install -y -qq ffmpeg libegl1 libegl-mesa0 libgl1-mesa-dri fonts-inter fonts-noto-color-emoji
python3 -m pip install -r requirements.txt
[ -n "${NO_VOICE:-}" ] && { echo "Ready for silent films."; exit 0; }
mkdir -p models; B=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
for f in kokoro-v1.0.onnx voices-v1.0.bin; do [ -s models/$f ] || curl -fL -o models/$f $B/$f; done
[ -n "${NO_DASHBOARD:-}" ] || (cd frontend && npm install && npm run build)
echo "Ready. Dashboard: bash scripts/start.sh"

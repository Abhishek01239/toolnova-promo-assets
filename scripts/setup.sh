#!/usr/bin/env bash
# One-time setup: system packages, Python deps, and the free Kokoro voice model.
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v apt-get >/dev/null; then
  sudo_cmd=""; [ "$(id -u)" -ne 0 ] && sudo_cmd="sudo"
  $sudo_cmd apt-get update -qq
  $sudo_cmd apt-get install -y -qq ffmpeg libegl1 libegl-mesa0 fonts-inter fonts-noto-color-emoji
fi
python3 -m pip install -q -r requirements.txt
bash scripts/get_models.sh
# Earshot: pro sound-effect bank rendered from code (MIT, CPU, no models, no network after install)
python3 -m pip install -q "earshot @ git+https://github.com/Leonxlnx/earshot" 2>/dev/null \
  || python3 -m pip install -q --break-system-packages "earshot @ git+https://github.com/Leonxlnx/earshot" \
  || echo "earshot not installed: built-in sound effects will be used"
# Word timings for outside narration (ElevenLabs "Liam"): faster-whisper base.en (model from huggingface.co)
python3 -m pip install -q faster-whisper 2>/dev/null || python3 -m pip install -q --break-system-packages faster-whisper \
  || echo "faster-whisper not installed: outside narration will use estimated word timings"

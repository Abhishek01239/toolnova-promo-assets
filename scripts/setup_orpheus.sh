#!/usr/bin/env bash
# Orpheus "Leo" fallback narrator (mcengine/voice_orpheus.py): llama.cpp runner + model + SNAC decoder.
# ~10 min to build llama-cpp-python on 2 cores, ~2.4 GB model download. Safe to run twice.
set -e
cd "$(dirname "$0")/.."
mkdir -p models
python3 -c "import llama_cpp" 2>/dev/null || CMAKE_ARGS="-DGGML_NATIVE=ON" pip install -q --break-system-packages --no-cache-dir llama-cpp-python
python3 -c "import onnxruntime, soundfile" 2>/dev/null || pip install -q --break-system-packages onnxruntime soundfile
[ -s models/orpheus-3b-0.1-ft-q4_k_m.gguf ] || curl -fsSL -o models/orpheus-3b-0.1-ft-q4_k_m.gguf \
  "https://huggingface.co/isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF/resolve/main/orpheus-3b-0.1-ft-q4_k_m.gguf"
[ -s models/snac_24khz_decoder.onnx ] || curl -fsSL -o models/snac_24khz_decoder.onnx \
  "https://huggingface.co/onnx-community/snac_24khz-ONNX/resolve/main/onnx/decoder_model.onnx"
python3 -c "import llama_cpp, onnxruntime; print('orpheus: ready')"

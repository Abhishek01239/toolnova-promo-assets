#!/usr/bin/env bash
# Narrator "Leo" (Orpheus 3B, Apache-2.0): about 5-10 minutes and a 2.4 GB download. Safe to run twice.
set -euo pipefail; cd "$(dirname "$0")/.."; mkdir -p models; P="${PYTHON:-python3}"
$P -c "import llama_cpp" 2>/dev/null || CMAKE_ARGS="-DGGML_NATIVE=ON" $P -m pip install -q --no-cache-dir llama-cpp-python || CMAKE_ARGS="-DGGML_NATIVE=ON" $P -m pip install -q --break-system-packages --no-cache-dir llama-cpp-python
$P -c "import onnxruntime, soundfile" 2>/dev/null || $P -m pip install -q onnxruntime soundfile || $P -m pip install -q --break-system-packages onnxruntime soundfile
H=https://huggingface.co
[ -s models/orpheus.gguf ] || { curl -fsSL -o models/o.part $H/isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF/resolve/main/orpheus-3b-0.1-ft-q4_k_m.gguf && mv models/o.part models/orpheus.gguf; }
[ -s models/snac.onnx ] || { curl -fsSL -o models/s.part $H/onnx-community/snac_24khz-ONNX/resolve/main/onnx/decoder_model.onnx && mv models/s.part models/snac.onnx; }
$P -c "import llama_cpp, onnxruntime, soundfile; print('leo: ready')"

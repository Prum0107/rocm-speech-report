#!/usr/bin/env bash
# Isolated source build of CTranslate2 (v4.9.3, WITH_HIP=ON, gfx1100) + faster-whisper (v1.2.1)
# for AMD Radeon PRO W7900D (48 GB, RDNA 3, gfx1100).
#
# CRITICAL gfx1100 DIFFERENCES:
# - Targets -DCMAKE_HIP_ARCHITECTURES="gfx1100" (NOT gfx942!)
# - Disables WITH_CUDA, WITH_FLASH_ATTN, WITH_CUDNN, WITH_TENSOR_PARALLEL per CT2 CMakeLists.txt
# - Requires CT2 model.bin conversion (convert_whisper_to_ct2.py --quantization float16)
# Status: source_verified / pending_live_w7900d_hardware.
set -euo pipefail

VENV_DIR="${CT2_HIP_VENV:-/opt/venv-ct2-hip}"
SRC_DIR="${CT2_SRC:-/root/rocm_bench_work/src/CTranslate2}"
CT2_TAG="${CT2_TAG:-v4.9.3}"
PREFIX="${CT2_PREFIX:-/opt/ctranslate2-hip-gfx1100}"
RECEIPT_OUT="${1:-/root/rocm_bench_work/preflight/faster_whisper_gfx1100_env_receipt.json}"
mkdir -p "$(dirname "$RECEIPT_OUT")" "$(dirname "$SRC_DIR")"

if [ ! -d "$SRC_DIR/.git" ]; then
  git clone --recursive https://github.com/OpenNMT/CTranslate2.git "$SRC_DIR"
fi
if ! git -C "$SRC_DIR" rev-parse --verify "${CT2_TAG}^{commit}" >/dev/null 2>&1; then
  git -C "$SRC_DIR" fetch --all --tags
fi
git -C "$SRC_DIR" checkout --detach "$CT2_TAG"
if [ ! -f "$SRC_DIR/third_party/cxxopts/include/cxxopts.hpp" ] && [ ! -d "$SRC_DIR/third_party/googletest/googletest" ]; then
  git -C "$SRC_DIR" submodule update --init --recursive
fi

rm -rf "$SRC_DIR/build"
CXX=/opt/rocm/bin/hipcc cmake -S "$SRC_DIR" -B "$SRC_DIR/build" \
  -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DWITH_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES="gfx1100" \
  -DWITH_CUDA=OFF \
  -DWITH_CUDNN=OFF \
  -DWITH_FLASH_ATTN=OFF \
  -DWITH_TENSOR_PARALLEL=OFF \
  -DWITH_MKL=OFF \
  -DOPENMP_RUNTIME=COMP \
  -DCMAKE_BUILD_TYPE=Release

cmake --build "$SRC_DIR/build" -j "$(nproc 2>/dev/null || echo 8)"
cmake --install "$SRC_DIR/build"

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi
PIP="$VENV_DIR/bin/pip"
PY="$VENV_DIR/bin/python3"

"$PIP" install --no-cache-dir --upgrade pip setuptools wheel pybind11
CTRANSLATE2_ROOT="$PREFIX" "$PIP" install --no-cache-dir --no-build-isolation "$SRC_DIR/python"
"$PIP" install --no-cache-dir "faster-whisper==1.2.1" "transformers>=4.40,<5" huggingface_hub soundfile "av>=11,<16"

COMMIT="$(git -C "$SRC_DIR" rev-parse HEAD)"
LD_LIBRARY_PATH="${PREFIX}/lib:${PREFIX}/lib64:/opt/rocm/lib/llvm/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}" \
"$PY" - "$RECEIPT_OUT" "$COMMIT" "$PREFIX" <<'PY'
import importlib.metadata as md
import json
import sys
from pathlib import Path

import av
import ctranslate2
import faster_whisper
import huggingface_hub
import tokenizers

ct2_gpu_count = int(ctranslate2.get_cuda_device_count())
assert ct2_gpu_count >= 1, (
    f"CTranslate2 HIP built for gfx1100 but get_cuda_device_count()={ct2_gpu_count} (< 1)!"
)

out = {
    "schema": "rocm-omni-bench.env_receipt.v2",
    "target_arch": "gfx1100",
    "engine_id": "faster-whisper-ct2-hip",
    "execution_backend": "rocm_hip_ctranslate2_rdna3",
    "source_commit": sys.argv[2],
    "install_prefix": sys.argv[3],
    "ld_library_path": f"{sys.argv[3]}/lib:{sys.argv[3]}/lib64",
    "venv": sys.prefix,
    "faster_whisper_version": md.version("faster-whisper"),
    "ctranslate2_version": getattr(ctranslate2, "__version__", "unknown"),
    "ct2_cuda_device_count_hip": ct2_gpu_count,
    "deps_verified": {
        "av": getattr(av, "__version__", "ok"),
        "tokenizers": getattr(tokenizers, "__version__", "ok"),
        "huggingface_hub": getattr(huggingface_hub, "__version__", "ok"),
        "faster_whisper": getattr(faster_whisper, "__version__", "ok"),
    },
    "requires_ct2_converted_model": True,
    "verified_build": True,
}
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
PY

#!/usr/bin/env bash
# Source build of ggml-org/whisper.cpp (v1.9.6, c331e9ca30b5) for AMD RDNA 3 (gfx1100, W7900D).
#
# CRITICAL gfx1100 DIFFERENCE vs gfx942:
# - Enables -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DAMDGPU_TARGETS="gfx1100"
# - Explicitly DISABLES -DGGML_HIP_MMQ_MFMA=OFF (MFMA is CDNA-only gfx908/90a/942; RDNA 3 is wave32!)
# Status: source_verified / pending_live_w7900d_hardware.
set -euo pipefail

SRC_DIR="${WHISPER_CPP_SRC:-/root/rocm_bench_work/src/whisper.cpp}"
TAG="${WHISPER_CPP_TAG:-v1.9.6}"
RECEIPT_OUT="${1:-/root/rocm_bench_work/preflight/whisper_cpp_gfx1100_env_receipt.json}"
mkdir -p "$(dirname "$RECEIPT_OUT")" "$(dirname "$SRC_DIR")"

if [ ! -d "$SRC_DIR/.git" ]; then
  git clone https://github.com/ggml-org/whisper.cpp.git "$SRC_DIR"
fi
if ! git -C "$SRC_DIR" rev-parse --verify "${TAG}^{commit}" >/dev/null 2>&1; then
  git -C "$SRC_DIR" fetch --all --tags
fi
git -C "$SRC_DIR" checkout --detach "$TAG"

cmake -S "$SRC_DIR" -B "$SRC_DIR/build" \
  -DGGML_HIP=ON \
  -DGGML_HIP_GRAPHS=ON \
  -DGGML_HIP_MMQ_MFMA=OFF \
  -DAMDGPU_TARGETS="gfx1100" \
  -DWHISPER_BUILD_SERVER=ON \
  -DWHISPER_BUILD_EXAMPLES=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build "$SRC_DIR/build" -j "$(nproc 2>/dev/null || echo 8)"

COMMIT="$(git -C "$SRC_DIR" rev-parse HEAD)"
SERVER_BIN="$SRC_DIR/build/bin/whisper-server"
test -x "$SERVER_BIN"

python3 - "$RECEIPT_OUT" "$COMMIT" "$SERVER_BIN" <<'PY'
import json, sys
from pathlib import Path

out = {
    "schema": "rocm-omni-bench.env_receipt.v2",
    "target_arch": "gfx1100",
    "engine_id": "whisper.cpp",
    "execution_backend": "rocm_hip_ggml_rdna3",
    "source_commit": sys.argv[2],
    "server_bin": sys.argv[3],
    "cmake_flags": [
        "-DGGML_HIP=ON",
        "-DGGML_HIP_GRAPHS=ON",
        "-DGGML_HIP_MMQ_MFMA=OFF",
        "-DAMDGPU_TARGETS=gfx1100",
    ],
    "requires_ggml_bin_weights": True,
    "verified_build": True,
}
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
PY

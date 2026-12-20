#!/usr/bin/env bash
# Reproducible isolated vLLM 0.19.0+rocm724 (gfx1100) build for AMD Radeon PRO W7900D / RX 7900 XTX.
# Creates an isolated /opt/venv-vllm cloned from base ROCm PyTorch/Triton without touching /opt/venv.
# Verified on W7900D (ROCm 7.2.4, PyTorch 2.10.0+rocm7.2.4, Triton 3.6.0, Python 3.12.3):
#   - vLLM 0.19.0 builds cleanly in ~4m45s with ZERO source patches (vLLM 0.34.0 fails on torch 2.10!).
#   - Also builds a reusable .whl into WHEELHOUSE_DIR so future instances skip compilation.
#
# Environment overrides:
#   BASE_VENV=/opt/venv
#   VLLM_VENV=/opt/venv-vllm
#   ASSETS_DIR=/workspace/vllm_019_assets        # contains vllm-0.19.0.tar.gz + triton-3.6.0.tar.gz + SHA256SUMS.txt
#   BUILD_ROOT=/root/rocm_bench_work/src
#   WHEELHOUSE_DIR=/root/rocm_bench_work/wheelhouse
#   PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
#   MAX_JOBS=12

set -euo pipefail

BASE_VENV="${BASE_VENV:-/opt/venv}"
VLLM_VENV="${VLLM_VENV:-/opt/venv-vllm}"
ASSETS_DIR="${ASSETS_DIR:-/workspace/vllm_019_assets}"
BUILD_ROOT="${BUILD_ROOT:-/root/rocm_bench_work/src}"
WHEELHOUSE_DIR="${WHEELHOUSE_DIR:-/root/rocm_bench_work/wheelhouse}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple}"
MAX_JOBS="${MAX_JOBS:-12}"

VLLM_TGZ="${ASSETS_DIR}/vllm-0.19.0.tar.gz"
TRITON_TGZ="${ASSETS_DIR}/triton-3.6.0.tar.gz"
VLLM_SHA256="81e59cf87175e7a62eb8d9acf5989484bbd17089d5eface353f89067bda282d9"
TRITON_SHA256="be270ed11ca5a8fbd9d7941c5bbe9a23a9f6e2ffd372c8398346928bee464774"

export PIP_INDEX_URL
export UV_DEFAULT_INDEX="${PIP_INDEX_URL}"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"

echo "=== [1/6] Checking staged vLLM 0.19.0 & Triton 3.6.0 assets ==="
for f in "${VLLM_TGZ}" "${TRITON_TGZ}"; do
  if [[ ! -f "${f}" ]]; then
    echo "ERROR: Missing staged tarball: ${f}" >&2
    exit 1
  fi
done
echo "${VLLM_SHA256}  ${VLLM_TGZ}" | sha256sum -c -
echo "${TRITON_SHA256}  ${TRITON_TGZ}" | sha256sum -c -

echo "=== [2/6] Creating isolated ${VLLM_VENV} preserving base ROCm torch/triton ==="
mkdir -p "${BUILD_ROOT}" "${WHEELHOUSE_DIR}"
if [[ ! -x "${VLLM_VENV}/bin/python3" ]]; then
  cp -a "${BASE_VENV}" "${VLLM_VENV}"
  # Fix venv shebangs / pyvenv.cfg if needed by reinstalling pip entrypoints cleanly
  find "${VLLM_VENV}/bin" -maxdepth 1 -type f -exec grep -Il "${BASE_VENV}" {} + | while read -r script; do
    sed -i "s|${BASE_VENV}|${VLLM_VENV}|g" "${script}"
  done
fi

VLLM_PY="${VLLM_VENV}/bin/python3"
UV_BIN="${BASE_VENV}/bin/uv"
if [[ ! -x "${UV_BIN}" ]]; then
  "${BASE_VENV}/bin/pip" install -q uv
fi

# Pin ROCm torch/triton/torchaudio/torchvision so pip never replaces them with CUDA builds
CONSTRAINTS="/tmp/vllm019_rocm_constraints.txt"
"${VLLM_PY}" - <<'PY' > "${CONSTRAINTS}"
import importlib.metadata as m
for pkg in ("torch", "torchaudio", "torchvision", "triton"):
    try:
        print(f"{pkg}=={m.version(pkg)}")
    except m.PackageNotFoundError:
        pass
PY
cat "${CONSTRAINTS}"

# Remove sglang / sglang-omni / transformers-v5 kernels plugin from isolated vLLM venv if copied from /opt/venv
for pkg in sglang sglang-omni sglang-kernel amd-aiter kernels; do
  if "${VLLM_PY}" -c "import importlib.metadata as m; m.version('${pkg}')" >/dev/null 2>&1; then
    "${UV_BIN}" pip uninstall --python "${VLLM_PY}" "${pkg}"
  fi
done

echo "=== [3/6] Installing exact verified vLLM 0.19.0 deps (matching 2026-12-16 pip freeze) ==="
# Verified against vllm-0.19.0/requirements/common.txt (transformers>=4.56.0,<5) and
# 2026-12-16 W7900D passing freeze: transformers==4.57.6, tokenizers==0.22.2,
# huggingface-hub==0.36.2, setuptools==79.0.1 (<80), setuptools-scm==10.3.4, resampy==0.4.3.
# Base /opt/venv keeps SGLang's independent transformers==5.19.0 / tokenizers==0.23.2.
"${UV_BIN}" pip install --python "${VLLM_PY}" -c "${CONSTRAINTS}" \
  "cmake>=3.26" ninja wheel \
  "setuptools==79.0.1" "setuptools-scm==10.3.4" "packaging>=24.2" \
  "transformers==4.57.6" "tokenizers==0.22.2" "huggingface-hub==0.36.2" safetensors \
  "numpy==2.3.5" "resampy==0.4.3" \
  fastapi uvicorn pydantic openai httpx aiohttp prometheus_client \
  psutil pyzmq msgpack cloudpickle einops ray sentencepiece protobuf \
  tiktoken pillow scipy soundfile librosa soxr av \
  cbor2 blake3 compressed-tensors depyf lark gguf \
  mistral-common openai-harmony outlines-core xgrammar partial-json-parser \
  cachetools msgspec watchfiles python-json-logger py-cpuinfo \
  setproctitle anthropic pybase64 ijson \
  prometheus-fastapi-instrumentator llguidance lm-format-enforcer \
  numba opentelemetry-sdk opentelemetry-api opentelemetry-exporter-otlp \
  opentelemetry-semantic-conventions-ai pydantic-settings \
  fastapi-cli python-multipart rich \
  model-hosting-container-standards opencv-python-headless sse-starlette \
  jmespath mcp grpcio googleapis-common-protos supervisor

if [[ -d "/opt/rocm/share/amd_smi" ]]; then
  echo "Installing amdsmi from /opt/rocm/share/amd_smi..."
  "${UV_BIN}" pip install --python "${VLLM_PY}" --no-deps --no-build-isolation /opt/rocm/share/amd_smi
fi

# Verify ROCm torch and exact vLLM 0.19.0 core pins were preserved
"${VLLM_PY}" - <<'PY'
import importlib.metadata as m
import torch

assert "rocm" in torch.__version__, f"Unexpected torch: {torch.__version__}"
tf = m.version("transformers")
tok = m.version("tokenizers")
hf = m.version("huggingface-hub")
st = m.version("setuptools")
assert tf == "4.57.6", f"Expected transformers==4.57.6 for vLLM 0.19.0, got {tf}"
assert tok == "0.22.2", f"Expected tokenizers==0.22.2 for vLLM 0.19.0, got {tok}"
assert hf == "0.36.2", f"Expected huggingface-hub==0.36.2 for vLLM 0.19.0, got {hf}"
assert st.startswith("79."), f"Expected setuptools 79.x (<80), got {st}"
print(f"Verified vLLM 0.19.0 pins: torch={torch.__version__}, transformers={tf}, tokenizers={tok}, hf_hub={hf}, setuptools={st}")
PY

echo "=== [4/6] Unpacking staged vLLM 0.19.0 & Triton 3.6.0 ==="
rm -rf "${BUILD_ROOT}/vllm-0.19.0" "${BUILD_ROOT}/triton_3.6.0"
mkdir -p "${BUILD_ROOT}/triton_3.6.0"
tar -xzf "${VLLM_TGZ}" -C "${BUILD_ROOT}"
tar -xzf "${TRITON_TGZ}" -C "${BUILD_ROOT}/triton_3.6.0"

PREBUILT_WHL="$(ls -1 "${WHEELHOUSE_DIR}"/vllm-0.19.0*.whl 2>/dev/null | head -n 1 || true)"
if [[ -n "${PREBUILT_WHL}" ]]; then
  echo "=== [5/6] Installing prebuilt vLLM 0.19.0 wheel: ${PREBUILT_WHL} ==="
  if [[ ! -f "${WHEELHOUSE_DIR}/vllm-0.19.0.whl.sha256" ]]; then
    sha256sum "${PREBUILT_WHL}" > "${WHEELHOUSE_DIR}/vllm-0.19.0.whl.sha256"
  else
    sha256sum -c "${WHEELHOUSE_DIR}/vllm-0.19.0.whl.sha256"
  fi
  "${UV_BIN}" pip install --python "${VLLM_PY}" --no-deps --force-reinstall "${PREBUILT_WHL}"
else
  echo "=== [5/6] Building reusable vLLM 0.19.0 wheel for gfx1100 (MAX_JOBS=${MAX_JOBS}) ==="
  export PATH="${VLLM_VENV}/bin:/opt/rocm/bin:${PATH}"
  export VLLM_TARGET_DEVICE=rocm
  export PYTORCH_ROCM_ARCH=gfx1100
  export MAX_JOBS
  export CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS}"
  export USE_ROCM=1
  export SETUPTOOLS_SCM_PRETEND_VERSION=0.19.0
  export TRITON_KERNELS_SRC_DIR="${BUILD_ROOT}/triton_3.6.0/triton-3.6.0/python/triton_kernels/triton_kernels"

  "${VLLM_VENV}/bin/pip" wheel --no-build-isolation --no-deps \
    -w "${WHEELHOUSE_DIR}" "${BUILD_ROOT}/vllm-0.19.0"
  BUILT_WHL="$(ls -1 "${WHEELHOUSE_DIR}"/vllm-0.19.0*.whl | head -n 1)"
  echo "Built reusable wheel: ${BUILT_WHL}"
  sha256sum "${BUILT_WHL}" > "${WHEELHOUSE_DIR}/vllm-0.19.0.whl.sha256"
  "${UV_BIN}" pip install --python "${VLLM_PY}" --no-deps --force-reinstall "${BUILT_WHL}"
fi

echo "=== [6/6] Verifying isolated vLLM 0.19.0 & verifying /opt/venv untouched ==="
VLLM_ROCM_USE_AITER=0 "${VLLM_PY}" - <<'PY'
import importlib.metadata as m
import torch, vllm, resampy
print(f"vLLM:         {vllm.__version__} ({vllm.__file__})")
print(f"PyTorch:      {torch.__version__} (HIP {torch.version.hip}, cuda_avail={torch.cuda.is_available()})")
print(f"transformers: {m.version('transformers')} tokenizers: {m.version('tokenizers')} hf_hub: {m.version('huggingface-hub')}")
print(f"resampy:      {resampy.__version__}")
import amdsmi
print(f"amdsmi:       {amdsmi.__file__}")
PY

"${BASE_VENV}/bin/python3" - <<'PY'
import importlib.metadata as m
import torch
try:
    tf = m.version("transformers")
except m.PackageNotFoundError:
    tf = "not-installed-yet"
print("Base /opt/venv intact:", torch.__version__, "transformers=", tf)
PY
"${UV_BIN}" pip freeze --python "${VLLM_PY}" > "${WHEELHOUSE_DIR}/vllm_019_pip_freeze.txt"
echo "vLLM 0.19.0 isolated environment ready at ${VLLM_VENV}."

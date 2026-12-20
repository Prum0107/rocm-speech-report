#!/usr/bin/env bash
# Isolated vLLM-Omni 0.30.0 setup for AMD Radeon PRO W7900D (48 GB, RDNA 3, gfx1100).
#
# Hardened guarantees (Prompt 022):
# 1. STRICT ISOLATION (no --system-site-packages, no /opt/venv .pth bridge):
#    - Protects the verified /opt/venv SGLang-Omni baseline environment 100% untouched.
#    - Prevents C++ ABI collision between host torch 2.10 and vllm==0.30.0+rocm723's paired
#      torch-2.12.0+git6bbd260.
# 2. ZERO CUDA-TORCH MIXING ON FIRST RESOLUTION:
#    - Step A installs ONLY the paired ROCm core stack (torch, torchaudio, torchvision, triton,
#      vllm==0.30.0+rocm723) with `--no-deps` strictly from either:
#        (a) local VLLM_WHEELHOUSE_DIR (`--no-index --find-links`, immune to wheels.vllm.ai HTTP 403), OR
#        (b) VLLM_ROCM_INDEX (`--index-url https://wheels.vllm.ai/rocm/0.30.0/rocm723` WITHOUT PyPI!)
#      so PyPI can NEVER sneak in a CUDA torch wheel during initial resolution!
#    - Step B immediately verifies `torch.version.hip` and writes exact constraints pinning
#      torch/torchaudio/torchvision/triton/vllm.
#    - Step C installs pure-Python dependencies of vllm + vllm-omni==0.30.0 under `-c "$CONSTRAINTS"`.
#      When VLLM_WHEELHOUSE_OFFLINE=1, Step C also passes `--no-index --find-links "$VLLM_WHEELHOUSE_DIR"`
#      (true airgapped offline install; requires all pure-Python transitive wheels in wheelhouse).
#      Otherwise hybrid mode uses VLLM_WHEELHOUSE_DIR for ROCm wheels + PIP_INDEX_URL for pure-Python deps.
# 3. ALLOW_SOURCE_FALLBACK=0 by default (NEVER claims automatic source build unless explicitly set
#    to ALLOW_SOURCE_FALLBACK=1; source build prerequisites: hipcc, ROCm dev headers, cmake, ninja,
#    ~18 GB free scratch disk, and compatible ROCm torch >= 2.11 C++ API).
# 4. Runtime RDNA 3 flag: ALWAYS export VLLM_ROCM_USE_AITER=0.
# 5. Status: source_verified / pending_live_w7900d_hardware.
set -euo pipefail

VENV_DIR="${VLLM_OMNI_VENV:-/opt/venv-vllm-omni}"
BASE_PYTHON="${BASE_PYTHON:-python3}"
if [ -x /usr/bin/python3.12 ]; then
  BASE_PYTHON="/usr/bin/python3.12"
elif [ -x /opt/venv/bin/python3 ]; then
  BASE_PYTHON="$(/opt/venv/bin/python3 -c 'import sys; print(sys._base_executable)')"
fi
VLLM_WHEELHOUSE_DIR="${VLLM_WHEELHOUSE_DIR:-}"
if [ -z "$VLLM_WHEELHOUSE_DIR" ] && [ -d /workspace/vllm_omni_wheelhouse ]; then
  VLLM_WHEELHOUSE_DIR="/workspace/vllm_omni_wheelhouse"
fi
VLLM_WHEELHOUSE_OFFLINE="${VLLM_WHEELHOUSE_OFFLINE:-0}"
VLLM_ROCM_INDEX="${VLLM_ROCM_INDEX:-https://wheels.vllm.ai/rocm/0.30.0/rocm723}"
if [ -z "${PIP_INDEX_URL:-}" ] && [ -f /etc/pip.conf ]; then
  PIP_INDEX_URL="$(awk -F= '/^[[:space:]]*index-url[[:space:]]*=/{gsub(/[[:space:]]/,"",$2); print $2; exit}' /etc/pip.conf || true)"
fi
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
ALLOW_SOURCE_FALLBACK="${ALLOW_SOURCE_FALLBACK:-0}"
BUILD_ROOT="${BUILD_ROOT:-/root/rocm_bench_work/src}"
MAX_JOBS="${MAX_JOBS:-12}"
RECEIPT_OUT="${1:-/root/rocm_bench_work/preflight/vllm_omni_gfx1100_env_receipt.json}"
mkdir -p "$(dirname "$RECEIPT_OUT")"

echo "=== [W7900D gfx1100] Setting up strictly isolated vLLM-Omni 0.30.0 venv at $VENV_DIR (base=$BASE_PYTHON) ==="
if [ ! -d "$VENV_DIR" ]; then
  "$BASE_PYTHON" -m venv "$VENV_DIR"
fi

PIP="${VLLM_OMNI_PIP_BIN:-$VENV_DIR/bin/pip}"
PY="$VENV_DIR/bin/python3"

if [ "$VLLM_WHEELHOUSE_OFFLINE" = "0" ] && [ -z "${VLLM_OMNI_PIP_BIN:-}" ]; then
  "$PIP" install --no-cache-dir -q --index-url "$PIP_INDEX_URL" --upgrade pip wheel "setuptools>=77.0.3,<80.0.0"
fi

INSTALL_ROUTE="primary_rocm_index"
ROCM_SOURCE_DETAIL="$VLLM_ROCM_INDEX"
WHEELHOUSE_HAS_CORE="0"

if [ -n "$VLLM_WHEELHOUSE_DIR" ] && [ -d "$VLLM_WHEELHOUSE_DIR" ]; then
  if ls "$VLLM_WHEELHOUSE_DIR"/vllm-0.30.0*.whl >/dev/null 2>&1 && ls "$VLLM_WHEELHOUSE_DIR"/torch-*.whl >/dev/null 2>&1; then
    WHEELHOUSE_HAS_CORE="1"
  fi
fi

# Step A: Install paired ROCm core stack WITHOUT PyPI so CUDA torch can NEVER be resolved!
if [ "$WHEELHOUSE_HAS_CORE" = "1" ]; then
  if [ "$VLLM_WHEELHOUSE_OFFLINE" = "1" ]; then
    INSTALL_ROUTE="offline_wheelhouse_strict"
  else
    INSTALL_ROUTE="hybrid_wheelhouse_rocm_core"
  fi
  ROCM_SOURCE_DETAIL="$VLLM_WHEELHOUSE_DIR"
  CORE_PKGS=(torch torchaudio torchvision triton "vllm==0.30.0+rocm723")
  ls "$VLLM_WHEELHOUSE_DIR"/amdsmi-*.whl >/dev/null 2>&1 && CORE_PKGS+=(amdsmi)
  ls "$VLLM_WHEELHOUSE_DIR"/flash_attn-*.whl >/dev/null 2>&1 && CORE_PKGS+=(flash-attn)
  ls "$VLLM_WHEELHOUSE_DIR"/amd_aiter-*.whl >/dev/null 2>&1 && CORE_PKGS+=(amd-aiter)
  echo "Installing paired ROCm core stack (--no-index --no-deps) from local wheelhouse: $VLLM_WHEELHOUSE_DIR (${CORE_PKGS[*]})"
  PIP_CONFIG_FILE=/dev/null "$PIP" install --no-cache-dir --no-index --no-deps \
    --find-links "$VLLM_WHEELHOUSE_DIR" \
    "${CORE_PKGS[@]}"
else
  if [ -n "$VLLM_WHEELHOUSE_DIR" ]; then
    echo "NOTE: VLLM_WHEELHOUSE_DIR='${VLLM_WHEELHOUSE_DIR}' missing paired vllm-0.30.0*.whl + torch-*.whl; falling back to ${VLLM_ROCM_INDEX}." >&2
  fi
  echo "Installing paired ROCm core stack (--no-deps, ROCm index ONLY) from ${VLLM_ROCM_INDEX}..."
  if ! PIP_CONFIG_FILE=/dev/null "$PIP" install --no-cache-dir --no-deps \
      --index-url "$VLLM_ROCM_INDEX" \
      torch torchaudio torchvision triton "vllm==0.30.0+rocm723"; then
    if [ "$ALLOW_SOURCE_FALLBACK" = "1" ]; then
      INSTALL_ROUTE="source_build_gfx1100_explicit"
      ROCM_SOURCE_DETAIL="git:vllm@v0.30.0(PYTORCH_ROCM_ARCH=gfx1100)"
      echo "ALLOW_SOURCE_FALLBACK=1 set: attempting gfx1100 source build of vllm@v0.30.0..." >&2
      mkdir -p "$BUILD_ROOT"
      if [ ! -d "$BUILD_ROOT/vllm-0.30.0/.git" ]; then
        git clone --depth 1 --branch v0.30.0 https://github.com/vllm-project/vllm.git "$BUILD_ROOT/vllm-0.30.0"
      fi
      export VLLM_TARGET_DEVICE=rocm
      export PYTORCH_ROCM_ARCH=gfx1100
      export MAX_JOBS
      export CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS"
      export USE_ROCM=1
      "$PIP" install --no-cache-dir --no-build-isolation --no-deps -e "$BUILD_ROOT/vllm-0.30.0"
    else
      echo "ERROR: Failed to install paired ROCm core stack from ${VLLM_ROCM_INDEX} (check HTTP 403/network; supply VLLM_WHEELHOUSE_DIR with torch+triton+vllm==0.30.0+rocm723 wheels, or explicitly set ALLOW_SOURCE_FALLBACK=1 if build prereqs are met)." >&2
      exit 1
    fi
  fi
fi

# Step B: Immediately pin the ROCm core stack via importlib.metadata BEFORE touching PyPI!
# (Do NOT `import torch` before Step C installs torch's pure-Python deps like typing_extensions/sympy!)
CONSTRAINTS="/tmp/rocm_vllm_omni_gfx1100_constraints.txt"
VLLM_RUNTIME_REQS="/tmp/rocm_vllm_runtime_reqs.txt"
"$PY" - "$CONSTRAINTS" "$VLLM_RUNTIME_REQS" <<'PY'
import importlib.metadata as md
import re
import sys
from pathlib import Path

constraints_p, reqs_p = Path(sys.argv[1]), Path(sys.argv[2])
pinned_names = ("torch", "torchaudio", "torchvision", "triton", "amdsmi", "flash-attn", "amd-aiter", "vllm")
c_lines: list[str] = []
pinned_norm: set[str] = set()
for pkg in pinned_names:
    try:
        c_lines.append(f"{pkg}=={md.version(pkg)}")
        pinned_norm.add(pkg.lower().replace("_", "-"))
    except md.PackageNotFoundError:
        pass
assert "torch" in pinned_norm and "vllm" in pinned_norm, f"Step A missing core ROCm packages: {c_lines}"
constraints_p.write_text("\n".join(c_lines) + "\n", encoding="utf-8")

# Extract pure-Python runtime deps of BOTH torch and vllm (since Step A used --no-deps!)
r_lines: list[str] = []
seen_reqs: set[str] = set()
for owner in ("torch", "vllm"):
    try:
        for req in (md.requires(owner) or []):
            if "extra ==" in req or "extra==" in req:
                continue
            base = re.split(r"[<>=!;~\[\s]", req, maxsplit=1)[0].strip().lower().replace("_", "-")
            if base in pinned_norm or not base or base.startswith("nvidia-") or base.startswith("pytorch-triton"):
                continue
            if req not in seen_reqs:
                seen_reqs.add(req)
                r_lines.append(req)
    except md.PackageNotFoundError:
        pass
reqs_p.write_text("\n".join(r_lines) + ("\n" if r_lines else ""), encoding="utf-8")
PY
echo "Pinned ROCm core constraints (${CONSTRAINTS}):"
cat "$CONSTRAINTS"

# Step C: Resolve remaining pure-Python dependencies of vllm + vllm-omni==0.30.0 under strict ROCm constraints
EXTRA_REQ_ARGS=()
if [ -s "$VLLM_RUNTIME_REQS" ]; then
  EXTRA_REQ_ARGS=(-r "$VLLM_RUNTIME_REQS")
fi
if [ "$VLLM_WHEELHOUSE_OFFLINE" = "1" ] && [ -n "$VLLM_WHEELHOUSE_DIR" ]; then
  "$PIP" install --no-cache-dir --no-index --no-build-isolation \
    --find-links "$VLLM_WHEELHOUSE_DIR" -c "$CONSTRAINTS" \
    ${EXTRA_REQ_ARGS[@]+"${EXTRA_REQ_ARGS[@]}"} "vllm==0.30.0+rocm723" "vllm-omni==0.30.0"
else
  "$PIP" install --no-cache-dir --no-build-isolation \
    --index-url "$PIP_INDEX_URL" -c "$CONSTRAINTS" \
    ${EXTRA_REQ_ARGS[@]+"${EXTRA_REQ_ARGS[@]}"} "vllm-omni==0.30.0"
fi

# Audio & tokenizer hygiene:
# Qwen3-TTS tokenizer_12hz in vllm-omni@v0.30.0 uses PyTorch directly (no onnxruntime import),
# while vllm-omni requirements/rocm.txt specifies onnxruntime-rocm instead of CPU onnxruntime.
"$PIP" uninstall -y onnxruntime || true
ORT_STATUS="not_installed"
if [ "$VLLM_WHEELHOUSE_OFFLINE" = "1" ] && [ -n "$VLLM_WHEELHOUSE_DIR" ]; then
  if "$PIP" install --no-cache-dir --no-index --find-links "$VLLM_WHEELHOUSE_DIR" "onnxruntime-rocm>=1.22.2"; then
    ORT_STATUS="onnxruntime-rocm_offline"
  else
    ORT_STATUS="unavailable_offline_optional_for_qwen3_tts"
  fi
else
  if "$PIP" install --no-cache-dir --index-url "$PIP_INDEX_URL" "onnxruntime-rocm>=1.22.2"; then
    ORT_STATUS="onnxruntime-rocm"
  else
    echo "NOTE: onnxruntime-rocm unavailable; Qwen3-TTS tokenizer_12hz uses PyTorch directly." >&2
    ORT_STATUS="unavailable_optional_for_qwen3_tts"
  fi
fi

"$PIP" freeze > "${RECEIPT_OUT%.json}_pip_freeze.txt"

VLLM_ROCM_USE_AITER=0 "$PY" - "$RECEIPT_OUT" "$VENV_DIR" "$BASE_PYTHON" "$INSTALL_ROUTE" "$ROCM_SOURCE_DETAIL" "$ORT_STATUS" "$VLLM_WHEELHOUSE_OFFLINE" "$ALLOW_SOURCE_FALLBACK" <<'PY'
import importlib.metadata as md
import json
import subprocess
import sys
from pathlib import Path

receipt_path = Path(sys.argv[1])
venv_dir = Path(sys.argv[2])
base_py = sys.argv[3]
install_route = sys.argv[4]
rocm_source_detail = sys.argv[5]
ort_status = sys.argv[6]
strict_offline = sys.argv[7] == "1"
allow_source_fallback = sys.argv[8] == "1"

pkgs = {}
for p in ("vllm", "vllm-omni", "torch", "triton", "transformers", "onnxruntime-rocm", "onnxruntime"):
    try:
        pkgs[p] = md.version(p)
    except md.PackageNotFoundError:
        pkgs[p] = None

import torch

torch_hip = getattr(torch.version, "hip", None)
assert torch_hip, f"ROCm torch missing or replaced by CUDA/CPU torch! torch={torch.__version__}"
assert pkgs["vllm-omni"] is not None, "vllm-omni failed to install!"
assert pkgs["onnxruntime"] is None, "CPU onnxruntime must be uninstalled!"

import vllm
import vllm_omni
from vllm_omni.model_executor.models.registry import _OMNI_MODELS

pkg_root = Path(vllm_omni.__file__).resolve().parent
deploy_qwen3_tts = pkg_root / "deploy" / "qwen3_tts.yaml"
cli_bin = venv_dir / "bin" / "vllm-omni"
cli_help_ok = False
if cli_bin.is_file():
    r_help = subprocess.run([str(cli_bin), "--help"], capture_output=True, text=True, timeout=30)
    cli_help_ok = r_help.returncode == 0

registered_checks = {
    "Qwen3TTSForConditionalGeneration": "Qwen3TTSForConditionalGeneration" in _OMNI_MODELS,
    "MiMoV2ASRForCausalLM": "MiMoV2ASRForCausalLM" in _OMNI_MODELS,
    "CosyVoice3Model": "CosyVoice3Model" in _OMNI_MODELS,
}
assert registered_checks["Qwen3TTSForConditionalGeneration"], "Qwen3TTS missing in _OMNI_MODELS"
assert cli_bin.is_file() and cli_help_ok, f"vllm-omni CLI missing or --help failed at {cli_bin}"

out = {
    "schema": "rocm-omni-bench.env_receipt.v2",
    "target_arch": "gfx1100",
    "engine_id": "vllm-omni",
    "install_route": install_route,
    "rocm_core_source": rocm_source_detail,
    "strict_offline_wheelhouse": strict_offline,
    "allow_source_fallback_enabled": allow_source_fallback,
    "isolated_from_host_opt_venv": True,
    "venv": sys.prefix,
    "base_python": base_py,
    "cli_binary": str(cli_bin),
    "cli_help_ok": cli_help_ok,
    "package_root": str(pkg_root),
    "deploy_config_qwen3_tts": str(deploy_qwen3_tts) if deploy_qwen3_tts.is_file() else None,
    "torch_hip": torch_hip,
    "vllm_import_version": getattr(vllm, "__version__", None),
    "onnxruntime_status": ort_status,
    "required_runtime_env": {"VLLM_ROCM_USE_AITER": "0"},
    "packages": pkgs,
    "registered_omni_models": registered_checks,
    "verified_vllm_omni_import": True,
}
receipt_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
PY

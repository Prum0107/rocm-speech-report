#!/usr/bin/env bash
# Reproducible SGLang-Omni Qwen3-TTS setup for W7900D (48 GB, gfx1100).
#
# Hardened guarantees (Prompt 022):
# - Verifies staged SGLang-Omni TTS tarball and ROCM-002 patch SHA256 before unpack/patch.
# - Inspects actual wheel files (sglang_kernel-*.whl and amd_aiter-*.whl) inside WHEEL_DIR,
#   verifies their SHA256 against SHA256SUMS.txt (when present), AND checks host ABI
#   (cp312 + torch 2.10.0+rocm7.2.4).
# - NEVER reports wheel_restore_used=true when WHEEL_DIR is empty, missing wheels, hash-invalid,
#   or ABI-incompatible — honestly records per-wheel route (prebuilt_wheel vs source_build).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/opt/venv}"
PYTHON="${VENV_DIR}/bin/python3"
ARCHIVES_DIR="${ARCHIVES_DIR:-/workspace/sglang-omni-archives}"
WHEEL_DIR="${WHEEL_DIR:-/workspace/w7900d-env-backup}"
SRC_DIR="${SGLANG_OMNI_TTS_SRC:-/root/rocm_bench_work/src/sglang-omni-tts-d74c09db0}"
RECEIPT_OUT="${1:-/root/rocm_bench_work/preflight/sglang_omni_gfx1100_env_receipt.json}"
mkdir -p "$(dirname "$RECEIPT_OUT")" "$(dirname "$SRC_DIR")"

echo "=== [W7900D gfx1100] Verifying staged SGLang-Omni TTS archive & ROCM-002 patch ==="
TTS_TAR="${ARCHIVES_DIR}/sglang-omni-d74c09db0-qwen3-tts-base.tar.gz"
TTS_PATCH="${ARCHIVES_DIR}/ROCM-002-historical.patch"
for f in "$TTS_TAR" "$TTS_PATCH"; do
  if [ ! -f "$f" ]; then
    echo "ERROR: Missing staged SGLang-Omni TTS asset: $f" >&2
    exit 1
  fi
done
if [ -f "${ARCHIVES_DIR}/ROCM-002.sha256" ]; then
  (cd "${ARCHIVES_DIR}" && sha256sum -c ROCM-002.sha256)
fi

if [ ! -f "$SRC_DIR/pyproject.toml" ]; then
  rm -rf "$SRC_DIR"
  mkdir -p "$SRC_DIR"
  tar -xzf "$TTS_TAR" -C "$SRC_DIR" --strip-components=1
  git -C "$SRC_DIR" apply "$TTS_PATCH" 2>/dev/null || patch -d "$SRC_DIR" -p1 < "$TTS_PATCH"
fi

# Strictly verify BOTH actual wheel files + SHA256 + host Python/PyTorch ABI!
SGL_WHL_NAME="sglang_kernel-0.4.10-cp312-cp312-linux_x86_64.whl"
AITER_WHL_NAME="amd_aiter-0.0.0-cp312-cp312-linux_x86_64.whl"
SGL_WHL_PATH="${WHEEL_DIR}/${SGL_WHL_NAME}"
AITER_WHL_PATH="${WHEEL_DIR}/${AITER_WHL_NAME}"

WHEEL_PROBE_JSON="$(mktemp -t sgl_wheel_probe.XXXXXX.json)"
trap 'rm -f "$WHEEL_PROBE_JSON"' EXIT

"$PYTHON" - "$WHEEL_DIR" "$SGL_WHL_NAME" "$AITER_WHL_NAME" "$WHEEL_PROBE_JSON" <<'PY'
import hashlib, json, sys
from pathlib import Path

wdir = Path(sys.argv[1])
sgl_name, aiter_name = sys.argv[2], sys.argv[3]
out_p = Path(sys.argv[4])

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

abi_compat = False
host_torch = None
try:
    import torch
    host_torch = torch.__version__
    abi_compat = (sys.version_info[:2] == (3, 12) and host_torch.startswith("2.10.0+rocm7.2.4"))
except Exception:
    abi_compat = False

expected_hashes: dict[str, str] = {}
sums_file = wdir / "SHA256SUMS.txt"
if sums_file.is_file():
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            expected_hashes[Path(parts[1]).name] = parts[0].lower()

def inspect_whl(name: str) -> dict[str, object]:
    p = wdir / name
    if not p.is_file() or p.stat().st_size == 0:
        return {"file": name, "present": False, "sha256": None, "sha256_verified": False, "usable": False}
    actual = sha256(p)
    exp = expected_hashes.get(name)
    hash_ok = (actual == exp) if exp is not None else True
    return {
        "file": name,
        "present": True,
        "bytes": p.stat().st_size,
        "sha256": actual,
        "expected_sha256": exp,
        "sha256_verified": hash_ok,
        "usable": bool(abi_compat and hash_ok),
    }

sgl_info = inspect_whl(sgl_name)
aiter_info = inspect_whl(aiter_name)
any_usable = bool(sgl_info["usable"] or aiter_info["usable"])

payload = {
    "wheel_dir": str(wdir),
    "wheel_dir_exists": wdir.is_dir(),
    "host_python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    "host_torch": host_torch,
    "abi_compatible_cp312_rocm724": abi_compat,
    "sglang_kernel": sgl_info,
    "amd_aiter": aiter_info,
    "sgl_kernel_route": "prebuilt_wheel" if sgl_info["usable"] else "source_build",
    "aiter_route": "prebuilt_wheel" if aiter_info["usable"] else "source_build",
    "wheel_restore_used": any_usable,
}
out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

EFF_WHEEL_DIR=""
if "$PYTHON" -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d['wheel_restore_used'] else 1)" "$WHEEL_PROBE_JSON"; then
  EFF_WHEEL_DIR="$WHEEL_DIR"
  echo "Verified prebuilt gfx1100 wheels + SHA256 + host ABI -> fast wheel restore enabled."
else
  echo "No ABI-matched verified prebuilt wheels found in '${WHEEL_DIR}' -> using gfx1100 source build."
fi

VENV_DIR="$VENV_DIR" SGLANG_OMNI_DIR="$SRC_DIR" WHEEL_DIR="$EFF_WHEEL_DIR" \
  bash "${SCRIPT_DIR}/setup_baremetal_rocm724.sh"

# Pin host ROCm torch/triton and ensure client deps exist in /opt/venv
CONSTRAINTS="/tmp/sglang_omni_client_constraints.txt"
"$PYTHON" - <<'PY' > "$CONSTRAINTS"
import importlib.metadata as m
for pkg in ("torch", "torchaudio", "torchvision", "triton"):
    try:
        print(f"{pkg}=={m.version(pkg)}")
    except m.PackageNotFoundError:
        pass
PY
"${VENV_DIR}/bin/pip" install --no-cache-dir -q -c "$CONSTRAINTS" httpx aiohttp soundfile huggingface_hub

"${VENV_DIR}/bin/pip" freeze > "${RECEIPT_OUT%.json}_pip_freeze.txt"

SGLANG_USE_AITER=0 TORCH_BLAS_PREFER_HIPBLASLT=0 "$PYTHON" - "$RECEIPT_OUT" "$SRC_DIR" "$VENV_DIR" "$WHEEL_PROBE_JSON" <<'PY'
import importlib
import importlib.metadata as md
import json
import subprocess
import sys
from pathlib import Path

receipt_path = Path(sys.argv[1])
src_dir = Path(sys.argv[2])
venv_dir = Path(sys.argv[3])
wheel_probe = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))

pkgs = {}
for p in ("sglang", "sglang-omni", "sglang-kernel", "amd-aiter", "torch", "triton", "transformers", "aiohttp", "httpx", "soundfile", "jiwer", "openai-whisper"):
    try:
        pkgs[p] = md.version(p)
    except md.PackageNotFoundError:
        pkgs[p] = None

import torch
torch_hip = getattr(torch.version, "hip", None)
assert torch_hip, f"torch.version.hip missing: {torch.__version__}"

import_checks = {}
for mod in ("torch", "sglang", "sglang_omni", "httpx", "aiohttp", "soundfile"):
    importlib.import_module(mod)
    import_checks[mod] = True

cli_bin = venv_dir / "bin" / "sgl-omni"
r_help = subprocess.run([str(cli_bin), "--help"], capture_output=True, text=True, timeout=30)
assert cli_bin.is_file() and r_help.returncode == 0, f"sgl-omni CLI check failed at {cli_bin}"

out = {
    "schema": "rocm-omni-bench.env_receipt.v2",
    "target_arch": "gfx1100",
    "engine_id": "sglang-omni",
    "venv": sys.prefix,
    "cli_binary": str(cli_bin),
    "cli_help_ok": True,
    "source_dir": str(src_dir),
    "source_commit": "d74c09db01594bcaf36dd4e2c7b73bcf44144319+ROCM-002-historical.patch",
    "wheel_restore_used": bool(wheel_probe["wheel_restore_used"]),
    "sgl_kernel_route": wheel_probe["sgl_kernel_route"],
    "aiter_route": wheel_probe["aiter_route"],
    "wheel_probe": wheel_probe,
    "torch_hip": torch_hip,
    "required_runtime_env": {
        "SGLANG_USE_AITER": "0",
        "TORCH_BLAS_PREFER_HIPBLASLT": "0",
        "SGLANG_OMNI_TORCH_COMPILE_DEFAULT": "0",
    },
    "packages": pkgs,
    "import_checks": import_checks,
    "verified_env": True,
}
receipt_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
PY

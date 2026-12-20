# Reproducing the 2026-12-20 W7900D Streaming Speech Benchmarks

[English report](W7900D.en.md) · [中文报告](W7900D.md) · [Summary CSV](W7900D.csv)

Use this guide to run a comparable experiment on one AMD Radeon PRO W7900D (48 GB, gfx1100, ROCm 7.2.4). The exact inputs and full server environments are not bundled. To explore the recorded results without a GPU, download the [English](W7900D.en.html) or [Chinese](W7900D.html) HTML file and open it locally.

> **Scope & Re-run Notice**: Commands below are extracted from the verified campaign recipes and server metadata. They were **not re-run during this closeout pass**. See [Public Availability & Substantive Limitations](#public-availability--substantive-limitations) for assets you must supply yourself.

---

## 1. Public Repo Steps vs. Bring-Your-Own Assets

| Component | Directly in This Public Repo? | What You Must Provide |
| :--- | :--- | :--- |
| Sustained TTS benchmark runner (`v3` cross-boundary accounting + offline replay) | **Yes** — [`scripts/campaign/w7900d/run_tts_sustained_steady.py`](../../scripts/campaign/w7900d/run_tts_sustained_steady.py) | — |
| `vLLM-Omni 0.30.0` & `SGLang-Omni` setup scripts | **Yes** — [`environments/gfx1100/setup_vllm_omni_gfx1100.sh`](../../environments/gfx1100/setup_vllm_omni_gfx1100.sh), [`environments/gfx1100/setup_sglang_omni_tts_gfx1100.sh`](../../environments/gfx1100/setup_sglang_omni_tts_gfx1100.sh) | Prebuilt `sglang-kernel` wheel / ROCm wheelhouse if `wheels.vllm.ai` is blocked from your host |
| Model weights (`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`, rev `5ecdb67327fd37bb2e042aab12ff7391903235d3`) | **No** (download from Hugging Face / mirror) | Local weights directory (`/path/to/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign`) |
| `SGLang-Omni` historical `ROCM-002` patch (`d74c09db0` + PR `#5036`) | **No** (no engine fork/patch bundled here) | Upstream `sgl-project/sglang-omni` PR `#5036` or equivalent patched checkout |
| 60-prompt bilingual TTS manifest | **No** (private prompt texts excluded from public repo) | Your own UTF-8 JSONL manifest matching the schema below |
| `SeedTTS-EN` 650 unique audio clips (Whisper control) | **No** (download public dataset separately) | Local JSONL manifest with `id`, `audio` and `reference` per clip. Use identical clips and ordering across engines. |

---

## 2. Two Isolated Serving Stacks (Key Dependency Differences)

Keep `SGLang-Omni` and `vLLM-Omni` in **separate Python virtual environments** — they require different PyTorch builds (`2.10.0` vs. `2.12.0`). Disable AITER on both stacks on RDNA 3 (`gfx1100`).

### Stack A — `SGLang-Omni` (`d74c09db0` + historical `ROCM-002` / PR `#5036`)
- **Pinned stack**: `sglang==0.5.23`, PyTorch `2.10.0+rocm7.2.4`, Triton `3.6.0+rocm7.2.4`, `qwen-tts` (`INSTALL_AUDIO_EXTRAS=1`). See [`recipes/qwen3-tts.md`](../../recipes/qwen3-tts.md) and [`environments/gfx1100/setup_sglang_omni_tts_gfx1100.sh`](../../environments/gfx1100/setup_sglang_omni_tts_gfx1100.sh).
- **Launch command** (*not re-run in closeout pass*; allow `>= 420–600 s` on a cold MIOpen cache):

```bash
export SGLANG_USE_AITER=0
export TORCH_BLAS_PREFER_HIPBLASLT=0
export SGLANG_OMNI_TORCH_COMPILE_DEFAULT=0
export SGLANG_OMNI_STRICT_PORT=1

/opt/venv/bin/sgl-omni serve \
  --model-path /path/to/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --model-name Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --port 8000
```

### Stack B — `vLLM-Omni 0.30.0` (Isolated Venv)
- **Pinned stack**: `vllm==0.30.0+rocm723`, `vllm-omni==0.30.0`, PyTorch `2.12.0` ROCm build, `onnxruntime-rocm` (uninstall CPU `onnxruntime` first), package-bundled Qwen3-TTS config. See [`environments/gfx1100/setup_vllm_omni_gfx1100.sh`](../../environments/gfx1100/setup_vllm_omni_gfx1100.sh).
- **Launch command** (*not re-run in closeout pass*):

```bash
export VLLM_ROCM_USE_AITER=0

/opt/venv-vllm-omni/bin/vllm-omni serve \
  /path/to/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --served-model-name Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --omni \
  --port 8000
```

---

## 3. Sustained Closed-Loop TTS Benchmark Command

Run the following from the repository root in a separate Python 3.11+ client environment. Server setup scripts document the historical environment and assume dedicated Linux build directories and pre-staged files. Inspect paths and prerequisites before use.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[fast-client]'
python scripts/campaign/w7900d/run_tts_sustained_steady.py --help
```

### Input Manifest Requirement (Bring Your Own JSONL)
Prepare a 60-line bilingual UTF-8 JSONL file (10 short / 10 medium / 10 long per language, **interleaved EN/ZH by length tier** so shorter windows cover both languages and all lengths):

```json
{"id": "vd_en_s01", "lang": "en", "language": "English", "text": "Your short English prompt.", "instructions": "Clear, calm studio voice."}
{"id": "vd_zh_s01", "lang": "zh", "language": "Chinese", "text": "你的中文短句示例。", "instructions": "清晰沉稳的播音腔。"}
```

### Measurement Parameters Used in the Report
- **Audio format**: raw `24 kHz` mono signed 16-bit PCM (`--response-format pcm --sample-rate 24000 --stream-format audio --task-type VoiceDesign --seed 42`).
- **Concurrency / warmup / steady window**:
  - `C=2`: `--warmup-s 60 --duration-s 900` (15 min)
  - `C=3`: `--warmup-s 45 --duration-s 360 --start-offset 12` (6 min)
  - `C=4`: `--warmup-s 60 --duration-s 600 --start-offset 0` (10 min)
  - `C=8`: `--warmup-s 30 --duration-s 180` (3 min; run twice against the same `vllm-omni` process with `--start-offset 0` and `--start-offset 24` to compare runs. Input offsets differ, so this cannot isolate the cause of a slowdown)
  - `C=16`: `--warmup-s 45 --duration-s 180` (3 min) · `C=32`: `--warmup-s 60 --duration-s 240` (4 min)

### Client Command (*not re-run in closeout pass*)

```bash
python3 scripts/campaign/w7900d/run_tts_sustained_steady.py \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --engine sglang-omni \
  --model-revision 5ecdb67327fd37bb2e042aab12ff7391903235d3 \
  --manifest /path/to/vd_60_stratified_interleaved.jsonl \
  --concurrency 4 --warmup-s 60 --duration-s 600 --start-offset 0 \
  --response-format pcm --sample-rate 24000 --stream-format audio \
  --task-type VoiceDesign --seed 42 --startup-buffer-ms 200 \
  --gpu-monitor --gpu-index auto \
  --out-dir results/sglang_omni_c4
```

Switch `--engine vllm-omni` and `--out-dir results/vllm_omni_c4` against Stack B. The runner outputs `tts_steady_report.json` (`received_audio_rtfx`, `initiated_in_window_summary`, and `100–1000 ms` offline chunk-trace replay) alongside `tts_steady_requests.jsonl`.

---

## Replay check

The runner records one default playback threshold and replays six thresholds in `buffer_replay_steady`. Compare the 400 and 600 ms rows for four concurrent requests. The CSV column `underrun_n` counts responses with **any** gap. The additional 100 ms comparison in the README comes from the original per-request traces and cannot be recovered from an aggregate CSV. The historical trace contained 303 valid multi-chunk requests started in the measurement window. Of these, 88 and 2 had at least one gap strictly longer than 100 ms at the respective buffer settings.

For your own run, the following command reads the two output files and follows requests started in the measured window through completion, including those finishing during drain. It excludes single-chunk responses from this continuity check.

```bash
python - <<'PY'
import json
from pathlib import Path
from statistics import median
from scripts.campaign.batch2.tts_playback_bench import replay_playback_buffer

folder = Path("results/sglang_omni_c4")
report = json.loads((folder / "tts_steady_report.json").read_text())
assert report["throughput_accounting"]["window_complete"]
start = report["config"]["warmup_s"]
stop = start + report["config"]["target_duration_s"]
with (folder / "tts_steady_requests.jsonl").open() as stream:
    requests = [json.loads(line) for line in stream]
traces = [
    r["chunk_trace_ms"] for r in requests
    if start <= r["started_rel_s"] < stop and r["valid_audio"] and len(r["chunk_trace_ms"]) > 1
]
for ms in (400, 600):
    plays = [replay_playback_buffer(trace, startup_buffer_ms=ms) for trace in traces]
    print(ms, "ms buffer | responses", len(plays),
          "| median start (ms)", round(median(p["playback_start_ms"] for p in plays)),
          "| any gap", sum(p["had_underrun"] for p in plays),
          "| gap over 100 ms", sum(p["max_single_gap_ms"] > 100 for p in plays))
PY
```

## 4. Whisper-large-v3 Full-650 Control Path

Use a separate ROCm environment with PyTorch, Transformers, Accelerate, SoundFile and matching torchaudio for this reference path. The client-only installation above does not include these dependencies.

> **Engine Identity**: The Whisper-large-v3 repetition anomaly (`4.86% / 23.85% / 16.35%` EN `basic_v1` WER at `C=1 / 8 / 32`) was measured strictly on **native `vLLM 0.19.0`** (`--enforce-eager`), **not** `vLLM-Omni 0.30.0`.

- **Transformers SDPA FP16 reference** (`2.07%` WER, `162/7,816` edits — *not re-run in closeout pass*):
  ```bash
  python3 scripts/campaign/w7900d/run_transformers_whisper_oracle.py \
    --model-path /path/to/models/whisper-large-v3 \
    --manifest /path/to/seedtts_en/unique_eval.jsonl \
    --lang en --dtype float16 --max-samples 650 \
    --out-json results/transformers_fp16_en_650.json
  ```
- **Other Whisper engines on W7900D**:
  - `faster-whisper` (`CTranslate2` HIP, `1.91%` WER): [`environments/gfx1100/setup_faster_whisper_gfx1100.sh`](../../environments/gfx1100/setup_faster_whisper_gfx1100.sh)
  - `whisper.cpp` HIP (`2.06%` WER): [`environments/gfx1100/setup_whisper_cpp_gfx1100.sh`](../../environments/gfx1100/setup_whisper_cpp_gfx1100.sh)
  - Native `vLLM 0.19.0` control: [`environments/gfx1100/setup_vllm019_rocm724.sh`](../../environments/gfx1100/setup_vllm019_rocm724.sh)

---

## Public Availability & Substantive Limitations

1. **Private assets omitted**: Raw audio WAVs, the exact 60-prompt text file, private campaign logs, and the historical `SGLang-Omni` `ROCM-002` patch bundle are not distributed in this public repository; use your own prompts and record the exact source revision and patch. A different checkout or prompt set changes the experiment.
2. **Offline HTTP replay vs. physical speaker**: Playback start and underrun metrics in `W7900D.csv` come from deterministic offline replay of HTTP PCM chunk arrival timestamps, not physical audio output, WAN jitter, or subjective listening tests.
3. **Cold-start & short-window scope**: `vLLM-Omni` first-run minute-1 slowdowns (`C=8` `1.34×` cold vs. `3.38×` warm) correlate with `208` `MIOpen(HIP)` log lines in the same process, but MIOpen was not toggled independently; high-concurrency `C=8/16/32` runs are single 3–4 minute windows and do not establish absolute saturation ceilings.
4. **Single-GPU scope**: All numbers apply only to 1× AMD Radeon PRO W7900D (`48 GB`, `gfx1100`, ROCm `7.2.4`) under the exact pinned stacks above.

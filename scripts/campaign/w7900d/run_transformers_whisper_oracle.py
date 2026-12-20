#!/usr/bin/env python3
# ruff: noqa: E501
"""Independent Hugging Face Transformers PyTorch SDPA Whisper-large-v3 reference oracle.

Runs single-request (C=1) greedy decoding directly on ROCm PyTorch (no vLLM/SGLang)
over a frozen SeedTTS manifest to isolate model/dtype behavior from serving engine layers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics import compute_error_rate  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Transformers SDPA Whisper-large-v3 independent reference baseline.")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--lang", choices=["en", "zh"], required=True)
    ap.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    ap.add_argument("--max-samples", type=int, default=100)
    ap.add_argument("--out-json", required=True, type=Path)
    args = ap.parse_args(argv)

    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    assert getattr(torch.version, "hip", None) or torch.cuda.is_available(), "ROCm GPU required"
    torch_dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    device = "cuda:0"

    processor = AutoProcessor.from_pretrained(args.model_path)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model_path,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.max_samples]
    base_dir = args.manifest.parent
    language_name = "english" if args.lang == "en" else "chinese"

    results: list[dict[str, Any]] = []
    refs: list[str] = []
    hyps: list[str] = []
    total_audio_s = 0.0
    t_wall0 = time.monotonic()

    for row in rows:
        ap_path = Path(row["audio"])
        if not ap_path.is_absolute():
            ap_path = base_dir / ap_path
        audio, sr = sf.read(str(ap_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        dur_s = len(audio) / float(sr)
        total_audio_s += dur_s
        if sr != 16000:
            import torchaudio

            audio = (
                torchaudio.functional.resample(
                    torch.from_numpy(audio).unsqueeze(0), sr, 16000
                )
                .squeeze(0)
                .numpy()
            )

        t0 = time.monotonic()
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(device=device, dtype=torch_dtype)
        with torch.inference_mode():
            pred_ids = model.generate(
                input_features,
                language=language_name,
                task="transcribe",
                do_sample=False,
                num_beams=1,
            )
        hyp = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
        lat_s = time.monotonic() - t0
        ref = str(row.get("reference") or row.get("text") or "")
        refs.append(ref)
        hyps.append(hyp)
        results.append(
            {
                "id": row["id"],
                "ok": True,
                "reference": ref,
                "hypothesis": hyp,
                "audio_duration_s": round(dur_s, 4),
                "latency_s": round(lat_s, 4),
                "hyp_chars": len(hyp),
                "ref_chars": len(ref),
            }
        )

    wall_s = time.monotonic() - t_wall0
    er = compute_error_rate(list(zip(refs, hyps)), args.lang)
    err_rate = float(er.rate) if er.rate is not None else 1.0
    err_metric = er.metric

    report = {
        "schema": "rocm-omni-bench.transformers_whisper_oracle.v1",
        "run_uuid": str(uuid.uuid4()),
        "measured_utc": datetime.now(timezone.utc).isoformat(),
        "simulated_watermark": False,
        "engine": "transformers",
        "execution_backend": f"pytorch_sdpa_{args.dtype}",
        "model": "openai/whisper-large-v3",
        "metadata": {
            "gpu_name": torch.cuda.get_device_name(0),
            "gfx_arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", "unknown"),
            "torch_version": torch.__version__,
            "torch_hip": getattr(torch.version, "hip", None),
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        },
        "config": {
            "lang": args.lang,
            "dtype": args.dtype,
            "concurrency": 1,
            "decoding": "greedy_do_sample_false_num_beams_1",
            "max_samples": args.max_samples,
        },
        "summary": {
            "total": len(results),
            "succeeded": len(results),
            "failed": 0,
            "wall_s": round(wall_s, 3),
            "total_audio_s": round(total_audio_s, 3),
            "rtfx": round(total_audio_s / wall_s, 3) if wall_s > 0 else 0.0,
            "error_rate_basic": round(err_rate, 6),
            "error_rate_metric": err_metric,
            "extreme_long_hyp_count": sum(
                1 for r in results if r["ref_chars"] > 0 and r["hyp_chars"] > max(3 * r["ref_chars"], 200)
            ),
        },
        "results": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

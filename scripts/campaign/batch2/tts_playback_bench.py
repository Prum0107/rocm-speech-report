#!/usr/bin/env python3
"""B5: Streaming & non-streaming TTS playback underrun benchmark.

Prompt 017 P0-4 / P0-6 hardened:
- Records complete provenance (`campaign_run_id`, `task_id`, `run_uuid`, `repetition`, `lang`,
  `model_revision`, `engine_version`, `server_meta_path`, `manifest_sha256`, `input_order_sha256`,
  `gpu_name`, `gfx_arch`, `simulated_watermark`).
- Aggregates BOTH `first_valid_audio_ms` AND `playback_start_ms` (P50/P95/mean) plus `rtf`,
  `underrun_request_rate`, `total_underrun_events`, `total_audio_s`, `failed`.
- Writes `wavs/wavs_sha256.json` alongside saved WAVs so `sync_loop.sh` & `verify_backup.py`
  archive and SHA256-verify every generated WAV.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import tarfile
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import aiohttp

from bench.gpu_monitor import AsyncGpuMonitor
from bench.metadata import collect_metadata
from bench.metrics import summarize_series, validate_wav_bytes


def evaluate_chunk_playback(
    chunk_events: list[tuple[float, float]],
    *,
    startup_buffer_ms: float = 200.0,
) -> dict[str, Any]:
    """Evaluate continuous playback continuity from (arrival_s, audio_duration_s) chunks."""
    if not chunk_events:
        return {
            "first_valid_audio_ms": None,
            "playback_start_ms": None,
            "total_audio_s": 0.0,
            "underrun_events": 0,
            "underrun_total_ms": 0.0,
            "max_single_gap_ms": 0.0,
            "first_underrun_chunk_idx": None,
            "had_underrun": False,
        }

    first_valid_s = chunk_events[0][0]
    buf_target_s = startup_buffer_ms / 1000.0
    cum_audio_s = 0.0
    playback_start_s: float | None = None
    buffered_until_s = 0.0
    underrun_events = 0
    underrun_total_s = 0.0
    max_single_gap_s = 0.0
    first_underrun_chunk_idx: int | None = None

    for chunk_idx, (arrival_s, dur_s) in enumerate(chunk_events, start=1):
        if dur_s <= 0:
            continue
        if playback_start_s is None:
            cum_audio_s += dur_s
            if cum_audio_s >= buf_target_s:
                playback_start_s = arrival_s
                buffered_until_s = playback_start_s + cum_audio_s
        else:
            if arrival_s > buffered_until_s + 1e-6:
                gap_s = arrival_s - buffered_until_s
                underrun_events += 1
                underrun_total_s += gap_s
                if gap_s > max_single_gap_s:
                    max_single_gap_s = gap_s
                if first_underrun_chunk_idx is None:
                    first_underrun_chunk_idx = chunk_idx
                buffered_until_s = arrival_s + dur_s
            else:
                buffered_until_s += dur_s
            cum_audio_s += dur_s

    if playback_start_s is None:
        playback_start_s = chunk_events[-1][0]

    return {
        "first_valid_audio_ms": round(first_valid_s * 1000.0, 3),
        "playback_start_ms": round(playback_start_s * 1000.0, 3),
        "total_audio_s": round(cum_audio_s, 4),
        "underrun_events": underrun_events,
        "underrun_total_ms": round(underrun_total_s * 1000.0, 3),
        "max_single_gap_ms": round(max_single_gap_s * 1000.0, 3),
        "first_underrun_chunk_idx": first_underrun_chunk_idx,
        "had_underrun": underrun_events > 0,
    }


def replay_playback_buffer(
    chunk_trace: list[list[float]],
    *,
    startup_buffer_ms: float = 200.0,
) -> dict[str, Any]:
    """Offline replay of a recorded [[arrival_ms, audio_ms], ...] chunk trace."""
    events = [(float(t_ms) / 1000.0, float(dur_ms) / 1000.0) for t_ms, dur_ms in chunk_trace]
    return evaluate_chunk_playback(events, startup_buffer_ms=startup_buffer_ms)


def evaluate_multi_buffer_playback(
    chunk_trace: list[list[float]],
    *,
    buffers_ms: tuple[float, ...] = (100.0, 200.0, 400.0, 600.0),
) -> dict[str, dict[str, Any]]:
    """Simulate continuous playback across multiple startup buffer thresholds."""
    return {
        f"{int(b)}ms": replay_playback_buffer(chunk_trace, startup_buffer_ms=b) for b in buffers_ms
    }


def _pcm_to_wav_bytes(
    pcm: bytes, sample_rate: int = 24000, channels: int = 1, sampwidth: int = 2
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


async def run_tts_bench(
    *,
    base_url: str,
    model: str,
    manifest_path: Path,
    concurrency: int,
    stream: bool,
    response_format: str,
    sample_rate: int,
    startup_buffer_ms: float,
    timeout_s: float,
    out_dir: Path,
    save_all_wav_dir: Path | None,
    archive_sample_count: int,
    gpu_monitor: bool,
    gpu_index: str,
    stream_format: str | None = None,
    task_type: str | None = None,
    seed: int | None = None,
    engine: str | None = None,
    engine_version: str | None = None,
    model_revision: str | None = None,
    lang: str | None = None,
    repetition: int | None = None,
    server_meta_path: Path | None = None,
    campaign_run_id: str | None = None,
    task_id: str | None = None,
    simulated_watermark: bool = False,
) -> dict[str, Any]:
    prompts = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not prompts:
        raise ValueError(f"Empty TTS manifest: {manifest_path}")

    eff_lang = lang or str(prompts[0].get("lang") or "unknown")
    input_order_sha = hashlib.sha256(
        "\n".join(str(p.get("id", "")) for p in prompts).encode("utf-8")
    ).hexdigest()[:16]

    out_dir.mkdir(parents=True, exist_ok=True)
    if save_all_wav_dir is not None:
        save_all_wav_dir.mkdir(parents=True, exist_ok=True)
        for old_wav in save_all_wav_dir.glob("*.wav"):
            old_wav.unlink(missing_ok=True)
        (save_all_wav_dir / "wavs_sha256.json").unlink(missing_ok=True)

    url = f"{base_url.rstrip('/')}/v1/audio/speech"
    sem = asyncio.Semaphore(concurrency)
    bytes_per_sec = sample_rate * 2  # 16-bit mono PCM

    mon = (
        AsyncGpuMonitor(
            out_dir / "gpu_telemetry.jsonl",
            experiment_id=out_dir.name,
            phase="measure",
            gpu_index=gpu_index,
            interval_s=1.0,
        )
        if gpu_monitor
        else None
    )
    if mon is not None:
        await mon.__aenter__()

    connector = aiohttp.TCPConnector(
        limit=max(concurrency * 2, 32), limit_per_host=max(concurrency * 2, 32)
    )
    client_timeout = aiohttp.ClientTimeout(total=timeout_s)

    records: list[dict[str, Any]] = []
    saved_audio_blobs: dict[str, bytes] = {}
    saved_wav_hashes: list[dict[str, Any]] = []

    async with aiohttp.ClientSession(connector=connector, timeout=client_timeout) as session:

        async def run_one(item: dict[str, Any]) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "model": model,
                "input": item["text"],
                "response_format": response_format,
                "stream": stream,
            }
            if item.get("voice"):
                payload["voice"] = item["voice"]
            if item.get("instructions"):
                payload["instructions"] = item["instructions"]
            if item.get("language"):
                payload["language"] = item["language"]
            if stream and stream_format:
                payload["stream_format"] = stream_format
            eff_task_type = task_type or item.get("task_type") or item.get("variant")
            if eff_task_type:
                payload["task_type"] = eff_task_type
            if seed is not None:
                payload["seed"] = seed

            async with sem:
                t0 = time.monotonic()
                chunk_events: list[tuple[float, float]] = []
                raw_chunks: list[bytes] = []
                http_status: int | None = None
                err: str | None = None
                valid_audio = False
                wav_bytes: bytes | None = None

                try:
                    async with session.post(url, json=payload) as resp:
                        http_status = resp.status
                        if resp.status != 200:
                            err = f"HTTP {resp.status}: {(await resp.text())[:160]}"
                        elif response_format == "pcm":
                            pending_byte = b""
                            async for chunk in resp.content.iter_any():
                                if not chunk:
                                    continue
                                now_s = time.monotonic() - t0
                                data = pending_byte + chunk
                                usable = (len(data) // 2) * 2
                                pending_byte = data[usable:]
                                frame_bytes = data[:usable]
                                if frame_bytes:
                                    raw_chunks.append(frame_bytes)
                                    chunk_events.append((now_s, len(frame_bytes) / bytes_per_sec))
                            all_pcm = b"".join(raw_chunks)
                            if len(all_pcm) >= 2:
                                wav_bytes = _pcm_to_wav_bytes(all_pcm, sample_rate=sample_rate)
                                info = validate_wav_bytes(wav_bytes)
                                valid_audio = bool(info.valid)
                                if not valid_audio:
                                    err = f"invalid_pcm_audio: {info.error}"
                            else:
                                err = "empty_pcm_audio"
                        else:
                            raw_body = bytearray()
                            header_seen = False
                            async for chunk in resp.content.iter_any():
                                if not chunk:
                                    continue
                                now_s = time.monotonic() - t0
                                raw_body.extend(chunk)
                                if not header_seen and len(raw_body) >= 44:
                                    header_seen = True
                                    data_len = len(raw_body) - 44
                                    if data_len > 0:
                                        chunk_events.append((now_s, data_len / bytes_per_sec))
                                elif header_seen:
                                    chunk_events.append((now_s, len(chunk) / bytes_per_sec))
                            wav_bytes = bytes(raw_body)
                            info = validate_wav_bytes(wav_bytes)
                            valid_audio = bool(info.valid)
                            if valid_audio and not chunk_events and info.duration_s:
                                chunk_events.append((time.monotonic() - t0, float(info.duration_s)))
                            if not valid_audio:
                                err = f"invalid_wav_audio: {info.error}"
                except TimeoutError:
                    err = f"timeout>{timeout_s}s"
                except Exception as exc:
                    err = f"{type(exc).__name__}: {str(exc)[:160]}"

                elapsed_s = time.monotonic() - t0
                pb = evaluate_chunk_playback(chunk_events, startup_buffer_ms=startup_buffer_ms)
                audio_dur_s = pb["total_audio_s"]
                rtf = round(elapsed_s / audio_dur_s, 4) if audio_dur_s > 0 else None

                audio_sha = None
                audio_rel = None
                if valid_audio and wav_bytes is not None:
                    audio_sha = hashlib.sha256(wav_bytes).hexdigest()
                    if save_all_wav_dir is not None:
                        wp = save_all_wav_dir / f"{item['id']}.wav"
                        wp.write_bytes(wav_bytes)
                        audio_rel = str(wp)
                        saved_wav_hashes.append(
                            {
                                "id": item["id"],
                                "file": wp.name,
                                "path": str(wp),
                                "bytes": len(wav_bytes),
                                "sha256": audio_sha,
                                "duration_s": audio_dur_s,
                                "sample_rate": sample_rate,
                            }
                        )
                    saved_audio_blobs[item["id"]] = wav_bytes

                trace = [
                    [round(t_s * 1000.0, 2), round(dur_s * 1000.0, 2)]
                    for t_s, dur_s in chunk_events
                ]
                return {
                    "id": item["id"],
                    "lang": item.get("lang") or eff_lang,
                    "length_bucket": item.get("length_bucket"),
                    "text": item["text"],
                    "expected_spoken_text": item.get("expected_spoken_text"),
                    "http_status": http_status,
                    "valid_audio": valid_audio,
                    "error": err,
                    "elapsed_ms": round(elapsed_s * 1000.0, 3),
                    "first_valid_audio_ms": pb["first_valid_audio_ms"],
                    "playback_start_ms": pb["playback_start_ms"],
                    "audio_duration_s": audio_dur_s,
                    "rtf": rtf,
                    "chunk_count": len(chunk_events),
                    "underrun_events": pb["underrun_events"],
                    "underrun_total_ms": pb["underrun_total_ms"],
                    "had_underrun": pb["had_underrun"],
                    "chunk_trace_ms": trace,
                    "buffer_replay": evaluate_multi_buffer_playback(trace),
                    "audio_sha256": audio_sha,
                    "saved_wav_path": audio_rel,
                }

        records = await asyncio.gather(*(run_one(item) for item in prompts))

    gpu_summary = None
    if mon is not None:
        await mon.__aexit__(None, None, None)
        gpu_summary = mon.summary()

    if save_all_wav_dir is not None and saved_wav_hashes:
        (save_all_wav_dir / "wavs_sha256.json").write_text(
            json.dumps(
                {
                    "schema": "rocm-omni-bench.tts_wavs_sha256.v1",
                    "engine": engine,
                    "model": model,
                    "lang": eff_lang,
                    "count": len(saved_wav_hashes),
                    "wavs": sorted(saved_wav_hashes, key=lambda x: str(x["id"])),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # Archive compact representative sample bundle (.tar.gz)
    sample_manifest: list[dict[str, Any]] = []
    if archive_sample_count > 0 and saved_audio_blobs:
        chosen_ids: list[str] = []
        for bucket in ("short", "medium", "long"):
            for rec in records:
                if rec["length_bucket"] == bucket and rec["id"] in saved_audio_blobs:
                    chosen_ids.append(rec["id"])
                    if len(chosen_ids) >= archive_sample_count:
                        break
            if len(chosen_ids) >= archive_sample_count:
                break
        if len(chosen_ids) < archive_sample_count:
            for rec in records:
                if rec["id"] in saved_audio_blobs and rec["id"] not in chosen_ids:
                    chosen_ids.append(rec["id"])
                    if len(chosen_ids) >= archive_sample_count:
                        break
        bundle_path = out_dir / "audio_samples_bundle.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as tf:
            for sid in chosen_ids:
                blob = saved_audio_blobs[sid]
                ti = tarfile.TarInfo(name=f"{sid}.wav")
                ti.size = len(blob)
                tf.addfile(ti, io.BytesIO(blob))
                sample_manifest.append(
                    {"id": sid, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
                )
        (out_dir / "audio_samples_sha256.json").write_text(
            json.dumps(
                {
                    "bundle_file": bundle_path.name,
                    "bundle_sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
                    "samples": sample_manifest,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    ok_recs = [r for r in records if r["valid_audio"] and not r["error"]]
    ttfas = [r["first_valid_audio_ms"] for r in ok_recs if r["first_valid_audio_ms"] is not None]
    pb_starts = [r["playback_start_ms"] for r in ok_recs if r["playback_start_ms"] is not None]
    rtfs = [r["rtf"] for r in ok_recs if r["rtf"] is not None]
    underrun_reqs = sum(1 for r in ok_recs if r["had_underrun"])

    env_meta = collect_metadata(
        engine=engine or "unknown",
        engine_version=engine_version,
        model=model,
    )
    server_meta_info: dict[str, Any] | None = None
    if server_meta_path is not None and server_meta_path.is_file():
        try:
            sm_raw = server_meta_path.read_bytes()
            sm = json.loads(sm_raw.decode("utf-8"))
            prov = sm.get("engine_provenance") or {}
            server_meta_info = {
                "path": str(server_meta_path),
                "sha256": hashlib.sha256(sm_raw).hexdigest(),
                "ready": sm.get("ready"),
                "server_cmd": sm.get("server_cmd"),
                "engine_id": prov.get("engine_id"),
                "source_commit": prov.get("source_commit"),
                "packages": prov.get("packages"),
            }
        except Exception:
            server_meta_info = {"path": str(server_meta_path), "unreadable": True}

    eff_simulated = bool(
        simulated_watermark
        or os.environ.get("ROCM_OMNI_SIMULATED_REHEARSAL") == "1"
        or "SIMULATED" in str(env_meta.get("gpu_name") or "").upper()
        or "SIMULATED" in str(env_meta.get("gfx_arch") or "").upper()
    )

    failed_cnt = len(records) - len(ok_recs)
    summary = {
        "total": len(records),
        "valid_audio": len(ok_recs),
        "failed": failed_cnt,
        "failed_or_invalid": failed_cnt,
        "startup_buffer_ms": startup_buffer_ms,
        "underrun_request_count": underrun_reqs,
        "underrun_request_rate": round(underrun_reqs / len(ok_recs), 4) if ok_recs else None,
        "total_underrun_events": sum(r["underrun_events"] for r in ok_recs),
        "first_valid_audio_ms": summarize_series(ttfas) or {},
        "playback_start_ms": summarize_series(pb_starts) or {},
        "rtf": summarize_series(rtfs) or {},
        "total_audio_s": round(sum(r["audio_duration_s"] for r in ok_recs), 3),
    }

    report = {
        "schema": "rocm-omni-bench.b5_tts_playback.v2",
        "run_uuid": str(uuid.uuid4()),
        "campaign_run_id": campaign_run_id or os.environ.get("CAMPAIGN_RUN_ID"),
        "task_id": task_id,
        "repetition": repetition,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "simulated_watermark": eff_simulated,
        "engine": engine,
        "engine_version": engine_version
        or ((server_meta_info or {}).get("source_commit") if server_meta_info else None),
        "model": model,
        "model_revision": model_revision,
        "metadata": {
            "gpu_name": env_meta.get("gpu_name") or "unknown",
            "gfx_arch": env_meta.get("gfx_arch") or "unknown",
            "rocm_version": env_meta.get("rocm_version") or "unknown",
            "engine": engine,
            "engine_version": engine_version,
            "model": model,
            "model_revision": model_revision,
            "server_meta": server_meta_info,
        },
        "config": {
            "base_url": base_url,
            "engine": engine,
            "model": model,
            "model_revision": model_revision,
            "lang": eff_lang,
            "repetition": repetition,
            "manifest": str(manifest_path),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "input_order_sha256": input_order_sha,
            "concurrency": concurrency,
            "stream": stream,
            "stream_format": stream_format,
            "task_type": task_type,
            "seed": seed,
            "response_format": response_format,
            "sample_rate": sample_rate,
            "startup_buffer_ms": startup_buffer_ms,
            "api_protocol": f"openai_audio_speech_{response_format}",
        },
        "summary": summary,
        "gpu_telemetry": gpu_summary,
        "archived_samples": sample_manifest,
        "results": records,
    }
    (out_dir / "tts_playback_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="B5 TTS Continuous Playback & Underrun Benchmark")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--save-all-wav-dir", type=Path, default=None)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--response-format", choices=("wav", "pcm"), default="pcm")
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--startup-buffer-ms", type=float, default=200.0)
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--archive-sample-count", type=int, default=6)
    ap.add_argument("--gpu-monitor", action="store_true")
    ap.add_argument("--gpu-index", default="auto")
    ap.add_argument("--stream-format", default=None)
    ap.add_argument("--task-type", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--engine", default=None)
    ap.add_argument("--engine-version", default=None)
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--lang", default=None)
    ap.add_argument("--repetition", type=int, default=None)
    ap.add_argument("--server-meta", type=Path, default=None)
    ap.add_argument("--task-id", default=None)
    ap.add_argument("--simulated-watermark", action="store_true")
    args = ap.parse_args()

    rep = asyncio.run(
        run_tts_bench(
            base_url=args.base_url,
            model=args.model,
            manifest_path=args.manifest,
            concurrency=args.concurrency,
            stream=args.stream,
            response_format=args.response_format,
            sample_rate=args.sample_rate,
            startup_buffer_ms=args.startup_buffer_ms,
            timeout_s=args.timeout_s,
            out_dir=args.out_dir,
            save_all_wav_dir=args.save_all_wav_dir,
            archive_sample_count=args.archive_sample_count,
            gpu_monitor=args.gpu_monitor,
            gpu_index=args.gpu_index,
            stream_format=args.stream_format,
            task_type=args.task_type,
            seed=args.seed,
            engine=args.engine,
            engine_version=args.engine_version,
            model_revision=args.model_revision,
            lang=args.lang,
            repetition=args.repetition,
            server_meta_path=args.server_meta,
            task_id=args.task_id,
            simulated_watermark=args.simulated_watermark,
        )
    )
    s = rep["summary"]
    print(
        f"[B5] valid={s['valid_audio']}/{s['total']} "
        f"TTFA_P50={s['first_valid_audio_ms'].get('p50')}ms "
        f"PBStart_P50={s['playback_start_ms'].get('p50')}ms "
        f"RTF_P50={s['rtf'].get('p50')} underrun_rate={s['underrun_request_rate']}"
    )
    return 0 if s["valid_audio"] == s["total"] and s["total"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

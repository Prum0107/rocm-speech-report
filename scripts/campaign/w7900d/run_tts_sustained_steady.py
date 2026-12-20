#!/usr/bin/env python3
# ruff: noqa: E501
"""Sustained steady-state TTS playback stability benchmark (v3).

Reuses `tts_playback_bench.evaluate_chunk_playback` and `bench.metrics.validate_wav_bytes`
to run continuous valid speech synthesis at a fixed concurrency across a frozen manifest.

Prompt 025 v3 accounting upgrades:
- Computes streaming client-received audio throughput inside `[warmup_s, warmup_s + target_duration_s)`
  across all valid requests (including warmup/drain boundary-crossing requests), using unrounded
  monotonic arrival timestamps in live runs and chunk traces in archived JSONL reanalysis.
- Retains legacy `contained` (`phase == "steady"`), `completed` (`ended_rel_s` in window), and
  `end_to_end` (all valid audio / full elapsed wall time) side by side for full auditability.
- Tracks `initiated_in_window` requests to completion (no fast-request survivor bias) and never
  silently substitutes full-run metrics when the steady cohort is empty.
- Persists `manifest_used.jsonl` + SHA256 and `sample_wavs_sha256.json` for full provenance.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import sys
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.gpu_monitor import AsyncGpuMonitor  # noqa: E402
from bench.metrics import validate_wav_bytes  # noqa: E402
from scripts.campaign.batch2.tts_playback_bench import (  # noqa: E402
    _pcm_to_wav_bytes,
    evaluate_chunk_playback,
    replay_playback_buffer,
)

REPLAY_BUFFERS_MS: tuple[float, ...] = (100.0, 200.0, 400.0, 600.0, 800.0, 1000.0)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(s[lo], 3)
    return round(s[lo] * (hi - idx) + s[hi] * (idx - lo), 3)


def _dist(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"p50": None, "p95": None, "max": None}
    return {"p50": _pct(vals, 50), "p95": _pct(vals, 95), "max": round(max(vals), 3)}


def replay_cohort_buffers(
    cohort: list[dict[str, Any]],
    *,
    buffers_ms: tuple[float, ...] = REPLAY_BUFFERS_MS,
) -> dict[str, Any]:
    """Offline HTTP chunk-trace playback buffer replay over a valid-audio request cohort.

    Never falls back to another cohort when `cohort` is empty.
    """
    out: dict[str, Any] = {}
    for buf_ms in buffers_ms:
        starts: list[float] = []
        gaps: list[float] = []
        max_single_gaps: list[float] = []
        total_audio_ms = 0.0
        any_ur = 0
        gt_1000ms = 0
        first_chunk_counts: Counter[int] = Counter()
        for r in cohort:
            tr = r.get("chunk_trace_ms") or []
            if not tr:
                continue
            rp = replay_playback_buffer(tr, startup_buffer_ms=buf_ms)
            if rp["playback_start_ms"] is not None:
                starts.append(float(rp["playback_start_ms"]))
            gap_tot = float(rp["underrun_total_ms"])
            max_single = float(rp["max_single_gap_ms"])
            gaps.append(gap_tot)
            max_single_gaps.append(max_single)
            total_audio_ms += float(rp["total_audio_s"]) * 1000.0
            if rp["had_underrun"]:
                any_ur += 1
                if rp["first_underrun_chunk_idx"] is not None:
                    first_chunk_counts[int(rp["first_underrun_chunk_idx"])] += 1
            if max_single > 1000.0 or gap_tot > 1000.0:
                gt_1000ms += 1
        sum_gaps = sum(gaps)
        n = len(starts)
        out[f"{int(buf_ms)}ms"] = {
            "replay_mode": "offline_http_chunk_trace_replay_not_physical_speaker",
            "n": n,
            "any_underrun_count": any_ur,
            "any_underrun_rate": round(any_ur / n, 4) if n else None,
            "playback_start_p50_ms": _pct(starts, 50),
            "playback_start_p95_ms": _pct(starts, 95),
            "playback_start_max_ms": round(max(starts), 3) if starts else None,
            "underrun_total_p50_ms": _pct(gaps, 50),
            "underrun_total_p95_ms": _pct(gaps, 95),
            "worst_request_total_gap_ms": round(max(gaps), 3) if gaps else None,
            "max_single_gap_ms": round(max(max_single_gaps), 3) if max_single_gaps else None,
            "sum_gaps_ms": round(sum_gaps, 3) if n else None,
            "gap_per_audio_percent": (
                round(sum_gaps / total_audio_ms * 100.0, 4) if total_audio_ms > 0 else None
            ),
            "requests_with_stall_gt_1000ms": gt_1000ms,
            "first_underrun_chunk_idx_counts": {
                str(k): int(v) for k, v in sorted(first_chunk_counts.items())
            },
        }
    return out


def _summarize_latency_cohort(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("valid_audio")]
    ttfa = [float(r["first_valid_audio_ms"]) for r in ok if r.get("first_valid_audio_ms") is not None]
    pb = [float(r["playback_start_ms"]) for r in ok if r.get("playback_start_ms") is not None]
    rtf = [float(r["rtf"]) for r in ok if r.get("rtf") is not None]
    gaps = [float(r.get("underrun_total_ms") or 0.0) for r in ok]
    max_singles = [float(r.get("max_single_gap_ms") or 0.0) for r in ok]
    lang_counts = Counter(str(r.get("lang") or "unknown") for r in ok)
    gt_1000 = sum(
        1
        for r in ok
        if float(r.get("max_single_gap_ms") or 0.0) > 1000.0
        or float(r.get("underrun_total_ms") or 0.0) > 1000.0
    )
    return {
        "total": len(rows),
        "valid_audio": len(ok),
        "failed": len(rows) - len(ok),
        "failure_rate": round((len(rows) - len(ok)) / len(rows), 4) if rows else None,
        "lang_counts": dict(sorted(lang_counts.items())),
        "first_valid_audio_ms": _dist(ttfa),
        "playback_start_ms": _dist(pb),
        "rtf": _dist(rtf),
        "underrun_request_rate": (
            round(sum(1 for r in ok if r.get("had_underrun")) / len(ok), 4) if ok else None
        ),
        "worst_request_total_gap_ms": round(max(gaps), 3) if gaps else None,
        "max_single_gap_ms": round(max(max_singles), 3) if max_singles else None,
        "requests_with_stall_gt_1000ms": gt_1000,
    }


def compute_sustained_window_metrics(
    records: list[dict[str, Any]],
    *,
    warmup_s: float,
    target_duration_s: float,
    actual_wall_s: float,
    concurrency: int,
    in_flight_samples: list[tuple[float, int]] | None = None,
    abort_reason: str | None = None,
    buffers_ms: tuple[float, ...] = REPLAY_BUFFERS_MS,
) -> dict[str, Any]:
    """Compute cross-boundary client-received audio throughput and cohort summaries.

    Uses unrounded `_started_rel_s_raw` / `_chunk_events_raw` when attached to live records,
    and falls back to serialized `started_rel_s` / `chunk_trace_ms` for archived JSONL traces.
    """
    w_start = max(0.0, float(warmup_s))
    w_end = w_start + float(target_duration_s)
    obs_end = min(float(actual_wall_s), w_end)
    actual_window_s = max(0.0, obs_end - w_start)
    window_complete = (abort_reason is None) and (float(actual_wall_s) >= w_end - 1e-6)
    drain_s = round(max(0.0, float(actual_wall_s) - w_end), 4)

    ok_all = [r for r in records if r.get("valid_audio")]
    total_audio_all_s = sum(float(r.get("audio_duration_s") or 0.0) for r in ok_all)

    # 1. Streaming client-received PCM audio inside [w_start, obs_end), including boundary-crossing requests.
    received_by_phase: dict[str, float] = {"warmup": 0.0, "steady": 0.0, "drain": 0.0}
    n_full_minutes = int(math.floor(actual_window_s / 60.0 + 1e-9))
    minute_audio = [0.0 for _ in range(max(n_full_minutes, 0))]
    partial_tail_s = max(0.0, actual_window_s - n_full_minutes * 60.0)
    partial_tail_audio = 0.0
    cross_boundary_requests = 0

    for r in ok_all:
        s_rel = float(r["_started_rel_s_raw"]) if "_started_rel_s_raw" in r else float(r["started_rel_s"])
        e_rel = float(r["_ended_rel_s_raw"]) if "_ended_rel_s_raw" in r else float(r["ended_rel_s"])
        phase = str(r.get("phase") or ("warmup" if s_rel < w_start else ("drain" if e_rel > w_end else "steady")))
        if phase not in received_by_phase:
            received_by_phase[phase] = 0.0

        raw_ev = r.get("_chunk_events_raw")
        if raw_ev is not None:
            chunks = [(float(t_s), float(d_s)) for t_s, d_s in raw_ev]
        else:
            chunks = [
                (float(t_ms) / 1000.0, float(d_ms) / 1000.0)
                for t_ms, d_ms in (r.get("chunk_trace_ms") or [])
            ]

        contributed = 0.0
        for arr_s, dur_s in chunks:
            if dur_s <= 0.0:
                continue
            abs_rel = s_rel + arr_s
            if w_start <= abs_rel < obs_end:
                contributed += dur_s
                offset = abs_rel - w_start
                m_idx = int(offset // 60.0)
                if m_idx < n_full_minutes:
                    minute_audio[m_idx] += dur_s
                else:
                    partial_tail_audio += dur_s
        if contributed > 0.0:
            received_by_phase[phase] += contributed
            if phase != "steady":
                cross_boundary_requests += 1

    received_audio_s = sum(received_by_phase.values())

    # 2. Completed inside [w_start, obs_end)
    completed_ok = []
    for r in ok_all:
        e_rel = float(r["_ended_rel_s_raw"]) if "_ended_rel_s_raw" in r else float(r["ended_rel_s"])
        if w_start <= e_rel < obs_end:
            completed_ok.append(r)
    completed_audio_s = sum(float(r.get("audio_duration_s") or 0.0) for r in completed_ok)

    # 3. Contained inside [w_start, w_end) (legacy v2 definition)
    contained_recs = [r for r in records if r.get("phase") == "steady"]
    contained_ok = [r for r in contained_recs if r.get("valid_audio")]
    contained_audio_s = sum(float(r.get("audio_duration_s") or 0.0) for r in contained_ok)

    # 4. Initiated inside [w_start, obs_end), tracked through completion (no survivor bias)
    initiated_recs = []
    for r in records:
        s_rel = float(r["_started_rel_s_raw"]) if "_started_rel_s_raw" in r else float(r["started_rel_s"])
        if w_start <= s_rel < obs_end:
            initiated_recs.append(r)
    initiated_ok = [r for r in initiated_recs if r.get("valid_audio")]

    def _safe_rtfx(audio_s: float, denom_s: float) -> float | None:
        return round(audio_s / denom_s, 3) if denom_s > 0.0 else None

    per_minute_received_rtfx = [round(a / 60.0, 3) for a in minute_audio]
    partial_final_minute = (
        {
            "duration_s": round(partial_tail_s, 3),
            "received_audio_s": round(partial_tail_audio, 3),
            "received_rtfx": _safe_rtfx(partial_tail_audio, partial_tail_s),
        }
        if partial_tail_s > 0.5
        else None
    )

    samples = in_flight_samples or []
    steady_if_vals = [float(val) for t_rel, val in samples if w_start <= t_rel <= obs_end]
    in_flight_summary = {
        "sample_count": len(steady_if_vals),
        "min": int(min(steady_if_vals)) if steady_if_vals else 0,
        "mean": round(sum(steady_if_vals) / len(steady_if_vals), 3) if steady_if_vals else 0.0,
        "p50": _pct(steady_if_vals, 50),
        "p95": _pct(steady_if_vals, 95),
        "max": int(max(steady_if_vals)) if steady_if_vals else 0,
        "pct_at_target_concurrency": (
            round(sum(1 for v in steady_if_vals if v >= concurrency) / len(steady_if_vals), 4)
            if steady_if_vals
            else 0.0
        ),
    }

    initiated_summary = _summarize_latency_cohort(initiated_recs)
    contained_summary = _summarize_latency_cohort(contained_recs)

    throughput_summary = {
        "metric_scope_note": (
            "Client-side HTTP streaming audio arrival rate (received_audio_rtfx); "
            "not internal GPU kernel decode rate."
        ),
        "window_s": [round(w_start, 3), round(obs_end, 3)],
        "target_window_s": round(float(target_duration_s), 3),
        "actual_window_s": round(actual_window_s, 3),
        "window_complete": window_complete,
        "drain_s": drain_s,
        "cross_boundary_contributing_requests": cross_boundary_requests,
        "window_audio_by_phase_s": {
            "warmup": round(received_by_phase.get("warmup", 0.0), 3),
            "steady": round(received_by_phase.get("steady", 0.0), 3),
            "drain": round(received_by_phase.get("drain", 0.0), 3),
        },
        "received_audio_s": round(received_audio_s, 3),
        "received_audio_rtfx": _safe_rtfx(received_audio_s, actual_window_s),
        "completed_valid_requests": len(completed_ok),
        "completed_audio_s": round(completed_audio_s, 3),
        "completed_rtfx": _safe_rtfx(completed_audio_s, actual_window_s),
        "contained_valid_requests": len(contained_ok),
        "contained_audio_s": round(contained_audio_s, 3),
        "contained_rtfx_legacy": _safe_rtfx(contained_audio_s, actual_window_s),
        "end_to_end_audio_s": round(total_audio_all_s, 3),
        "end_to_end_wall_s": round(float(actual_wall_s), 3),
        "end_to_end_rtfx": _safe_rtfx(total_audio_all_s, float(actual_wall_s)),
        "per_minute_received_rtfx": per_minute_received_rtfx,
        "partial_final_minute": partial_final_minute,
    }

    steady_window_summary = {
        "window_complete": window_complete,
        "warmup_requests": sum(1 for r in records if r.get("phase") == "warmup"),
        "steady_requests": len(contained_recs),
        "steady_valid_audio": len(contained_ok),
        "steady_failed": len(contained_recs) - len(contained_ok),
        "initiated_in_window_requests": len(initiated_recs),
        "initiated_in_window_valid_audio": len(initiated_ok),
        "initiated_in_window_failed": len(initiated_recs) - len(initiated_ok),
        "drain_requests": sum(1 for r in records if r.get("phase") == "drain"),
        "drain_s": drain_s,
        "steady_window_s": round(actual_window_s, 3),
        "steady_audio_s": round(contained_audio_s, 3),
        "received_audio_s": round(received_audio_s, 3),
        "received_audio_rtfx": _safe_rtfx(received_audio_s, actual_window_s),
        "completed_rtfx": _safe_rtfx(completed_audio_s, actual_window_s),
        "steady_throughput_rps": (
            round(len(completed_ok) / actual_window_s, 4) if actual_window_s > 0.0 else None
        ),
        "steady_audio_rtfx": _safe_rtfx(contained_audio_s, actual_window_s),
        "window_audio_by_phase_s": throughput_summary["window_audio_by_phase_s"],
        "per_minute_received_rtfx": per_minute_received_rtfx,
        "first_valid_audio_ms": initiated_summary["first_valid_audio_ms"],
        "playback_start_ms": initiated_summary["playback_start_ms"],
        "rtf": initiated_summary["rtf"],
        "underrun_request_rate": initiated_summary["underrun_request_rate"],
        "worst_request_total_gap_ms": initiated_summary["worst_request_total_gap_ms"],
        "max_single_gap_ms": initiated_summary["max_single_gap_ms"],
        "requests_with_stall_gt_1000ms": initiated_summary["requests_with_stall_gt_1000ms"],
        "in_flight": in_flight_summary,
    }

    return {
        "throughput_accounting": throughput_summary,
        "steady_window_summary": steady_window_summary,
        "initiated_in_window_summary": initiated_summary,
        "contained_in_window_summary": contained_summary,
        "buffer_replay_initiated": replay_cohort_buffers(initiated_ok, buffers_ms=buffers_ms),
        "buffer_replay_contained": replay_cohort_buffers(contained_ok, buffers_ms=buffers_ms),
    }


async def run_sustained_tts(
    *,
    base_url: str,
    model: str,
    engine: str,
    model_revision: str,
    manifest_path: Path,
    concurrency: int,
    duration_s: float,
    response_format: str,
    sample_rate: int,
    startup_buffer_ms: float,
    stream_format: str | None,
    task_type: str | None,
    seed: int | None,
    timeout_s: float,
    gpu_monitor: bool,
    gpu_index: str,
    out_dir: Path,
    warmup_s: float = 0.0,
    start_offset: int = 0,
    max_requests: int | None = None,
    save_sample_wavs: int = 0,
    max_consecutive_failures: int = 20,
    simulated_watermark: bool = False,
) -> dict[str, Any]:
    raw_manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = _sha256_bytes(raw_manifest_bytes)
    prompts = [
        json.loads(line)
        for line in raw_manifest_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    if not prompts:
        raise ValueError(f"Empty manifest: {manifest_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_used_path = out_dir / "manifest_used.jsonl"
    manifest_used_path.write_bytes(raw_manifest_bytes)
    wav_dir = out_dir / "sample_wavs"
    if save_sample_wavs > 0:
        wav_dir.mkdir(parents=True, exist_ok=True)
    url = f"{base_url.rstrip('/')}/v1/audio/speech"
    bytes_per_sec = sample_rate * 2

    mon = (
        AsyncGpuMonitor(
            out_dir / "gpu_telemetry.jsonl",
            experiment_id=out_dir.name,
            phase="steady",
            gpu_index=gpu_index,
            interval_s=2.0,
        )
        if gpu_monitor
        else None
    )
    if mon is not None:
        await mon.__aenter__()

    t_start = time.monotonic()
    t_steady_start = t_start + max(0.0, warmup_s)
    t_deadline = t_steady_start + duration_s
    started_utc = datetime.now(timezone.utc).isoformat()

    records: list[dict[str, Any]] = []
    in_flight_samples: list[tuple[float, int]] = []
    saved_wav_hashes: dict[str, str] = {}
    in_flight = 0
    saved_wavs = 0
    req_counter = 0
    consec_fail = 0
    abort_reason: str | None = None
    stop_sampling = False
    lock = asyncio.Lock()

    async def sample_in_flight() -> None:
        while not stop_sampling:
            now_rel = time.monotonic() - t_start
            in_flight_samples.append((now_rel, in_flight))
            await asyncio.sleep(0.5)

    sampler_task = asyncio.create_task(sample_in_flight())

    connector = aiohttp.TCPConnector(
        limit=max(concurrency * 2, 64), limit_per_host=max(concurrency * 2, 64)
    )
    client_timeout = aiohttp.ClientTimeout(total=timeout_s)

    async with aiohttp.ClientSession(connector=connector, timeout=client_timeout) as session:

        async def worker(wid: int) -> None:
            nonlocal req_counter, consec_fail, abort_reason, in_flight, saved_wavs
            while time.monotonic() < t_deadline and abort_reason is None:
                async with lock:
                    if max_requests is not None and req_counter >= max_requests:
                        break
                    idx = req_counter
                    req_counter += 1
                    in_flight += 1
                    if_start = in_flight
                item = prompts[(idx + start_offset) % len(prompts)]
                payload: dict[str, Any] = {
                    "model": model,
                    "input": item["text"],
                    "response_format": response_format,
                    "stream": True,
                }
                if item.get("voice"):
                    payload["voice"] = item["voice"]
                if item.get("instructions"):
                    payload["instructions"] = item["instructions"]
                if item.get("language"):
                    payload["language"] = item["language"]
                if stream_format:
                    payload["stream_format"] = stream_format
                eff_tt = task_type or item.get("task_type") or item.get("variant")
                if eff_tt:
                    payload["task_type"] = eff_tt
                if seed is not None:
                    payload["seed"] = seed

                req_t0 = time.monotonic()
                started_rel_s = req_t0 - t_start
                minute_bucket = int(started_rel_s // 60.0)
                chunk_events: list[tuple[float, float]] = []
                raw_chunks: list[bytes] = []
                valid_audio = False
                wav_b: bytes | None = None
                err: str | None = None
                http_status: int | None = None

                try:
                    async with session.post(url, json=payload) as resp:
                        http_status = resp.status
                        if resp.status != 200:
                            err = f"HTTP {resp.status}: {(await resp.text())[:160]}"
                        else:
                            pending = b""
                            async for chunk in resp.content.iter_any():
                                if not chunk:
                                    continue
                                now_s = time.monotonic() - req_t0
                                data = pending + chunk
                                usable = (len(data) // 2) * 2
                                pending = data[usable:]
                                frame_bytes = data[:usable]
                                if frame_bytes:
                                    raw_chunks.append(frame_bytes)
                                    chunk_events.append((now_s, len(frame_bytes) / bytes_per_sec))
                            all_pcm = b"".join(raw_chunks)
                            if len(all_pcm) >= 2:
                                wav_b = _pcm_to_wav_bytes(all_pcm, sample_rate=sample_rate)
                                info = validate_wav_bytes(wav_b)
                                valid_audio = bool(info.valid)
                                if not valid_audio:
                                    err = f"invalid_pcm: {info.error}"
                            else:
                                err = "empty_pcm"
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"

                req_t1 = time.monotonic()
                ended_rel_s = req_t1 - t_start
                elapsed_s = req_t1 - req_t0
                pb = evaluate_chunk_playback(chunk_events, startup_buffer_ms=startup_buffer_ms)
                audio_dur = pb["total_audio_s"] if valid_audio else 0.0
                rtf = round(elapsed_s / audio_dur, 4) if audio_dur > 0 else None
                chunk_trace_ms = [
                    [round(t_s * 1000.0, 3), round(d_s * 1000.0, 3)]
                    for t_s, d_s in chunk_events
                ]
                req_phase = (
                    "warmup"
                    if req_t0 < t_steady_start
                    else ("drain" if req_t1 > t_deadline else "steady")
                )

                async with lock:
                    in_flight -= 1
                    if_end = in_flight
                    saved_wav_rel = None
                    if (
                        valid_audio
                        and wav_b is not None
                        and saved_wavs < save_sample_wavs
                        and req_t0 >= t_steady_start
                    ):
                        wname = f"sample_{saved_wavs:02d}_{item.get('id', idx)}.wav"
                        (wav_dir / wname).write_bytes(wav_b)
                        saved_wav_rel = f"sample_wavs/{wname}"
                        saved_wav_hashes[saved_wav_rel] = _sha256_bytes(wav_b)
                        saved_wavs += 1
                    rec = {
                        "seq": idx,
                        "worker": wid,
                        "phase": req_phase,
                        "minute_bucket": minute_bucket,
                        "prompt_id": item.get("id"),
                        "lang": item.get("lang"),
                        "started_rel_s": round(started_rel_s, 6),
                        "ended_rel_s": round(ended_rel_s, 6),
                        "_started_rel_s_raw": started_rel_s,
                        "_ended_rel_s_raw": ended_rel_s,
                        "_chunk_events_raw": chunk_events,
                        "in_flight_at_start": if_start,
                        "in_flight_at_end": if_end,
                        "http_status": http_status,
                        "valid_audio": valid_audio,
                        "error": err,
                        "elapsed_ms": round(elapsed_s * 1000.0, 3),
                        "first_valid_audio_ms": pb["first_valid_audio_ms"],
                        "playback_start_ms": pb["playback_start_ms"],
                        "audio_duration_s": audio_dur,
                        "rtf": rtf,
                        "had_underrun": pb["had_underrun"],
                        "underrun_events": pb["underrun_events"],
                        "underrun_total_ms": pb["underrun_total_ms"],
                        "max_single_gap_ms": pb["max_single_gap_ms"],
                        "first_underrun_chunk_idx": pb["first_underrun_chunk_idx"],
                        "chunk_count": len(chunk_trace_ms),
                        "chunk_trace_ms": chunk_trace_ms,
                        "saved_wav": saved_wav_rel,
                    }
                    records.append(rec)
                    if valid_audio:
                        consec_fail = 0
                    else:
                        consec_fail += 1
                        if consec_fail >= max_consecutive_failures and abort_reason is None:
                            abort_reason = f"aborted_after_{consec_fail}_consecutive_failures"

        await asyncio.gather(*(worker(i) for i in range(concurrency)))

    stop_sampling = True
    sampler_task.cancel()
    try:
        await sampler_task
    except asyncio.CancelledError:
        pass

    wall_s = time.monotonic() - t_start
    gpu_summary = None
    if mon is not None:
        await mon.__aexit__(None, None, None)
        gpu_summary = mon.summary()

    if save_sample_wavs > 0:
        (out_dir / "sample_wavs_sha256.json").write_text(
            json.dumps(saved_wav_hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    # Aggregate per-minute buckets (by request start minute, legacy diagnostic)
    by_min: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_min[int(r["minute_bucket"])].append(r)

    minute_series: list[dict[str, Any]] = []
    for m in sorted(by_min):
        rows = by_min[m]
        ok_rows = [r for r in rows if r["valid_audio"]]
        ttfas = [r["first_valid_audio_ms"] for r in ok_rows if r["first_valid_audio_ms"] is not None]
        rtfs = [r["rtf"] for r in ok_rows if r["rtf"] is not None]
        underruns = sum(1 for r in ok_rows if r["had_underrun"])
        minute_series.append(
            {
                "minute": m,
                "total_requests": len(rows),
                "valid_audio": len(ok_rows),
                "failed": len(rows) - len(ok_rows),
                "req_per_min": len(ok_rows),
                "audio_s_generated": round(sum(r["audio_duration_s"] for r in ok_rows), 2),
                "ttfa_p50_ms": _pct(ttfas, 50),
                "ttfa_p95_ms": _pct(ttfas, 95),
                "rtf_p50": _pct(rtfs, 50),
                "underrun_rate": round(underruns / len(ok_rows), 4) if ok_rows else None,
            }
        )

    ok_all = [r for r in records if r["valid_audio"]]
    ttfa_all = [r["first_valid_audio_ms"] for r in ok_all if r["first_valid_audio_ms"] is not None]
    pb_all = [r["playback_start_ms"] for r in ok_all if r["playback_start_ms"] is not None]
    rtf_all = [r["rtf"] for r in ok_all if r["rtf"] is not None]
    total_audio_s = round(sum(r["audio_duration_s"] for r in ok_all), 3)

    window_metrics = compute_sustained_window_metrics(
        records,
        warmup_s=warmup_s,
        target_duration_s=duration_s,
        actual_wall_s=wall_s,
        concurrency=concurrency,
        in_flight_samples=in_flight_samples,
        abort_reason=abort_reason,
    )

    report = {
        "schema": "rocm-omni-bench.tts_sustained_steady.v3",
        "run_uuid": str(uuid.uuid4()),
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "simulated_watermark": simulated_watermark,
        "engine": engine,
        "model": model,
        "model_revision": model_revision,
        "config": {
            "concurrency": concurrency,
            "warmup_s": warmup_s,
            "target_duration_s": duration_s,
            "start_offset": start_offset,
            "max_requests": max_requests,
            "actual_wall_s": round(wall_s, 3),
            "steady_window_s": window_metrics["throughput_accounting"]["actual_window_s"],
            "response_format": response_format,
            "sample_rate": sample_rate,
            "startup_buffer_ms": startup_buffer_ms,
            "stream_format": stream_format,
            "task_type": task_type,
            "seed": seed,
            "manifest": str(manifest_path),
            "manifest_used": str(manifest_used_path),
            "manifest_sha256": manifest_sha256,
            "saved_wav_count": len(saved_wav_hashes),
            "records_chunk_trace_ms": True,
        },
        "abort_reason": abort_reason,
        "summary": {
            "total": len(records),
            "valid_audio": len(ok_all),
            "failed": len(records) - len(ok_all),
            "failure_rate": round((len(records) - len(ok_all)) / len(records), 4) if records else 1.0,
            "throughput_rps": round(len(ok_all) / wall_s, 4) if wall_s > 0 else 0.0,
            "total_audio_s": total_audio_s,
            "rtfx": round(total_audio_s / wall_s, 3) if wall_s > 0 else 0.0,
            "first_valid_audio_ms": _dist(ttfa_all),
            "playback_start_ms": _dist(pb_all),
            "rtf": _dist(rtf_all),
            "underrun_request_rate": (
                round(sum(1 for r in ok_all if r["had_underrun"]) / len(ok_all), 4)
                if ok_all
                else None
            ),
        },
        "throughput_accounting": window_metrics["throughput_accounting"],
        "steady_window_summary": window_metrics["steady_window_summary"],
        "initiated_in_window_summary": window_metrics["initiated_in_window_summary"],
        "contained_in_window_summary": window_metrics["contained_in_window_summary"],
        "buffer_replay_steady": window_metrics["buffer_replay_initiated"],
        "buffer_replay_contained": window_metrics["buffer_replay_contained"],
        "gpu_summary": gpu_summary,
        "minute_series": minute_series,
    }
    (out_dir / "tts_steady_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (out_dir / "tts_steady_requests.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            fh.write(json.dumps(clean, ensure_ascii=False) + "\n")
    print(json.dumps(report["throughput_accounting"], indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sustained steady-state TTS playback benchmark.")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model-revision", required=True)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--warmup-s", type=float, default=0.0)
    ap.add_argument("--duration-s", type=float, default=1800.0)
    ap.add_argument("--start-offset", type=int, default=0)
    ap.add_argument("--max-requests", type=int, default=None)
    ap.add_argument("--save-sample-wavs", type=int, default=0)
    ap.add_argument("--response-format", default="pcm")
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--startup-buffer-ms", type=float, default=200.0)
    ap.add_argument("--stream-format", default=None)
    ap.add_argument("--task-type", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout-s", type=float, default=180.0)
    ap.add_argument("--gpu-monitor", action="store_true")
    ap.add_argument("--gpu-index", default="auto")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--simulated-watermark", action="store_true")
    args = ap.parse_args(argv)

    rep = asyncio.run(
        run_sustained_tts(
            base_url=args.base_url,
            model=args.model,
            engine=args.engine,
            model_revision=args.model_revision,
            manifest_path=args.manifest,
            concurrency=args.concurrency,
            warmup_s=args.warmup_s,
            duration_s=args.duration_s,
            start_offset=args.start_offset,
            max_requests=args.max_requests,
            save_sample_wavs=args.save_sample_wavs,
            response_format=args.response_format,
            sample_rate=args.sample_rate,
            startup_buffer_ms=args.startup_buffer_ms,
            stream_format=args.stream_format,
            task_type=args.task_type,
            seed=args.seed,
            timeout_s=args.timeout_s,
            gpu_monitor=args.gpu_monitor,
            gpu_index=args.gpu_index,
            out_dir=args.out_dir,
            simulated_watermark=args.simulated_watermark,
        )
    )
    if rep["abort_reason"] is not None or rep["summary"]["valid_audio"] == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

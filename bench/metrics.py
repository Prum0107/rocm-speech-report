"""Pure-Python ASR, diarization, TTS, and latency metrics."""

from __future__ import annotations

import io
import math
import re
import sys
import unicodedata
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

# Matches optional leading timestamp like [0.00] followed by speaker tag like [S01] or [SPEAKER_00].
_INLINE_SPEAKER_RE = re.compile(
    r"(?:\[(?P<start>\d+(?:\.\d+)?)\])?\s*\[(?P<speaker>S\d+|SPEAKER_\d+)\]\s*",
    re.IGNORECASE,
)
_TRAILING_TS_RE = re.compile(r"\s*\[(?P<end>\d+(?:\.\d+)?)\]\s*$")
_SEG_SPEAKER_PREFIX_RE = re.compile(
    r"^\s*\[(?P<speaker>S\d+|SPEAKER_\d+)\]\s*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ErrorRateResult:
    metric: str
    rate: float | None
    edits: int
    ref_units: int


@dataclass(frozen=True)
class SpeakerSegment:
    speaker: str
    text: str
    start: float | None = None
    end: float | None = None


@dataclass(frozen=True)
class AudioCheck:
    valid: bool
    duration_s: float | None
    sample_rate: int | None
    channels: int | None
    sampwidth: int | None
    byte_count: int
    error: str | None = None


def normalize_units(text: str, lang: str) -> list[str]:
    """Tokenize text into words (en/default) or characters (zh) without punctuation."""
    chars: list[str] = []
    for ch in text.lower():
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S"):
            chars.append(" ")
        else:
            chars.append(ch)
    cleaned = "".join(chars)
    if lang.lower().startswith("zh"):
        return [ch for ch in cleaned if not ch.isspace()]
    return cleaned.split()


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Levenshtein edit distance in O(min(len(ref), len(hyp))) memory."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, h_tok in enumerate(hyp, start=1):
            cost = 0 if r_tok == h_tok else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_error_rate(pairs: Sequence[tuple[str, str]], lang: str) -> ErrorRateResult:
    """Compute corpus-level micro-averaged WER (default) or CER (zh)."""
    metric = "CER" if lang.lower().startswith("zh") else "WER"
    total_edits = 0
    total_ref_units = 0
    for ref_text, hyp_text in pairs:
        ref_units = normalize_units(ref_text, lang)
        hyp_units = normalize_units(hyp_text, lang)
        total_edits += edit_distance(ref_units, hyp_units)
        total_ref_units += len(ref_units)
    rate = (total_edits / total_ref_units) if total_ref_units > 0 else None
    return ErrorRateResult(
        metric=metric,
        rate=rate,
        edits=total_edits,
        ref_units=total_ref_units,
    )


def parse_speaker_segments(
    text: str,
    segments: Sequence[dict[str, Any]] | None = None,
) -> list[SpeakerSegment]:
    """Parse speaker-attributed segments from verbose_json segments or inline tags."""
    if segments:
        parsed: list[SpeakerSegment] = []
        for seg in segments:
            seg_text = str(seg.get("text", "")).strip()
            speaker = seg.get("speaker")
            if speaker:
                speaker_id = str(speaker).strip().upper()
                body = _TRAILING_TS_RE.sub("", seg_text).strip()
            else:
                match = _SEG_SPEAKER_PREFIX_RE.match(seg_text)
                if not match:
                    continue
                speaker_id = match.group("speaker").upper()
                body = _TRAILING_TS_RE.sub("", seg_text[match.end() :]).strip()
            if body:
                parsed.append(
                    SpeakerSegment(
                        speaker=speaker_id,
                        text=body,
                        start=seg.get("start"),
                        end=seg.get("end"),
                    )
                )
        if parsed:
            return parsed

    matches = list(_INLINE_SPEAKER_RE.finditer(text))
    if not matches:
        return []

    parsed = []
    for idx, match in enumerate(matches):
        start_pos = match.end()
        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        raw_chunk = text[start_pos:end_pos].strip()
        end_ts: float | None = None
        ts_match = _TRAILING_TS_RE.search(raw_chunk)
        if ts_match:
            end_ts = float(ts_match.group("end"))
            raw_chunk = raw_chunk[: ts_match.start()].strip()
        start_ts = float(match.group("start")) if match.group("start") is not None else None
        if raw_chunk:
            parsed.append(
                SpeakerSegment(
                    speaker=match.group("speaker").upper(),
                    text=raw_chunk,
                    start=start_ts,
                    end=end_ts,
                )
            )
    return parsed


def group_by_speaker(segments: Sequence[SpeakerSegment]) -> dict[str, str]:
    """Concatenate segment text per speaker in chronological order."""
    grouped: dict[str, list[str]] = {}
    for seg in segments:
        grouped.setdefault(seg.speaker, []).append(seg.text)
    return {spk: " ".join(parts) for spk, parts in grouped.items()}


def _hungarian_min_cost(cost: list[list[int]]) -> int:
    """Exact minimum-weight assignment for an n x n integer cost matrix."""
    n = len(cost)
    if n == 0:
        return 0
    u = [0] * (n + 1)
    v = [0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [sys.maxsize] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = sys.maxsize
            j1 = 0
            row = cost[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return -v[0]


def compute_cp_edits(
    ref_speakers: dict[str, str],
    hyp_speakers: dict[str, str],
    lang: str,
) -> tuple[int, int]:
    """Compute minimum-permutation edit distance (cpCER/cpWER numerator & denominator)."""
    ref_seqs = [normalize_units(text, lang) for text in ref_speakers.values()]
    hyp_seqs = [normalize_units(text, lang) for text in hyp_speakers.values()]
    total_ref_units = sum(len(seq) for seq in ref_seqs)

    n = max(len(ref_seqs), len(hyp_seqs))
    if n == 0:
        return 0, 0
    while len(ref_seqs) < n:
        ref_seqs.append([])
    while len(hyp_seqs) < n:
        hyp_seqs.append([])

    cost = [
        [edit_distance(ref_seq, hyp_seq) for hyp_seq in hyp_seqs]
        for ref_seq in ref_seqs
    ]
    return _hungarian_min_cost(cost), total_ref_units


def validate_wav_bytes(data: bytes) -> AudioCheck:
    """Validate RIFF/WAV payload and extract duration and stream parameters."""
    if not data:
        return AudioCheck(False, None, None, None, None, 0, error="empty audio payload")
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            nframes = wf.getnframes()
            if sample_rate <= 0 or nframes <= 0 or channels <= 0 or sampwidth <= 0:
                return AudioCheck(
                    False,
                    0.0,
                    sample_rate,
                    channels,
                    sampwidth,
                    len(data),
                    error="WAV header reports zero frames or invalid format",
                )
            frames = wf.readframes(nframes)
    except (wave.Error, EOFError) as exc:
        return AudioCheck(False, None, None, None, None, len(data), error=f"invalid WAV: {exc}")

    frame_bytes = channels * sampwidth
    expected_pcm_bytes = nframes * frame_bytes
    if not frames:
        return AudioCheck(
            False,
            0.0,
            sample_rate,
            channels,
            sampwidth,
            len(data),
            error="WAV payload contains no audio frames",
        )
    if len(frames) < expected_pcm_bytes or len(frames) % frame_bytes != 0:
        return AudioCheck(
            False,
            None,
            sample_rate,
            channels,
            sampwidth,
            len(data),
            error=(
                f"truncated WAV payload: header declares {expected_pcm_bytes} PCM bytes "
                f"({nframes} frames), got {len(frames)} bytes"
            ),
        )
    return AudioCheck(
        valid=True,
        duration_s=nframes / sample_rate,
        sample_rate=sample_rate,
        channels=channels,
        sampwidth=sampwidth,
        byte_count=len(data),
    )


def validate_pcm_bytes(
    data: bytes,
    sample_rate: int,
    channels: int = 1,
    sampwidth: int = 2,
) -> AudioCheck:
    """Validate raw PCM payload alignment and compute audio duration."""
    if not data:
        return AudioCheck(
            False, None, sample_rate, channels, sampwidth, 0, error="empty PCM payload"
        )
    frame_bytes = channels * sampwidth
    if len(data) % frame_bytes != 0:
        return AudioCheck(
            False,
            None,
            sample_rate,
            channels,
            sampwidth,
            len(data),
            error=f"PCM byte count {len(data)} is not aligned to {frame_bytes}-byte frames",
        )
    nframes = len(data) // frame_bytes
    return AudioCheck(
        valid=True,
        duration_s=nframes / sample_rate,
        sample_rate=sample_rate,
        channels=channels,
        sampwidth=sampwidth,
        byte_count=len(data),
    )


def percentile(values: Sequence[float], p: float) -> float:
    """Linearly interpolated percentile (p in [0, 100]) on a non-empty sequence."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize_series(values: Sequence[float]) -> dict[str, float] | None:
    """Return mean, p50, and p95 summary statistics for a numeric series."""
    if not values:
        return None
    return {
        "mean": round(sum(values) / len(values), 6),
        "p50": round(percentile(values, 50.0), 6),
        "p95": round(percentile(values, 95.0), 6),
    }

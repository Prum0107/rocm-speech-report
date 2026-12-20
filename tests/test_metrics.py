"""Unit tests for WER/CER, diarization parsing, cpCER, audio validation, and stats."""

from __future__ import annotations

import io
import wave

import pytest

from bench.metrics import (
    compute_cp_edits,
    compute_error_rate,
    group_by_speaker,
    parse_speaker_segments,
    percentile,
    validate_pcm_bytes,
    validate_wav_bytes,
)


def _make_wav_bytes(sample_rate: int = 24000, duration_s: float = 0.5) -> bytes:
    buf = io.BytesIO()
    nframes = int(sample_rate * duration_s)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * nframes)
    return buf.getvalue()


def test_wer_and_cer_strip_punctuation_and_compute_micro_average() -> None:
    en = compute_error_rate(
        [
            ("Today is a sunny morning, and it works!", "today is a sunny morning and it works"),
            ("How many cars are there?", "How many cats are there"),
        ],
        lang="en",
    )
    assert en.metric == "WER"
    assert en.edits == 1
    assert en.ref_units == 13
    assert en.rate == pytest.approx(1 / 13)

    zh = compute_error_rate(
        [
            (
                "今天天气非常晴朗，语音合成服务正在稳定运行。",
                "今天天气非常晴朗。语音合成服务正在稳定运行。",
            )
        ],
        lang="zh",
    )
    assert zh.metric == "CER"
    assert zh.edits == 0
    assert zh.ref_units == 20
    assert zh.rate == 0.0


def test_parse_speaker_segments_handles_moss_td_inline_and_verbose_json() -> None:
    inline = (
        "[0.00][S01] Hi David. I missed class.[4.67] "
        "[9.68][S02] Sure, no problem.[16.62] "
        "[17.36][S01] Thank you.[20.84]"
    )
    segs = parse_speaker_segments(inline)
    assert [(s.speaker, s.text, s.start, s.end) for s in segs] == [
        ("S01", "Hi David. I missed class.", 0.0, 4.67),
        ("S02", "Sure, no problem.", 9.68, 16.62),
        ("S01", "Thank you.", 17.36, 20.84),
    ]
    assert group_by_speaker(segs) == {
        "S01": "Hi David. I missed class. Thank you.",
        "S02": "Sure, no problem.",
    }

    verbose_segs = [
        {"id": 0, "start": 0.0, "end": 4.67, "text": "[S01]Hi David."},
        {"id": 1, "start": 9.68, "end": 16.62, "text": "[S02]Sure, no problem."},
    ]
    parsed_verbose = parse_speaker_segments("", verbose_segs)
    assert [(s.speaker, s.text) for s in parsed_verbose] == [
        ("S01", "Hi David."),
        ("S02", "Sure, no problem."),
    ]

    assert parse_speaker_segments("plain transcript without speaker tags") == []


def test_cp_edits_is_speaker_permutation_invariant_and_penalizes_merges() -> None:
    ref = {"S01": "你好世界", "S02": "今天天气很好"}
    swapped_hyp = {"S02": "你好世界", "S01": "今天天气很好"}
    edits, units = compute_cp_edits(ref, swapped_hyp, lang="zh")
    assert edits == 0
    assert units == 10

    merged_hyp = {"S01": "你好世界今天天气很好"}
    edits_merged, units_merged = compute_cp_edits(ref, merged_hyp, lang="zh")
    assert units_merged == 10
    # Pairing S02 (6 chars) with merged (10 chars) costs 4 + unmatched S01 (4 chars) = 8 edits.
    assert edits_merged == 8


def test_wav_and_pcm_validation() -> None:
    wav_ok = validate_wav_bytes(_make_wav_bytes(sample_rate=24000, duration_s=1.25))
    assert wav_ok.valid is True
    assert wav_ok.sample_rate == 24000
    assert wav_ok.duration_s == pytest.approx(1.25)

    assert validate_wav_bytes(b"not a wav file").valid is False
    assert validate_wav_bytes(_make_wav_bytes(duration_s=0.0)).valid is False

    # Header declares 0.5s (12000 frames / 24000 PCM bytes), but audio data is missing or truncated.
    full_wav = _make_wav_bytes(sample_rate=24000, duration_s=0.5)
    header_only_wav = full_wav[:44]
    header_only_check = validate_wav_bytes(header_only_wav)
    assert header_only_check.valid is False
    assert "no audio frames" in (header_only_check.error or "")

    truncated_wav = full_wav[:44 + 1000]
    truncated_check = validate_wav_bytes(truncated_wav)
    assert truncated_check.valid is False
    assert "truncated WAV" in (truncated_check.error or "")

    pcm_ok = validate_pcm_bytes(b"\x00\x00" * 12000, sample_rate=24000)
    assert pcm_ok.valid is True
    assert pcm_ok.duration_s == pytest.approx(0.5)

    assert validate_pcm_bytes(b"\x00\x00\x00", sample_rate=24000).valid is False
    assert validate_pcm_bytes(b"", sample_rate=24000).valid is False


def test_percentile_interpolation() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(values, 50.0) == pytest.approx(3.0)
    assert percentile(values, 95.0) == pytest.approx(4.8)
    assert percentile([42.0], 95.0) == pytest.approx(42.0)

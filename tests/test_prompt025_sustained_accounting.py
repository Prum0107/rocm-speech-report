"""Prompt 025 regression tests for cross-boundary sustained TTS throughput accounting.

Covers:
1. Requests crossing BOTH warmup and drain boundaries (client-received PCM audio inside
   [warmup_s, warmup_s + target_duration_s) vs legacy contained, completed, end_to_end,
   and initiated_in_window latency without fast-request survivor bias).
2. Zero fully-contained requests inside the steady window while valid audio chunks still
   arrive from boundary-crossing requests — verifying NO silent fallback to full-run data.
3. Failed requests and early abort (`abort_reason != None`, incomplete window) — verifying
   failed requests are excluded from received audio throughput and `window_complete` is False.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.campaign.w7900d.run_tts_sustained_steady import (  # noqa: E402
    compute_sustained_window_metrics,
)


def _rec(
    *,
    seq: int,
    phase: str,
    started: float,
    ended: float,
    chunks_ms: list[list[float]],
    valid: bool = True,
    lang: str = "en",
    ttfa_ms: float | None = 100.0,
    pb_ms: float | None = 250.0,
    rtf: float | None = 0.8,
    had_underrun: bool = False,
    ur_total_ms: float = 0.0,
    max_single_ms: float = 0.0,
) -> dict:
    dur_s = round(sum(d for _, d in chunks_ms) / 1000.0, 4) if valid else 0.0
    return {
        "seq": seq,
        "worker": seq % 2,
        "phase": phase,
        "prompt_id": f"p_{seq}",
        "lang": lang,
        "started_rel_s": started,
        "ended_rel_s": ended,
        "valid_audio": valid,
        "error": None if valid else "HTTP 500",
        "first_valid_audio_ms": ttfa_ms if valid else None,
        "playback_start_ms": pb_ms if valid else None,
        "audio_duration_s": dur_s,
        "rtf": rtf if valid else None,
        "had_underrun": had_underrun if valid else False,
        "underrun_total_ms": ur_total_ms if valid else 0.0,
        "max_single_gap_ms": max_single_ms if valid else 0.0,
        "chunk_trace_ms": chunks_ms if valid else [],
    }


def test_cross_boundary_warmup_and_drain_accounting_and_no_survivor_bias() -> None:
    """Window [10.0, 70.0) (60s): warmup & drain crossing requests contribute exact chunks."""
    records = [
        # Warmup-crossing: starts 8s, chunk0 at 9s (out), chunk1 at 12s (in: 4s), ends 15s
        _rec(
            seq=0,
            phase="warmup",
            started=8.0,
            ended=15.0,
            chunks_ms=[[1000.0, 2000.0], [4000.0, 4000.0]],
            lang="en",
        ),
        # Fully contained fast request: starts 20.0s, ends 30.0s, 6.0s audio all inside
        _rec(
            seq=1,
            phase="steady",
            started=20.0,
            ended=30.0,
            chunks_ms=[[200.0, 2000.0], [1000.0, 4000.0]],
            lang="zh",
            pb_ms=200.0,
            rtf=0.5,
        ),
        # Drain-crossing slow request: starts at 60.0s (in window), chunk 0 at 65.0s (inside: 3.0s),
        # chunk 1 at 75.0s (outside: 5.0s), ends at 80.0s. Must be tracked in initiated_in_window!
        _rec(
            seq=2,
            phase="drain",
            started=60.0,
            ended=80.0,
            chunks_ms=[[5000.0, 3000.0], [15000.0, 5000.0]],
            lang="en",
            pb_ms=5000.0,
            rtf=2.5,
            had_underrun=True,
            ur_total_ms=7000.0,
            max_single_ms=7000.0,
        ),
    ]
    res = compute_sustained_window_metrics(
        records,
        warmup_s=10.0,
        target_duration_s=60.0,
        actual_wall_s=80.0,
        concurrency=2,
    )
    ta = res["throughput_accounting"]
    assert ta["window_complete"] is True
    assert ta["actual_window_s"] == 60.0
    assert ta["drain_s"] == 10.0
    assert ta["window_audio_by_phase_s"] == {"warmup": 4.0, "steady": 6.0, "drain": 3.0}
    assert ta["received_audio_s"] == 13.0
    assert ta["received_audio_rtfx"] == round(13.0 / 60.0, 3)
    # Completed inside [10, 70): seq 0 (6.0s) + seq 1 (6.0s) = 12.0s
    assert ta["completed_audio_s"] == 12.0
    assert ta["completed_rtfx"] == round(12.0 / 60.0, 3)
    # Legacy contained: seq 1 only (6.0s)
    assert ta["contained_audio_s"] == 6.0
    assert ta["contained_rtfx_legacy"] == 0.1
    # End-to-end: (6 + 6 + 8) / 80 = 0.25
    assert ta["end_to_end_audio_s"] == 20.0
    assert ta["end_to_end_rtfx"] == 0.25
    assert ta["per_minute_received_rtfx"] == [round(13.0 / 60.0, 3)]

    # Initiated in window must include seq 1 (fast) AND seq 2 (slow drain-crossing).
    init = res["initiated_in_window_summary"]
    assert init["valid_audio"] == 2
    assert init["rtf"]["max"] == 2.5
    assert init["requests_with_stall_gt_1000ms"] == 1
    assert init["lang_counts"] == {"en": 1, "zh": 1}


def test_zero_contained_requests_does_not_fallback_to_full_run() -> None:
    """Zero phase=steady requests, yet chunks arrive in [10, 70); contained replay must stay n=0."""
    records = [
        # Started in warmup (5s), finishes in drain (75s), delivers 12s audio inside [10, 70)
        _rec(
            seq=0,
            phase="warmup",
            started=5.0,
            ended=75.0,
            chunks_ms=[[10000.0, 6000.0], [30000.0, 6000.0]],
        ),
    ]
    res = compute_sustained_window_metrics(
        records,
        warmup_s=10.0,
        target_duration_s=60.0,
        actual_wall_s=75.0,
        concurrency=1,
    )
    ta = res["throughput_accounting"]
    assert ta["contained_valid_requests"] == 0
    assert ta["contained_rtfx_legacy"] == 0.0
    assert ta["received_audio_s"] == 12.0
    assert ta["received_audio_rtfx"] == 0.2
    # Strictly no silent fallback to ok_all for contained OR initiated cohorts!
    assert res["contained_in_window_summary"]["valid_audio"] == 0
    assert res["contained_in_window_summary"]["rtf"]["p50"] is None
    assert res["buffer_replay_contained"]["200ms"]["n"] == 0
    assert res["buffer_replay_contained"]["200ms"]["any_underrun_rate"] is None
    assert res["buffer_replay_initiated"]["200ms"]["n"] == 0


def test_failed_requests_and_early_abort_mark_incomplete_window() -> None:
    """Aborted run before target window end sets window_complete=False and excludes failed."""
    records = [
        _rec(
            seq=0,
            phase="steady",
            started=12.0,
            ended=20.0,
            chunks_ms=[[500.0, 4000.0]],
            valid=True,
        ),
        _rec(
            seq=1,
            phase="steady",
            started=15.0,
            ended=25.0,
            chunks_ms=[[500.0, 9000.0]],  # must be ignored since valid=False
            valid=False,
        ),
    ]
    res = compute_sustained_window_metrics(
        records,
        warmup_s=10.0,
        target_duration_s=60.0,
        actual_wall_s=30.0,
        concurrency=2,
        abort_reason="aborted_after_20_consecutive_failures",
    )
    ta = res["throughput_accounting"]
    assert ta["window_complete"] is False
    assert ta["actual_window_s"] == 20.0
    assert ta["received_audio_s"] == 4.0
    assert ta["received_audio_rtfx"] == 0.2
    assert res["initiated_in_window_summary"]["total"] == 2
    assert res["initiated_in_window_summary"]["failed"] == 1
    assert res["initiated_in_window_summary"]["failure_rate"] == 0.5

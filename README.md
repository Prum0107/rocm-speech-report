# Streaming speech on AMD ROCm

**Why did 63 of 73 replies stall in playback simulation when every request succeeded?**

We ran Qwen3-TTS on a single 48 GB AMD Radeon PRO W7900D with SGLang-Omni and vLLM-Omni. We recorded when each audio chunk arrived, then replayed the same responses with six startup buffers. We also checked Whisper transcription accuracy under load.

**[Read the report](reports/w7900d-2026-12-20/W7900D.en.md) · [阅读中文报告](reports/w7900d-2026-12-20/W7900D.md)**

[Interactive HTML](reports/w7900d-2026-12-20/W7900D.en.html) · [中文交互版](reports/w7900d-2026-12-20/W7900D.html) · [Summary CSV](reports/w7900d-2026-12-20/W7900D.csv) · [Reproduction guide](reports/w7900d-2026-12-20/REPRODUCE.md)

Download either HTML file and open it in a browser. Both work offline and include the CSV. Try **four concurrent requests** and switch from **400 ms to 600 ms**.

## What changed when we waited for one more chunk?

![At four concurrent requests, raising the SGLang-Omni startup buffer from 400 to 600 ms reduced responses with a gap longer than 100 ms from 88 to 2 out of 303. Median playback start rose from 616 to 1,239 ms.](reports/w7900d-2026-12-20/buffer-tradeoff.png)

On SGLang-Omni, the first three chunks typically held 560 ms of audio. A 600 ms threshold made the player wait for chunk four. That extra wait cut the number of responses with **any gap** from 294 to 3. Counting only responses with **a single gap over 100 ms** gives 88 and 2. Both comparisons use the same 303 requests. [How we counted gaps](reports/w7900d-2026-12-20/REPRODUCE.md#replay-check).

## What we learned

- **Streaming.** With eight requests in flight, vLLM-Omni 0.30.0 delivered 3.44 seconds of audio per second across all streams in a three-minute repeat run. All 73 requests returned valid audio. With 600 ms of startup buffering, 63 responses stalled in replay.
- **GPU memory.** With three requests in flight, observed peak usage was 16.5 GiB for vLLM-Omni and 42.2 GiB for SGLang-Omni. These numbers include memory reserved by each configuration.
- **Transcription.** On 650 English clips, five transcripts accounted for 76.5% of word errors at eight concurrent requests with **native vLLM 0.19.0**. This Whisper result belongs to a separate engine and workload.

## Scope and reproduction

This repository accompanies a **December 2026 technical report**. Results describe the tested builds on W7900D with ROCm 7.2.4. Playback estimates come from recorded client-side arrival times. We did not test physical audio output, wide-area network jitter or subjective voice quality.

[Measurement script](scripts/campaign/w7900d/run_tts_sustained_steady.py) · [Playback calculation](scripts/campaign/batch2/tts_playback_bench.py) · [MIT license](LICENSE)

The [guide](reports/w7900d-2026-12-20/REPRODUCE.md) lists the inputs and historical dependencies needed for a comparable run. We publish aggregate data and measurement code. Raw recordings, request text, private traces and model weights are excluded. The original benchmark CLI retains the name `rocm-omni-bench` for compatibility.

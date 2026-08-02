"""
latency_benchmark.py — Day 23

Measures the thing that actually matters for a voice UI: time-to-first-audio (TTFA),
not total synthesis time. Run standalone:

    python latency_benchmark.py

or import `compare()` from main.py's /tts/benchmark endpoint.

Two conditions:
  A) NON-STREAMING  — call synthesize_full(), which blocks until the entire
     utterance is generated, then measure time until that single blob is ready.
  B) STREAMING      — call synthesize_stream(), and measure time to the FIRST
     chunk yielded, plus total time as a sanity check that total cost didn't
     regress.

Fill in the ACTUAL numbers you measure locally in README_Day23.md — the ones
printed here depend entirely on your CPU/GPU, so don't hardcode results without
running this on your machine.
"""

import time
import statistics
from tts_services import XTTSService

SAMPLE_TEXT = (
    "Based on the retrieved context, the Pakistan Nursing and Midwifery "
    "Council Act outlines the registration requirements for practicing "
    "nurses across the country."
)


def measure_non_streaming(tts: XTTSService, text: str) -> float:
    t0 = time.time()
    tts.synthesize_full(text)
    return time.time() - t0


def measure_streaming_ttfa(tts: XTTSService, text: str) -> tuple[float, float]:
    t0 = time.time()
    ttfa = None
    total = 0
    for chunk in tts.synthesize_stream(text):
        if ttfa is None:
            ttfa = time.time() - t0
        total += len(chunk)
    t_total = time.time() - t0
    return ttfa, t_total


def compare(tts: XTTSService, text: str = SAMPLE_TEXT, runs: int = 3) -> dict:
    non_stream_times = [measure_non_streaming(tts, text) for _ in range(runs)]
    ttfa_times, stream_totals = [], []
    for _ in range(runs):
        ttfa, total = measure_streaming_ttfa(tts, text)
        ttfa_times.append(ttfa)
        stream_totals.append(total)

    return {
        "non_streaming": {
            "time_to_audio_ready_s": round(statistics.mean(non_stream_times), 3),
            "runs": non_stream_times,
        },
        "streaming": {
            "time_to_first_audio_s": round(statistics.mean(ttfa_times), 3),
            "time_to_full_audio_s": round(statistics.mean(stream_totals), 3),
            "ttfa_runs": ttfa_times,
        },
        "ttfa_improvement_s": round(
            statistics.mean(non_stream_times) - statistics.mean(ttfa_times), 3
        ),
    }


if __name__ == "__main__":
    print("Loading XTTS v2 and computing speaker conditioning latents...")
    tts = XTTSService()
    print("Running benchmark (this synthesizes the sample sentence 6x total)...")
    results = compare(tts)
    print("\n--- RESULTS ---")
    print(f"Non-streaming, time until audio ready : {results['non_streaming']['time_to_audio_ready_s']}s")
    print(f"Streaming, time to FIRST audio chunk  : {results['streaming']['time_to_first_audio_s']}s")
    print(f"Streaming, time to full audio done    : {results['streaming']['time_to_full_audio_s']}s")
    print(f"TTFA improvement vs non-streaming      : {results['ttfa_improvement_s']}s")
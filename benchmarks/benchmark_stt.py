
"""Benchmark different Faster-Whisper configurations."""

import argparse
from statistics import median, mean
from time import perf_counter
from pathlib import Path

from voice_assistant.config import Settings
from voice_assistant.stt import SpeechRecognizer


CONFIGURATIONS = [
    (5, 0),
    (1, 0),
    (1, 4),
    (1, 6),
    (1, 12),
    (3, 6),
]

REPETITIONS = 5


def benchmark(audio_path: Path) -> None:
    results = []

    for beam_size, cpu_threads in CONFIGURATIONS:
        print("\n" + "=" * 55)
        print(
            f"Beam size: {beam_size} | "
            f"CPU threads: {cpu_threads}"
        )

        settings = Settings(
            whisper_beam_size=beam_size,
            whisper_cpu_threads=cpu_threads,
        )

        recognizer = SpeechRecognizer(settings)

        # Warm-up: excluded from measured results.
        if not recognizer.transcribe(audio_path):
            raise RuntimeError("Warm-up transcription failed.")

        timings = []

        for attempt in range(REPETITIONS):
            start = perf_counter()

            text = recognizer.transcribe(audio_path)

            elapsed = perf_counter() - start

            if not text:
                raise RuntimeError("Transcription failed.")

            timings.append(elapsed)

            print(
                f"Run {attempt + 1}: "
                f"{elapsed:.3f} s"
            )
            print(
                f"Language: {recognizer.detected_language} | "
                f"Confidence: "
                f"{recognizer.language_probability:.2%}"
            )
            print(f"Text: {text}")

        results.append({
            "beam_size": beam_size,
            "cpu_threads": cpu_threads,
            "mean": mean(timings),
            "median": median(timings),
            "min": min(timings),
            "max": max(timings),
        })

        del recognizer

    results.sort(key=lambda item: item["median"])

    print("\n" + "=" * 65)
    print("STT BENCHMARK RESULTS")
    print("=" * 65)

    print(
        f"{'Beam':<8}"
        f"{'Threads':<10}"
        f"{'Mean':<12}"
        f"{'Median':<12}"
        f"{'Min':<12}"
        f"{'Max':<12}"
    )

    for result in results:
        print(
            f"{result['beam_size']:<8}"
            f"{result['cpu_threads']:<10}"
            f"{result['mean']:<12.3f}"
            f"{result['median']:<12.3f}"
            f"{result['min']:<12.3f}"
            f"{result['max']:<12.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Faster-Whisper."
    )

    parser.add_argument(
        "audio",
        type=Path,
        help="Path to a recorded WAV file.",
    )

    args = parser.parse_args()

    if not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")

    benchmark(args.audio)


if __name__ == "__main__":
    main()

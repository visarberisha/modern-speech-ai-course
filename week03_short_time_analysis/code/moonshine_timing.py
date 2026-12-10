#!/usr/bin/env python3
"""Time Moonshine non-streaming speech-to-text on an audio file.

Usage:
    python moonshine_timing.py --audio_path /abs/path/to/audio.wav [--arch tiny|base] [--runs 3]
"""
import argparse
import os
import statistics
import time

from moonshine_voice import ModelArch, Transcriber, get_model_for_language, load_wav_file


ARCHS = {"tiny": ModelArch.TINY, "base": ModelArch.BASE}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Transcribe an audio file with Moonshine (non-streaming) and time it."
    )
    parser.add_argument(
        "--audio_path",
        help="Absolute path to a 16- or 24-bit PCM WAV file.",
        required=True
    )
    parser.add_argument(
        "--arch",
        choices=ARCHS.keys(),
        default="tiny",
        help="Non-streaming model architecture."
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of timed runs after one warm-up run."
    )
    return parser.parse_args()


def load_audio(path):
    if not os.path.isfile(path):
        raise ValueError(f"File does not exist: {path}")
    if os.path.splitext(path)[1].lower() != ".wav":
        raise ValueError(f"Moonshine's load_wav_file only reads .wav files: {path}")

    print(f"Loading Audio: {path}")
    # returns mono float samples in [-1, 1] at the file's native sample rate;
    # Moonshine resamples to 16 kHz internally
    audio, sr = load_wav_file(path)
    return audio, sr


def transcribe_timed(transcriber, audio, sr):
    """Return (transcript, wall-clock seconds, Moonshine-reported model ms)."""
    start = time.perf_counter()
    transcript = transcriber.transcribe_without_streaming(audio, sample_rate=sr)
    wall_s = time.perf_counter() - start

    # Moonshine times each VAD segment's model inference (core/transcriber.cpp),
    # excluding VAD, resampling, and Python <-> C conversion
    model_ms = sum(line.last_transcription_latency_ms for line in transcript.lines)
    return transcript, wall_s, model_ms


def main():
    args = parse_args()
    audio, sr = load_audio(args.audio_path)
    duration_s = len(audio) / sr

    # download (first time only) and load the model
    model_path, model_arch = get_model_for_language("en", ARCHS[args.arch])
    start = time.perf_counter()
    transcriber = Transcriber(model_path, model_arch)
    load_s = time.perf_counter() - start

    # warm-up run so one-time allocation costs don't skew the timed runs
    transcript, _, _ = transcribe_timed(transcriber, audio, sr)
    for line in transcript.lines:
        print(f"Transcript: [{line.start_time:.2f}s - {line.start_time + line.duration:.2f}s] {line.text}")

    wall_times, model_times = [], []
    for i in range(args.runs):
        _, wall_s, model_ms = transcribe_timed(transcriber, audio, sr)
        wall_times.append(wall_s)
        model_times.append(model_ms)
        print(f"Run {i + 1}: wall {wall_s * 1000:.1f} ms, Moonshine model {model_ms} ms")

    transcriber.close()

    wall_median = statistics.median(wall_times)
    print(f"\nModel: {args.arch} ({model_path})")
    print(f"Sample rate: {sr} Hz")
    print(f"Audio duration: {duration_s:.2f} s")
    print(f"VAD segments: {len(transcript.lines)}")
    print(f"Model load time: {load_s * 1000:.1f} ms")
    print(f"Wall time (median of {args.runs}): {wall_median * 1000:.1f} ms "
          f"[range {min(wall_times) * 1000:.1f} - {max(wall_times) * 1000:.1f}]")
    print(f"Moonshine model time (median of {args.runs}): {statistics.median(model_times)} ms")
    print(f"Real-time factor (wall / duration): {wall_median / duration_s:.3f}")


if __name__ == "__main__":
    main()

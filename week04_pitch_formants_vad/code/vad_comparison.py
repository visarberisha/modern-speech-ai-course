#!/usr/bin/env python3

import argparse
import os

import numpy as np
import torch
from scipy.signal.windows import hamming
from scipy.io import wavfile
import matplotlib.pyplot as plt
from classical_vad import ClassicalVAD
from moonshine_vad import load_vad
from silero_vad import get_speech_timestamps, load_silero_vad


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute STFT of audio file and plot as spectrogram."
    )

    parser.add_argument(
        "--audio_path",
        help="Absolute path to audio file.",
        required=True
    )
    return parser.parse_args()


def plot_vad_comparison(classical_result, silero_timestamps,
                        moonshine_timestamps, sample_rate, audio_name):
    """Plot VAD decisions and pairwise frame-level differences."""
    classical_vad = np.asarray(classical_result["vad"], dtype=float).ravel()
    n_frames = len(classical_vad)
    audio_duration = len(classical_result["audio"]) / sample_rate
    frame_times = (np.arange(n_frames) + 0.5) * audio_duration / n_frames

    def timestamps_to_vad(timestamps, values_are_samples):
        vad = np.zeros(n_frames, dtype=float)
        for timestamp in timestamps:
            if isinstance(timestamp, dict):
                start = timestamp["start"]
                end = timestamp["end"]
            else:
                start, end = timestamp[:2]
            if values_are_samples:
                start /= sample_rate
                end /= sample_rate
            vad[(frame_times >= start) & (frame_times < end)] = 1.0
        return vad

    # Silero timestamps are sample indices; Moonshine timestamps are seconds.
    silero_vad = timestamps_to_vad(silero_timestamps, values_are_samples=True)
    moonshine_vad = timestamps_to_vad(
        moonshine_timestamps, values_are_samples=False
    )

    vad_lines = {
        "Classical": classical_vad,
        "Silero": silero_vad,
        "Moonshine": moonshine_vad,
    }

    waveform = np.asarray(classical_result["audio"]).ravel()
    waveform_times = np.arange(len(waveform)) / sample_rate

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(waveform_times, waveform, color="black", linewidth=0.6)
    axes[0].set_title(audio_name)
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(alpha=0.3)

    for label, vad in vad_lines.items():
        axes[1].plot(frame_times, vad, label=label)
    axes[1].set_ylabel("Speech (1) / no speech (0)")
    axes[1].set_title("VAD comparison")
    axes[1].set_ylim(-0.1, 1.1)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    differences = {
        "Silero vs Classical": np.abs(silero_vad - classical_vad),
        "Silero vs Moonshine": np.abs(silero_vad - moonshine_vad),
        "Moonshine vs Classical": np.abs(moonshine_vad - classical_vad),
    }
    for label, difference in differences.items():
        axes[2].plot(frame_times, difference, label=label)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Difference")
    axes[2].set_title("Pairwise VAD differences")
    axes[2].set_ylim(-0.1, 1.1)
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


def transcribe_vad_regions(regions, audio, asr, timestamps_are_samples,
                           sample_rate=16000):
    """Transcribe audio selected by VAD regions.

    ``asr`` is a moonshine_voice Transcriber.  There is no one-shot
    ``transcribe`` function and no tokenizer to load: the tokenizer is baked
    into the model directory and driven from C++, so the Transcriber is the
    whole ASR API.  It returns a Transcript whose lines are Moonshine's own VAD
    segments, which we join back into one string.
    """
    chunks = []
    for region in regions:
        if isinstance(region, dict):
            start, end = region["start"], region["end"]
        else:
            start, end = region[:2]
        if not timestamps_are_samples:
            start, end = start * sample_rate, end * sample_rate
        start = max(0, int(start))
        end = min(len(audio), int(end))
        if end > start:
            chunks.append(audio[start:end])
    speech = torch.cat(chunks) if chunks else audio[:0]
    transcript = asr.transcribe_without_streaming(speech.tolist(), sample_rate)
    return " ".join(line.text for line in transcript.lines if line.text)


def classical_vad_regions(vad, hop_length, window_length, audio_length):
    """Convert frame-level classical VAD output to sample regions."""
    regions = []
    region_start = None
    for frame, is_speech in enumerate(np.r_[vad, False]):
        if is_speech and region_start is None:
            region_start = frame * hop_length
        elif not is_speech and region_start is not None:
            region_end = min(
                (frame - 1) * hop_length + window_length,
                audio_length,
            )
            regions.append((region_start, region_end))
            region_start = None
    return regions



def main():
    args = parse_args()
    detector = ClassicalVAD(
        sample_rate=16000,
        window_length=400,
        hop_length=160,
        window_type="rect",
        )

    result = detector.run(args.audio_path)

    # Create a Silero VAD and run it on audio_path.
    # silero_vad.read_audio needs torchaudio or torchcodec; the loader in
    # ClassicalVAD already does the job and the model only wants a 1-D float32
    # tensor.  This is the unfiltered audio: the band-pass in ClassicalVAD.run
    # is part of the classical detector, not something Silero or Moonshine
    # should be handed.
    silero_vad = load_silero_vad()
    raw_audio, raw_sr = ClassicalVAD.load_audio(args.audio_path)
    audio = torch.from_numpy(
        np.ascontiguousarray(
            ClassicalVAD.resample_audio(raw_audio, raw_sr, 16000), dtype=np.float32
        )
    )
    silero_speech_timestamps = get_speech_timestamps(
        audio,
        silero_vad,
        sampling_rate=16000,
    )

    # Create a Moonshine VAD and run it on audio_path.
    moonshine_vad = load_vad()
    moonshine_speech_timestamps = moonshine_vad(audio)

    plot_vad_comparison(
        result,
        silero_speech_timestamps,
        moonshine_speech_timestamps,
        16000,
        os.path.basename(args.audio_path),
    )

    detector.plot_vad(result["audio"], result["energy"], result["zcr"], result["vad"])


    # Feed moonshine ASR with two different VAD methods and fetch the string result
    # "en", not "english": any other tag prints a non-commercial license notice
    # even though it resolves to the same English model.  This downloads on
    # first use and is cached under ~/.cache/moonshine_voice thereafter.
    from moonshine_voice import get_model_for_language
    from moonshine_voice.transcriber import Transcriber

    asr_model_path, asr_model_arch = get_model_for_language("en")
    # vad_threshold=0 makes the transcriber treat all input as speech, so the
    # ASR hears exactly what the upstream VAD selected instead of Moonshine's
    # VAD re-segmenting the concatenation.  That is the point of the exercise:
    # hold the recognizer fixed and vary only the segmentation.
    asr = Transcriber(
        asr_model_path, asr_model_arch, options={"vad_threshold": 0.0}
    )

    classical_vad = np.asarray(result["vad"]).ravel().astype(bool)
    classical_regions = classical_vad_regions(
        classical_vad,
        hop_length=160,
        window_length=400,
        audio_length=len(audio),
    )

    print(
        "Moonshine ASR (Classical VAD):",
        transcribe_vad_regions(
            classical_regions,
            audio,
            asr,
            timestamps_are_samples=True,
        ),
    )
    print(
        "Moonshine ASR (Silero VAD):",
        transcribe_vad_regions(
            silero_speech_timestamps,
            audio,
            asr,
            timestamps_are_samples=True,
        ),
    )

    print(
            "Moonshine ASR (Moonshine VAD):",
            transcribe_vad_regions(
                moonshine_speech_timestamps,
                audio,
                asr,
                # Moonshine reports seconds; Silero reports sample indices.
                timestamps_are_samples=False,
            ),
    )
    


if __name__ == "__main__":
    main()


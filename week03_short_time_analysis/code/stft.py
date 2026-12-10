#!/usr/bin/env python3
"""Minimal framed STFT in NumPy, plotted as a spectrogram.

Usage:
    python stft.py path/to/audio.wav [--n-fft 1024] [--hop 256] [--window hann] [--center]
"""
import argparse
import os

import matplotlib
import scipy
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")  # must come before pyplot is imported

import numpy as np
import matplotlib.pyplot as plt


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
    # TODO: optional args for n_fft, hop_length, window type, center (flag),
    #       and an output path for the figure


def load_audio(path):
    """Return (samples as float array in [-1, 1], sample_rate)."""

    audio_extensions = (".wav", ".mp3")

    # Handle single images file given as path
    if os.path.isfile(path):
        ext = os.path.splitext(path)[1].lower()
        if ext not in audio_extensions:
             raise ValueError(f"File is not a supported audio type: {ext} is not in {audio_extensions}")
    else:
        raise ValueError(f"File does not exist: {path}")


    print(f"Loading Audio: {path}")
    # read the file (e.g. scipy.io.wavfile or soundfile)
    sr, x = scipy.io.wavfile.read(path)

    # if stereo, mix down to mono
    if x.ndim > 1:
        x = x.mean(axis=-1)

    # convert integer PCM to float and normalize
    x = x.astype(np.float32)
    if x.dtype == np.int16:
        x /= 32768.0
    elif x.dtype == np.int32:
        x /= 2147483648.0

    return x, sr


def make_window(name, n_fft):
    """Return a length-n_fft analysis window."""
    windows = ("hann", "rect")

    if name not in windows:
        name = "hann"

    if name == "hann":
        return np.hanning(n_fft)
    elif name == "rect":
        return np.ones(n_fft)


def frame_signal(x, n_fft, hop_length):
    """Slice x into overlapping frames of shape (n_frames, n_fft)."""
    # compute n_frames from len(x), n_fft, hop_length
    n_frames = 1 + (len(x) - n_fft) // hop_length

    # build the frame matrix (loop, fancy indexing, or stride tricks)
    frames = np.zeros((n_frames, n_fft), dtype=x.dtype)
    for i in range(n_frames):
        start = i * hop_length
        end = start + n_fft
        frames[i] = x[start:end]

    return frames

def stft(x, n_fft, hop_length, window):
    """Return complex STFT of shape (n_fft // 2 + 1, n_frames)."""
    # frame the signal
    frames = frame_signal(x, n_fft, hop_length)
    # multiply each frame by the window
    frames *= window
    # FFT each frame (np.fft.rfft) along the right axis
    # transpose so rows are frequency bins, columns are frames
    S = np.fft.rfft(frames, axis=-1).T
    return S


def to_db(S, ref=1.0, amin=1e-10, top_db=80.0):
    """Convert magnitude spectrogram to dB, clipped to top_db below the max."""
    # 20 * log10 of magnitude (why 20 and not 10?)
    # floor with amin to avoid log(0), clip dynamic range with top_db
    S = 20 * np.log10(np.maximum(amin, S))
    S -= S.max()
    S = np.maximum(S, -top_db)
    return S


def time_freq_axes(n_frames, n_fft, hop_length, sr):
    """Return (times in seconds, frequencies in Hz) for plotting."""
    # frame index -> seconds
    times = np.arange(n_frames) * hop_length / sr
    # bin index -> Hz (np.fft.rfftfreq)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return times, freqs


def plot_spectrogram(S_db, times, freqs, title, out_path):
    # pcolormesh / imshow with time on x, frequency on y
    # axis labels, colorbar in dB, save figure
    matplotlib.pyplot.figure(figsize=(10, 6))
    # skip the 0 Hz (DC) bin, since log(0) is undefined on a log axis
    plt.pcolormesh(times, freqs[1:], S_db[1:], shading='gouraud',
               cmap='magma', vmin=-80, vmax=0)
    plt.yscale('log')
    plt.title(title)
    plt.ylabel('Frequency [Hz]')
    plt.xlabel('Time [sec]')
    plt.colorbar(label='Magnitude [dB]')
    plt.tight_layout()
    plt.savefig(out_path)   
    plt.show()


def main():
    args = parse_args()
    # load audio
    audio, sr = load_audio(args.audio_path)
    # build window
    window_size = 1024
    hop_length = 256
    window = make_window("rect", window_size)
    # compute STFT, take magnitude, convert to dB
    S = stft(audio, n_fft=window_size, hop_length=hop_length, window=window)

    # compute axes and plot
    times, freqs = time_freq_axes(S.shape[1], window_size, hop_length, sr)
    S_db = to_db(np.abs(S))
    plot_spectrogram(S_db, times, freqs, "STFT Spectrogram", "stft_spectrogram.png")
    # print a few sanity numbers: sr, duration, n_frames, n_bins,
    #       frequency resolution (Hz/bin), time resolution (s/hop)
    print(f"Sample rate: {sr} Hz")
    print(f"Duration: {len(audio) / sr:.2f} s")
    print(f"Number of frames: {S.shape[1]}")
    print(f"Number of frequency bins: {S.shape[0]}")
    print(f"Frequency resolution: {sr / window_size:.2f} Hz/bin")
    print(f"Time resolution: {hop_length / sr:.2f} s/hop")


if __name__ == "__main__":
    main()

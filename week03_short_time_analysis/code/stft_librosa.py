#!/usr/bin/env python3

# Use librosa to compute STFT and plot as a spectrogram.

import argparse
import os


import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf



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
    # read the file with librosa
    x, sr = librosa.load(path, sr=None)
    return x, sr

def main():
    args = parse_args()
    audio_path = args.audio_path
    n_fft =  4096 * 8
    hop_length =  1024 * 8

    # Load audio
    y, sr = load_audio(audio_path)

    # Compute STFT
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)

    # Convert to magnitude and dB
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

    # Plot spectrogram
    plt.figure(figsize=(10, 6))
    librosa.display.specshow(S_db, sr=sr, hop_length=hop_length,
                         x_axis='time', y_axis='log',
                         cmap='magma', vmin=-80, vmax=0)
    plt.colorbar(format='%+2.0f dB')
    plt.title('Spectrogram (dB)')
    plt.tight_layout()
    plt.savefig("spectrogram_librosa.png")
    plt.show()


    # Reconsturct audio from STFT
    y_reconstructed = librosa.istft(D, hop_length=hop_length)
    # Save reconstructed audio
    sf.write("reconstructed_audio.wav", y_reconstructed, sr)




if __name__ == "__main__":
    main()
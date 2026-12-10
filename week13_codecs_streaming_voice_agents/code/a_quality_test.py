"""
### A. Bitrate-quality ladder
Encode and reconstruct the same speech at several EnCodec bandwidths.

Uses the 24 kHz EnCodec model (the only one that supports 1.5 kbps).
The input is converted to 24 kHz mono, encoded to discrete codes at each
bandwidth, then decoded back to a waveform.

Outputs (in <out-dir>):
  original_24k.wav, recon_<bw>kbps.wav  - audio for listening
  waveforms_spectrograms.png            - waveform + spectrogram per version
and prints a table of code shape, code rate, and ESTOI vs the original.

Usage:
  python a_quality_test.py
  python a_quality_test.py --input ../../../personal_artifacts/Shakespeare2.wav --out-dir quality_outputs
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from pystoi import stoi

from encodec import EncodecModel
from encodec.utils import convert_audio

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parents[2] / "personal_artifacts" / "Shakespeare2.wav"
BANDWIDTHS = [1.5, 6.0, 24.0]  # kbps


def load_audio(path: Path, model: EncodecModel) -> torch.Tensor:
    """Read a WAV and convert it to the model's sample rate and channel count."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # (time, channels)
    wav = torch.from_numpy(data.T)  # (channels, time)
    return convert_audio(wav, sr, model.sample_rate, model.channels)


def encode_decode(model: EncodecModel, wav: torch.Tensor, bandwidth: float):
    """Return (codes, reconstruction) at the given bandwidth."""
    model.set_target_bandwidth(bandwidth)
    with torch.no_grad():
        frames = model.encode(wav.unsqueeze(0))  # list of (codes, scale)
        codes = torch.cat([c for c, _ in frames], dim=-1)  # (1, n_codebooks, n_frames)
        recon = model.decode(frames)[0]  # (channels, time)
    # The decoder can pad a few samples past the input; trim to match.
    return codes, recon[:, : wav.shape[-1]]


def plot_all(versions, sr: int, path: Path) -> None:
    """One row per version: waveform on the left, spectrogram on the right."""
    fig, axes = plt.subplots(len(versions), 2, figsize=(14, 2.8 * len(versions)),
                             sharex="col", squeeze=False)
    for row, (label, audio) in enumerate(versions):
        t = np.arange(len(audio)) / sr
        ax_w, ax_s = axes[row]
        ax_w.plot(t, audio, linewidth=0.4)
        ax_w.set_ylim(-1, 1)
        ax_w.set_ylabel("Amplitude")
        ax_w.set_title(f"{label} - waveform")

        _, _, _, im = ax_s.specgram(audio, NFFT=1024, Fs=sr, noverlap=768,
                                    cmap="magma", vmin=-120, vmax=-20)
        ax_s.set_ylabel("Frequency (Hz)")
        ax_s.set_title(f"{label} - spectrogram")
        fig.colorbar(im, ax=ax_s, label="dB")
    axes[-1][0].set_xlabel("Time (s)")
    axes[-1][1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=HERE / "quality_outputs")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = EncodecModel.encodec_model_24khz()
    model.eval()
    sr = model.sample_rate

    wav = load_audio(args.input, model)
    original = wav[0].numpy()
    duration = len(original) / sr
    sf.write(args.out_dir / "original_24k.wav", original, sr)

    versions = [("Original (24 kHz mono)", original)]
    print(f"Input: {args.input} ({duration:.2f} s, resampled to {sr} Hz mono)\n")
    print(f"{'Bandwidth':>10} | {'Codebooks':>9} | {'Frames':>6} | {'Codes/s':>8} | {'ESTOI':>6}")
    print("-" * 52)
    for bw in BANDWIDTHS:
        codes, recon = encode_decode(model, wav, bw)
        recon_np = recon[0].numpy()
        n_codebooks, n_frames = codes.shape[1], codes.shape[2]
        estoi = stoi(original, recon_np, sr, extended=True)
        sf.write(args.out_dir / f"recon_{bw:g}kbps.wav", recon_np, sr)
        versions.append((f"EnCodec {bw:g} kbps", recon_np))
        print(f"{bw:>6g} kbps | {n_codebooks:>9} | {n_frames:>6} | "
              f"{n_codebooks * n_frames / duration:>8.0f} | {estoi:>6.3f}")

    plot_path = args.out_dir / "waveforms_spectrograms.png"
    plot_all(versions, sr, plot_path)
    print(f"\nWrote audio and {plot_path.name} to {args.out_dir}")


if __name__ == "__main__":
    main()

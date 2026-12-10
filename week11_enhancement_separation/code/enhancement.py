"""
Mix clean speech with supplied noise at three measured SNRs. 
Preserve the clean reference, mixture, and exact mixing coefficients.
Run one pretrained enhancer. 
Compare at least one signal metric, a small blinded listening judgment, and fixed ASR WER. 
Find a case in which the metrics disagree.

Output spectrograms of enhanced audio for visual comparison.
"""
import os
import time
import pathlib as path
from math import gcd

import json

import jiwer
import matplotlib
matplotlib.use("Agg")  # write PNGs without a display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from pystoi import stoi
from scipy.signal import resample_poly
import whisper
from whisper.normalizers import EnglishTextNormalizer

# Pretrained spectral-mask enhancer (MetricGAN+ trained on VoiceBank-DEMAND). The
# recipes/Voicebank/enhance/spectral_mask recipe is a training script, not an importable
# module, and its checkpoint is only on Dropbox; this is the HF model with the same interface.
from speechbrain.inference.enhancement import SpectralMaskEnhancement

ENHANCER_SOURCE = "speechbrain/metricgan-plus-voicebank"

SEED = 0
NOISE_PATH = "/home/charlie/asu/data/musan/noise"
# Tuples, not sets: set iteration order of strings changes between runs (hash randomization).
NOISE_OPTIONS = (
    NOISE_PATH + "/sound-bible/noise-sound-bible-0005.wav",
    NOISE_PATH + "/sound-bible/noise-sound-bible-0007.wav",
    NOISE_PATH + "/sound-bible/noise-sound-bible-0015.wav",
    NOISE_PATH + "/sound-bible/noise-sound-bible-0053.wav",
)
NOISE_SNR = (-5, 0, 5)

SPEECH_DIR = "/home/charlie/asu/data/LibriSpeech/test-clean"
SPEECH_SAMPLES = 10
SAMPLE_RATE = 16000

OUT_PATH = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week11_enhancement_separation/outputs/"


def get_transcript_for_file(audio_file):
    """Return the LibriSpeech transcript corresponding to an audio file."""
    audio_file = path.Path(audio_file)
    transcript_id = audio_file.stem

    for transcript_file in audio_file.parent.glob("*.txt"):
        with transcript_file.open(encoding="utf-8") as f:
            for line in f:
                # Split at the first space to separate the utterance ID from its transcript.
                utterance_id, separator, transcript = line.rstrip("\n").partition(" ")
                # Use this line only if it contains a transcript and its ID matches the audio file.
                if separator and utterance_id == transcript_id:
                    return transcript.strip()

    raise FileNotFoundError(
        f"No transcript found for {audio_file} in {audio_file.parent}"
    )

def load_libri(rng):
    """ 
    Return a randomly selected audio file from Librispeech
    """
    files = sorted({f for f in path.Path(SPEECH_DIR).rglob("*.flac")})
    file = files[rng.integers(len(files))]
    return file

def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path} is {sr} Hz; Whisper expects {SAMPLE_RATE} Hz.")
    return audio

def build_noise(noise_path, length):
    """
    Opens an audio file given by noise_path and sizes it to the appropriate length.
    Audio repeats if it is shorter than required length.
    """
    # Read directly: load_audio() returns only the array and rejects non-16 kHz files.
    audio, sr = sf.read(noise_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        # Polyphase resampling by the reduced ratio SAMPLE_RATE/sr (anti-aliased).
        g = gcd(SAMPLE_RATE, sr)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)

    if len(audio) == 0:
        raise ValueError(f"{noise_path} contains no samples.")
    if len(audio) < length:
        # Loop the whole clip end-to-end enough times, then crop.
        audio = np.tile(audio, int(np.ceil(length / len(audio))))

    return audio[:length]


def mix_pair_at_snr(clean, noise, snr_db):
    """(noisy, clean as it is inside noisy, mixing coefficients). The clipping guard scales
    both together, so a training target must be the returned clean, not the input.

    noisy == output_scale * (clean + noise_gain * noise), exactly.
    """
    p_clean = np.mean(clean ** 2) + 1e-12
    p_noise = np.mean(noise ** 2) + 1e-12
    noise_gain = np.sqrt(p_clean / (p_noise * 10 ** (snr_db / 10)))
    noisy = clean + noise * noise_gain
    peak = np.abs(noisy).max()
    output_scale = 0.99 / peak if peak > 0.99 else 1.0
    if peak > 0.99:  # avoid clipping, keeps SNR (same arithmetic as before, bit for bit)
        noisy, clean = noisy / peak * 0.99, clean / peak * 0.99

    # Measure the SNR actually realized in the mixture (the guard scales both terms equally).
    noise_part = noisy - clean
    measured_snr = 10 * np.log10(np.sum(clean ** 2) / (np.sum(noise_part ** 2) + 1e-12))
    coeffs = {
        "noise_gain": float(noise_gain),
        "output_scale": float(output_scale),
        "measured_snr_db": float(measured_snr),
    }
    return noisy.astype(np.float32), clean.astype(np.float32), coeffs


def load_enhancer():
    savedir = path.Path(OUT_PATH).parent / "pretrained_models" / "metricgan-plus-voicebank"
    return SpectralMaskEnhancement.from_hparams(
        source=ENHANCER_SOURCE, savedir=str(savedir), run_opts={"device": "cpu"}
    )


def enhance(enhancer, noisy):
    """Enhance one mono 16 kHz clip; output is trimmed/padded to the input length."""
    batch = torch.from_numpy(noisy).unsqueeze(0)
    with torch.no_grad():
        out = enhancer.enhance_batch(batch, lengths=torch.tensor([1.0]))
    out = out.squeeze(0).cpu().numpy().astype(np.float32)
    if len(out) < len(noisy):  # iSTFT can drop a few trailing samples
        out = np.pad(out, (0, len(noisy) - len(out)))
    return out[: len(noisy)]


def compute_stoi(clean, test):
    return float(stoi(clean, test, SAMPLE_RATE, extended=False))


def compute_wer(normalizer, reference, hypothesis):
    ref, hyp = normalizer(reference), normalizer(hypothesis)
    return float(jiwer.wer(ref, hyp)) if ref else float("nan")


def save_spectrograms(png_path, signals, title):
    """Stacked log-magnitude spectrograms (shared color scale) for visual comparison."""
    fig, axes = plt.subplots(len(signals), 1, figsize=(10, 2.6 * len(signals)),
                             sharex=True, constrained_layout=True)
    im = None
    for ax, (name, sig) in zip(axes, signals.items()):
        _, _, _, im = ax.specgram(sig, NFFT=512, Fs=SAMPLE_RATE, noverlap=384,
                                  cmap="magma", vmin=-120, vmax=-20)
        ax.set_title(name)
        ax.set_ylabel("Hz")
    axes[-1].set_xlabel("Time (s)")
    fig.colorbar(im, ax=axes, label="dB")
    fig.suptitle(title)
    fig.savefig(png_path, dpi=120)
    plt.close(fig)


def load_whisper():
    return whisper.load_model("base.en", device="cpu")


def transcribe_whisper(model, audio):
    """Return the transcript text for one clip.

    Settings are fixed across durations. temperature=0.0 disables the
    temperature-fallback retries so every clip gets exactly one greedy decode
    and timings are comparable. whisper pads/trims every input to 30 s internally.
    """
    result = model.transcribe(
        audio,
        language="en",
        fp16=False,
        temperature=0.0,
        condition_on_previous_text=False,
    )
    return result["text"].strip()

def main():
    rng = np.random.default_rng(seed=SEED)
    save_all_data = True

    out_dir = path.Path(OUT_PATH)
    out_dir.mkdir(parents=True, exist_ok=True)
    enhancer = load_enhancer()
    asr = load_whisper()
    normalizer = EnglishTextNormalizer()
    results = []
    start = time.time()

    # Select speech
    for i in range(SPEECH_SAMPLES):
        if i > 0:
            save_all_data = False

        # Load speech from librispeech including transcript 
        audio_path = load_libri(rng)
        audio_gt = load_audio(audio_path)
        transcript_gt = get_transcript_for_file(audio_path)

        if save_all_data:
            clip_dir = out_dir / audio_path.stem
            clip_dir.mkdir(parents=True, exist_ok=True)

        # Clean ASR baseline: independent of noise/SNR (and of the clipping guard's
        # scale, up to Whisper's own normalization), so decode it once per clip.
        hyp_clean = transcribe_whisper(asr, audio_gt)
        wer_clean = compute_wer(normalizer, transcript_gt, hyp_clean)

        # Add noise for successive noise files across a SNR sweep
        for noise_path in NOISE_OPTIONS:
            noise_audio = build_noise(noise_path, len(audio_gt))
            noise_name = path.Path(noise_path).stem
            for snr in NOISE_SNR:
                noisy_speech, clean_speech, coeffs = mix_pair_at_snr(audio_gt, noise_audio, snr)
                tag = f"{noise_name}_snr{snr:+d}"
                if save_all_data:
                    sf.write(clip_dir / "clean.wav", clean_speech, SAMPLE_RATE)
                    sf.write(clip_dir / f"noisy_{tag}.wav", noisy_speech, SAMPLE_RATE)

                # Run noisy through enhancer
                enhanced_speech = enhance(enhancer, noisy_speech)

                # STOI against the clean reference as it sits inside the mixture.
                # clean-vs-clean is a sanity check and should be 1.0.
                stoi_clean = compute_stoi(clean_speech, clean_speech)
                stoi_noisy = compute_stoi(clean_speech, noisy_speech)
                stoi_enh = compute_stoi(clean_speech, enhanced_speech)

                if save_all_data:
                    save_spectrograms(
                        clip_dir / f"spectrogram_{tag}.png",
                        {"clean": clean_speech, "noisy": noisy_speech, "enhanced": enhanced_speech},
                        f"{audio_path.stem} | {noise_name} | target SNR {snr:+d} dB",
                    )
                    sf.write(clip_dir / f"enhanced_{tag}.wav", enhanced_speech, SAMPLE_RATE)

                # Run noisy and enhanced through Whisper base.en (clean decoded above)
                hyp_noisy = transcribe_whisper(asr, noisy_speech)
                hyp_enh = transcribe_whisper(asr, enhanced_speech)

                # Compute WER against transcript_gt
                row = {
                    "utterance": audio_path.stem,
                    "noise": noise_name,
                    "snr_target_db": snr,
                    **coeffs,
                    "stoi_clean": stoi_clean,
                    "stoi_noisy": stoi_noisy,
                    "stoi_enhanced": stoi_enh,
                    "wer_clean": wer_clean,
                    "wer_noisy": compute_wer(normalizer, transcript_gt, hyp_noisy),
                    "wer_enhanced": compute_wer(normalizer, transcript_gt, hyp_enh),
                    "ref": transcript_gt,
                    "hyp_clean": hyp_clean,
                    "hyp_noisy": hyp_noisy,
                    "hyp_enhanced": hyp_enh,
                }
                results.append(row)
                print(f"[{i + 1}/{SPEECH_SAMPLES}] {audio_path.stem} {tag}: "
                      f"STOI {stoi_noisy:.3f}->{stoi_enh:.3f}  "
                      f"WER {row['wer_noisy']:.3f}->{row['wer_enhanced']:.3f} "
                      f"(clean {wer_clean:.3f})  [{time.time() - start:.0f}s]", flush=True)

    # Save all results to text file: TSV for tables, JSONL with full transcripts.
    metric_cols = ["utterance", "noise", "snr_target_db", "measured_snr_db", "noise_gain",
                   "output_scale", "stoi_clean", "stoi_noisy", "stoi_enhanced",
                   "wer_clean", "wer_noisy", "wer_enhanced"]
    with open(out_dir / "results.tsv", "w", encoding="utf-8") as f:
        f.write("\t".join(metric_cols) + "\n")
        for r in results:
            f.write("\t".join(f"{r[c]:.6g}" if isinstance(r[c], float) else str(r[c])
                              for c in metric_cols) + "\n")
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Per-SNR summary, plus conditions where the signal metric and ASR disagree
    # (STOI improves but WER gets worse, or vice versa).
    print("\nSNR   STOI noisy  STOI enh   WER noisy  WER enh")
    for snr in NOISE_SNR:
        rs = [r for r in results if r["snr_target_db"] == snr]
        print(f"{snr:+3d}   {np.mean([r['stoi_noisy'] for r in rs]):.3f}       "
              f"{np.mean([r['stoi_enhanced'] for r in rs]):.3f}      "
              f"{np.mean([r['wer_noisy'] for r in rs]):.3f}      "
              f"{np.mean([r['wer_enhanced'] for r in rs]):.3f}")
    disagree = [r for r in results
                if (r["stoi_enhanced"] - r["stoi_noisy"]) * (r["wer_noisy"] - r["wer_enhanced"]) < 0]
    print(f"\n{len(disagree)}/{len(results)} conditions where STOI and WER disagree on "
          f"whether enhancement helped. Results in {out_dir}")

if __name__ == "__main__":
    main()
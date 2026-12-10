#!/usr/bin/env python3
"""Exercise B: linear probe for acoustic condition (clean vs. reverb), layer by layer.

Data: LibriSpeech dev-clean. --per_speaker utterances are sampled (seeded) from
each of the 40 speakers. Every utterance appears twice:

	clean   RMS-normalized to TARGET_RMS
	reverb  convolved with its own synthetic RIR (week 8 recipe: exponentially
	        decaying noise, no direct path), dry/wet blended, RMS restored

RT60 and wet mix are drawn per utterance from --rt60_range and --mix_range, so
the probe has to detect reverberation in general, not one room, and weak
reverb (low mix) gives it hard cases. Both are saved per clip for error analysis.

Features: frozen facebook/wav2vec2-base, each layer mean-pooled over time to one
vector per clip (cnn = extract_features, 0 = transformer input, i = output of
transformer layer i), plus an MFCC baseline (mean + std of 13 MFCCs) for
Exercise C. Features are cached to --cache so the probe can be rerun cheaply.

Split: GroupKFold over speakers. Train and test speakers never overlap, and the
clean and reverb versions of an utterance always land in the same fold, so the
split is both speaker-disjoint and recording-disjoint.

Probe: StandardScaler + LogisticRegression (linear). One probe per feature set,
same folds for all. Outputs a per-layer accuracy CSV, a plot, and out-of-fold
predictions for every clip and feature set.
"""

import argparse
import csv
import glob
import os

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model


LIBRISPEECH_DIR = "/home/charlie/asu/Speech_Audio_Proc_IS/data/LibriSpeech/dev-clean"
OUTPUT_DIR = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week09_self_supervised_models/results"
FIGURE_PATH = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week09_self_supervised_models/figures/b_condition_probe.png"
MODEL_NAME = "facebook/wav2vec2-base"
SAMPLE_RATE = 16000
TARGET_RMS = 0.05
LABELS = ["clean", "reverb"]


def parse_args():
    parser = argparse.ArgumentParser(description="Speaker-disjoint linear probe for clean vs. reverb, per wav2vec2 layer.")
    parser.add_argument("--librispeech_dir", default=LIBRISPEECH_DIR)
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    parser.add_argument("--figure_path", default=FIGURE_PATH)
    parser.add_argument("--model_name", default=MODEL_NAME)
    parser.add_argument("--cache", default=os.path.join(OUTPUT_DIR, "b_condition_features.npz"))
    parser.add_argument("--per_speaker", type=int, default=10, help="Utterances sampled per speaker.")
    parser.add_argument("--rt60_range", type=float, nargs=2, default=[0.2, 0.8], help="RT60 (s) drawn uniformly per utterance.")
    parser.add_argument("--mix_range", type=float, nargs=2, default=[0.05, 0.5], help="Wet mix drawn uniformly per utterance.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--recompute", action="store_true", help="Ignore the feature cache.")
    return parser.parse_args()


def sample_utterances(librispeech_dir, per_speaker, rng):
    """Return a seeded list of (utt_id, speaker_id, flac_path), per_speaker from each speaker."""
    by_speaker = {}
    for path in sorted(glob.glob(os.path.join(librispeech_dir, "**", "*.flac"), recursive=True)):
        utt_id = os.path.basename(path)[:-5]
        by_speaker.setdefault(utt_id.split("-")[0], []).append((utt_id, path))
    utterances = []
    for speaker, items in sorted(by_speaker.items()):
        chosen = rng.choice(len(items), size=min(per_speaker, len(items)), replace=False)
        utterances += [(items[i][0], speaker, items[i][1]) for i in sorted(chosen)]
    return utterances


def rms(audio):
    return np.sqrt(np.mean(audio ** 2))


def synthetic_rir(rt60_s, rng):
    """Exponentially decaying noise tail with no direct path (same as week 8)."""
    n = int(rt60_s * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    rir = rng.normal(0.0, 1.0, size=n) * np.exp(-6.91 * t / rt60_s)
    rir[0] = 0.0
    return rir.astype(np.float32)


def add_reverb(audio, rt60_s, mix, rng):
    """Blend RMS-matched dry and wet signals, then restore the original RMS."""
    wet = fftconvolve(audio, synthetic_rir(rt60_s, rng))[: len(audio)]
    wet *= rms(audio) / max(rms(wet), 1e-9)
    mixed = (1.0 - mix) * audio + mix * wet
    mixed *= rms(audio) / max(rms(mixed), 1e-9)
    return np.clip(mixed, -1.0, 1.0).astype(np.float32)


def mfcc_features(audio):
    """Mean and std of 13 MFCCs (25 ms window, 10 ms hop), 26 dims."""
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=13, n_fft=400, hop_length=160)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])


@torch.no_grad()
def wav2vec2_features(audio, feature_extractor, model):
    """Mean-pooled vector per layer: [cnn, 0, 1, ..., L]."""
    inputs = feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    outputs = model(inputs.input_values, output_hidden_states=True)
    layers = [outputs.extract_features[0]] + [h[0] for h in outputs.hidden_states]
    return [layer.mean(dim=0).numpy() for layer in layers]


def build_dataset(args):
    """Create clean/reverb clips, extract features, and return arrays + metadata."""
    rng = np.random.default_rng(args.seed)
    utterances = sample_utterances(args.librispeech_dir, args.per_speaker, rng)
    print(f"{len(utterances)} utterances from {len({s for _, s, _ in utterances})} speakers -> {2 * len(utterances)} clips")

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.model_name)
    model = Wav2Vec2Model.from_pretrained(args.model_name).eval()

    layer_feats, mfccs, meta = [], [], []
    for i, (utt_id, speaker, path) in enumerate(utterances):
        audio, sr = sf.read(path, dtype="float32")
        if sr != SAMPLE_RATE:
            raise ValueError(f"{path} is {sr} Hz; expected {SAMPLE_RATE} Hz.")
        clean = audio * (TARGET_RMS / max(rms(audio), 1e-9))
        rt60 = rng.uniform(*args.rt60_range)
        mix = rng.uniform(*args.mix_range)
        reverb = add_reverb(clean, rt60, mix, rng)

        for label, clip, clip_rt60, clip_mix in [(0, clean, 0.0, 0.0), (1, reverb, rt60, mix)]:
            layer_feats.append(wav2vec2_features(clip, feature_extractor, model))
            mfccs.append(mfcc_features(clip))
            meta.append((utt_id, speaker, label, clip_rt60, clip_mix, len(clip) / SAMPLE_RATE))
        if (i + 1) % 25 == 0:
            print(f"  encoded {i + 1}/{len(utterances)} utterances")

    num_layers = len(layer_feats[0])
    data = {f"layer_{j}": np.stack([f[j] for f in layer_feats]) for j in range(num_layers)}
    data["mfcc"] = np.stack(mfccs)
    data["utt_id"] = np.array([m[0] for m in meta])
    data["speaker"] = np.array([m[1] for m in meta])
    data["label"] = np.array([m[2] for m in meta])
    data["rt60"] = np.array([m[3] for m in meta])
    data["mix"] = np.array([m[4] for m in meta])
    data["duration"] = np.array([m[5] for m in meta])
    return data


def feature_sets(data):
    """Ordered (display name, array): mfcc, cnn, 0..L."""
    layer_keys = sorted((k for k in data if k.startswith("layer_")), key=lambda k: int(k.split("_")[1]))
    sets = [("mfcc", data["mfcc"]), ("cnn", data[layer_keys[0]])]
    sets += [(str(j), data[k]) for j, k in enumerate(layer_keys[1:])]
    return sets


def run_probe(x, y, groups, folds):
    """Speaker-grouped CV. Returns per-fold accuracies and out-of-fold predictions/probabilities."""
    predictions = np.zeros_like(y)
    probabilities = np.zeros(len(y))
    accuracies = []
    for train_idx, test_idx in GroupKFold(n_splits=folds).split(x, y, groups):
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        probe.fit(x[train_idx], y[train_idx])
        predictions[test_idx] = probe.predict(x[test_idx])
        probabilities[test_idx] = probe.predict_proba(x[test_idx])[:, 1]
        accuracies.append(np.mean(predictions[test_idx] == y[test_idx]))
    return np.array(accuracies), predictions, probabilities


def plot(names, means, stds, figure_path):
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.errorbar(x[1:], means[1:], yerr=stds[1:], marker="o", capsize=3, label="wav2vec2-base layer")
    ax.axhline(means[0], color="gray", linestyle="--", label=f"MFCC baseline ({means[0]:.3f})")
    ax.axhline(0.5, color="lightgray", linestyle=":", label="chance")
    ax.set_xticks(x[1:])
    ax.set_xticklabels(names[1:])
    ax.set_xlabel("layer (cnn = extract_features, 0 = transformer input)")
    ax.set_ylabel("accuracy (speaker-disjoint CV, mean ± std)")
    ax.set_title("Linear probe: clean vs. reverb")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(figure_path), exist_ok=True)
    fig.savefig(figure_path, dpi=150)
    print(f"Saved figure to {figure_path}")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if os.path.exists(args.cache) and not args.recompute:
        print(f"Loading cached features from {args.cache}")
        data = dict(np.load(args.cache))
    else:
        data = build_dataset(args)
        np.savez(args.cache, **data)
        print(f"Cached features to {args.cache}")

    y, groups = data["label"], data["speaker"]
    names, means, stds = [], [], []
    oof = {}
    print(f"\n{'features':>8}  {'dim':>4}  {'accuracy':>14}")
    for name, x in feature_sets(data):
        accuracies, predictions, probabilities = run_probe(x, y, groups, args.folds)
        names.append(name)
        means.append(accuracies.mean())
        stds.append(accuracies.std())
        oof[name] = (predictions, probabilities)
        print(f"{name:>8}  {x.shape[1]:>4}  {accuracies.mean():.3f} ± {accuracies.std():.3f}")

    with open(os.path.join(args.output_dir, "b_condition_probe_accuracy.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["features", "accuracy_mean", "accuracy_std"])
        writer.writerows(zip(names, means, stds))

    # Out-of-fold predictions for every clip and feature set, for error analysis (Exercise C).
    with open(os.path.join(args.output_dir, "b_condition_probe_predictions.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["utt_id", "speaker", "label", "rt60", "mix", "duration"]
                        + [f"{n}_{c}" for n in names for c in ("pred", "p_reverb")])
        for i in range(len(y)):
            row = [data["utt_id"][i], data["speaker"][i], LABELS[y[i]],
                   f"{data['rt60'][i]:.3f}", f"{data['mix'][i]:.3f}", f"{data['duration'][i]:.2f}"]
            for n in names:
                row += [LABELS[oof[n][0][i]], f"{oof[n][1][i]:.3f}"]
            writer.writerow(row)
    print(f"Saved accuracy and per-clip predictions to {args.output_dir}")

    plot(names, np.array(means), np.array(stds), args.figure_path)


if __name__ == "__main__":
    main()

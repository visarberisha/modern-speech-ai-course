#!/usr/bin/env python3
"""Exercises A and B: MFCC baseline vs. frozen pretrained-encoder embeddings.

Train a deliberately small keyword classifier on a small, fixed subset of
Google Speech Commands, then report overall accuracy, macro accuracy, and a
confusion matrix.

    --features mfcc      Exercise A: MFCC summary vector per clip
    --features wav2vec2  Exercise B: frozen wav2vec2 embeddings per clip
    --split_mode random  Exercise C: deliberately leaky split (see build_subset)

Pipeline:
    1. build_subset       -> fixed, seeded, speaker-independent file lists
    2. extract_features   -> MFCC summary vector per clip, or
       extract_encoder_features -> pooled frozen-encoder embedding per clip
    3. build_classifier   -> small model (keep capacity fixed for Exercise B)
    4. train              -> fit on train, select on dev
    5. evaluate           -> predictions on test
    6. report             -> overall acc, macro acc, confusion matrix figure

Both feature types share steps 1 and 3-6: same subset (same seed), same
training loop, and the same classifier shape (one hidden layer of
--hidden_dim units). Only the classifier's input layer grows with the
feature dimension.
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from librosa.feature import spectral


# Update this to wherever Speech Commands v0.02 is extracted.
DATASET_DIR = "/home/charlie/asu/Speech_Audio_Proc_IS/data/speech_commands_v0.02"
FIGURES_DIR = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week05_features_embeddings_kws/figures"
SUBSET_DIR = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week05_features_embeddings_kws/subset"
NOISE_FOLDER = "_background_noise_"

# Same 10 command words as the SpeechBrain recipe, plus "unknown" and "silence".
COMMANDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
LABELS = COMMANDS + ["unknown", "silence"]

SAMPLE_RATE = 16000
CLIP_SAMPLES = SAMPLE_RATE  # every clip is padded/cropped to 1 s


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a small keyword classifier on MFCC or frozen-encoder features and report macro accuracy."
    )

    parser.add_argument("--dataset_dir", default=DATASET_DIR,
                        help="Absolute path to extracted Speech Commands dataset.")
    parser.add_argument("--seed", type=int, default=1234,
                        help="Seed for subset selection and training.")
    parser.add_argument("--per_class_train", type=int, default=100,
                        help="Training clips per label in the fixed subset.")
    parser.add_argument("--per_class_eval", type=int, default=30,
                        help="Dev and test clips per label in the fixed subset.")
    parser.add_argument("--features", choices=["mfcc", "wav2vec2"], default="mfcc",
                        help="Clip representation fed to the classifier.")
    parser.add_argument("--n_mfcc", type=int, default=13)
    parser.add_argument("--encoder_name", default="facebook/wav2vec2-base",
                        help="Hugging Face model id of the frozen encoder.")
    parser.add_argument("--encoder_layer", type=int, default=-1,
                        help="Encoder hidden state to pool (0 = CNN output, -1 = last layer).")
    parser.add_argument("--hidden_dim", type=int, default=17,
                        help="Classifier hidden width, kept fixed across feature types.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--split_mode", choices=["speaker", "random"], default="speaker",
                        help="speaker: official speaker-independent lists. "
                             "random: assign each clip to a split at random (LEAKY).")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 1. Data subset
# ---------------------------------------------------------------------------

def load_split_lists(dataset_dir):
    """Return {"dev": set(relpaths), "test": set(relpaths)}.

    Speech Commands ships validation_list.txt and testing_list.txt, built with
    the speaker-hash rule, so using them keeps the split speaker-independent.
    Every file not in either list is train.
    """
    split_files = {"dev": "validation_list.txt", "test": "testing_list.txt"}
    split_lists = {}
    for split, filename in split_files.items():
        with open(os.path.join(dataset_dir, filename)) as f:
            split_lists[split] = {line.strip() for line in f if line.strip()}
    return split_lists


def label_for_word(word):
    """Map a dataset folder name to one of LABELS (command word or "unknown")."""
    return word if word in COMMANDS else "unknown"


def read_wav(path):
    """Return a wav file as float32 samples in [-1, 1]."""
    sample_rate, samples = wavfile.read(path)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"{path} is {sample_rate} Hz, expected {SAMPLE_RATE} Hz")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if np.issubdtype(samples.dtype, np.integer):
        samples = samples / (np.iinfo(samples.dtype).max + 1)
    return samples.astype(np.float32)


def make_silence_clips(dataset_dir, split, n_clips, rng):
    """Pick n_clips 1-second windows from _background_noise_/*.wav for one split.

    Returns a list of ((noise_relpath, start_sample), "silence") pairs; the
    audio itself is read later by load_clip.

    Every noise file is cut in time into disjoint regions (first 80% train,
    next 10% dev, last 10% test), so each split sees every noise type but no
    split shares any samples with another.
    """
    region_bounds = {"train": (0.0, 0.8), "dev": (0.8, 0.9), "test": (0.9, 1.0)}
    lo, hi = region_bounds[split]

    noise_dir = os.path.join(dataset_dir, NOISE_FOLDER)
    regions = []
    for filename in sorted(os.listdir(noise_dir)):
        if not filename.endswith(".wav"):
            continue
        n_samples = len(read_wav(os.path.join(noise_dir, filename)))
        region_start = int(lo * n_samples)
        last_start = int(hi * n_samples) - CLIP_SAMPLES
        if last_start >= region_start:
            regions.append((os.path.join(NOISE_FOLDER, filename), region_start, last_start))

    clips = []
    for i in rng.integers(len(regions), size=n_clips):
        relpath, region_start, last_start = regions[i]
        start = int(rng.integers(region_start, last_start + 1))
        clips.append(((relpath, start), "silence"))
    return clips


def sample_items(files, n, rng, label, split):
    """Pick n files without replacement (or all of them, with a warning)."""
    if len(files) < n:
        print(f"Warning: only {len(files)} {split} files for '{label}', wanted {n}")
        n = len(files)
    chosen = rng.choice(len(files), size=n, replace=False)
    return [(files[i], label) for i in sorted(chosen)]


def save_manifest(splits, save_path):
    """Write split,label,source rows so the exact subset can be audited or reused."""
    with open(save_path, "w") as f:
        f.write("split,label,source\n")
        for split, items in splits.items():
            for source, label in items:
                if isinstance(source, tuple):
                    source = f"{source[0]}@{source[1]}"
                f.write(f"{split},{label},{source}\n")


def build_subset(dataset_dir, per_class_train, per_class_eval, seed, split_mode="speaker"):
    """Return {"train": [...], "dev": [...], "test": [...]}.

    Each entry is a (source, label) pair, where source is a clip path relative
    to dataset_dir, or (noise_relpath, start_sample) for silence. Sampling
    uses a seeded RNG so the subset is identical on every run (and identical
    for Exercise B), and the chosen items are saved to a CSV manifest.

    split_mode="speaker" uses the official lists. split_mode="random" is the
    deliberately leaky split for Exercise C: each word clip is assigned to
    train/dev/test independently at random (80/10/10, like the official
    sizes), so one speaker's clips, including repeats of the same word and
    byte-identical copies, can land in more than one split. Silence windows
    are built the same way in both modes.
    """
    rng = np.random.default_rng(seed)
    split_lists = load_split_lists(dataset_dir)
    # Separate generator so the leaky assignment does not shift the draws below.
    split_rng = np.random.default_rng(seed + 1)

    # files_by_split[split][label] -> sorted list of relpaths
    files_by_split = {split: {label: [] for label in LABELS}
                      for split in ("train", "dev", "test")}
    for word in sorted(os.listdir(dataset_dir)):
        word_dir = os.path.join(dataset_dir, word)
        if word.startswith("_") or not os.path.isdir(word_dir):
            continue
        for filename in sorted(os.listdir(word_dir)):
            if not filename.endswith(".wav"):
                continue
            relpath = f"{word}/{filename}"
            if split_mode == "random":
                split = split_rng.choice(["train", "dev", "test"], p=[0.8, 0.1, 0.1])
            elif relpath in split_lists["dev"]:
                split = "dev"
            elif relpath in split_lists["test"]:
                split = "test"
            else:
                split = "train"
            files_by_split[split][label_for_word(word)].append(relpath)

    per_class = {"train": per_class_train, "dev": per_class_eval, "test": per_class_eval}
    splits = {}
    for split, n in per_class.items():
        items = []
        for label in LABELS:
            if label == "silence":
                items += make_silence_clips(dataset_dir, split, n, rng)
            else:
                items += sample_items(files_by_split[split][label], n, rng, label, split)
        splits[split] = items

    os.makedirs(SUBSET_DIR, exist_ok=True)
    prefix = "subset" if split_mode == "speaker" else "subset_random"
    save_manifest(splits, os.path.join(SUBSET_DIR, f"{prefix}_seed{seed}.csv"))
    return splits


# ---------------------------------------------------------------------------
# 2. Features
# ---------------------------------------------------------------------------

def load_clip(source, dataset_dir):
    """Load one subset item as float32 at SAMPLE_RATE, exactly CLIP_SAMPLES long.

    source is a relpath for word clips, or (noise_relpath, start_sample) for
    silence. Short clips are zero-padded at the end; long ones are cropped.
    """
    if isinstance(source, tuple):
        relpath, start = source
        return read_wav(os.path.join(dataset_dir, relpath))[start:start + CLIP_SAMPLES]

    samples = read_wav(os.path.join(dataset_dir, source))[:CLIP_SAMPLES]
    return np.pad(samples, (0, CLIP_SAMPLES - len(samples)))


def compute_mfcc(waveform, n_mfcc):
    """Return an (n_mfcc, n_frames) MFCC matrix.

    Steps to make explicit: framing/window, power spectrum, Mel filterbank,
    log compression, DCT. Pick window/hop to match the SpeechBrain recipe
    (25 ms / 10 ms) and note your choice in EXPERIMENTS.md.
    """
    return spectral.mfcc(
        y=waveform,
        sr=SAMPLE_RATE,
        n_mfcc=n_mfcc,
        n_fft=int(0.025 * SAMPLE_RATE),
        hop_length=int(0.010 * SAMPLE_RATE),
        win_length=int(0.025 * SAMPLE_RATE),
    )


def summarize_mfcc(mfcc):
    """Collapse (n_mfcc, n_frames) to a fixed-length vector.

    For example, concatenate the mean and std over time -> (2 * n_mfcc,).
    Which axis is this pooling over, and what information does it discard?
    """
    # Pool over the time/frame axis; this discards temporal ordering.
    mean = np.mean(mfcc, axis=1)
    std = np.std(mfcc, axis=1)
    return np.concatenate((mean, std))


def extract_features(items, dataset_dir, n_mfcc):
    """Return (X, y) arrays for a list of (source, label) items."""
    features = []
    labels = []

    for source, label in items:
        wav = load_clip(source, dataset_dir)
        mfcc = compute_mfcc(wav, n_mfcc)
        mfcc_summary = summarize_mfcc(mfcc)
        features.append(mfcc_summary.astype(np.float32))
        labels.append(LABELS.index(label))

    X = np.vstack(features) if features else np.empty((0, 2 * n_mfcc), dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    return X, y


def extract_encoder_features(items, dataset_dir, encoder_name, layer, batch_size=32):
    """Return (X, y) arrays of frozen pretrained-encoder embeddings.

    Each clip goes through the encoder with gradients off; the chosen hidden
    layer, shape (n_frames, hidden_size), is pooled over time with mean and
    std exactly like summarize_mfcc, giving a (2 * hidden_size,) vector.
    """
    import torch
    from transformers import AutoFeatureExtractor, AutoModel

    # The feature extractor applies the waveform normalization the encoder
    # was pretrained with (zero mean, unit variance per clip).
    feature_extractor = AutoFeatureExtractor.from_pretrained(encoder_name)
    encoder = AutoModel.from_pretrained(encoder_name)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False

    features = []
    labels = []
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        waveforms = [load_clip(source, dataset_dir) for source, _ in batch]
        inputs = feature_extractor(waveforms, sampling_rate=SAMPLE_RATE,
                                   return_tensors="pt")
        with torch.no_grad():
            outputs = encoder(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states[layer].numpy()  # (batch, n_frames, hidden_size)

        # Pool over the time/frame axis, as in summarize_mfcc.
        pooled = np.concatenate((hidden.mean(axis=1), hidden.std(axis=1)), axis=1)
        features.append(pooled.astype(np.float32))
        labels += [LABELS.index(label) for _, label in batch]
        print(f"Encoded {start + len(batch)}/{len(items)} clips", end="\r")
    print()

    X = np.vstack(features)
    y = np.asarray(labels, dtype=np.int64)
    return X, y


def normalize_features(X_train, X_dev, X_test):
    """Standardize each feature dimension.

    Compute mean/std on X_train ONLY, then apply to all three splits.
    """
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    # Avoid division by zero for constant feature dimensions.
    std = np.where(std == 0, 1.0, std)
    return (X_train - mean) / std, (X_dev - mean) / std, (X_test - mean) / std


# ---------------------------------------------------------------------------
# 3-5. Classifier
# ---------------------------------------------------------------------------

def build_classifier(input_dim, n_classes, hidden_dim, seed):
    """Return a one-hidden-layer MLP with a fixed hidden width.

    Keeping hidden_dim fixed across feature types keeps the classifier shape
    the same; only the input layer grows with input_dim. Print the parameter
    count so the two runs can be compared.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, n_classes),
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Classifier parameters: {parameter_count}")
    return model


def train(model, X_train, y_train, X_dev, y_dev, epochs):
    """Fit model on train; use dev macro accuracy to pick the best epoch."""
    import copy
    import torch
    from torch import nn
    from tqdm import tqdm

    X_train = torch.as_tensor(X_train, dtype=torch.float32)
    y_train = torch.as_tensor(y_train, dtype=torch.long)
    X_dev = torch.as_tensor(X_dev, dtype=torch.float32)
    y_dev = torch.as_tensor(y_dev, dtype=torch.long)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    best_state = copy.deepcopy(model.state_dict())
    best_score = -np.inf
    n_classes = model[-1].out_features

    for e in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            y_pred = model(X_dev).argmax(dim=1).cpu().numpy()
        cm = confusion_matrix(y_dev.cpu().numpy(), y_pred, n_classes)
        score = macro_accuracy(cm)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_print = "* best model"
        else:
            best_print = ""

        print(f"Epoch: #{e}\t| Loss: {loss:.6f}\t| Score: {score:.6f}\t| {best_print}")

    model.load_state_dict(best_state)
    return model


def predict(model, X):
    """Return integer class predictions for X."""
    import torch

    X = torch.as_tensor(X, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        return model(X).argmax(dim=1).cpu().numpy()


# ---------------------------------------------------------------------------
# 6. Metrics and reporting
# ---------------------------------------------------------------------------

def confusion_matrix(y_true, y_pred, n_classes):
    """Return an (n_classes, n_classes) count matrix, rows = true, cols = predicted."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for true_idx, pred_idx in zip(y_true, y_pred):
        if true_idx < 0 or true_idx >= n_classes or pred_idx < 0 or pred_idx >= n_classes:
            raise ValueError(
                f"Class indices out of range for {n_classes} classes: "
                f"true={true_idx}, pred={pred_idx}"
            )
        cm[true_idx, pred_idx] += 1
    return cm


def overall_accuracy(cm):
    """Correct predictions / total predictions."""
    total = cm.sum()
    if total == 0:
        return 0.0
    return float(np.trace(cm) / total)


def macro_accuracy(cm):
    """Mean of per-class recall (diagonal / row sum), each class weighted equally.

    Decide how to handle a class with zero test examples.
    """
    row_sums = cm.sum(axis=1)
    recalls = np.divide(
        np.diag(cm),
        row_sums,
        out=np.zeros(cm.shape[0], dtype=np.float64),
        where=row_sums != 0,
    )
    return float(np.mean(recalls))


def plot_confusion_matrix(cm, labels, save_path):
    """Save a row-normalized confusion matrix heatmap with labeled axes."""
    if cm.shape[0] != len(labels):
        raise ValueError(f"Label count {len(labels)} does not match confusion matrix shape {cm.shape}.")

    row_sums = cm.sum(axis=1, keepdims=True)
    row_norm = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(row_norm, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Row-normalized confusion matrix")

    for i in range(row_norm.shape[0]):
        for j in range(row_norm.shape[1]):
            value = row_norm[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if value > 0.5 else "black", fontsize=8)

    fig.colorbar(image, ax=ax, label="Recall")
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def print_report(cm, labels):
    """Print overall accuracy, macro accuracy, and per-class recall."""
    overall = overall_accuracy(cm)
    macro = macro_accuracy(cm)
    row_sums = cm.sum(axis=1)
    recalls = np.divide(
        np.diag(cm),
        row_sums,
        out=np.zeros(cm.shape[0], dtype=np.float64),
        where=row_sums != 0,
    )

    print(f"Overall accuracy: {overall:.3f}")
    print(f"Macro accuracy: {macro:.3f}")
    print("Per-class recall:")
    for label, recall in zip(labels, recalls):
        print(f"  {label:>8}: {recall:.3f}")


def main():
    args = parse_args()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    splits = build_subset(args.dataset_dir, args.per_class_train,
                          args.per_class_eval, args.seed, args.split_mode)

    if args.features == "mfcc":
        def featurize(items):
            return extract_features(items, args.dataset_dir, args.n_mfcc)
        figure_name = "mfcc_baseline_confusion.png"
    else:
        def featurize(items):
            return extract_encoder_features(items, args.dataset_dir,
                                            args.encoder_name, args.encoder_layer)
        figure_name = f"wav2vec2_layer{args.encoder_layer}_confusion.png"

    X_train, y_train = featurize(splits["train"])
    X_dev, y_dev = featurize(splits["dev"])
    X_test, y_test = featurize(splits["test"])
    X_train, X_dev, X_test = normalize_features(X_train, X_dev, X_test)
    print(f"Feature dimension: {X_train.shape[1]}")

    model = build_classifier(X_train.shape[1], len(LABELS), args.hidden_dim, args.seed)
    model = train(model, X_train, y_train, X_dev, y_dev, args.epochs)

    if args.split_mode == "random":
        figure_name = figure_name.replace("_confusion", "_randomsplit_confusion")

    y_pred = predict(model, X_test)
    cm = confusion_matrix(y_test, y_pred, len(LABELS))

    print_report(cm, LABELS)
    plot_confusion_matrix(cm, LABELS,
                          os.path.join(FIGURES_DIR, figure_name))


if __name__ == "__main__":
    main()

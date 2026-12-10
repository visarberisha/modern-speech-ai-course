#!/usr/bin/env python3
"""Exercise A: layer-by-layer similarity between a clean and a reverberant recording.

The two clips are the same LibriSpeech utterance (652-130726-0000) with and
without reverberation, sample-aligned and the same length, so frame t of one
encoding corresponds to frame t of the other. Each clip is run through a
pretrained (not fine-tuned) wav2vec2 model with output_hidden_states=True, and
every layer is compared with three cosine similarities:

	frame     mean over frames of cos(clean[t], reverb[t])
	pooled    cos(mean_t clean, mean_t reverb), one vector per utterance
	baseline  mean over frames of cos(clean[t], reverb[t + T/2]), the same
	          pair with frames deliberately mismatched

Layer "cnn" is extract_features (CNN output after the projection LayerNorm,
512-dim). Layer 0 is hidden_states[0], the input to the first transformer
layer; layer i >= 1 is the output of transformer layer i.

The baseline matters: transformer layers are anisotropic, so even unrelated
frames can have high cosine similarity. Compare frame against baseline, not
frame against 0.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model


CLEAN_RECORDING_PATH = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week09_self_supervised_models/clips/s1_clean_652-130726-0000.wav"
REVERB_RECORDING_PATH = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week09_self_supervised_models/clips/s1_reverb_652-130726-0000.wav"
OUTPUT_FIGURE = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week09_self_supervised_models/figures/a_layer_similarity_clean_vs_reverb.png"
MODEL_NAME = "facebook/wav2vec2-base"
SAMPLE_RATE = 16000


def parse_args():
    parser = argparse.ArgumentParser(description="Layer-by-layer cosine similarity of wav2vec2 hidden states for a clean/reverb pair.")
    parser.add_argument("--clean_path", default=CLEAN_RECORDING_PATH)
    parser.add_argument("--reverb_path", default=REVERB_RECORDING_PATH)
    parser.add_argument("--output_figure", default=OUTPUT_FIGURE)
    parser.add_argument("--model_name", default=MODEL_NAME)
    return parser.parse_args()


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path} is {sr} Hz; wav2vec2 expects {SAMPLE_RATE} Hz.")
    return audio


@torch.no_grad()
def extract_layers(audio, feature_extractor, model):
    """Return a list of (name, [frames, dim] tensor): cnn, then hidden_states[0..L]."""
    inputs = feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    outputs = model(inputs.input_values, output_hidden_states=True)
    layers = [("cnn", outputs.extract_features[0])]
    layers += [(str(i), h[0]) for i, h in enumerate(outputs.hidden_states)]
    return layers


def layer_similarities(clean, reverb):
    """Frame-aligned, utterance-pooled and mismatched-frame cosine similarity."""
    num_frames = min(clean.shape[0], reverb.shape[0])
    clean, reverb = clean[:num_frames], reverb[:num_frames]
    frame = F.cosine_similarity(clean, reverb, dim=-1).mean().item()
    pooled = F.cosine_similarity(clean.mean(0), reverb.mean(0), dim=0).item()
    shifted = torch.roll(reverb, shifts=num_frames // 2, dims=0)
    baseline = F.cosine_similarity(clean, shifted, dim=-1).mean().item()
    return frame, pooled, baseline


def plot(names, frame, pooled, baseline, output_figure):
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(x, frame, marker="o", label="frame-aligned (clean[t] vs reverb[t])")
    ax.plot(x, pooled, marker="s", label="utterance mean-pooled")
    ax.plot(x, baseline, marker="x", linestyle="--", color="gray", label="baseline (mismatched frames)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlabel("layer (cnn = extract_features, 0 = transformer input)")
    ax.set_ylabel("cosine similarity")
    ax.set_title("wav2vec2-base: clean vs. reverb, same utterance")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_figure), exist_ok=True)
    fig.savefig(output_figure, dpi=150)
    print(f"Saved figure to {output_figure}")


def main():
    args = parse_args()

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.model_name)
    model = Wav2Vec2Model.from_pretrained(args.model_name).eval()

    clean_layers = extract_layers(load_audio(args.clean_path), feature_extractor, model)
    reverb_layers = extract_layers(load_audio(args.reverb_path), feature_extractor, model)

    names, frame, pooled, baseline = [], [], [], []
    print(f"{'layer':>5}  {'frame':>7}  {'pooled':>7}  {'baseline':>8}  {'frame-base':>10}")
    for (name, clean), (_, reverb) in zip(clean_layers, reverb_layers):
        f, p, b = layer_similarities(clean, reverb)
        names.append(name)
        frame.append(f)
        pooled.append(p)
        baseline.append(b)
        print(f"{name:>5}  {f:7.3f}  {p:7.3f}  {b:8.3f}  {f - b:10.3f}")

    plot(names, frame, pooled, baseline, args.output_figure)


if __name__ == "__main__":
    main()

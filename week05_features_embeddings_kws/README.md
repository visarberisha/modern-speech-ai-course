# Week 5 — Engineered features, learned embeddings, and keyword spotting

## Central question

When do compact engineered features suffice, and when does a pretrained representation provide useful invariance?

## Learning goals

- Connect Mel filterbanks, log compression, DCT, MFCCs, and normalization.
- Distinguish features, embeddings, classifier heads, and decision thresholds.
- Prevent speaker and recording leakage across train/dev/test partitions.
- Compare systems at matched data splits and operating points.

## Read before class

1. Technion, [Speech Processing with Deep Learning](https://keshet.technion.ac.il/lorem-ipsum-dolor-sit-amet-consectetur-adipiscing-elit/): LPC, representations, and keyword-spotting portions.
    This webpage only summarizes the coures and does not show material for LPC, representations, and keyword spotting.
2. SpeechBrain, [What can I do with SpeechBrain?](https://speechbrain.readthedocs.io/en/stable/tutorials/basics/what-can-i-do-with-speechbrain.html).
3. Warden, [Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition](https://arxiv.org/abs/1804.03209).

## Clone

Primary repository: [speechbrain/speechbrain](https://github.com/speechbrain/speechbrain).

Locate the Google Speech Commands recipe using `rg --files | rg -i 'speech.*command|keyword'`. Read the recipe README, experiment entry point, YAML configuration, data preparation, and metric code before running training.

## Repository questions

1. Which behavior is controlled in Python and which in YAML?
2. How are unknown words, silence, augmentation, and speaker-independent splits represented?
3. Where are features normalized, and over which axes/data?
4. What changes when the encoder is frozen versus fine-tuned?

## Exercises

### A. MFCC baseline

Train a deliberately small keyword classifier on a small fixed subset. Produce a confusion matrix and report macro accuracy, not only overall accuracy.

### B. Frozen representation comparison

Replace MFCC summary features with embeddings from a provided pretrained speech encoder. Keep the split and classifier capacity as similar as practical.

### C. Leakage challenge

Ask AI to review the data pipeline for leakage. Verify each concern in the code and metadata. Intentionally construct one leaky split, quantify the inflated result, then remove it.

## Deliverable

A reproducible comparison with matched splits, one confusion analysis, one leakage demonstration, and a short answer to: “What invariance did the representation appear to learn?”


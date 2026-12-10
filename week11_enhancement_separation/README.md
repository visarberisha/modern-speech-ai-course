# Week 11 — Enhancement, separation, and downstream consequences

## Central question

Does speech that sounds cleaner necessarily become more intelligible to people or easier for ASR?

## Learning goals

- Distinguish denoising, dereverberation, source separation, target-speaker extraction, and beamforming.
- Explain masks, time-domain separation, permutation ambiguity, and common enhancement artifacts.
- Compare signal, perceptual, and downstream task metrics.
- Avoid evaluating an enhancement system only on the data conditions used to train it.

## Read before class

1. FAU AudioLabs, [Advanced Speech Processing topic overview](https://www.audiolabs-erlangen.de/fau/professor/habets/teaching/2025w-advanced-speech-processing).
2. SpeechBrain, [Speech Enhancement from Scratch](https://speechbrain.readthedocs.io/en/stable/tutorials/tasks/speech-enhancement-from-scratch.html).
3. SpeechBrain, [Source Separation tutorial](https://speechbrain.readthedocs.io/en/stable/tutorials/tasks/source-separation.html).

## Clone

Primary repository: [speechbrain/speechbrain](https://github.com/speechbrain/speechbrain).

Locate a current pretrained enhancement/separation interface, its recipe, YAML configuration, data preparation, loss, and evaluation metrics. Identify sample-rate and channel assumptions before running a model.

## Repository questions

1. Is the model estimating a mask, a waveform, or both?
2. How does the recipe match estimated sources with references?
3. Which losses are optimized, and which metrics are only reported?
4. What mismatch in train vs. test data would likely produce artifacts or suppression of valid speech?

## Exercises

### A. Controlled corruption

Mix clean speech with supplied noise at three measured SNRs. Preserve the clean reference, mixture, and exact mixing coefficients.

### B. Enhancement evaluation triangle

Run one pretrained enhancer. Compare at least one signal metric, a small blinded listening judgment, and fixed ASR WER. Find a case in which the metrics disagree.

### C. Artifact autopsy

Select one enhanced segment with a conspicuous artifact. Use waveform/spectrogram evidence and repository knowledge to propose two competing explanations. Design one follow-up test.

## Deliverable

Paired audio examples, an evaluation triangle table, artifact analysis, and a recommendation about when enhancement should be placed before ASR.


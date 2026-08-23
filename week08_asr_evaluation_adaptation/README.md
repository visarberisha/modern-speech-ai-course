# Week 8 — ASR evaluation, robustness, and adaptation

## Central question

When a benchmark reports one WER and one speed number, what population, normalization, segmentation, hardware, and application does that number actually describe?

## Learning goals

- Compute and interpret WER, CER, insertion/deletion/substitution counts, and real-time factor.
- Distinguish throughput from end-of-phrase response latency.
- Design paired robustness experiments and subgroup analyses.
- Reproduce a benchmark claim before attempting to extend or dispute it.

## Read before class

1. Moonshine, [`docs/using/benchmarks.md`](https://github.com/moonshine-ai/moonshine/blob/main/docs/using/benchmarks.md).
2. Moonshine, [`docs/models/accuracy.md`](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/accuracy.md).
3. Prabhavalkar et al., [End-to-End Speech Recognition: A Survey](https://arxiv.org/abs/2303.03329): evaluation and decoding portions.

## Clone

Continue with the pinned Moonshine repository. Inspect `core/benchmark.cpp`, `scripts/run-benchmarks.py`, `scripts/test-mobile-latency.sh`, model catalog metadata, and benchmark documentation. Use the repository's stated metric definitions rather than substituting a preferred one silently.

## Repository questions

1. What exactly starts and stops each latency timer?
2. Are model download, warm-up, VAD, resampling, and tokenization included?
3. How are Moonshine and Whisper segmented, and is that comparison favorable to one system?
4. Which result changes are treated as run-to-run noise?

## Exercises

### A. Partial reproduction

Reproduce one small benchmark comparison on available hardware. Run enough repetitions to show variability and report median plus range. If exact reproduction is impossible, state the blocking difference.

### B. Robustness matrix

Create a factorial test with at least two speakers and three conditions such as clean, additive noise, reverberation, compression, distance, or domain vocabulary. Use identical references and normalization.

### C. Benchmark critique and extension

Ask AI to identify threats to validity, verify each against code, then add one small measurement that makes the benchmark more informative—for example peak memory, first partial transcript time, energy use proxy, or subgroup WER.

## Deliverable

A benchmark card containing the claim, setup, code path, hardware, repetitions, uncertainty, limitations, and proposed decision rule for choosing a model in one concrete application.


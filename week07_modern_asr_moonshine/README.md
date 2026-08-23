# Week 7 — Modern ASR through Moonshine and Whisper

## Central question

How do two encoder-decoder ASR systems make different architectural choices about input duration, frontend representation, positional information, and inference?

## Learning goals

- Explain encoder-decoder ASR, autoregressive decoding, attention, and tokenization.
- Connect Moonshine's paper architecture to the current repository without assuming they are identical.
- Compare flexible-duration and fixed-window inference behavior.
- Separate parameter count, compute, memory, throughput, response latency, and WER.

## Read before class

1. Jeffries et al., [Moonshine](https://arxiv.org/abs/2410.15608): architecture, training, and evaluation sections.
2. Radford et al., [Robust Speech Recognition via Large-Scale Weak Supervision](https://proceedings.mlr.press/v202/radford23a.html): model and multitask-format sections.
3. Moonshine, [`docs/moonshine-vs-whisper.md`](https://github.com/moonshine-ai/moonshine/blob/main/docs/moonshine-vs-whisper.md).

## Clone

Primary repositories: pinned [Moonshine](https://github.com/moonshine-ai/moonshine) and [OpenAI Whisper](https://github.com/openai/whisper).

Moonshine targets in the current repository include `core/moonshine-model.cpp`, `core/moonshine-streaming-model.cpp`, model headers, catalog metadata, and tests. Whisper targets include audio loading, log-Mel preprocessing, model definition, decoding, and transcription orchestration.

## Repository questions

1. Which parts of the original Moonshine paper are visible in the current exported runtime, and which are hidden in model weights or training code?
2. How does each system turn arbitrary-duration audio into model inputs?
3. Where are special task/language tokens inserted?
4. What ends decoding, and what guards against repetition or implausible output?

## Exercises

### A. Architecture-to-code concordance

Create a table with one row per paper component. For each, cite current Moonshine runtime evidence, mark it as directly visible, inferred from metadata, or unavailable, and explain discrepancies.

### B. Duration sweep

Create equivalent utterances or clips of approximately 1, 3, 5, 10, and 20 seconds. Measure wall time and transcript behavior for comparable small Moonshine and Whisper models after warm-up.

### C. Decode a failure

Choose one substitution, deletion, insertion, repetition, or hallucination. Trace the preprocessing and decoding settings that could influence it, then change one setting or input condition.

## Deliverable

Concordance table, duration-versus-time plot, one ASR failure autopsy, exact model revisions, and a statement of what the experiment does not prove.


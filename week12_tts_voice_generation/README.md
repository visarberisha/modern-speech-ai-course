# Week 12 — TTS, text normalization, G2P, and voice generation

## Central question

How does a modern TTS stack convert ambiguous written text into pronunciations, prosody, and a waveform, and which failures originate before waveform generation?

## Learning goals

- Separate text normalization, tokenization, grapheme-to-phoneme conversion, acoustic modeling, and vocoding.
- Explain autoregressive, non-autoregressive, flow/diffusion, and end-to-end TTS at a systems level.
- Design a small listening test with randomized presentation and a defined question.
- Treat voice identity, cloning, consent, and model licenses as system requirements.

## Read before class

1. Stanford CS224S, [TTS foundations and deep-learning weeks](https://web.stanford.edu/class/cs224s/semesters/2025-spring/syllabus).
2. Hayashi et al., [ESPnet2-TTS](https://arxiv.org/abs/2110.07840): system overview and supported architectures.
3. Moonshine, [text-to-speech documentation](https://github.com/moonshine-ai/moonshine/blob/main/docs/using/text-to-speech.md).

## Clone

Primary repository: pinned [Moonshine](https://github.com/moonshine-ai/moonshine). Advanced reference: [espnet/espnet](https://github.com/espnet/espnet); use an instructor-provided sparse snapshot or notebook rather than requiring a full build.

Moonshine targets in the current tree include `core/moonshine-tts/src/text-normalize.cpp`, `moonshine-g2p.cpp`, language-specific G2P code, `piper-tts.cpp`, `zipvoice-tts.cpp`, their tests, and `examples/python/text_to_speech.py`.

## Repository questions

1. What happens to numbers, abbreviations, punctuation, heteronyms, and out-of-vocabulary words?
2. Which stages are language-specific?
3. Where does voice identity enter?
4. Which test cases protect linguistic behavior, and what important cases are absent?

## Exercises

### A. Frontend adversarial suite

Create 20 short inputs containing dates, currency, units, acronyms, proper names, heteronyms, punctuation, and multilingual text. Predict normalized text and/or pronunciation before synthesis.

### B. Trace and patch

Choose one unexpected frontend result. Trace it through normalization and G2P. Add a focused regression test and, if feasible, a minimal fix on the course branch. Do not make a broad language rule from one example.

### C. Listening experiment

Compare two voices, frontends, or TTS systems on a randomized subset. Ask one narrow question such as intelligibility of names, naturalness of phrasing, or pronunciation correctness. Preserve audio and test order.

## Deliverable

Adversarial suite, one verified code trace, test/patch or documented blocker, listening-test results, and a consent/license note for every voice used.


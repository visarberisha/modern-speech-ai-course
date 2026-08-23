# Week 4 — Pitch, formants, VAD, and phrase segmentation

## Central question

How do local acoustic estimates become boundaries and events that control an entire real-time speech system?

## Learning goals

- Connect energy, periodicity, pitch, spectral envelope, and learned VAD decisions.
- Distinguish frame-level detection, smoothing, hysteresis, and phrase segmentation.
- Measure false starts, missed speech, endpoint delay, and downstream ASR effects.
- Trace Moonshine phrase completion into the transcriber event flow.

## Read before class

1. Edinburgh Speech Processing, [The Source-Filter Model](https://speech.zone/courses/speech-processing/module-4-the-source-filter-model/).
2. Moonshine, [benchmark documentation](https://github.com/moonshine-ai/moonshine/blob/main/docs/using/benchmarks.md), focusing on phrase completion and response latency.
3. [Silero VAD repository overview](https://github.com/snakers4/silero-vad).

## Clone

Primary repositories: the pinned [Moonshine](https://github.com/moonshine-ai/moonshine) clone and [Silero VAD](https://github.com/snakers4/silero-vad).

Moonshine investigation targets include `core/voice-activity-detector.cpp`, its header and tests, `core/transcriber.cpp`, and the microphone transcription example. Paths are tied to the course-pinned revision and must be rechecked before release.

## Repository questions

1. Where does a frame-level score become “speech started” or “speech ended”?
2. What state or temporal context prevents rapid toggling?
3. Which parameter most directly trades endpoint latency against truncation?
4. Does ASR receive exactly the same audio under both VAD systems?

## Exercises

### A. Classical baseline

Build a simple short-time energy/ZCR detector. Tune it on one file only, then freeze its settings.

### B. Three-way comparison

Compare the classical detector, Silero VAD, and Moonshine segmentation on supplied audio containing silence, breaths, fricatives, background noise, and pauses. Measure boundary error and inspect at least five disagreements.

### C. Downstream consequence

Feed segments from two VAD configurations to the same ASR model. Determine whether apparent ASR errors are recognition errors or segmentation errors.

## Deliverable

One boundary timeline, a compact error table, five disagreement case studies, and a small configuration or instrumentation patch. Include an operational definition of “correct boundary.”


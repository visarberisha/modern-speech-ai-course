# Week 1 — Speech AI as a system

## Central question

What actually happens between microphone samples and a transcript, and how can we investigate a large unfamiliar repository without pretending to understand it?

## Learning goals

- Distinguish task, model, runtime, application, dataset, and metric.
- Clone and pin an upstream repository and create a course branch.
- Trace a public API into implementation code using search, tests, and AI assistance.
- Record audio provenance, sample rate, duration, compute time, and transcript.

## Read before class

1. Moonshine, [repository overview and architecture](https://github.com/moonshine-ai/moonshine).
2. Jeffries et al., [Moonshine: Speech Recognition for Live Transcription and Voice Commands](https://arxiv.org/abs/2410.15608): abstract, introduction, and system overview only.
3. Course [AI-assisted development protocol](../AI_DEVELOPMENT_PROTOCOL.md).

## Clone

Primary repository: [moonshine-ai/moonshine](https://github.com/moonshine-ai/moonshine).

Start with `README.md`, `docs/quickstart.md`, `docs/design/api-principles.md`, `examples/python/basic_transcription.py`, and the repository license. Do not begin in the model internals.

## Repository questions for AI-assisted investigation

Ask AI for a tentative trace, then verify it:

1. What is the smallest public entry point for file transcription?
2. Where does audio type, channel count, or sample rate become constrained?
3. Which code belongs to the application layer, library API, model wrapper, and runtime?
4. What is downloaded at runtime, and how would you pin it?
5. Which README claims are measurements, which are design goals, and which are product positioning?

## Exercises

### A. Black-box smoke test

Run the smallest provided transcription example on one supplied file and two student-recorded utterances. Record duration, sample rate, transcript, per-word wall-clock time, and hardware. Include one case the system gets wrong.

### B. Build a verified repository map

Draw a six-to-ten-node trace from the Python example to the C/C++ core and model execution layer. Every arrow must cite a file and symbol. Mark any section you could not verify. Suggestion: Have AI create a .vscode/settings.json file to help Intellisense link symbol definitions.

### C. One safe perturbation

Choose one: resample the input, change amplitude, add leading silence, use a very short utterance, or use a non-speech sound. Predict the effect before running it. Do not change several variables at once.

## Deliverable

A two-page repository field report, one trace diagram, a small script, the commit SHA, and the AI log. The conclusion must distinguish observed behavior from inferred architecture.


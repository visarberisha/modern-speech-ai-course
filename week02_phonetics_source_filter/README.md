# Week 2 — Production, phonetics, and source-filter intuition

## Central question

Which visible acoustic patterns arise from the sound source, and which arise from the vocal-tract filter?

## Learning goals

- Relate articulation, voicing, coarticulation, formants, harmonics, and prosody.
- Use Praat algorithms from Python rather than relying only on a GUI.
- Identify where a wrapper delegates to an established native implementation.
- Recognize when an acoustic measurement is an estimate with assumptions, not ground truth.

## Read before class

1. Edinburgh Speech Processing, [Phonetics and Representations of Speech](https://speech.zone/courses/speech-processing/module-1-phonetics-and-visual-representations-of-speech/).
2. Edinburgh Speech Processing, [Acoustic Phonetics](https://speech.zone/courses/speech-processing/module-2-acoustic-phonetics/).
3. Parselmouth, [project overview](https://github.com/YannickJadoul/Parselmouth), especially its explanation of direct access to Praat code.

## Clone

Primary repository: [YannickJadoul/Parselmouth](https://github.com/YannickJadoul/Parselmouth).

Inspect the examples and documentation before native bindings. Use `rg` to find how a Python call reaches a Praat operation. The goal is not to understand the full Praat codebase.

## Repository questions

1. Which measurements have dedicated Python objects and which require `parselmouth.praat.call`?
2. Where do default pitch floor, ceiling, time step, and formant settings enter?
3. What does Parselmouth implement itself versus expose from Praat?
4. How could a plausible default systematically fail for children, high-pitched voices, creaky voice, or noisy recordings?

## Exercises

### A. Acoustic inventory

Record or use supplied examples containing two vowels, a voiced/voiceless consonant contrast, and a pitch movement. Extract waveform, spectrogram, pitch, intensity, and first two formants. Annotate which patterns are attributed to source and filter.

### B. Parameter sensitivity

Vary one pitch or formant-analysis parameter over a defensible range. Plot the resulting tracks and identify frames where the algorithm changes interpretation. Listen and visually inspect rather than choosing the smoothest output automatically.

### C. AI versus acoustic evidence

Give AI only the measurement table and ask it to infer the speech contrast. Then give it plots and audio descriptions. Document what additional evidence changes its explanation and where it remains unjustifiably confident.

## Deliverable

A reproducible analysis script, four annotated figures, one parameter-sensitivity table, and a short statement about what the measurements cannot establish.


# Week 3 — Short-time analysis and speech representations

## Central question

What information is preserved or discarded when a waveform becomes an STFT, log-Mel spectrogram, MFCC sequence, or learned frontend representation?

## Learning goals

- Explain framing, windowing, hop size, FFT size, magnitude, phase, and time-frequency resolution.
- Trace a feature function from public API to implementation and tests.
- Reconstruct speech and listen to representation-induced artifacts.
- Contrast hand-designed frontends with Moonshine's learned convolutional frontend.

## Read before class

1. Edinburgh Speech Processing, [Digital Speech Signals](https://speech.zone/courses/speech-processing/module-3-digital-speech-signals/).
2. McFee et al., [librosa: Audio and Music Signal Analysis in Python](https://conference.scipy.org/proceedings/scipy2015/brian_mcfee.html).
3. Moonshine, [`docs/models/quantization.md`](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/quantization.md), especially the description of the convolutional frontend.

## Clone

Primary repository: [librosa/librosa](https://github.com/librosa/librosa). Reuse the pinned Moonshine clone from week 1.

In librosa, locate the STFT, inverse STFT, Mel filterbank, and display code plus their tests. In Moonshine, use repository search to identify references to the frontend and raw-audio input; do not assume the original 2024 implementation matches the current runtime.

## Repository questions

1. How do centering and padding alter the apparent timing of events?
2. Which parameters control the number and spacing of frames and frequency bins?
3. Where is phase retained, discarded, or reconstructed?
4. Why might a learned convolutional frontend be useful for deployment and quantization?

## Exercises

### A. Implement, compare, verify

Implement a minimal framed STFT using NumPy. Compare its magnitude output with librosa on a controlled sinusoid and one speech file. Account for any discrepancy by identifying normalization, padding, centering, or window conventions.

### B. Resolution listening lab

Create three analysis settings with different frame and hop sizes. Compare narrowband/wideband spectrogram behavior, reconstruct each signal, and identify what changes are visible, audible, or neither.

### C. Representation stress test

For a short utterance, measure how waveform duration maps to STFT frames and Moonshine input handling. Form a hypothesis about how compute should scale with duration and save it for testing in weeks 7–8.

## Deliverable

Notebook or script, numeric equivalence test, three paired spectrogram/audio examples, and a representation ledger listing what each transform retains and discards.


# Week 4 — AI interaction log
## Student: Charlie Nicholson

Verbatim prompts from two Claude Code sessions, in chronological order, each
followed by a short summary of the assistant's response. Entries 1-10 are from the
earlier session (classical detector: theory, debugging, decision logic); entries
11-17 are from the later session (Moonshine/Silero VAD comparison and transcripts).
Required by `AI_DEVELOPMENT_PROTOCOL.md`.

---

### 1

> Is my answer to question number 4 correct? Answer by looking at Moonshine source. I believe the file to look at is core/transcriber.cpp and the function is transcribe_without_streaming.

- Confirmed the verdict "No" is correct: `transcribe_without_streaming` (`core/transcriber.cpp:649`) builds its own `TranscriberStream` and VAD, and the model is only ever called on `segment.audio_data` (`transcriber.cpp:1109`), never on the raw input array.
- Flagged "ASR only receives segments containing voice" as imprecise: 0.512 s of look-behind is prepended at every onset (`vad_look_behind_sample_count = 8192`, `voice-activity-detector.cpp:184`), so each segment carries pre-onset silence.
- Other omissions: audio is resampled to 16 kHz inside the VAD before segmenting; speech approaching 15 s is force-split by a probability fade; up to `hop_size - 1` tail samples are left unflushed in the remainder buffer and dropped.
- Key point for Exercise C: `transcribe_without_streaming` re-runs Moonshine's own VAD over whatever it is given, so externally pre-segmented audio is re-segmented unless `vad_threshold` is set to 0.
- Supplied a rewritten answer for the deliverable.

---

### 2

> Explain the theory and how to build a short-time energy/ZCR detector. Are these two ways of saying the same thing?

- No. Energy is an amplitude measure blind to frequency; ZCR is scale-invariant (a positive gain flips no signs) and estimates a spectral-centroid proxy - by Rice's formula, crossings/s = 2*f_rms.
- The complementarity: voiced frames are high-energy/low-ZCR, fricatives low-energy/high-ZCR, and broadband silence is low-energy/high-ZCR. So energy alone truncates fricatives, and ZCR alone cannot separate /s/ from room noise.
- Build recipe (essentially Rabiner-Sambur): DC removal, 25 ms / 10 ms framing, energy in dB, noise-floor estimate, two energy thresholds with hysteresis, ZCR used only to extend boundaries outward, then min-duration and gap-merge rules.
- Gave the feature-extraction code and advised freezing parameters after tuning on one file, per the README.

---

### 3

> is Pratt intensity similar to short-time energy?

- Yes, the same quantity with four different conventions, read from `Parselmouth/praat/fon/Sound_to_Intensity.cpp:104-119`.
- Praat computes a weighted mean of power, `sum(w*x^2)/sum(w)`, not the textbook `sum((w*x)^2)`.
- Its window is pitch-adaptive: physical window = 6.4/pitch_floor (64 ms at the 100 Hz default), sized to span >= 3.2 glottal periods so the contour does not ripple at F0; default time step 0.8/pitch_floor; Kaiser-20 window; per-frame mean subtraction.
- dB is referenced to 2e-5 Pa, so absolute values are meaningless for a normalized wav; only differences are interpretable.
- To cross-check an own implementation: `minimum_pitch=256`, `time_step=0.010`, and expect a constant +93.98 dB offset.
- Caution for boundary work: the 64 ms default window smears onsets/offsets by ~+/-32 ms.

---

### 4

> resolve runtime error in classical_vad. Feel free to make minor edits for includes and function calls

- Five defects, each hidden behind the previous; fixed all and confirmed a clean exit 0.
- `from scipy.signal import hamming` - removed in modern SciPy (1.18.1 here), now `scipy.signal.windows`. Also deleted a stray `from moonshine.examples...make_notebook import build`, which would have been the next ImportError.
- `frame_signal` returned a Python list, so `frames ** 2` raised TypeError; now `np.stack`. Hoisted the window build out of the loop.
- `calculate_energy` summed the entire array to a scalar; added `axis=1` for per-frame values.
- `calculate_zcr` had an IndexError (`zcr[i] += 1` against an empty list) and compared `np.sign(s)` with `np.sign(s+1)` - the sample's value plus one, not the next sample.
- `load_audio` never normalized int16: the stereo mixdown and the float cast both changed the dtype before the check ran, so samples peaked at 22161 instead of 0.68. Energy range moved from 23..81 dB to -67..-9 dB.
- Sanity check: mean ZCR 0.051 in the loudest 20% of frames vs 0.156 in the quietest, the expected inverse relationship.

---

### 5

> my classic_vad doesn't perform very well. It detect speech even though it is just background white noise. How might I improve my detect_speech function? Only suggest edits, do not write code.

- Measured the failure on `check_the_mic.wav`: energy exceeded threshold on 4.8% of frames while 48.1% were labeled speech, so the ZCR disjunct was doing nearly all the triggering.
- Root cause is structural, not tuning. The start rule ORed ZCR with energy, letting noise (high ZCR by definition) originate a speech decision; the stop rule ANDed them, so once noise triggered onset the detector could never release and latched on.
- Recommended: gate ZCR behind energy, make the stop condition energy-only, derive thresholds from a per-file noise floor in dB rather than the absolute `energy_threshold=2`, use genuinely asymmetric hysteresis levels, add min-duration and gap-merge rules.
- Also flagged a ~50 ms alignment error (the smoothed window covers frames i..i+9 but is stored and plotted at index i), band-limiting energy to roughly 300-3400 Hz, and adding an autocorrelation periodicity test - `440hz_sine.wav` currently reads as 99.8% speech.

---

### 6

> Explain this further Your start rule ORs ZCR with energy — it must gate ZCR behind energy instead. I believe I am already doing this

- Showed the counter-evidence: of 6 onsets on `check_the_mic.wav`, 5 fired with the energy test returning False, at peak amplitude 0.00003 (about -90 dBFS), one with smoothed ZCR 0.99 - dither in digital silence.
- The confusion is short-circuiting. In `A or B`, energy being true skips B, which feels like energy is in charge; but when energy is false, `or` delegates to ZCR and lets it overrule, which is the opposite of gating.
- ZCR is scale-invariant, so it carries no information about whether sound is present: an inaudible attenuated fricative and a loud one have identical ZCR. It can only discriminate among frames energy has already established are non-silent.
- Therefore untunable: any threshold excluding noise (ZCR ~0.5-1.0) also excludes fricatives (~0.4-0.6).
- Gave two gated structures: the Rabiner-Sambur two-stage form, and a single-pass conjunctive clause carrying its own energy precondition.

---

### 7

> I modified my detection logic, and am getting pretty good result. However, a lot of windows fall to the default = True class. Is there a condition I am missing or is it just a matter of tuning parameters?

- Neither. First observation: all three non-silence branches returned True, so `determine_speech` reduced exactly to `smoothed_energy >= energy_low_thresh` and ZCR had no effect on the output at all - the voiced/unvoiced split only fed `class_counts`.
- Derived the default region from the elif chain: `E_lo <= E <= E_hi` and `Z < Z_T`, i.e. the intermediate energy band with low ZCR. Structurally inevitable once there are two thresholds, and the reason for having two.
- Those frames are undecidable in isolation - a decaying vowel tail and above-floor room tone look identical frame-by-frame. The classical resolution is to inherit the previous decision, which is what the commented-out hysteresis branch had been doing.
- Measured 48-58% default on the quieter files; resolving default by history instead of True moved `ten_sec_rec.wav` from 81.5% to 63.5% speech with no threshold changes.
- Also flagged the unvoiced gate sitting directly on the silence floor, a redundant condition in branch 2, and thresholds still being absolute constants on a linear sum.

---

### 8

> This is too wordy to clearly understand. Suggest actual decision logic code, without modifying my file.

- Gave a four-outcome branch block with three distinct behaviors - False, True, and inherit - with `speech` initialized once before the loop so the `else` carries state.
- Gave per-file threshold derivation in dB from a 20th-percentile noise floor, and advised smoothing `edb` rather than linear energy so one loud frame cannot dominate the window.
- Gave a post-pass that merges short gaps then drops short segments, in that order.

---

### 9

> how is zcr_gate determined and why do you suggest a third energy threshold?

- Corrected an ordering flaw in the previous block: with `zcr_gate` below `energy_low_thresh`, the silence branch catches those frames first and the ZCR branch never fires. The ZCR test must precede the silence test.
- Rationale for a third threshold: the ZCR branch needs an energy precondition lower than the silence line, or it admits nothing energy had not already granted, but above the floor, or it admits noise. Three thresholds for three questions - loud enough to be certain, quiet enough to be certain it is nothing, and above the floor by enough that high ZCR is worth believing.
- Correction to a number given in that answer: an initial claim that high-ZCR noise sits 1-2 dB above the floor was asserted without measurement and is wrong. Measured, relative to the 20th-percentile floor: high-ZCR noise far from speech sits at -66.6, -33.2, -5.1 and +7.8 dB on Shakespeare3, med_length_rec, ten_sec_rec and noise_with_voice; fricatives near confirmed speech sit at +7.0 to +15.1 dB. The fricative figure was about right; the noise figure was not.
- Consequence: no single margin works across the set. On `noise_with_voice.wav` noise (+7.8) and fricatives (+12.8) are only 5 dB apart, so `floor + 3` is far too permissive there, while `floor + 10` would reject the fricatives on `ten_sec_rec` (+7.0) and `med_length_rec` (+8.0).
- So the proximity restriction is the fix, not a refinement: run the ZCR rescue only within ~250 ms of an energy-confirmed boundary, as a second pass over segments, so noise in the middle of a silent stretch is never tested.

---

### 10

> Dump all of my verbatim prompts along with a short summary of your response to AI_LOG for week04. This chat predates my other chat, so put these prompts first.

- Prepended entries 1-10 from this session and renumbered the existing entries to 11-17.
- Re-ran the `zcr_gate` separation measurement while writing entry 9 and corrected the fabricated figures there.

---

### 11

> Encapsulate classic_vad in an object that other files can create and interact with. Keep all the functionality the exact same.

- Rewrote `code/classical_vad.py` as a `ClassicalVAD` class; analysis parameters moved to `__init__`, pure functions became `@staticmethod`s.
- Added `preprocess`, `compute_thresholds`, and `run` as reusable entry points; `run` returns audio, frames, energy, edb, zcr, thresholds, and vad.
- Verified against the pre-refactor code on a synthetic file: `edb`, `zcr`, and `vad` bit-identical.

---

### 12

> Im confused: I thought moonshine used silero VAD as its VAD engine. If that's true I am confused what value comparing Silero VAD and Moonshine segmentation would give considering they are the same thing.

- Confirmed the premise: Moonshine calls the same Silero ONNX network, but only for raw per-chunk probabilities.
- Moonshine ignores Silero's own flag and state machine (`min_speech_duration_ms`, `min_silence_duration_ms`, `speech_pad_ms`, hysteresis) and substitutes a 512 ms boxcar average, a single threshold, 512 ms of pre-roll, and a forced cut on long segments.
- Silero's reference `get_speech_timestamps` is offline; Moonshine is causal, even on files.
- Conclusion: the comparison isolates the decision layer with the acoustic model held constant.
- Flagged a possible bug: the long-segment fade ramp at `voice-activity-detector.cpp:172-179` appears inverted relative to its comment, so segments may cut near 10 s rather than 15 s. Untested.

---

### 13

> Resolve my moonshine import error. I'm not sure which import will give me vad

- `moonshine_voice` 0.1.5 exposes no VAD symbol; the detector is C++ only and reachable solely through `Transcriber`.
- Wrote `code/moonshine_vad.py` (`MoonshineVAD` + `load_vad`) using the undocumented `skip_transcription` option, which sets the model source to NONE so each transcript line is a bare VAD segment.
- Fixed a second error behind it: `silero_vad.read_audio` requires torchaudio or torchcodec, so audio loading now goes through `ClassicalVAD.load_audio`.
- Noted that `SileroVad` is a leaked global static whose LSTM state persists across runs, shifting boundaries by ~32 ms between repeated runs in one process.

---

### 14

> help fix my runtime error of importing moonshine load_tokenizer

- `load_tokenizer` and `transcribe` do not exist in `moonshine_voice`; the tokenizer lives in the model directory and is driven from C++.
- Replaced them with `get_model_for_language("en")` (returns a path/arch tuple) and a `Transcriber`, calling `transcribe_without_streaming`.
- Set `vad_threshold=0.0` on the ASR transcriber so its internal VAD does not re-segment the upstream VAD's output.
- Used `"en"` rather than `"english"` to avoid a spurious non-commercial license notice.

---

### 15

> Silero VAD leads to non-null STT on the noise_with_voice.wav file. However, moonshine VAD leads to null STT even though it correctly detects the speech area. Are the moonshine_speech_timestamps of correct scale to locate the speech?

- Yes, the scale was wrong at the call site, not in the timestamps.
- Moonshine returns seconds; Silero returns sample indices. The call passed `timestamps_are_samples=True`, so `audio[8:11]` was sliced instead of `audio[143840:186400]`.
- The plot looked correct because it already passed `values_are_samples=False` for the same list.
- One-line fix; Moonshine VAD then produced the cleanest transcript of the three.

---

### 16

> Help me make sense of why the classical VAD has a null transcript, even though it classified the speech portion as voice. It does classify the noise in the recording as voice, but why does this create a null transcript.

- The empty string is a returned line with zero decoded tokens, not a missing result or a "no speech" signal.
- The classical detector kept 1.83 s of the 2.66 s utterance as two regions with a 0.36 s hole cut mid-phrase, then wrapped the fragment in 6.3 s of leading and 2.9 s of trailing noise.
- Dropping only the leading noise regions restored the transcript, establishing the prefix as the trigger.
- Silence-padding sweep showed a sharp asymmetry: ~1 s of leading silence is fatal, 5 s of trailing silence is harmless, on both model architectures. Consistent with Moonshine's 512 ms pre-roll and Silero's 30 ms pad.
- Per-region transcription is more informative: the noise region hallucinates "Thank you for watching!" and the spliced utterance yields "Hello." / "This is Charlie 6." All are segmentation errors, not recognition errors.

---

### 17

> Dump all of my verbatim prompts in this conversation to a file in week04 called AI_LOG.md. For each prompt provide a very short bulleted summary of your response.

- Wrote this file.

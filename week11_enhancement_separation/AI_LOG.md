# AI Log: Week 11 (Enhancement, separation, and downstream consequences)

Assistant: Claude Code (Claude Opus 5.5), 2026-11-18.
Each entry gives the student's prompt verbatim, followed by a summary of the assistant's response. Where it helps, a context note says what was selected in the editor.

---

## 1. Does Repository Question 2 need a separation model?

> **Prompt:** Is this question now asking about a separation model: "How does the recipe match estimated sources with references?"
> Do I need to find both an enhancement and separation model to answer these questions?

*Context: the selected text was Repository Question 2 in EXPERIMENTS.md.*

**Summary of response:**
- **Yes, the question comes from separation.** A separation model outputs several sources in an arbitrary order, so the recipe has to decide which estimate goes with which reference. The standard fix is permutation invariant training (PIT), which takes the lowest loss over all pairings. SpeechBrain's separation recipes (for example SepFormer on WSJ0-2mix) wrap the SI-SNR loss in a PIT wrapper.
- **The spectral-mask enhancement model still has an answer.** It produces one estimate and compares it to one clean reference, so the matching is fixed and one-to-one.
- **No second model needed.** Answer all four questions for the enhancement model. For Q2, add a sentence contrasting it with PIT in a separation recipe; reading that recipe's loss code is enough.
- **Detail worth mentioning:** some SpeechBrain enhancement models are built on separation architectures (SepFormer trained for enhancement on WHAM!) and may still pass through the PIT wrapper with a single source.

---

## 2. A hint for Repository Question 4

> **Prompt:** Give me a hint on question 4 without giving me answers.

*Context: the selected text was my draft answer to Q4, which said that swapping the clean reference for a different clip would make training ineffective.*

**Summary of response:**
- **The draft answers a different question.** It describes corrupted training labels. The question is more likely about a mismatch between the training data and the audio given to the model at inference.
- **Guiding questions only, no answers:**
  - What dataset, noise types, SNR range and recording conditions does the recipe's YAML and data-prep script use?
  - What does a mask model learn speech looks like, and what happens to speech it rarely saw?
  - What does it learn noise looks like? What about noise with an unfamiliar shape, noise that overlaps speech in frequency, or distortion that isn't additive noise?
  - What happens if the input breaks the sample-rate and channel assumptions?
  - How do the SNRs chosen for Exercise A compare with the training SNR range?
- **For a strong answer:** name one specific mismatch, explain how it causes artifacts or suppression of valid speech, and back it up with evidence from the recipe.

---

## 3. Bugs in `load_libri`

> **Prompt:** Dont fix my function, but tell me what the bugs are and what api functions to use to resolve the issue.     file = sorted(chapter_dir.glob("*.flac"))[rng.integers(len(chapter_dir))]
>                                                            ^^^^^^^^^^^^^^^^
> TypeError: object of type 'PosixPath' has no len()

*Context: the selected text was the `load_libri` function in code/enhancement.py.*

**Summary of response (no code changes):**
- **The crash:** `len()` was called on `chapter_dir`, which is a single folder `Path`, instead of on the list of `.flac` files inside it. Fix: store the sorted glob result in a variable, then take its length and index into it. `rng.choice(seq)` can replace the `integers(len(...))` step.
- **Sampling bias:** picking a chapter first and then a file isn't uniform over files; files in small chapters get picked more often. Sample from the full file list if every utterance should be equally likely.
- **Performance:** `rglob` walks the whole LibriSpeech tree on every call. Scan once and reuse the result, or cache it with `functools.lru_cache`.

---

## 4. Bugs in `build_noise` and adding resampling

> **Prompt:** Check this function for bugs and implement the resampling.

*Context: the selected text was the `build_noise` function in code/enhancement.py.*

**Summary of response (code changed):**
- **Bugs found and fixed:**
  - `load_audio` returns only the array, not `(audio, sr)`, and it raises an error for any file that isn't 16 kHz, so the resampling branch could never run. `build_noise` now reads the file with `sf.read` directly.
  - `audio.repeat()` with no arguments raises an error, and `np.repeat` repeats individual samples rather than looping the clip. Replaced with `np.tile(audio, ceil(length / len(audio)))` followed by a crop.
  - An empty noise file would loop forever. It now raises an error.
  - Fixed extra indentation on the downmix line.
- **Resampling:** `scipy.signal.resample_poly` with the ratio reduced by the greatest common divisor (for example 160/441 for 44.1 kHz to 16 kHz). It includes anti-alias filtering. Tested on a 1-second stereo 44.1 kHz file; the output had the expected length.
- **Data check:** all four MUSAN noise files are already 16 kHz mono (12–22 s long), so the resampling branch is only a safeguard.
- **Problems reported in `main()` but not changed:**
  - `noise` was passed where the variable is `noise_audio`.
  - `NOISE_OPTIONS` and `NOISE_SNR` were sets, so the loop order can change between runs.
  - The output path wrote files next to the `outputs` folder instead of inside it.
  - The mixing coefficients weren't saved anywhere.

---

## 5. Completing the experiment pipeline in `enhancement.py`

> **Prompt:** Complete the last components of my enhancement.py file according to the comments.

**Summary of response (code changed, smoke-tested):**
- **Enhancer:**
  - The `from speechbrain.recipes...` import can't work, because recipes are training scripts, and the spectral-mask recipe's checkpoint is only on Dropbox.
  - Switched to `SpectralMaskEnhancement` with `speechbrain/metricgan-plus-voicebank`, a spectral-mask model trained on VoiceBank-DEMAND.
  - Installed the local SpeechBrain clone (editable, 1.1.1) and `pystoi` into the venv.
- **Implemented the TODO comments, for each clip × noise × SNR condition:**
  - Enhance the mixture, trimmed or padded to the input length.
  - Compute STOI for clean, noisy and enhanced against the clean reference inside the mixture.
  - For the first clip only, save a three-panel spectrogram PNG and the enhanced WAV.
  - Transcribe noisy and enhanced audio with Whisper base.en; the clean audio is transcribed once per clip.
  - Compute WER after normalizing both sides with `EnglishTextNormalizer`.
  - Write `results.tsv` and `results.jsonl`, print a per-SNR summary, and count the conditions where STOI and WER disagree.
- **Changes outside the TODOs:**
  - `mix_pair_at_snr` now also returns the mixing coefficients (noise gain, the clipping guard's output scale, and the measured SNR). The mixing arithmetic is unchanged.
  - Changed the noise and SNR sets to tuples so the loop order is fixed.
- **Smoke test (1 clip, 1 noise, 3 SNRs):** the measured SNRs matched the targets exactly. STOI improved at every SNR while WER got worse (for example 0.286 → 0.643 at 0 dB), which is an Exercise B disagreement case. The 0 dB spectrogram showed candidate artifacts for Exercise C: broadband streaks near 2.9 s and a hard cutoff near 7.8 kHz.
- **Not implemented:** the blinded listening judgment. Offered to add shuffled A/B files with a hidden key.

---

## 6. Is jiwer necessary?

> **Prompt:** Do I really need jiwer?

**Summary of response:**
- **Not strictly.** WER is word-level edit distance divided by the number of reference words, about 10 lines of dynamic programming.
- **Recommended keeping it anyway:**
  - It's already installed.
  - It's the standard implementation, so results match what others report and you avoid edge-case bugs.
  - `jiwer.process_words` breaks errors into substitutions, deletions and insertions. A rise in deletions would be evidence that the enhancer suppresses speech.
- **Offered** to add those counts as columns in `results.tsv`.

---

## 7. How to plot the STOI and WER differences

> **Prompt:** How might I plot the STOI difference and WER difference to illustrate the distribution of my results.

**Summary of response:**
- **Sign convention:** ΔSTOI = enhanced − noisy and ΔWER = noisy − enhanced, so positive means enhancement helped for both metrics.
- **Figure 1:** a ΔSTOI vs ΔWER scatter with reference lines at 0. Quadrants show where the metrics agree or disagree. Color shows SNR (one blue from light to dark, checked with the dataviz palette validator) and marker shape shows noise type. Vertical jitter separates points, because WER moves in whole-word steps.
- **Figure 2:** box plots with points overlaid for each SNR. ΔSTOI and ΔWER go in separate panels with their own y-axes rather than one plot with two y-axes.
- **Gave a matplotlib code example,** and suggested reporting quadrant counts and splitting the plots by noise type.

---

## 8. Implementing the plots

> **Prompt:** implement this in code/plot_results.py

**Summary of response (new file, run on the full 120-condition results):**
- **Created `code/plot_results.py`.** It writes `delta_scatter.png`, `delta_by_snr.png` and `delta_by_noise.png` to `outputs/` and prints quadrant counts and median deltas.
- **Findings:**
  - WER improved in only 6 of 120 conditions and got worse in 72.
  - The median ΔWER was negative at every SNR: −0.27 at −5 dB, −0.06 at 0 dB, −0.03 at +5 dB.
  - In 38 of 120 conditions STOI rose while WER got worse.
  - 42 conditions had unchanged WER, so the quadrant counts add up to 78.
- **By noise:**
  - Noise 0015 cuts STOI sharply at −5 dB, which may mean speech is being suppressed.
  - Noise 0007 shows the strongest disagreement: STOI up, WER much worse.
  - Noise 0053 is barely affected.
- **Caveat:** with 10 utterances per cell, single clips can dominate; check the transcripts before interpreting WER values of −1.0.

---

## 9. Writing this log

> **Prompt:** Dump this log including verbatim prompts and a short summary of your responses to AI_LOG.md in week11

**Summary of response:** wrote this file, following the format of the earlier weeks' logs.

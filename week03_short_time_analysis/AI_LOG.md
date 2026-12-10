# Week 3 - AI Assistance Log
## Student: Charlie Nicholson

This log records my prompts verbatim, with a summary of the assistant's responses
and what changed in the code as a result.

---

## 1. Outline for a NumPy STFT script

**My prompt:**

> Write me an outline in stft.py. I want to call it with an argument that points to my audio file, and I want it to plot a spectrogram STFT using NumPy. Do not give me the full implementation

**Summary of the exchange:**

The assistant wrote `code/stft.py` as function signatures, docstrings, and `TODO`
comments with no working code, split into steps I could implement and test one at
a time: `parse_args`, `load_audio`, `make_window`, `frame_signal`, `stft`,
`to_db`, `time_freq_axes`, `plot_spectrogram`, and `main`.

Several TODOs were phrased as questions pointing at the conventions that usually
explain a mismatch with librosa in Exercise A: periodic vs. symmetric Hann
windows, the padding mode used for centering, `20 * log10` vs. `10 * log10`, and
how centering shifts the time axis. The matplotlib backend guard from the week 2
scripts was reused so figures still save when there is no display.

---

## 2. Figure did not appear

**My prompt:**

> My figure did not plot. Why not?

**Summary of the exchange:**

The figure had been created; I was looking in the wrong place. Two causes:

- `plot_spectrogram` called `plt.savefig()` but never `plt.show()`, so no window
  ever opened even though `DISPLAY` was set.
- The output path `"stft_spectrogram.png"` is relative, so the PNG landed in the
  directory I launched the script from (the project root) instead of next to the
  script.

The assistant also flagged a bug in `load_audio`: the array is cast to `float32`
*before* the `int16`/`int32` checks, so neither branch can ever match and the
samples are never scaled into [-1, 1]. It is invisible in the plot because
`to_db` normalizes against the maximum, but it matters when comparing raw
magnitudes against librosa.

---

## 3. Log-scale frequency axis

**My prompt:**

> Make the modification to plot the y axis in log scale

**Summary of the exchange:**

`plt.yscale('log')` was added, and the 0 Hz DC bin dropped from the plot
(`freqs[1:]`, `S_db[1:]`) because a log axis cannot represent zero. The axis now
starts at the first FFT bin, about 47 Hz for a 48 kHz file with `n_fft=1024`.

Two observations from the resulting figure: the low end looks stretched and
blurry because every bin is the same 46.9 Hz wide but occupies far more vertical
space on a log axis, and a bright band below roughly 150 Hz runs the length of
the clip even during silence, which suggests a DC offset or low-frequency rumble
in the recording rather than speech.

---

## 4. Matching colors between the two spectrograms

**My prompt:**

> how to get my stft and stft_librosa to plot with the same color

**Summary of the exchange:**

The two scripts were using different colormaps by default. `plt.pcolormesh` uses
matplotlib's default `viridis`; `librosa.display.specshow` infers its own, which
is `magma` for all-negative dB data and `coolwarm` if any value exceeds zero.

Fix: pass the same `cmap` *and* the same `vmin`/`vmax` to both. Pinning
`vmin=-80, vmax=0` also makes a given color mean the same dB level in both
figures, instead of each plot autoscaling to its own data. Both scripts already
produce a -80..0 dB range, since my `to_db` subtracts the max and clips at
`top_db=80`, matching `amplitude_to_db(ref=np.max)`.

The assistant also caught a stray `plt.pcolormesh(times, freqs[1:], ...)` line I
had copied into `stft_librosa.py`, where `times` and `freqs` do not exist. It
would crash before saving and would draw over the `specshow` output.

---

## 5. Improving frequency resolution (discussion only)

**My prompt:**

> Don't code. How would I achieve better frequency resolution in stft.py

**Summary of the exchange:**

Bin spacing is `sr / n_fft`, which is about 46.9 Hz for my 48 kHz file with a
1024-sample (21 ms) window. Options discussed:

- **Longer window.** The only change that genuinely separates nearby frequencies.
  2048 gives about 23 Hz, 4096 about 12 Hz, at the cost of smearing short events
  in time. This is the narrowband/wideband trade-off in Exercise B.
- **Zero padding** (`n_fft` larger than the window). More, closer-spaced bins and
  a smoother plot, but no new detail: it interpolates between existing points.
  Requires separating `win_length` from `n_fft`, which my script currently
  conflates in one `window_size` variable.
- **Window shape.** Rectangular gives the narrowest peaks but heavy leakage;
  Hann roughly doubles peak width with far less leakage. A trade-off, not a win.
- **Downsampling first.** 16 kHz with a 1024-sample window means 64 ms frames and
  about 15.6 Hz bins. This is really the "longer window" option in disguise.

Hop size does not affect frequency resolution at all; it only sets how many
frames per second appear on the time axis.

---

## 6. Does librosa resample automatically?

**My prompt:**

> does audio get downsampled automatically by librosa?

**Summary of the exchange:**

Yes by default, but my script disables it. `librosa.load` resamples to 22,050 Hz
unless `sr=None` is passed. Measured on `pecan_pie_octave_up.wav`:

| Call | Sample rate | Samples |
|---|---|---|
| `librosa.load(path)` | 22,050 Hz | 29,174 |
| `librosa.load(path, sr=None)` | 48,000 Hz | 63,507 |

`stft_librosa.py` passes `sr=None`, so it matches what `scipy.io.wavfile.read`
hands to `stft.py`. That matters: at 22,050 Hz the same 1024-sample window would
last 46 ms instead of 21 ms, changing the frame count and bin spacing and making
the two outputs incomparable.

`librosa.load` also mixes to mono and returns `float32` in [-1, 1] by default.
`librosa.stft` never resamples. `specshow` assumes 22,050 Hz unless given `sr`,
which would mislabel both axes; my script already passes it.

---

## 7. What Exercise B is asking for

**My prompt:**

> what is this asking Create three analysis settings with different frame and hop sizes. Compare narrowband/wideband spectrogram behavior, reconstruct each signal, and identify what changes are visible, audible, or neither.

**Summary of the exchange:**

Analyze the same recording three ways, look at and listen to each, then sort what
changed. Suggested settings for 48 kHz: wideband (about 5 ms / 256 samples, hop
64), medium (21 ms / 1024, hop 256, my current setting), and narrowband (about
85 ms / 4096, hop 1024), with the hop around a quarter of the window.

The reconstruction step teaches different things depending on how it is done.
Keeping the phase (inverse STFT, overlap-add) returns the audio nearly perfectly
at every setting, because nothing was discarded. Reconstructing from magnitude
alone (Griffin-Lim) makes the settings audible: long windows smear transients and
add pre-echo, short windows sound rough. A hop that breaks the overlap-add
condition adds a buzz at the frame rate.

The deliverable is one plot plus one reconstructed WAV per setting, each labeled
as a change that is visible, audible, or neither.

---

## 8. Measuring Moonshine's input handling

**My prompt:**

> How to measure this moonshine input handling? For a short utterance, measure how waveform duration maps to STFT frames and Moonshine input handling. Form a hypothesis about how compute should scale with duration and save it for testing in weeks 7–8.

**Summary of the exchange:**

The assistant traced the audio path through the Moonshine clone and proposed a
frame-count ledger plus a written prediction.

What the code shows (paths relative to `moonshine/`):

- Everything is resampled to 16 kHz first (`core/transcriber.cpp:21`,
  `core/resampler.cpp`), and above 16 kHz the resampler just block-averages with
  no anti-aliasing filter.
- Even `transcribe_without_streaming` runs the VAD, so the model sees speech
  segments, not the whole file, capped at 15 s by default
  (`core/transcriber.cpp:649-686`, `core/transcriber.h:182-188`).
- Streaming models: 80-sample frames, two strided convs, 320 samples per encoder
  frame = 20 ms = 50 frames/s (`lora/export.py:54-98`,
  `core/moonshine-streaming-model.cpp:1431`). The stride values themselves are
  not written literally anywhere; 50 frames/s is inferred from the 20 ms constant.
- Non-streaming Tiny/Base: the conv frontend lives inside `encoder_model.ort` and
  is not in the repo. The v1 paper (arXiv 2410.15608) gives kernel/stride
  127/64, 7/3, 3/2, about 384x downsampling, roughly 41.6 frames/s.
- Decoder budget is `ceil(seconds * 6.5)` tokens
  (`core/moonshine-model.cpp:358-360`), a ceiling rather than the actual count.

For my own STFT the frame count is `1 + floor((N - n_fft) / hop)` without
centering, or `1 + floor(N / hop)` with it: linear in duration at `sr / hop`
frames per second (about 188/s at my current settings).

To measure empirically: run clips of 1, 2, 4, 8 s through `Transcriber` with
`log_ort_run=true` (logs per-graph input shapes and elapsed ms),
`vad_threshold=0`, and `vad_max_segment_duration` longer than the clip, then
record encoder frames, token cap, actual tokens, and wall time alongside the STFT
frame counts.

Hypothesis to carry into weeks 7-8: frontend and resampling are linear in
samples; Tiny/Base encoder attention is quadratic in frames while the streaming
encoders' sliding windows keep them near-linear; the decoder is roughly quadratic
in duration since tokens grow with duration and each attends to every encoder
frame; past about 15 s the VAD cap makes total cost linear in segment count; and
fixed load/warm-up cost dominates very short clips. Whisper should stay roughly
flat because of its fixed 30 s window.

---

## 9. Timing Moonshine's non-streaming model

**My prompt:**

> make me a week03 python file that takes an audio input file, and feeds it into moonshine non-streaming model. Using either time or a moonshine-native measurement, print how long the stt operation takes

**Summary of the exchange:**

The assistant wrote `code/moonshine_timing.py`. It takes `--audio_path`,
`--arch tiny|base`, and `--runs`, does one untimed warm-up run, then reports the
median and range of the timed runs. Two timings are printed:

- **Wall time**, via `time.perf_counter()` around `transcribe_without_streaming`,
  covering the entire call.
- **Moonshine's own measurement**, the sum of `last_transcription_latency_ms`
  across transcript lines. Moonshine times each VAD segment's model inference
  itself (`core/transcriber.cpp:1153-1158`), excluding VAD, resampling, and the
  Python-to-C conversion.

It also prints model load time, duration, segment count, and real-time factor.
Measured results:

| Clip | Duration | Segments | Wall (median) | Model | RTF |
|---|---|---|---|---|---|
| `pecan_pie_octave_up.wav` | 1.32 s | 1 | 67.5 ms | 43 ms | 0.051 |
| `Shakespeare1.wav` | 17.21 s | 2 | 533.5 ms | 381 ms | 0.031 |

Notes: the first run downloaded the Tiny model (about 42 MB) to
`~/.cache/moonshine_voice/`. Wall time exceeds model time by roughly 150 ms on
the 17 s clip, which is VAD, 48 kHz to 16 kHz resampling, and copying ~826k
samples into a C array, all of which grow with file length. The VAD split the
Shakespeare clip into two segments, so the model never saw 17 s at once; a clean
duration sweep needs `vad_threshold=0` and a raised `vad_max_segment_duration`.
The pitch-shifted "pecan pie" clip transcribed as "You can't hide", a possible
candidate for the week 7 failure autopsy.

---

## 10. Identical reconstructions at very different window lengths

**My prompt:**

> why am I getting identical reconstructed audio when windowing with reasonable window lengths vs extreme window lengths (600 ms)? Look at my stft_librosa

**Summary of the exchange:**

Expected behavior, and the core point of Exercise B. `librosa.istft` is inverting
the *complex* STFT, which retains magnitude and phase, so nothing was discarded.
With a Hann window and a hop of `n_fft / 4` the overlapping windows sum to a
constant, so overlap-add returns the original samples regardless of window
length. My script uses `n_fft / 4` in both cases.

Measured on `Shakespeare1.wav`:

| Window | Frames | Largest error vs. original |
|---|---|---|
| 1024 (21 ms) | 3227 | 1.2e-07 |
| 32768 (683 ms) | 101 | 1.2e-07 |

Both are at `float32` rounding level; the two reconstructions differ from each
other by 1.5e-07. The 683 ms window does lose about 0.14 s off the end, since the
audio does not divide evenly into frames.

To make the difference audible, something has to actually be discarded: invert
`np.abs(D)` with `librosa.griffinlim` (phase guessed; the resulting waveforms
differ from the original by about 1.1 in amplitude while still sounding like the
speech), set the hop equal to the window so overlap-add no longer sums flat, or
modify the spectrogram before inverting. This is a clean "visible but not
audible" result for the deliverable: the spectrograms differ completely, the
frame count drops from 3227 to 101, and the audio is unchanged.

---

## 11. This log

**My prompt:**

> dump my exact prompts along with a short summary of what we discussed while I was working on files within week03_short_time_analysis to a file called "AI_LOG.md" in week03.

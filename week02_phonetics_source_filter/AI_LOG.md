# Week 2 - AI Assistance Log
## Student: Charlie Nicholson

This log records my prompts verbatim, with a summary of the assistant's responses
and what changed in the code as a result.

---

## 1. Plotting the first two formants

**My prompt:**

> How to plot line showing first two formants

**Summary of the exchange:**

The assistant added a `draw_formants()` helper to `code/audio_analyzer.py` and a
third figure that overlays F1 and F2 on the spectrogram. The main points:

- Formant tracks come from `snd.to_formant_burg(max_number_of_formants=5,
  maximum_formant=5500)`. The `maximum_formant` ceiling controls how many poles
  Praat fits, so it should be ~5500 Hz for a female voice and ~5000 Hz for a male
  voice.
- Parselmouth has no bulk accessor for formant values. You sample each track by
  looping `formant.get_value_at_time(n, t)` over the frame times in
  `formant.xs()`, with `n = 1` for F1 and `n = 2` for F2.
- Frames that Praat considers unvoiced should be set to `NaN` before plotting.
  Formant estimates in silence and in fricatives are essentially noise, and
  blanking them is what makes the tracks break into clean voiced segments instead
  of jumping wildly. The voicing mask is built from the `Pitch` object by checking
  which times return `NaN` from `pitch.get_value_at_time(t)`.
- Each track is drawn twice, a thick black line underneath a thin colored line, so
  it stays readable against the bright `afmhot` spectrogram.
- Important gotcha: the formants must be drawn on the *spectrogram* axes, before
  any `plt.twinx()` call. Formants and the spectrogram y-axis are both in Hz, so
  they share an axis. The existing pitch/intensity figure creates a twin axis,
  which is why the formant overlay lives in its own figure.

Result was saved to `code/formants.png`, and the tracks visibly follow the dark
formant bands in the spectrogram.

---

## 2. Understanding the `which` argument and `zip`

**My prompt:**

> Help me understand what the which argument is doing, and what zip does in the for loop

**Summary of the exchange:**

- `which` is simply the tuple of formant numbers to draw, defaulting to `(1, 2)`
  for F1 and F2. Praat numbers formants from 1 upward, and that number is passed
  straight to `get_value_at_time(n, t)`, which asks for the frequency of formant
  `n` at time `t`. Passing `which=(1, 2, 3)` would add F3; `which=(2, 3)` would
  draw only those.
- `zip(which, colors)` pairs the two sequences element by element so the loop can
  walk both at once. The first iteration gets `n = 1` with the cyan color, the
  second gets `n = 2` with the yellow color. It is equivalent to indexing the
  color list manually with `range(len(which))`, just less noisy.
- Gotcha the assistant flagged: `zip` stops at the shorter sequence. Asking for
  three formants while leaving only two default colors silently drops F3 rather
  than raising an error. A third color has to be added alongside a third formant.

---

## 3. PraatError when loading the octave-shifted file

**My prompt:**

> Why do I get this error when trying to read my new pecan_pie_octave_up.wav file Traceback (most recent call last):
>   File "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week02_phonetics_source_filter/code/audio_analyzer.py", line 70, in <module>
>     snd = parselmouth.Sound("/home/charlie/asu/Speech_Audio_Proc_IS/week02_phonetics_source_filter/pecan_pie_octave_up.wav")
>           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
> parselmouth.PraatError: Cannot open file "/home/charlie/asu/Speech_Audio_Proc_IS/week02_phonetics_source_filter/pecan_pie_octave_up.wav".
> Sound not read from sound file "/home/charlie/asu/Speech_Audio_Proc_IS/week02_phonetics_source_filter/pecan_pie_octave_up.wav".

**Summary of the exchange:**

The path was missing the `modern-speech-ai-course/` directory level. The file
actually lives at:

```
/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week02_phonetics_source_filter/pecan_pie_octave_up.wav
```

Notable detail: Praat reports this as a `PraatError` reading "Cannot open file"
rather than a Python `FileNotFoundError`, because the failure happens inside
Praat's own C file reader rather than in Python. The same message appears whether
the path is missing, unreadable, or not a valid sound file, so it is worth
verifying the file exists before suspecting the audio itself is corrupt.

The assistant corrected line 70 and re-ran the script; both figures regenerated
cleanly from the octave-up recording.

It also flagged something to watch for in the new plots: raising the pitch an
octave pushes the harmonics far apart, and Burg formant tracking becomes less
reliable when harmonic spacing approaches the formant bandwidths. If the F1/F2
tracks appear to snap onto individual harmonics, that is the cause.

---

## 4. Creating this log

**My prompt:**

> Dump this conversation to a file week02_phonetics_source_filter/AI_LOG.md. Rather than including the full text, summarize the main topics and points of this converstaion, but include my verbatim prompts.

**Summary of the exchange:**

The assistant wrote this file.

---

## Files changed during this session

- `code/audio_analyzer.py` - added the `draw_formants()` helper, added a
  spectrogram-plus-formants figure, and corrected the input audio path.
- `code/formants.png` - new output figure showing F1 and F2 over the spectrogram.

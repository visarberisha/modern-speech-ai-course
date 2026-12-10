# AI Log — Week 14

Session with Claude Code (Claude Opus 5.5), 2026-12-02. User prompts are verbatim. Assistant responses are summarized.

---

## 1. Exercise A: Whisper WER on LibriSpeech vs CORAAL

**Prompt:**

> Implement Exercise A according to my instuctions given in the file. You may delete my instructions after writing code.

Instructions from the docstring of `code/a_racial_wer_test.py` (selected in the editor):

> Run Whisper base.en on 1000 words to the nearest sentence boundary from:
> 1. /home/charlie/asu/data/LibriSpeech/test-clean/1580. Simply run each audio file in order, and compute wer after 1000 words. Compare to the ground truth transcript. Helpers functions to read librispeech transcripts exist in previous weeks code.
> 2. /home/charlie/asu/Speech_Audio_Proc_IS/data/ROC_audio_part01_2020.05. Select one of the interviews, start with an offset of 120 seconds to skip the intro banter. End after 1000 words. Compare to ground truth transcript. You need to make a transcript file parser.
>
> Finally, compute WER for both speakers, and print metrics (Ins, Del, Sub, WER).

**Response summary:** Wrote `a_racial_wer_test.py`, reusing `get_transcript_for_file` and `edit_ops` from week 8.
- **LibriSpeech:** transcribes utterances in order and stops at the first utterance boundary at or past 1000 reference words.
- **CORAAL parser:** reads the tab-separated transcript. It keeps the words inside overlap brackets `[...]` and uncertain `/word/` spans. It removes pauses, `<laugh>`/`<ts>` tags, `(laughing)`-style notes, and unintelligible or redacted spans (`/?/`, `/inaudible/`, `/RD-NAME-2/`).
- **CORAAL window:** interview `ROC_se0_ag1_f_01_1`, from 121.2 s to the first sentence end after 1000 words (451.0 s). The reference includes both the interviewer (118 words) and the interviewee (890 words). Audio is resampled from 44.1 kHz to 16 kHz.
- **Scoring:** Whisper's English normalizer is applied to reference and output before alignment.

First result: LibriSpeech 19.52% WER vs CORAAL 8.48%. The LibriSpeech figure was inflated by hallucinations: on two short clips, `model.transcribe()` repeated invented sentences ("I'm going to go ahead and get a little bit of a look at the video." ×7), adding 171 insertions. Without them, WER is about 2.6%. Offered a single-pass decode as a fix instead of changing it unasked.

---

## 2. Single-pass decode for short clips

**Prompt:**

> yes, add the single-pass decode for short clips

**Response summary:** Clips of 30 s or less are now decoded once over the padded window with `whisper.decode(..., without_timestamps=True)`. Longer audio (the CORAAL window) still uses `model.transcribe()`. `language="en"` had to be set because English-only models can't detect language. Result: LibriSpeech 2.58% WER (17 sub, 7 del, 2 ins) vs CORAAL 8.48% (33 sub, 46 del, 8 ins). This now points the same way as the audit.

---

## 3. Exercise B comparison table

**Prompt:**

> Write a table in EXPERIMENTS.md for exercise B that compares Whisper base.en and tiny.en vs moonshine base for these factors: accuracy, subgroup evidence, memory, latency, license, privacy, and failure cost. Where information is not available, leave the cell blank.

**Response summary:** Added a factor × model table under Exercise B. Measured values came from Exercise A, and published values from the Whisper README and Moonshine `available-models.md`. Each cell names its source. Earlier weeks measured multilingual Whisper `tiny` and Moonshine Tiny, not these models, so those results were not used. Many tiny.en and Moonshine Base cells were left blank. Noted that the accuracy row mixed a single-speaker WER with a leaderboard average, and that failure cost depends on a chosen use case.

---

## 4. Model selection argument

**Prompt:**

> Add an argument to a_racial_test.py to let me choose whisper base.en, whisper tiny.en or moonshine base to use as the transcription.

**Response summary:** Added `--model {whisper-base.en,whisper-tiny.en,moonshine-base}` (default `whisper-base.en`). Moonshine Base runs through `Transcriber.transcribe_without_streaming`, which splits long audio with its own VAD. Before each clip it transcribes 1 s of silence, so audio from the previous clip doesn't leak in (the week 7 VAD bug). Results:

| model | LibriSpeech 1580 | CORAAL ROC interview |
|---|---|---|
| whisper-base.en | 2.58% | 8.48% |
| whisper-tiny.en | 3.87% | 29.24% |
| moonshine-base | 2.38% | 14.81% |

tiny.en had 176 insertions on the CORAAL window, likely a long-form repetition loop; the transcript was not inspected.

---

## 5. Update the table

**Prompt:**

> Update the table in EXPERIMENTS.md

**Response summary:** Filled the Accuracy and Subgroup evidence rows with the measured tiny.en and Moonshine Base results. Added tiny.en's 176 CORAAL insertions to Failure cost, marked as not yet inspected. Memory, latency, license and privacy were unchanged. Suggested rewriting Failure cost in terms of the chosen YouTube-captions use case.

---

## 6. AI log

**Prompt:**

> Dump this log to AI_LOG.md in week 14. Include verbatim prompts and a short summary or you response. Leave out debugging prompts with a lengthy error message.

**Response summary:** Wrote this file, following the week 8 log format.

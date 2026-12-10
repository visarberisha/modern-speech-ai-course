# Week 7 — AI interaction log
## Student: Charlie Nicholson

Verbatim prompts from one Claude Code session (2026-10-21), in chronological
order, each followed by a short summary of the assistant's response. Entries
1-6 are the repository questions, 7-13 are Exercise B (duration sweep), and
entry 9 is also the starting point for Exercise C (an insertion traced to
Moonshine's VAD). Required by `AI_DEVELOPMENT_PROTOCOL.md`.

---

### 1

> Does moonshine do anything fancy to preprocess the input audio, or does it just feed segments with voice activity into the model?

- No hand-crafted preprocessing: Moonshine takes the raw 16 kHz waveform and uses a learned 3-layer conv stem (kernels 127/7/3, strides 64/3/2, 384× downsampling, ~41.7 Hz frames) instead of a mel spectrogram. It uses RoPE and no padding, so compute scales with clip length. Long audio is split outside the model by a VAD (Silero in the demos), and generation is capped at ~6.5 tokens per second of audio.
- Note: the conv-stem numbers came from the assistant's knowledge of the paper, not from this repository. As my repository-questions table records, the strides are not visible in `core/`.

### 2

> For long audio >30 seconds, how is audio split to 30-second chunks without putting a boundary in the middle of a word? Is there overlap?

- Two strategies. (1) VAD-based cuts at pauses, with no overlap; this is what Moonshine's pipeline does, with a forced cut only after long unbroken speech (`vad_max_segment_duration`, default 15 s in `core/transcriber.h`). (2) Fixed windows with overlap and longest-common-sequence merging, as in the Hugging Face Whisper chunked pipeline. Also described OpenAI Whisper's timestamp-driven sequential decoding and WhisperX's VAD cut-and-merge.

### 3

> Based on moonshine/core/moonshine-tts/src give me definitions for the acronyms in the code "ipa", "g2p"

- G2P = grapheme-to-phoneme (text spelling → pronunciation), implemented by `MoonshineG2P::text_to_ipa` with rule-based G2P per language and a model fallback for out-of-vocabulary words. IPA = International Phonetic Alphabet, the phoneme format G2P outputs. Traced the pipeline text → G2P → IPA → `ipa-postprocess` → model phoneme IDs → Piper/Kokoro/ZipVoice, citing comments in `piper-tts.h` and `zipvoice-tts.h`.

### 4

> Point me to files that can help me answer this question: Where are special task/language tokens inserted?

- Whisper: `whisper/tokenizer.py:139-159` builds `sot_sequence` (start-of-transcript, language, task); `decoding.py:587` `_get_initial_tokens()` builds the prompt; `decoding.py:29-77` `detect_language()`. Moonshine: `moonshine-model.cpp:56-57,381` and `moonshine-streaming-model.cpp:132-133,1583` start from a single BOS token with no language or task tokens, because each Moonshine model covers one language and one task.

### 5

> What do the options without_timestamps and max_initial_timestamps do in whisper decoding.py

- `without_timestamps` adds `<|notimestamps|>` to the prompt and drops the `ApplyTimestampRules` filter (`decoding.py:532,559`). `max_initial_timestamp` (default 1.0 s → token index 50 at 0.02 s precision) limits the first timestamp so the model can't skip early speech (`decoding.py:487-495`). Also listed the other timestamp rules: pairing, monotonic order, and nonzero-length segments.

### 6

> Check my answer to question 4 for completness and accuracy

- Accurate but incomplete. Corrections: `max_tokens_per_second` and `sample_len` are configurable options, not constants; `suppress_blank` acts only at the first sampled position; `suppress_tokens` defaults to suppressing non-speech symbols. Missing: the EOS/EOT token as the actual stop condition; Whisper's temperature fallback driven by gzip compression ratio (the real repetition detector) and log-probability; `no_speech_threshold`; and the timestamp rules. Gave a suggested rewrite with file/line citations.

### 7

> In @modern-speech-ai-course/week07_modern_asr_moonshine/duration_sweep_benchmark.py , write a skeleton where I can implement code for exercise B. Use moonshine tiny and whisper tiny.

- Checked the installed `moonshine_voice` and `whisper` APIs, then wrote a skeleton: constants and absolute paths, working model loaders (`ModelArch.TINY`, `whisper.load_model("tiny")`), and TODO stubs for clip building, transcription, timing, transcript metrics, and the results table. Flagged that Moonshine runs its own VAD, that Whisper pads to 30 s, the `tiny` vs `tiny.en` choice, and that `jiwer` isn't installed.

### 8

> Fill in the remaining code in duration_sweep_benchmark.py

- Found that my unused `speechbrain.recipes` import crashed the script, and that dev-clean has no utterances near 1 s and only 2 within ±0.2 s of 20 s. Kept my clip-selection plan but used Speech Commands for 1 s clips and concatenated consecutive same-chapter utterances where needed. Filled in transcription (Whisper at temperature 0, no conditioning on previous text), timing, normalized WER with substitution/deletion/insertion counts, a repetition metric, CSV output, and the summary table. Smoke-tested with 2 clips per duration.

### 9

> What might affect insertions (greedy decoding?) and is there a way to modify this behavior without recompiling the moonshine runtime? moonshine_tiny,10,4,10.165,0.7625277650004136,0.7740852975999587,0.07501502852930779,0.10344827586206896,1,0,2,29,31,False,1,MISSUS HORTON TOO IN THE SELF APPROVING REFLECTION THAT SHE WAS NOT IN A QUARREL OR ALTERCATION OF ANY KIND FELT HERSELF AT THIS MOMENT REMARKABLY PEACEFUL AND CHARITABLE,"And? Mrs. Horton, too, in the self-approving reflection that she was not in a quarrel or altercation of any kind. Felt herself at this moment, were markedly peaceful and charitable."

- My greedy-decoding hypothesis was not the main cause. Re-running the clip showed the first call is clean, but later calls on the same `Transcriber` add a spurious line at t=0 ("And?", "And we'", or "I don'" after other clips) and shift VAD boundaries ("remarkably" → "were markedly"). Traced to two state leaks: `VoiceActivityDetector::start()` uses `resize()`, which doesn't clear the look-behind buffer (`voice-activity-detector.cpp:55`), and Silero VAD is a process-global singleton whose RNN state is never reset (`voice-activity-detector.cpp:34-36`). The 2-token cap (`ceil(0.16 s × 6.5)`) explains why the insertions are short fragments.
- Workarounds without recompiling: transcribe 1 s of silence between calls (tested: removes the t=0 line), or a new `Transcriber`/process per clip, plus the options parsed by `moonshine-c-api.cpp` (`vad_look_behind_sample_count`, `vad_window_duration`, `vad_hop_size`, `vad_max_segment_duration`, `max_tokens_per_second`, `keyterms`/`context`). `vad_threshold` is not settable without recompiling.

### 10

> Please add the silence flush to time_transcription before each warm-up and timed call.

- The script had been moved to `code/`, so the assistant located it there. Added `flush_moonshine_vad()` (Moonshine only, untimed) before every warm-up and timed call. Verified on clip 10s #4: the "And?" insertion is gone (insertions 2 → 1, WER 0.103 → 0.069); "were markedly" remains because the global Silero state isn't reset.

### 11

> I lost my terminal output from my most recent run. Can you reconstruct the summary from my duration_sweep_results.csv

- Confirmed the CSV was written after the flush was added and has 10 clips per cell, then rebuilt the summary table with the script's own aggregation code. Moonshine's RTF stays ~0.09-0.10 at every duration; Whisper has a ~500 ms floor from 30 s padding; 1 s single words are the weak point for both.

### 12

> Give me a per-audio duration metric for how much moonshine's WER improved from the first run to the second run, and a comparison of moonshine vs whisper of the second run. Look in my EXPERIMENTS.md for the values.

- Moonshine WER, run 1 → run 2: 1 s −42.9%, 3 s −33.0%, 5 s −18.2%, 10 s 0%, 20 s −8.3%, which fits a fixed per-clip insertion that matters most on short references. Run 2 comparison: Moonshine is 2× worse at 1 s but 2.5-76.7% lower WER from 3 s up, and 5.58× → 1.41× faster as duration grows. Warned that wall times can't be compared across runs because Whisper's own timings also changed.

### 13

> Put table #2 (comprison) in my EXPERIMENTS.md

- Added the run-2 comparison table to section B of `EXPERIMENTS.md`, with a one-line intro and the speed-up definition.

### 14

> Dump my verbatim prompts from this session including a short summary of your response to a AI_LOG.md in week07 directory

- Wrote this file.

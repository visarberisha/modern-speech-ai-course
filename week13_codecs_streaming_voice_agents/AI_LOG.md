# AI Log: Week 13 (Neural codecs, streaming, and voice agents)

Assistant: Claude Code (Claude Opus 5.5), 2026-12-02.
Each entry gives the student's prompt verbatim, followed by a summary of the assistant's response. Where it helps, a context note says what was selected in the editor. Two debugging messages that contained only pasted PortAudio error tracebacks are left out, as noted below.

---

## 1. Adding context to the repository questions

> **Prompt:** Add more context to these repository questions. Are they asking about a certain model (encodec, moonshine, etc.)?

*Context: the selected text was the four Repository Questions in README.md.*

**Summary of response:**
- **Yes, each question is about a specific model.** Q1 is EnCodec. Q2 is mainly Moonshine's streaming model. Q3 is Moonshine's transcriber and example apps (`ollama_voice.py`, `agent_flow.py`). Q4 is Moonshine's `core/benchmark.cpp`.
- **Rewrote the questions in README.md** to name the model, files and identifiers for each, checked against the local Moonshine clone at commit `234f60f`.
- **Q2 also asked for a comparison** with EnCodec's and Moshi's streaming state.
- **Not checked:** there was no local EnCodec clone, so Q1 names no EnCodec files.

---

## 2. Shortening the questions

> **Prompt:** Make each question 1 sentence. Drop the file hints.

**Summary of response:**
- **Cut each question to one sentence,** with the model name in bold and no file or code hints.
- **Dropped the EnCodec/Moshi comparison** from Q2 so it would fit in one sentence.

---

## 3. Checking the first answer to Repository Question 1

> **Prompt:** Check my answer to #1. I do not see details about the discrete codes anywhere in the paper. If incorrect, give me a hint not the answer.

**Summary of response:**
- **The answer was incorrect.** It gave bitrates in kbps instead of a count of codes, had four values for five bandwidths, and the figures looked like the bitrates after the paper's optional entropy coding.
- **Hints, not the answer:**
  - work out frames per second from the encoder strides and the 24 kHz sample rate;
  - get bits per code from the codebook size (log₂);
  - solve bitrate = frames/s × codebooks × bits per code for the number of codebooks;
  - check the result against the codes tensor shape from `model.encode()`.

---

## 4. Checking the derivation and getting the codebook counts

> **Prompt:** Check these numbers. Give me the number of codebooks used for each bandwidth. I can not find this information in the paper.

*Context: the selected notes said 75 latent steps per second, 10 bits per codebook, and "Number of codebooks: ??".*

**Summary of response:**
- **Both numbers were correct.** 24,000 Hz ÷ 320 samples per frame gives 75 frames per second, and 1,024 codebook entries is 10 bits.
- **Codebook counts:** the paper doesn't list them; they come from bandwidth ÷ 750 bps. 1.5 → 2, 3 → 4, 6 → 8, 12 → 16, 24 → 32 codebooks, which is 150, 300, 600, 1,200 and 2,400 codes per second.
- **Where to confirm:** the repo's bandwidth list for the 24 kHz model, and the codes tensor shape after `set_target_bandwidth`.

---

## 5. Checking the revised answer to Repository Question 1

> **Prompt:** Check my answer to #1

**Summary of response:**
- **The derivation lines were correct.**
- **The last line was wrong.** "1.5k … 24k codes per second" are bitrates in bits per second, not code counts.
- **Correct values:** codes per second = bitrate ÷ 10 bits = 150, 300, 600, 1,200 and 2,400.

---

## 6. Is the bitrate formula wrong?

> **Prompt:** So is this formula you suggested earlier wrong: bitrate = frames per second × number of codebooks × bits per code? for 1.5kbps: 75*2*10=1500

**Summary of response:**
- **The formula and the arithmetic are both correct.** The result is 1,500 bits per second.
- **The mix-up was in the label.** Codes per second leaves out the bits-per-code factor: 75 × 2 = 150 codes/s. Bits per second = 150 × 10 = 1,500.

---

## 7. Where to look for Repository Question 3

> **Prompt:** Where in the code should I look to answer question 3?

**Summary of response:**
- **C++ transcriber:** `core/transcriber.cpp` sets `is_complete` and `has_text_changed`, and only decodes incomplete segments when `decode_incomplete_lines` is on.
- **Python binding:** `transcriber.py` turns those flags into `on_line_started`, `on_line_text_changed` and `on_line_completed` events. `update_interval` controls how often partial transcripts can appear.
- **The example apps:** `ollama_voice.py` (compare what the partial-transcript and final-transcript handlers do) and the library's `agent_flow.py` (`ask`/`confirm`/`say` and their event handlers).
- **What to look for:** which flag or callback each output depends on, and whether it can fire before the VAD closes the segment.

---

## 8. Where intent is triggered

> **Prompt:** Where do I find where intent is triggered?

**Summary of response:**
- **Location:** intent is decided in the library runtime, `moonshine_voice/agent_flow.py`, not in the example script.
- **Call chain:**
  1. `_on_line_completed`;
  2. `handle_utterance`, which sends the utterance to the active flow, a global command, or a new flow;
  3. the matching code (`_match_trigger`, `PhraseMatcher`, `SubstringMatcher`);
  4. `_interpret_*` and `_advance`, which turn the utterance into a value and feed it to the flow.
- **Suggested check:** which transcript event must fire before step 1, and whether partial text ever reaches `handle_utterance`.

---

## 9. Exercise A: EnCodec bitrate–quality ladder

> **Prompt:** Implement encoder/decoder using cloned encodec repo and Shakespeare2.wav in personal_artifacts. Encode at 3 bandwidths: 1.5 kbps, 6 kbps, and 24 kbps. Output waveforms and spectrograms including one for the original recording. Compute ESTOI on the reconstructed audio vs the original.

**Summary of response:**
- **Wrote and ran `code/a_quality_test.py`.** It uses the 24 kHz EnCodec model, the only one that supports 1.5 kbps. The input (48 kHz stereo) is converted to 24 kHz mono, and that converted version is the reference for the plots and ESTOI.
- **Outputs** in `code/quality_outputs/`: the reconstructed WAVs and a figure with a waveform and spectrogram for the original and each bandwidth.
- **Results:**

  | Bandwidth | Codebooks | Codes/s | ESTOI |
  |---|---|---|---|
  | 1.5 kbps | 2 | 150 | 0.707 |
  | 6 kbps | 8 | 600 | 0.883 |
  | 24 kbps | 32 | 2,402 | 0.951 |

- **Code counts match the Q1 derivation.** The 24 kbps row reads 2,402 because the last frame is rounded up.
- **Spectrogram:** at 1.5 kbps the harmonic and high-frequency detail is visibly smeared.

---

## 10. Exercise B: streaming instrumentation

> **Prompt:** Write a python script to implement Exercise B.

*Context: the selected text was the Exercise B description in EXPERIMENTS.md.*

**Summary of response:**
- **Wrote `code/b_streaming_timeline.py`.** It runs the flows from Moonshine's `agent_flow.py` example under `AgentFlow` and logs these events with `time.monotonic()`:
  - speech start
  - line started
  - first partial transcript
  - phrase end
  - final transcript
  - response start
  - first synthesized audio
  - completion
- **Output:** an event CSV and a per-turn latency CSV.
- **Two input modes:**
  - `--mic` for live use;
  - `--wav` to feed a recording in real time, with TTS synthesized but not played. Added because PortAudio wasn't installed.
- **How it gets the timestamps:** it wraps some Moonshine internals (`_speak`, the TTS synthesis and playback methods, and the stream's `add_audio`). Speech start and phrase end are estimated by mapping the transcript's audio times to wall time.
- **Bug fixed while testing:** the logging listener has to run before `AgentFlow`'s, because the flow speaks inside the completion callback.
- **Test result** on a TTS-generated dialogue:
  - end of speech → first reply audio: about 1.1–1.2 s;
  - early partials were often wrong ("Thank you" for "Pacific time").

---

## 11. PortAudio errors in `--mic` mode (debugging)

*Two prompts in this part were only pasted error tracebacks and are omitted: "Error querying device -1", then "Wait timed out [PaErrorCode -9987]".*

**Summary of responses:**
- **"Error querying device -1":** PortAudio's ALSA backend wasn't connected to WSLg's PulseAudio server, so there was no default input. Fix: install `libasound2-plugins` and add a `~/.asoundrc` that routes ALSA's default device to `pulse`.
- **"Wait timed out":**
  - After that setup, the devices showed up and a test recording captured real microphone audio.
  - The timeout happened once on the first open; about ten later fresh opens all worked, so the advice was to rerun.
  - Suggested fallback if it recurs: set `sounddevice`'s default latency to `'high'`.

---

## 12. What CHUNK_SECONDS and FEED_RATE mean

> **Prompt:** What is chunk seconds and feed rate?

**Summary of response:**
- **`FEED_RATE` (16 kHz):** the sample rate the WAV is converted to, matching the microphone.
- **`CHUNK_SECONDS` (0.1):** how much audio is fed per real-time step.
- **Only used in `--wav` mode.**
- **Chunk size is not the transcription rate.** Moonshine's `update_interval` (0.5 s minimum) controls how often a transcription pass runs.

---

## 13. Changing the transcriber update interval

> **Prompt:** How to change the transcriber update interval?

**Summary of response:**
- **`--wav` mode:** pass `update_interval=` to the `Transcriber` constructor.
- **`--mic` mode:** `AgentFlow` doesn't expose the setting. Either set the private `runner._mic.mic_stream._update_interval` after `load()`, or build a `MicTranscriber` with `.update_interval()` and pass it in.
- **The interval is a minimum.** A pass also waits for at least as much audio as the previous pass took to compute.
- **Offered** to add an `--update-interval` option.

---

## 14. Making the response faster

> **Prompt:** How to make the response faster?

**Summary of response:**
- **End of speech → final transcript (about 0.55–0.68 s):** mostly VAD endpointing. Options: a shorter `vad_window_duration`, a higher `vad_threshold`, or a smaller ASR model. The risk is splitting or clipping phrases.
- **Final transcript → response start (under 0.1 s):** already small. In `--mic` mode, `.beeps(False)` removes the beep that plays before the reply.
- **Response start → first audio (about 0.45–0.57 s):** TTS synthesis. Options: a shorter first sentence, a faster voice, or synthesizing the fixed prompts ahead of time.
- **Largest change:** act on partial transcripts, at the cost of wrong early words.
- **Suggestion for Exercise C:** `vad_window_duration` is the simplest single parameter to change.

---

## 15. Writing this log

> **Prompt:** Dump this chat to AI_LOG.md in week13. Include verbatim prompts and a short summary of you responses. You may omit debugging prompts that include long error messages.

**Summary of response:** wrote this file in the same format as the Week 12 log.

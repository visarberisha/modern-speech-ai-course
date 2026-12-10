# AI Log: Week 10 (Speaker embeddings and diarization)

Assistant: Claude Code (Claude Opus 5.5), 2026-11-05.
Each entry gives the student's prompt verbatim, followed by a summary of the assistant's response. Where it helps, a context note says which part of EXPERIMENTS.md was selected in the editor.

---

## 1. Checking the answer to Repository Question 1

> **Prompt:** Check my answer to 1 against the pyannote-audio repo. Please explain what temporal pooling is.

*Context: the selected text was my draft answer to Q1 (learned vs. algorithmic stages).*

**Summary of response:**
- **Mostly right, but out of date.** The draft matches the 2019 pyannote paper, not the cloned repo (pyannote.audio 4.x, `speaker-diarization-community-1`).
- **Correct points:**
  - The LSTM layers, the SincNet front end and the speaker embeddings are learned. For SincNet, only the filter cutoff frequencies are trained.
  - Averaging the scores of overlapping windows (`Inference.aggregate`, Hamming-weighted) is algorithmic.
  - Thresholding probabilities into labels is algorithmic.
- **Issues:**
  - The current pipeline has no separate VAD model and no speaker change detection model. A single segmentation model (PyanNet / powerset) does local diarization.
  - The answer leaves out clustering, the main algorithmic stage: AHC, then VBx with PLDA, then KMeans when the speaker count is forced.
  - It also leaves out speaker counting, constrained assignment and `reconstruct()`.
  - The default embedding model (WeSpeaker ResNet) takes fixed Kaldi fbank features. The MFCC variant (`XVectorMFCC`) exists but isn't the default.
  - Suggested a third category: *tuned* hyperparameters (`threshold`, `min_duration_off`, `Fa`, `Fb`), set by searching hyperparameters with pyannote.pipeline rather than by gradient descent.
- **Temporal pooling:**
  - It turns a variable-length sequence of frame features into one fixed-size vector.
  - pyannote uses statistics pooling (`StatsPool`): the mean and standard deviation over time are concatenated, then projected to the embedding.
  - The pooling is weighted by the segmentation mask, so frames where the target speaker is silent or overlapped count for less.
  - It has no trainable parameters, but it sits inside the network that is trained.

---

## 2. Checking the answer to Repository Question 3

> **Prompt:** Check my answer to question three. I can't find a strong answer in the paper, so suggest a location in the repo to look for a better answer.

*Context: the selected text was my draft answer to Q3, which described a binary overlapped speech detector combined with clustering.*

**Summary of response:**
- **Mostly right, but out of date.** The draft is accurate for the 2019 paper (a binary overlapped speech detector plus resegmentation), but the current repo has no separate overlap detector.
- **How the current repo represents overlap:**
  - **Model output:** the segmentation model uses *powerset* classes. Each frame is classified as one subset of local speakers (∅, {1}, {1,2}, …), so overlap is an explicit class.
  - **Decoding:** clustering only maps local speakers to global ones. Then `speaker_count()` estimates how many speakers are active per frame, and `to_diarization()` switches on the top-k speakers for each frame, where k is that count.
  - **Pipeline output:** `speaker_diarization` contains overlapping turns. `exclusive_speaker_diarization` caps the count at 1, so overlap is removed.
  - **Embeddings:** with `embedding_exclude_overlap=True`, overlapped frames are left out of the pooling.
- **Where to look in the repo:**
  - `utils/powerset.py`
  - `pipelines/utils/diarization.py` (`to_diarization`, `speaker_count`)
  - `pipelines/speaker_diarization.py` (the exclusive output)
  - `tasks/segmentation/speaker_diarization.py` (`max_speakers_per_frame=2`)
  - For a citation: Plaquet & Bredin, Interspeech 2023, on the powerset loss.
- Gave a suggested rewrite of the answer.

---

## 3. Understanding Repository Question 4

> **Prompt:** What is this question asking? Which diarization decisions are lost when results are reconciled with ASR timestamps?

**Summary of response:**
- **What the question asks:** diarization produces turns at frame resolution, and turns can overlap. ASR produces one stream of words or segments. Merging them usually gives each word or segment exactly one speaker, and that throws some diarization decisions away.
- **What gets lost:**
  - overlap, because the second speaker is dropped
  - speaker changes inside a long ASR segment
  - short backchannels that ASR never transcribes
  - speech with no words, and the reverse: ASR text in regions where diarization found no speech
  - soft confidence scores
  - exact boundaries, because ASR timestamps can be off
- **Where it shows in the repo:** `exclusive_speaker_diarization` exists for this alignment step and drops overlap by design. `min_duration_off` merges short gaps before ASR is involved.
- Connected each kind of loss to the error owners in Exercise C.

---

## 4. Defining "short backchannel"

> **Prompt:** what is a short backchannel "Create or use supplied two-speaker audio with turn changes, short backchannels"

**Summary of response:**
- **Definition:** a backchannel is a short listener response ("mm-hm", "yeah", "right") that signals attention without taking the turn. It differs from a turn change.
- **Why they're hard:**
  - They're very short (200–500 ms) and give weak speaker embeddings.
  - They often overlap the main speaker.
  - ASR often drops them.
  - Missing one barely affects DER.
- **Advice for the test audio:** include several backchannels, some overlapping the main speaker and some in pauses, and annotate each one as its own reference segment.

---

## 5. Setting the Hugging Face access token

> **Prompt:** How to set my access token once generated?

**Summary of response:**
- **Problem:** the script passed the literal placeholder string `"HUGGINGFACE_ACCESS_TOKEN"` as the token.
- **Recommendations:**
  - Store the token as `HF_TOKEN` in `~/.bashrc`, or run `hf auth login`.
  - Read it with `os.environ["HF_TOKEN"]`, or leave out `token=` entirely.
  - Accept the gated model's conditions on Hugging Face.
  - Don't hard-code the token in the script.

---

## 6. `hf auth login` and `os.environ["HF_TOKEN"]`

> **Prompt:** Does this work when using hf auth login method token=os.environ["HF_TOKEN"]

**Summary of response:**
- **Answer: no.** `hf auth login` saves the token to a file and doesn't set the environment variable, so `os.environ["HF_TOKEN"]` raises a `KeyError`.
- **Options that work:**
  - leave out `token=` so huggingface_hub reads the saved login
  - use `huggingface_hub.get_token()`, which checks the environment variable first and then the saved login
- **Note:** pyannote replaces any token that doesn't start with `hf_` with `None`, so the old placeholder string accidentally fell back to the saved login.

---

## 7. Debugging runtime errors in script B

> **Prompt:** Help me debug b_diarization runtime errors

*(Debugging session, no summary included.)*

---

## 8. Formatting the diarization output for comparison

> **Prompt:** modify the output formatting of diarization so I can compare to my audio file's ground truth text file.

**Summary of response:** rewrote `code/b_diarization_intervention.py` so that it:
- writes `speech_diarization_hypothesis.txt` in the same layout as the ground truth (`Speaker, Start, End`, grouped by speaker)
- renames pyannote's `SPEAKER_xx` labels to the reference letters, using the optimal mapping the DER metric uses
- prints DER plus missed detection, false alarm and confusion

The formatting and scoring code was tested on a synthetic hypothesis, because the real pipeline was still blocked by token permissions.

---

## 9. Changing the duration and speaker-count constraints

> **Prompt:** How can I change the constraint on min_duration and known number of speakers? Tell me don't code

**Summary of response:** explanation only, no code changes.
- **Which file:** the file open in the editor is the *training* task. The changes belong in the inference pipeline.
- **Speaker count:**
  - pass `num_speakers`, or `min_speakers` / `max_speakers`, when calling the pipeline
  - VBx falls back to KMeans when its automatic count doesn't satisfy the constraint
- **`min_duration_off`** (fills short gaps within a speaker's turns): change it through `pipeline.parameters(instantiated=True)` followed by `pipeline.instantiate(...)`.
- **`min_duration_on`** (drops short turns): hard-coded to 0, so filter the turns after the pipeline runs instead.
- Predicted the effect of each change on this audio, especially on speaker D's backchannels.

---

## 10. What Exercise C asks for

> **Prompt:** Is exercise C asking me to generate source separated audio and feed that into ASR, or to separate the transcript based on diarization boundaries?

**Summary of response:**
- **Answer: the second.** "Fixed ASR output" means running ASR once on the mixed audio and leaving the transcript unchanged. Speakers are then assigned to words using the diarization boundaries. Source separation is the topic of week 11.
- **Workflow:**
  1. Get word-level timestamps.
  2. Assign each word to the speaker with the most time overlap.
  3. Compare against `transcripts.txt`.
- **Likely failure spots in the audio:** 12.5 s, 25.0 s, 34.6–37.2 s and 40.3–42.3 s.

---

## 11. Getting word timestamps from Moonshine

> **Prompt:** Where do timestamps go?
>
> ```
> moonshine transcribe --wav-path /home/charlie/asu/Speech_Audio_Proc_IS/personal_artifacts/diarization/speech_diarization_test.wav --model-arch 1 --word-timestamps
> Thread 127446147158144:transcriber.cpp:402:load_from_files(): Warning: No word timestamp model found, word timestamps disabled
>
> Line started: Here she would stay.
> Line text changed: Here she would stay.
> ```

**Summary of response:**
- **Cause:** word timestamps need an extra model file, `decoder_with_attention.ort`, which the `moonshine transcribe` CLI doesn't download.
- **Fix:** downloaded the file for `base-en` (`--model-arch 1`) with `get_model_for_language(..., include_word_timestamps=True)`. The same command then printed each word with its start and end time.
- **Saving the output:** the CLI writes to stderr, so use `--quiet 2> asr_words.txt`.
- **Observations:**
  - The word timestamps show the A→B switch at 4.82 s, inside a single Moonshine line.
  - "ruffled way" is an ASR error that belongs to ASR, not diarization.

---

## 12. Script to split the transcript by speaker

> **Prompt:** Write a script in Week10 that segments a transcript into per-speaker utterances given diarization timestamps and a transcript with per-word timestamps.

**Summary of response:** created `code/c_attribute_transcript.py`.
- **Method:**
  - Each word goes to the speaker whose turns overlap it most. A word outside every turn goes to the nearest turn within 0.25 s, otherwise it's labelled `UNK`.
  - Consecutive words from the same speaker become one utterance. A pause longer than 1.0 s also starts a new one.
- **Output:**
  - writes `attributed_transcript.txt` in the same layout as `transcripts.txt`
  - prints a chronological view, plus every word where overlap was reduced to one speaker
- **Results on the real data:**
  - 35 of 194 words overlapped more than one speaker.
  - D's backchannel "Well, I'm not sure" was split between C and A, a clustering error.
  - C's second sentence was labelled D.
  - Several ASR errors and repeated phrases appeared where speakers overlap.

---

## 13. This log

> **Prompt:** Dump our converstaion to a file AI_LOG.md in week10 including my verbatim prompts and a summary of your response. You can exclude a summary for when I ask for debugging help.

**Summary of response:** created this file.

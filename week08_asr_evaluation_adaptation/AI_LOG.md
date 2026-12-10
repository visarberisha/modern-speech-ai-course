# AI Log — Week 8

Session with Claude Code (Claude Opus 5.5), 2026-10-28. User prompts are verbatim; long pasted content is shortened to about 50 words and marked `[…]`. Assistant responses are summarized.

---

## 1. Building Moonshine: Git LFS error

**Prompt:**

> I am trying to build moonshine to run benchmark, but I get this error.
>
> ```
> [ 21%] Building CXX object moonshine-tts/CMakeFiles/moonshine_tts_ort.dir/src/zipvoice-tts.cpp.o
> ... warning: '__builtin_memmove' forming offset 4 is out of the bounds [0, 4] [-Warray-bounds=] ...
> zipvoice-voices-data.cpp:1:1: error: 'version' does not name a type
>     1 | version https://git-lfs.github.com/spec/v1
> gmake: *** [Makefile:101: all] Error 2 […]
> ```

**Response summary:** `zipvoice-voices-data.cpp` was a Git LFS pointer file, not real source, because `git-lfs` was not installed. The repo had 11 such stub files; two are C++ sources that break the Linux build (`zipvoice-voices-data.cpp`, `community1_cpp_annote_embedded.cpp`). Fix: `sudo apt install git-lfs`, then `git lfs install` and `git lfs pull`, then rebuild. The `-Warray-bounds` warning is a harmless GCC 13 false positive.

---

## 2. Running `./benchmark`: missing onnxruntime library

**Prompt** (pasted output only):

> ```
> [100%] Built target english_rule_g2p_test
> $ ./benchmark
> ./benchmark: error while loading shared libraries: libonnxruntime.so.1: cannot open shared object file: No such file or directory
> $ ls
> CMakeCache.txt  clone-clip-eval  gemma-embedding-model-test  libmoonshine.so  benchmark  onnxruntime […]
> ```

**Response summary:** `libmoonshine.so` loads onnxruntime with a runpath of `$ORIGIN` (its own folder, `build/`), but the library had not been copied there. The runpath on `benchmark` doesn't help, because a RUNPATH applies only to a binary's direct dependencies, not to libraries those load in turn. Fixed by symlinking `third-party/onnxruntime/lib/linux/x86_64/libonnxruntime.so.1` into `build/`; setting `LD_LIBRARY_PATH` also works. The benchmark then loaded and ran.

---

## 3. Latency statistics per line

**Prompt:**

> Based on the benchmarks provided, give me a markdown table showing number of transcriptions, average latency, median latency, min and max latency, and standard deviation. Compute per line.
>
> ```
> Transcript with 13 lines:
> [0.960000s] 'It was the best of times, it was the worst of times.' (3.936000s) [...] last transcription latency ms=143
> [4.800000s] 'It was the age of wisdom.' (1.792000s) [...] last transcription latency ms=97
> ... Average Latency: 110ms
> Transcription took 6.46 seconds (14.56% of audio duration) […5 runs total]
> ```

**Response summary:** Computed N, mean, median, min, max, and sample standard deviation for each of the 13 lines across the 5 runs, plus an overall row (N=65, mean 104.1 ms, median 87 ms, range 50–329 ms, SD 61.5 ms). Observations:
- Latency rises with segment length; the 9.5 s line averaged about 293 ms.
- Per-run means matched the benchmark's own "Average Latency" output.
- Total transcription time varied 14–20% of the audio duration, more than the per-line latencies did, which suggests other CPU load during some runs.
- All 5 runs produced identical transcripts.

---

## 4. Table as copyable markdown

**Prompt:**

> Give this table to me in markdown syntax that I can copy.

**Response summary:** Returned the same table inside a fenced markdown code block.

---

## 5. Exercise B: robustness matrix script

**Prompt:**

> Complete my @modern-speech-ai-course/week08_asr_evaluation_adaptation/b_robustness_test.py  outline to satisfy ### B. Robustness matrix exercise.

**Response summary:** Completed the outline as a 3-speaker × 3-condition (clean, noise, reverb) test:
- `build_clips()` loads each speaker's `.flac` files and references from the LibriSpeech `.trans.txt` files.
- `normalize_clips()` scales every clip to the same loudness (RMS 0.05).
- `add_noise()` adds white Gaussian noise at a fixed SNR with a fixed random seed.
- `add_reverb()` applies one shared synthetic room echo and restores each clip's loudness.
- `main()` replaces the line that was a syntax error, then times and scores every clip with the same Whisper text normalizer and writes the per-clip CSV.
- `print_summary()` prints a corpus-WER matrix by speaker × condition and a breakdown with substitution, deletion and insertion rates.

A 2-clips-per-speaker smoke test ran end to end. A full run with 2 warm-up + 5 timed calls per clip takes about 25 minutes; setting `N_RUNS=1` is enough for WER only.

Note: two background runs that the assistant started and wrongly reported as dead actually finished later. They overwrote `transcription_results.csv` with results from the old settings; see entry 8.

---

## 6. Saving example clips for listening

**Prompt:**

> Save one clip for each speaker-condition scenario to clips/outputs so that I can hear what the noise and reverb sounds like. There should be 9 clips saved.

**Response summary:** Added `EXAMPLE_DIR` and `save_example_clips()` to `code/b_robustness_test.py`, and `main()` now calls it before transcription. Generated 9 WAVs in `clips/outputs/` named `{speaker}_{condition}_{clip_id}.wav`. Each speaker's three files use the same sentence so the conditions can be compared by ear.

---

## 7. Reverb wet/dry mix

**Prompt:**

> Implement Mix (0 to 1) determines if the returned audio is completely clean (0) or completly reverb (1) in add_reverb

**Response summary:**
- `synthetic_rir()` now returns only the echo tail, without the direct sound, so `mix=1` is fully reverberant.
- `add_reverb(..., mix=REVERB_MIX)` scales the reverb to the clean clip's loudness, blends `(1-mix)·clean + mix·reverb`, and rescales the result. Loudness stays constant across mix levels.
- Added a `REVERB_MIX = 0.5` default and a range check.
- Verified: at `mix=0` the output equals the clean clip; at `mix=1` its correlation with the clean clip is about 0.01.
- Noted that the earlier example WAVs used the old reverb and are out of date.

---

## 8. Exercise C: threats to validity

**Prompt:**

> ### C. Benchmark critique and extension
>
> Identify threats to validity

**Response summary:** Read `core/benchmark.cpp`, `scripts/run-benchmarks.py`, `core/transcriber.cpp`, the Python `Stream` class, and `docs/using/benchmarks.md`. Found 11 threats, each checked against the code:
1. "Latency" is model inference time only. The VAD hangover and the update interval are excluded, unlike the docs' "speech ending to response" description.
2. Audio is fed as fast as the CPU allows, not in real time.
3. Moonshine's compute timer excludes `transcriber.stop()`, where the final and longest segment is transcribed, while Whisper's total includes that segment.
4. No WER is computed; Whisper's output text is discarded.
5. One recording from one speaker, 13 segments.
6. A mean hides the tail.
7. Single run, no warm-up.
8. Whisper uses default settings: beam 5, language detected per segment, every segment padded to 30 s.
9. Thread counts and hardware state are not controlled.
10. Resampling from 48 kHz is outside the latency timer.
11. Times are truncated to whole milliseconds, and Python uses `time.time()`.

Also corrected the Q1 answer (the timer starts at segment inference, not when the VAD detects end of speech). Disclosed that the assistant's stray background runs had overwritten `transcription_results.csv` with old-settings results (clean/noise/reverb WER 4.1 / 15.5 / 5.0%) that don't match the EXPERIMENTS.md table, and recommended rerunning the script.

---

## 9. This log

**Prompt:**

> dump this session including my verbatim prompts (shorten prompts where I paste long content to 50 words) and a short summary of your responses to a file called AI_LOG.md in week08

**Response summary:** Wrote this file.

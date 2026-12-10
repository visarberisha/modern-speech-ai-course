# Week 8 — ASR evaluation, robustness, and adaptation
## Student: Charlie Nicholson

## Repository questions

1. What exactly starts and stops each latency timer?
- The latency timer is started when the VAD detector detects speech has stopped.
- The latency timer is stopped when the ASR ouputs the final transcript.

2. Are model download, warm-up, VAD, resampling, and tokenization included in the latency measurement?
- These components are measured by running `scripts/test-mobile-latency.sh`. "That script downloads the models from the CDN, feeds two_cities.wav in small chunks as fast as the device can process, and averages lastTranscriptionLatencyMs over completed lines."

3. How are Moonshine and Whisper segmented, and is that comparison favorable to one system?
- The Moonshine VAD segmenter is used to test both model families. The comparison is favorable to Moonshine since the segmented audio is often shorter than 30 seconds. This means that Whisper must zero pad the audio and trascribe the full chunk at once, whereas Moonshine transcribes the speech as it is being streamed, giving Moonshine a latency advantage.
- Moonshine benchmarks.md explicit states that they test for live speech applications rather than bulk offline processing scenarios which Whisper is better at. 

4. Which result changes are treated as run-to-run noise?
- `./scripts/test-mobile-latency.sh --update-readme` writes whatever a single run measures. For most devices, the run-to-run variation is 10-20% of the average latency. This is attributed to how recently the device had been busy with other tasks.




## Exercises

### A. Partial reproduction

Reproduce one small benchmark comparison on available hardware. Run enough repetitions to show variability and report median plus range. If exact reproduction is impossible, state the blocking difference.

I ran the benchmark test described in `docs/using/benchmarks.md` 5 times. It uses the `two_cities.wav` recording and Tiny English model.

| # | Start (s) | Dur (s) | Text | N | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Std dev (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.960 | 3.936 | It was the best of times, it was the worst of times. | 5 | 130.4 | 138 | 101 | 143 | 17.0 |
| 2 | 4.800 | 1.792 | It was the age of wisdom. | 5 | 70.4 | 65 | 59 | 97 | 15.3 |
| 3 | 6.400 | 2.144 | It was the age of foolishness. | 5 | 77.2 | 76 | 73 | 88 | 6.2 |
| 4 | 8.544 | 2.080 | It was the epoch of belief, | 5 | 74.8 | 65 | 62 | 99 | 16.2 |
| 5 | 10.496 | 2.624 | That was the epoch of incredulity. | 5 | 83.6 | 85 | 72 | 92 | 7.4 |
| 6 | 13.216 | 1.888 | It was a season of light. | 5 | 59.4 | 59 | 52 | 64 | 5.0 |
| 7 | 14.880 | 2.144 | It was a season of darkness. | 5 | 53.4 | 51 | 50 | 60 | 4.4 |
| 8 | 17.312 | 3.488 | It was the spring of hope. It was the winter of despair. | 5 | 118.6 | 111 | 105 | 150 | 18.9 |
| 9 | 20.992 | 3.328 | We had everything before us, we had nothing before us. | 5 | 108.6 | 106 | 88 | 148 | 24.2 |
| 10 | 24.384 | 1.952 | We're all going direct to heaven. | 5 | 72.8 | 74 | 66 | 77 | 4.1 |
| 11 | 26.304 | 2.272 | We were all going to act the other way. | 5 | 89.2 | 89 | 81 | 102 | 8.0 |
| 12 | 28.832 | 3.776 | In short,, the period was so far like the present period, | 5 | 122.6 | 115 | 104 | 163 | 23.2 |
| 13 | 32.480 | 9.472 | That some of its noisiest authorities … superlative degree of comparison only. | 5 | 292.6 | 301 | 262 | 329 | 29.3 |
| **All** | | | | **65** | **104.1** | **87** | **50** | **329** | **61.5** |


### B. Robustness matrix

Create a factorial test with at least two speakers and three conditions such as clean, additive noise, reverberation, compression, distance, or domain vocabulary. Use identical references and normalization.

WER (%) by speaker x condition

| speaker | clean | noise | reverb |
|---|---|---|---|
| s1 | 6.426 | 10.598 | 12.289 |
| s2 | 2.415 | 7.407 | 15.298 |
| s3 | 2.737 | 8.394 | 16.423 |
| all | 4.232 | 9.047 | 14.300 |

Error breakdown by speaker x condition

| speaker | condition | clips | ref_words | wer | sub_rate | del_rate | ins_rate | empty_outputs | median_rtf |
|---|---|---|---|---|---|---|---|---|---|
| s1 | clean | 36 | 887 | 0.064 | 0.036 | 0.012 | 0.016 | 0 | 0.142 |
| s1 | noise | 36 | 887 | 0.106 | 0.055 | 0.017 | 0.034 | 0 | 0.138 |
| s1 | reverb | 36 | 887 | 0.123 | 0.088 | 0.016 | 0.019 | 0 | 0.143 |
| s2 | clean | 25 | 621 | 0.024 | 0.023 | 0.000 | 0.002 | 0 | 0.077 |
| s2 | noise | 25 | 621 | 0.074 | 0.056 | 0.010 | 0.008 | 0 | 0.132 |
| s2 | reverb | 25 | 621 | 0.153 | 0.132 | 0.010 | 0.011 | 0 | 0.131 |
| s3 | clean | 30 | 548 | 0.027 | 0.015 | 0.004 | 0.009 | 0 | 0.137 |
| s3 | noise | 30 | 548 | 0.084 | 0.064 | 0.007 | 0.013 | 0 | 0.140 |
| s3 | reverb | 30 | 548 | 0.164 | 0.119 | 0.015 | 0.031 | 0 | 0.122 |

### C. Benchmark critique and extension

Ask AI to identify threats to validity, verify each against code, then add one small measurement that makes the benchmark more informative—for example peak memory, first partial transcript time, energy use proxy, or subgroup WER.

This is AI's answer for checking "threats to validity":
Threats to validity in Moonshine's benchmark (`core/benchmark.cpp`, `scripts/run-benchmarks.py`), each checked against the code.

| # | Threat | Evidence in code | Effect on the claim |
|---|---|---|---|
| 1 | **"Latency" is model compute time, not time from end of speech to text.** | Timer starts just before inference on the segment and stops when it finishes (`core/transcriber.cpp:1047`, `:1153-1157`). Time the VAD waits in silence before closing a segment, and the wait until the next update pass (0.481 s in `benchmark.cpp:50`; at least 0.5 s and adaptive in Python `Stream.add_audio`), are not counted. | The docs say "time between speech ending and the app doing something", but the number covers only one part of that. The real wait a user feels is longer by the VAD hangover plus up to one update interval. |
| 2 | **Audio is fed as fast as the CPU allows, not in real time.** | `benchmark.cpp:135-143` loops over 21.4 ms chunks with no sleeps; `run-benchmarks.py:162-168` does the same. | Live use doesn't happen this way. Streaming models normally spread encoder work over the time the person is talking; here there is no idle time, and other CPU load in a real app is ignored. "% of audio duration" is a throughput figure. |
| 3 | **Moonshine and Whisper compute load are timed over different spans.** | Moonshine's timer covers only the `add_audio` loop (`run-benchmarks.py:158-170`); `transcriber.stop()`, which transcribes the leftover audio and the final segment, runs after `end_time` (`:172`). Whisper's total includes every segment, the final one too, via the listener (`:137-147`). | The final segment of `two_cities.wav` is the longest (9.5 s) and costs the most, and it is left out of Moonshine's compute total only. |
| 4 | **No accuracy is measured.** | Neither script computes WER. `whisper_text` is printed and discarded (`run-benchmarks.py:143`); `benchmark.cpp` has no reference transcript. Pairing Medium Streaming with Whisper large-v3 relies on a WER claim from elsewhere (`:26-28`). | Speed is compared without checking that the outputs are equally accurate. |
| 5 | **One recording, one speaker, 13 segments.** | Default `two_cities.wav` (`benchmark.cpp:49`, `run-benchmarks.py:60`): 44.4 s of clean read speech from a single speaker. | Results can't be generalized to other speakers, accents, noise, or spontaneous speech. Exercise B shows WER moving 2–5x across speakers and conditions. |
| 6 | **The mean hides the tail.** | `Average Latency = sum(lastTranscriptionLatencyMs) / lines` (`benchmark.cpp:156-164`; `run-benchmarks.py:184`, `:190`). | In exercise A one 9.5 s line averaged 293 ms while the median was 87 ms. A mean doesn't show whether the 200 ms target is met per phrase; p90 or max would. |
| 7 | **Single run, no warm-up.** | `benchmark.cpp` and `run-benchmarks.py` both run once. The first inference includes ONNX Runtime and faster-whisper initialization. `test-mobile-latency.sh` writes a single run to the README and only rewrites a cell if it changes by more than 5% (`:482`); the docs admit 56–83 ms spread on Mac and 383–432 ms on Pixel. | Run-to-run variation (14–20% total time across my 5 runs in A) is as large as many of the differences being reported. |
| 8 | **Whisper is set up in a way that makes it slower.** | `WhisperModel(..., "cpu", compute_type="int8")` with default `transcribe()` settings (`run-benchmarks.py:88`, `:140`): beam size 5, language detected on every segment, and every segment padded to Whisper's 30 s window. | Some of Whisper's latency comes from these settings (beam search and padding short phrases to 30 s) rather than from the model itself, and Moonshine's decoding settings differ. |
| 9 | **Results depend on the machine.** | Thread counts are left at their defaults for ONNX Runtime and faster-whisper; CPU frequency and thermal state aren't recorded. The docs say the Linux x86 and Pi 5 columns were measured before a build-optimization fix. | The published table mixes measurements taken under different conditions, and the numbers can't be reproduced without the same hardware and settings. |
| 10 | **Resampling is outside the latency timer.** | `two_cities.wav` is 48 kHz stereo-free mono; resampling to 16 kHz happens in `addAudio`, before segment inference starts (`transcriber.cpp:1047`). | Small, but it is a front-end cost that's counted in total compute and not in latency. Apps capturing at 44.1/48 kHz pay it per chunk. |
| 11 | **Timing resolution.** | Times are truncated to whole milliseconds (`duration_cast<milliseconds>`, `transcriber.cpp:1155`; `benchmark.cpp:148`). Python uses `time.time()`, which can jump with clock adjustments, rather than `perf_counter()`. | Small error for the 50–100 ms values, but it adds up across a sum of 13 values. |

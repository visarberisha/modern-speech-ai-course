# Upstream repository snapshots

Research and link-check date: **2026-08-23**.

## Verified Moonshine snapshot

- Repository: <https://github.com/moonshine-ai/moonshine>
- Inspected commit: `db88bffd14574212b6094a2e230d4f328029c31b`
- Commit date: `2026-08-17`
- Commit subject: `Added LoRA retraining support`

The repository tree at this revision was inspected to verify the weekly investigation targets. Relevant paths included:

```text
core/benchmark.cpp
core/moonshine-model.cpp
core/moonshine-streaming-model.cpp
core/transcriber.cpp
core/voice-activity-detector.cpp
core/word-alignment.cpp
core/moonshine-tts/src/text-normalize.cpp
core/moonshine-tts/src/moonshine-g2p.cpp
core/moonshine-tts/src/piper-tts.cpp
core/moonshine-tts/src/zipvoice-tts.cpp
docs/models/accuracy.md
docs/models/papers.md
docs/models/quantization.md
docs/using/benchmarks.md
docs/using/text-to-speech.md
examples/python/agent_flow.py
examples/python/basic_transcription.py
examples/python/mic_transcription.py
examples/python/text_to_speech.py
scripts/run-benchmarks.py
scripts/test-mobile-latency.sh
```

The clone uses Git LFS. Instructor and student setup instructions must include Git LFS or use a release/source archive that resolves required assets. A failed LFS checkout should not be mistaken for a missing Git commit.

## Repositories to pin before release

| Repository | Used in | Instructor check |
|---|---|---|
| [moonshine-ai/moonshine](https://github.com/moonshine-ai/moonshine) | 1, 3, 4, 7, 8, 12, 13, 14 | Pin commit, model files, LFS assets, and licenses |
| [YannickJadoul/Parselmouth](https://github.com/YannickJadoul/Parselmouth) | 2 | Pin package and Praat behavior |
| [librosa/librosa](https://github.com/librosa/librosa) | 3 | Pin centering/padding conventions and dependencies |
| [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | 4 | Pin model revision and runtime |
| [speechbrain/speechbrain](https://github.com/speechbrain/speechbrain) | 5, 6, 11 | Pin recipes, YAMLs, data preparation, and pretrained models |
| [openai/whisper](https://github.com/openai/whisper) | 7 | Pin code, model, and decoding options |
| [huggingface/transformers](https://github.com/huggingface/transformers) | 9 | Provide sparse snapshot and pin model revision |
| [pyannote/pyannote-audio](https://github.com/pyannote/pyannote-audio) | 10 | Resolve model-access conditions before class |
| [espnet/espnet](https://github.com/espnet/espnet) | 12 | Use a tested notebook or sparse snapshot |
| [facebookresearch/encodec](https://github.com/facebookresearch/encodec) | 13 | Test legacy dependencies in course environment |
| [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi) | 13 optional | Treat as inspection/advanced extension unless compute is available |
| [stanford-policylab/asr-disparities](https://github.com/stanford-policylab/asr-disparities) | 14 | Verify data access and reproducible subset |

Do not assume `main` remains compatible during the semester. Publish a `COURSE_PINS.md` with exact commit SHAs, model revisions, and tested commands after the pre-semester environment check.


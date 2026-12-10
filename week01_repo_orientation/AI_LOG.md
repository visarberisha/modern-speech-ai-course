# AI-Assisted Investigation Log

## Summary

Investigated the Moonshine repository's file-transcription API, audio constraints, Python-to-C API bridge, model wrappers, and runtime model downloading.

Findings:
- File transcription uses `Transcriber.transcribe_without_streaming()`.
- Audio input is float32 mono PCM in `[-1.0, 1.0]`.
- Input sample rates may vary; Moonshine resamples audio internally to 16 kHz.
- `transcriber.py` is the Python application-facing API.
- `moonshine_api.py` is the Python `ctypes` foreign-function interface layer.
- `core/moonshine-c-api.h` defines the public C API.
- `core/moonshine-c-api.cpp` implements the C API and forwards to C++.
- `MoonshineModel` wraps non-streaming speech recognition.
- `MoonshineStreamingModel` wraps streaming speech recognition.
- `Transcriber` orchestrates the model, VAD, streams, and transcripts.
- High-level helpers such as `MicTranscriber` download missing models during the first `load()`.
- Low-level `Transcriber` does not download models automatically; it requires a local model path.
- `models_from(path)` selects locally stored models.
- Reproducible pinning requires preserving a specific downloaded model version and its complete file set.

## Exact Prompts

1. `in the moonshine repo, point me to the api documentation for file transcription.`

2. `Point me to moonshine documentation and the source files that describe or implement constraints on audio type, channel count, and sample rate.`

3. `How does the python application layer call the underlying C API? What files define the C API?`

4. `I am unsure what the libarary API is. Perhaps this is the language-bindings/python/src/moonshine_voice/moonshine_api.py. If so what would be the model wrapper?`

5. `Is my analysis of what is downloaded at runtime correct based on moonshine's docs?`

6. `Dump a summary of this chat (including my prompts with exact wording) to my AI_LOG.md`
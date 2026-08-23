# Week 13 — Neural codecs, streaming, and voice agents

## Central question

What representations and timing decisions make a speech system interactive rather than merely accurate offline?

## Learning goals

- Explain encoder, quantizer/codebook, decoder, bitrate, reconstruction, and discrete audio tokens.
- Distinguish chunk size, algorithmic latency, time to first token, endpoint latency, and real-time factor.
- Compare cascaded ASR–text–TTS systems with direct speech-token modeling.
- Instrument an event-driven voice pipeline rather than judging responsiveness impressionistically.

## Read before class

1. Défossez et al., [High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438).
2. Kyutai, [Neural audio codecs: how to get audio into LLMs](https://kyutai.org/codec-explainer/).
3. Kudlur et al., [Moonshine v2: Ergodic Streaming Encoder ASR](https://arxiv.org/abs/2602.12241).
4. Optional: [Moshi: a speech-text foundation model for real-time dialogue](https://arxiv.org/abs/2410.00037).

## Clone

Primary repositories: [facebookresearch/encodec](https://github.com/facebookresearch/encodec) and pinned [Moonshine](https://github.com/moonshine-ai/moonshine). Advanced inspection: [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi).

Moonshine targets include `core/moonshine-streaming-model.cpp`, `core/transcriber.cpp`, `core/benchmark.cpp`, `examples/python/agent_flow.py`, and `examples/python/ollama-voice/`. EnCodec targets include the public compression API, model definition, quantization/codebook code, and benchmark.

## Repository questions

1. How many discrete codes are produced per second and at each bandwidth?
2. What state is retained across streaming chunks?
3. When can the application emit a partial transcript, final transcript, intent, or synthesized response?
4. Which latency numbers exclude VAD, network, model loading, LLM generation, or audio playback?

## Exercises

### A. Bitrate–quality ladder

Encode and reconstruct the same speech at several EnCodec bandwidths. Record file/code rate, one objective measure, and blinded artifact descriptions. Identify which phonetic or prosodic cues degrade first.

### B. Streaming instrumentation

Instrument Moonshine's example flow to log speech start, first partial transcript, phrase end, final transcript, response start, first synthesized audio, and completion. Use monotonic timestamps.

### C. Interaction tradeoff

Change one chunking or update-interval parameter. Measure compute and response timing, then document one case where faster response produces unstable or incomplete output.

## Deliverable

Codec listening ladder, event timeline, latency table with definitions, and a short comparison of cascaded versus speech-token architectures.


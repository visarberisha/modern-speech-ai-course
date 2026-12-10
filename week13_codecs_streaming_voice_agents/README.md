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

1. **EnCodec:** How many discrete codes per second does the 24 kHz model produce at each bandwidth (1.5, 3, 6, 12, 24 kbps)?
2. **Moonshine streaming ASR:** What state carries over from one audio chunk to the next, and when is it reset?
3. **Moonshine example apps:** What condition triggers each of these: a partial transcript, a final transcript, an intent, and a synthesized response?
4. **Moonshine benchmark:** Which parts of the latency a user experiences does the reported "Average Latency" leave out (VAD, network, model loading, LLM generation, audio playback)?

## Exercises

### A. Bitrate–quality ladder

Encode and reconstruct the same speech at several EnCodec bandwidths. Record file/code rate, one objective measure, and blinded artifact descriptions. Identify which phonetic or prosodic cues degrade first.

### B. Streaming instrumentation

Instrument Moonshine's example flow to log speech start, first partial transcript, phrase end, final transcript, response start, first synthesized audio, and completion. Use monotonic timestamps.

### C. Interaction tradeoff

Change one chunking or update-interval parameter. Measure compute and response timing, then document one case where faster response produces unstable or incomplete output.

## Deliverable

Codec listening ladder, event timeline, latency table with definitions, and a short comparison of cascaded versus speech-token architectures.


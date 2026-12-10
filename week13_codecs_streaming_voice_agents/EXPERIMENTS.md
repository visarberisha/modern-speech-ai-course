# Week 13 — Neural codecs, streaming, and voice agents
### Student: Charlie Nicholson



## Clone

Primary repositories: [facebookresearch/encodec](https://github.com/facebookresearch/encodec) and pinned [Moonshine](https://github.com/moonshine-ai/moonshine). Advanced inspection: [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi).

Moonshine targets include `core/moonshine-streaming-model.cpp`, `core/transcriber.cpp`, `core/benchmark.cpp`, `examples/python/agent_flow.py`, and `examples/python/ollama-voice/`. EnCodec targets include the public compression API, model definition, quantization/codebook code, and benchmark.

## Repository questions

1. **EnCodec:** How many discrete codes per second does the 24 kHz model produce at each bandwidth (1.5, 3, 6, 12, 24 kbps)?
- The encoder ouputs 75 latent steps per second of audio at 24 kHz.
- 10 bits per codebook
- Number of codebooks: 2, 4, 8, 16, 32 for 1.5, 3, 6, 12, 24 kbps bandwidths respectively. (bandwidth / (75 frames * 10 bits))
- bitrate = latent frames per second * number of codebooks * bits per code
- 1.5, 3, 6, 12, 24 kbps are represented by 150, 300, 600, 1.2k, and 2.4k codes per second, respectively.

2. **Moonshine streaming ASR:** What state carries over from one audio chunk to the next, and when is it reset?
- The paper mentions provisional and finalized encoder states. Finalized state is a prediction of the representation after the full context window (looking 16 frames or 320 ms into the future) has arrived. A "provisional" encoding is available before the full context window has arrived. Therefore, provisional state is reset to finalized state for frame t when frame t+16 has arrived.

3. **Moonshine example apps:** What condition triggers each of these: a partial transcript, a final transcript, an intent, and a synthesized response?
- A partial transcript is only generated when `options.decode_incomplete_lines` is set in `core/transcriber.cpp`. Then the partial transcript is updated every time the event `on_line_text_changed` fires.
- A final transcript is generated when `segment.is_complete` is set in `core/transcriber.cpp`.
- An intent is triggered in `handle_utterance` function in `language-bindings/python/src/moonshine_voice/agent_flow.py`. Input is matched to a trigger word by the closest embedding rather than string matching. 
- An synthesized response is triggered in `examples/python/ollama-voice/ollama_voice.py` in the `on_line_completed` function. 


4. **Moonshine benchmark:** Which parts of the latency a user experiences does the reported "Average Latency" leave out (VAD, network, model loading, LLM generation, audio playback)?
- It leaves out model loading and audio playback.


## Exercises

### A. Bitrate–quality ladder

Encode and reconstruct the same speech at several EnCodec bandwidths. Record file/code rate, one objective measure, and blinded artifact descriptions. Identify which phonetic or prosodic cues degrade first.
- I wrote a test in `code/a_quality_test.py`. I use a recording of myself reading a paragraph of Shakespeare. 
- At 1.5 kbps encoding, the reconstructed audio is intelligible but of poor quality. The spectrogram shows that the harmonics of my voice are not very well reconstructed. This results in robotic and distorted audio. Compared to the original, this receives 0.707 (in the range 0-1) ESTOI score.
- At 6 kbps encoding, there is still noticable distortion, but without careful listening or good speakers, the speech completely passes my subjective "naturalness test". It sounds like there is a faint "rattle" in my voice like I have something caught in my throat. Higher order harmonics (greater than 7) are absent from the spectrogram. This reconstuction receives an ESTOI score of 0.883 out of 1.
- At 24 kbps reconstruction, the audio sounds nearly identical to the original. With good speakers and careful listening, there is still a raspiness to the reconstructed audio, but it is very faint. Harmonics above 7 are still absent from the spectrogram, but otherwise the spectrogram looks very similar to the original. This reconstruction receives an ESTOI score of 0.951 out of 1. 


### B. Streaming instrumentation

Instrument Moonshine's example flow to log speech start, first partial transcript, phrase end, final transcript, response start, first synthesized audio, and completion. Use monotonic timestamps.

- This code is at `code/b_streaming_timeline.py`
- Below is an example of one prompt and response (streaming)
```
  61.666s  speech_start      
  62.958s  line_started      
  62.958s  first_partial     Scent
  63.804s  phrase_end        
  64.151s  final_transcript  Central time please
  64.170s  response_start    I heard, Central time please. Use that?
  65.178s  first_audio       
  68.924s  completion
```


### C. Interaction tradeoff

Change one chunking or update-interval parameter. Measure compute and response timing, then document one case where faster response produces unstable or incomplete output.
- I made the update interval faster. This however did not really have any effect on response timing. I am unsure how to make the response time faster, and Claude suggests that this change would be quite involved. I can predict that a faster response (achieved either by making the VAD end-of-speech window duration shorter or starting the response without the final transcript -- using a partial transcript) would result in errors. A shorter VAD window would cause a short breath in the middle of a sentence to trigger a response on the partial utterance. Triggering a response based on a partial transcription may produce unstable output since the partial transcript may not represent what was said.

## Deliverable

Codec listening ladder, event timeline, latency table with definitions, and a short comparison of cascaded versus speech-token architectures.


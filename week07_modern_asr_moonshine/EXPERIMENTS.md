# Week 7 — Modern ASR through Moonshine and Whisper
### Student: Charlie Nicholson



## Repository questions

1. Which parts of the original Moonshine paper are visible in the current exported runtime, and which are hidden in model weights or training code? \
**From the original Moonshine paper:**
- Variable length speech window (not fixed to 30 seconds like Whisper)
- The Tiny and Base model dimensions remain 288 and 416 respectively. In `core/moonshine-streaming-model.cpp`  
- The original model's trained weights are available in .ort files. \
**Hidden:**
- The training code and dataset are not given.
- Streaming models pull pretrained models from Huggingface which embeds the rotary embedding, SwiGLU, 3-layer conv, etc. architectal details of the encoder/decoder. 
- The list of possible tokens (learned vocab) is a compiled binary rather than human readable.

2. How does each system turn arbitrary-duration audio into model inputs?
- Whisper zero-pads audio to 30-second windows for processing which adds unnecessary processing and latency for short audio clips. Long clips >30 seconds are simply split into 30-second overlapping chunks. 

- Moonshine just feeds arbitrary-length audio into the model (a capability that Whisper has but results in horrible WER becuase it is only trained on 30-second recordings), but uses rotary position embeddings. By training on variable length recodings (duration between 4 and 30 seconds), moonshine is robust to variable length utterances. Long clips >30 seconds are split to <30-second chunks at VAD boundaries.

3. Where are special task/language tokens inserted?
- Moonshine defined special tokens for start and end-of-sequence in `core/moonshine-model.cpp`. Moonshine models are trained for one language and one task, so there are not language/task specific tokens. 
- Whisper defines tokens for each language and special task tokens including end-of-text, start-of-transcript, translate, transcribe, no speech, etc. This is defined in `whisper/tokenizer.py`.

4. What ends decoding, and what guards against repetition or implausible output?
- Both models stop decoding when they reach an "end" token
- Moonshine defines a max token per second constant (default 6.5 tok/s) to prevent repetitive and implausible output.
- Whisper defines a sample_len constant which sets an upper bound on the number of output tokens. It also allows suppressing beginning with a blank tokens, non-speech tokens, and defining the max timestamp value of the first token to avoid skipping speech early in a window.


## Exercises
### A. Architecture-to-code concordance
Create a table with one row per paper component. For each, cite current Moonshine runtime evidence, mark it as directly visible, inferred from metadata, or unavailable, and explain discrepancies.


*Table generated with AI. I have inspected an understand all of these claims.*
| # | Paper Component | Runtime Evidence | Visibility | Discrepancy / Notes |
|---|---|---|---|---|
| 1 | Encoder-decoder Transformer, trained from scratch | [`core/moonshine-model.cpp`](https://github.com/moonshine-ai/moonshine/blob/main/core/moonshine-model.cpp) loads `encoder_session` / `decoder_session` as two separate ONNXRuntime sessions and feeds tensors between them | Inferred from metadata | The two-session split confirms an encoder-decoder *interface*, but the transformer internals (self-attention, cross-attention, feed-forward blocks) exist only as generic `MatMul`/`Softmax` ops inside the `.onnx`/`.ort` graph — no human-readable encoder/decoder class ships in `core/`. |
| 2 | Convolutional stem: 3 conv layers, strides 64/3/2, 384x compression | Not present as code in `core/`; a `Frontend` class with causal conv buffering appears in [`language-bindings/python/src/moonshine_voice/lora/export.py`](https://github.com/moonshine-ai/moonshine/blob/main/language-bindings/python/src/moonshine_voice/lora/export.py) | Inferred from metadata | `export.py`'s `Frontend` is for the newer *streaming* architecture (carries `conv1_buffer`/`conv2_buffer` state across chunks) and wraps an externally-defined HF model — it doesn't confirm the original paper's exact stride sequence. The strides themselves are only baked into the `.onnx` graph as opaque `Conv` nodes. |
| 3 | Rotary Position Embeddings (RoPE), every encoder/decoder layer | `decoder.rotary_emb` and `apply_rotary_pos_emb` referenced in [`lora/export.py`](https://github.com/moonshine-ai/moonshine/blob/main/language-bindings/python/src/moonshine_voice/lora/export.py) | Directly visible (name only) | The *name* and call site are visible, but `rotary_emb` is an attribute of the externally-imported `transformers.MoonshineStreamingForConditionalGeneration` object — its rotation math is not defined in this repo. The actual computation at inference time is fused into the ONNX graph, not this Python code. |
| 4 | Variable-length input handling (no 30s padding) | `core/moonshine-model.cpp::transcribe()` runs the encoder over exactly `input_audio_data_size` samples; no fixed-length pad step anywhere in the call path | **Directly visible** | Matches the paper's core claim with no discrepancy — this is the one component you can confirm by reading the runtime's control flow alone. |
| 5a | Model shapes — hidden dim (Tiny 288 / Base 416) | `#define MOONSHINE_STREAMING_TINY_ENCODER_DIM 288`, `#define MOONSHINE_STREAMING_BASE_ENCODER_DIM 416` in [`core/moonshine-streaming-model.cpp`](https://github.com/moonshine-ai/moonshine/blob/main/core/moonshine-streaming-model.cpp) | **Directly visible** | Numbers match Table 1 of the paper exactly, but these constants describe the *current streaming* models, not a re-statement of the original (now-deprecated) non-streaming checkpoints — the match is likely because later generations kept the same width, not because the runtime is citing the paper. |
| 5b | Model shapes — layers/heads/head_dim | `model->num_layers`, `model->num_kv_heads`, `model->head_dim` assigned per-architecture in [`core/moonshine-model.cpp`](https://github.com/moonshine-ai/moonshine/blob/main/core/moonshine-model.cpp) (e.g. `MOONSHINE_TINY_NUM_LAYERS`) | Inferred from metadata | Values exist only because the C++ runtime must pre-allocate correctly-shaped KV-cache tensors before calling ONNXRuntime — they are plumbing constants, not documentation, and aren't labeled against the paper's Table 1. |
| 5c | Model shapes — SwiGLU decoder FFN vs. GELU encoder FFN | No occurrence of `SwiGLU`, `GELU`, or any activation-function name in any `.cpp`/`.h`/`.py` file in the repo (confirmed by repo-wide grep) | **Unavailable** | The activation choice is purely an attribute of the exported ONNX graph (as fused `Gelu`/`Sigmoid`-multiply nodes), with nothing in the runtime or export code naming it. |
| 6 | Tokenizer — byte-level BPE algorithm | `BinTokenizerEncoding::kBpe` merge-rank decoding implemented in [`core/bin-tokenizer/bin-tokenizer.h`](https://github.com/moonshine-ai/moonshine/blob/main/core/bin-tokenizer/bin-tokenizer.h) | **Directly visible** | The *algorithm* (merge-rank joining) is real, open C++ and matches the paper's description of a Llama-1/2-style byte-level BPE tokenizer. |
| 6b | Tokenizer — learned vocabulary (32,000 base + 768 reserved) | Loaded from a downloaded `tokenizer.bin` blob at runtime; no `vocab.json`/`merges.txt` in the source tree | Inferred from metadata | The vocabulary *size* can be inferred from config/download manifests, but the actual token-to-bytes mapping is an opaque compiled binary asset, not human-readable in the repo. |
| 7 | Training data (~200K hrs: ~90K open + 100K+ internal, Levenshtein-filtered web captions, Whisper-v3 pseudo-labeling) | No data-curation, filtering, or pseudo-labeling code anywhere in the repo | **Unavailable** | Complete absence, not a discrepancy of degree — there is no partial implementation to compare against the paper. |
| 8 | Training procedure (32×H100, Accelerate + BF16, 250K steps, schedule-free AdamW, LR warmup to 1.4e-3) | Closest match is [`language-bindings/python/src/moonshine_voice/lora/train.py`](https://github.com/moonshine-ai/moonshine/blob/main/language-bindings/python/src/moonshine_voice/lora/train.py) | **Unavailable** | `train.py` is a LoRA/full-fine-tune *adapter* script that starts from an already-pretrained `transformers.MoonshineStreamingForConditionalGeneration` checkpoint pulled from the Hugging Face Hub — it is not the pretraining loop the paper describes, and no pretraining-from-scratch code exists in this repo at all. |
| 9 | Evaluation methodology (OpenASR leaderboard datasets, greedy decoding, 6 tokens/sec repetition cap) | [`scripts/eval-model-accuracy.py`](https://github.com/moonshine-ai/moonshine/blob/main/scripts/eval-model-accuracy.py), [`scripts/eval-librispeech.py`](https://github.com/moonshine-ai/moonshine/blob/main/scripts/eval-librispeech.py); `max_tokens_per_second` option documented in [`docs/models/available-models.md`](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/available-models.md) | **Directly visible** | Fully reproducible — you can rerun these scripts and regenerate WER numbers comparable to the paper's Table in Section 4. |
| 10 | Speed claims (~5x less compute than Whisper tiny.en on 10s audio; up to 3x latency reduction) | [`docs/moonshine-vs-whisper.md`](https://github.com/moonshine-ai/moonshine/blob/main/docs/moonshine-vs-whisper.md) restates "5x faster or more"; `scripts/run-benchmarks.py` and `docs/using/benchmarks.md` provide a live benchmark harness | Directly visible (restated), Inferred (reproduced) | The original paper's specific 10-second-clip measurement isn't re-run verbatim; the current benchmark harness measures today's (streaming) models on today's devices, which is a different comparison than the paper's H100 FLOPs estimate. |


### B. Duration sweep
Create equivalent utterances or clips of approximately 1, 3, 5, 10, and 20 seconds. Measure wall time and transcript behavior for comparable small Moonshine and Whisper models after warm-up.

I transcribed 10 clips for each duration (1, 3, 5, 10, and 20) using Whisper Tiny and Moonshine Tiny on clean LibriSpeech recordings. I measured wall time and WER after warm up for each model. The results are below. 

```
                         median_wall_ms  median_rtf  corpus_wer  empty_outputs  max_trigram_repeats
target_s system                                                                                    
1        moonshine_tiny         116.694       0.117       1.400              1                    1
         whisper_tiny           347.609       0.356       0.400              0                    0
3        moonshine_tiny         251.443       0.082       0.100              0                    1
         whisper_tiny           609.008       0.203       0.089              0                    1
5        moonshine_tiny         323.022       0.067       0.088              0                    1
         whisper_tiny           702.629       0.146       0.112              0                    1
10       moonshine_tiny         677.355       0.068       0.014              0                    2
         whisper_tiny          1243.579       0.124       0.060              0                    2
20       moonshine_tiny        1678.466       0.084       0.084              0                    2
         whisper_tiny          2493.369       0.125       0.079              0                    2
```


### C. Decode a failure
Choose one substitution, deletion, insertion, repetition, or hallucination. Trace the preprocessing and decoding settings that could influence it, then change one setting or input condition.

Moonshine transcription inserting "And?" at the start of 10 second audio clip #4, and split "remarkably" into "were markedly". This did not occur when the transcription was run without warmup. Claude found that audio and VAD state from the previous transcription (warmup) was leaking into the next transcription, so 0.5 seconds of the previous run was being prepended to the next clip. This causes "And?" at the beginning. The VAD which considers past audio was also looking at past runs causing it's detection boundary to shift and put a boundary mid word splitting "remarkably" into "were markedly". I ran my benchmark again with a patch to zero the audio buffer after each run. The results are below:

```
                         median_wall_ms  median_rtf  corpus_wer  empty_outputs  max_trigram_repeats
target_s system                                                                                    
1        moonshine_tiny          94.246       0.094       0.800              0                    0
         whisper_tiny           525.631       0.526       0.400              0                    0
3        moonshine_tiny         288.240       0.096       0.067              0                    1
         whisper_tiny           795.070       0.259       0.089              0                    1
5        moonshine_tiny         444.368       0.092       0.072              0                    1
         whisper_tiny           943.484       0.196       0.112              0                    1
10       moonshine_tiny         976.815       0.097       0.014              0                    2
         whisper_tiny          1596.136       0.158       0.060              0                    2
20       moonshine_tiny        2077.669       0.104       0.077              0                    2
         whisper_tiny          2930.092       0.147       0.079              0                    2
```


Moonshine improved WER between run1 and run2 (where run2 flushes the audio buffer) for every duration except 10 seconds (small sample size means these measurements are noisy).
```
Duration	Run 1 WER	Run 2 WER	Absolute change	Relative change
1 s	        1.400	    0.800	    −0.600	        −42.9%
3 s	        0.100	    0.067	    −0.033	        −33.0%
5 s	        0.088	    0.072	    −0.016	        −18.2%
10 s	    0.014	    0.014	    0.000	        0.0%
20 s	    0.084	    0.077	    −0.007	        −8.3%
 ```

 Moonshine (run2) is as accurate as Whisper or better from 3 seconds and up, but twice as bad on single words.

| Duration | Moonshine WER | Whisper WER | WER difference (M − W) | Moonshine relative to Whisper | Moonshine ms | Whisper ms | Moonshine speed-up |
|---|---|---|---|---|---|---|---|
| 1 s | 0.800 | 0.400 | +0.400 | 2.0× higher | 94 | 526 | 5.58× |
| 3 s | 0.067 | 0.089 | −0.022 | 24.7% lower | 288 | 795 | 2.76× |
| 5 s | 0.072 | 0.112 | −0.040 | 35.7% lower | 444 | 943 | 2.12× |
| 10 s | 0.014 | 0.060 | −0.046 | 76.7% lower | 977 | 1596 | 1.63× |
| 20 s | 0.077 | 0.079 | −0.002 | 2.5% lower | 2078 | 2930 | 1.41× |

Speed-up = Whisper median wall time ÷ Moonshine median wall time.
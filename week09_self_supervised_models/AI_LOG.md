# AI Log — Week 9

Session with Claude Code (Claude Opus 5.5), 2026-10-28. User prompts are verbatim; long pasted content is shortened to about 50 words and marked `[…]`. Assistant responses are summarized.

---

## 1. Sparse checkout of transformers

**Prompt:**

> How would I do a sparse checkout? huggingface/transformers. A sparse checkout or instructor-provided source snapshot is recommended because the repository is large.

**Response summary:** Gave `git clone --depth 1 --filter=blob:none --sparse` followed by `git sparse-checkout set` for the speech folders (`models/whisper`, `models/wav2vec2`, `pipelines`, `examples/pytorch/speech-recognition`), plus the `add`, `list` and `disable` commands and `--branch <tag>` for a specific release. Caveat: the sparse tree is for reading the source; `pip install -e .` needs all of `src/transformers`, so install the library from pip.

---

## 2. Question 1: what counts as "normalization"

**Prompt:**

> Help me answer "Which normalization happens in the processor and which inside the model?". I am unsure what is considered normalization. Is this simply NN parameter normalization, or is it transcript normalization, or is it waveform normalization?

**Response summary:** The question means waveform normalization (processor) vs. normalization layers (model), not transcripts; `pad` only batches. Processor: `zero_mean_unit_var_norm` in `feature_extraction_wav2vec2.py` when `do_normalize=True`, computed over non-padded samples only. Model: GroupNorm on the first conv layer or LayerNorm on every conv layer (`feat_extract_norm`), LayerNorm in the feature projection, weight norm on the positional conv, and pre- or post-LN LayerNorm in each transformer block (`do_stable_layer_norm`). Group-norm models expect zero padding and no attention mask. Gave file/line references and a draft answer.

---

## 3. Question 2: checking the source of the answer

**Prompt:**

> I believe this is the information I need to answer question 2.
>
> ```
> conv_dim: list[int] | tuple[int, ...] = (512, 512, 512, 512, 512, 512, 512)
> conv_stride: list[int] | tuple[int, ...] = (5, 2, 2, 2, 2, 2, 2)
> conv_kernel: list[int] | tuple[int, ...] = (10, 3, 3, 3, 3, 2, 2)
> conv_bias: bool = False […]
> ```
>
> Can you confirm if this is the correct information without giving me the answer?

**Response summary:** Confirmed it was the right block without giving the number. Hints: `conv_stride` is what matters; `conv_kernel` affects the receptive field and exact frame count, not the factor; `conv_dim` is channels; the positional-embedding settings are irrelevant. Suggested converting to time using the 16 kHz sampling rate and checking `_get_feat_extract_output_lengths`.

---

## 4. Question 2: checking the answer

**Prompt:**

> Is this correct the time will be downsampled by `5 * 2 * 2 * 2 * 2 * 2 * 2 = 320`. Since the input is 16 kHz, the final encoded representation will be 50 Hz.

**Response summary:** Correct: 320× downsampling gives 50 frames/s (20 ms hop). Optional refinements: 1 s of audio gives 49 frames, not 50, because no padding is used, and each frame's receptive field is 400 samples (25 ms), comparable to MFCC framing.

---

## 5. Question 3: what it asks and where to look

**Prompt:**

> What is this question asking? What files should I look in for the answer?  How are hidden states exposed, and does indexing include the frontend projection?

**Response summary:** Explained the two parts: how to get per-layer outputs (`output_hidden_states=True`, a tuple of tensors), and whether `hidden_states[0]` is the CNN output, the projection, or the transformer input, which affects layer numbering. Pointed to `Wav2Vec2Model.forward`, the encoder forward methods, `_can_record_outputs`, and `utils/output_capturing.py` in the installed package (not in the sparse checkout). Suggested checking empirically by comparing `len(hidden_states)` with `num_hidden_layers` and `hidden_states[-1]` with `last_hidden_state`.

---

## 6. Question 3: checking the answer

**Prompt:**

> Check my answer to problem 3

**Response summary:** The first bullet described `last_hidden_state`, not the per-layer hidden states. Needed: `output_hidden_states=True` returns a tuple of length `num_hidden_layers + 1`, collected by hooks, with `extract_features` exposed separately. The second bullet quoted the comment without a conclusion. Yes, index 0 includes the frontend projection: it is the input to the first transformer layer (projection + positional conv + LayerNorm/dropout), and `hidden_states[i]` is the output of layer i. Also noted `tie_last_hidden_states=False` (for stable-LN models the last entry differs from `last_hidden_state`) and corrected the class names (`Wav2Vec2Model`, not `Wav2VecModel`).

---

## 7. Question 4: where to look

**Prompt:**

> Which files to look at to answer question 4?

**Response summary:** Pointed to `_freeze_parameters` on the feature encoder and the `freeze_feature_encoder()` / `freeze_base_model()` methods on each task head in `modeling_wav2vec2.py`, and to the example scripts `run_speech_recognition_ctc.py` and `run_audio_classification.py`, with a `git sparse-checkout add` command for them. Also noted that SpecAugment masking and LayerDrop are regularization, not freezing.

---

## 8. Example folders missing from the sparse checkout

**Prompt** (pasted terminal output only):

> ```
> charlie@LAPTOP-8H5UOCHO:~/asu/Speech_Audio_Proc_IS/transformers$ git sparse-checkout add examples/pytorch/speech-recognition examples/pytorch/audio-classification
> charlie@LAPTOP-8H5UOCHO:~/asu/Speech_Audio_Proc_IS/transformers$ ls
> AGENTS.md     CLAUDE.md           CONTRIBUTING.md  LICENSE […]
> ```

**Response summary:** The command worked, but `examples/pytorch/` no longer exists on `main`; only `generate`, `modular-transformers`, `quantization` and `scheduler` remain, as the PyTorch example scripts were removed in the v5 cleanup. Gave GitHub links to the v4.57.1 versions, a `git fetch` + `git show` recipe to copy them into a separate folder, and a command to remove the dead sparse paths. Noted that the model's freeze helpers are current (v5.18) while the scripts are v4.

---

## 9. Is the feature encoder usually frozen?

**Prompt:**

> Is it accurate that the feature encoder is generally frozen for fine tuning

**Response summary:** Yes. The wav2vec 2.0 paper does not train the CNN during fine-tuning, the HF example scripts default `freeze_feature_encoder=True` (with `freeze_base_model=False`), and most tutorials call it. Usual setup: CNN frozen; projection, transformer and head trainable. Reasons: low-level filters transfer, memory/compute cost, stability on small datasets. Caveats: some work fine-tunes everything under large domain shift, and `freeze_base_model` is a different, probe-like setup.

---

## 10. Exercise A: filling in the layer-similarity skeleton

**Prompt:**

> Fill in my provided skeleton to compare hidden states for each encoder layer

**Response summary:** Wrote `code/a_layer_similarity.py`, replacing the `pipeline` import with `Wav2Vec2FeatureExtractor` + `Wav2Vec2Model` (`facebook/wav2vec2-base`, pretrained only). For each layer (cnn, 0–12) it computes frame-aligned cosine similarity, utterance mean-pooled cosine, and a mismatched-frame baseline (frames shifted by T/2) to correct for anisotropy; it prints a table and saves `figures/a_layer_similarity_clean_vs_reverb.png`. Ran it: the frame-minus-baseline gap rose from 0.45 (cnn) to 0.66 (layer 8), then fell; at layers 11–12 the baseline jumped to about 0.42. Reminded that the prediction should be stated before running and that only the noise/reverb condition was covered.

---

## 11. Exercise A: interpreting the plot

**Prompt:**

> Help me decipher this plot

**Response summary:** Explained each line, and that the blue-minus-gray gap is the quantity to read. Robustness to reverb increases through layer 8, declines at 9–10, and at 11–12 all frames become similar (anisotropy), so the pooled spike there is not real robustness. Review of the write-up: peak at layers 7–8 (raw and gap peak at 8), state that the prediction was partly supported, don't attribute the similarity to phonetic content without a different-utterance contrast, and note the single pair. Gave a replacement paragraph.

---

## 12. Exercise B: what the probe task means

**Prompt:**

> What is this asking me to do Train a linear probe for one modest label set, such as speaker, vowel category, or acoustic condition. Use speaker-disjoint or recording-disjoint splits as appropriate.

**Response summary:** Explained linear probes on frozen, mean-pooled features (one per layer), and speaker-disjoint vs. recording-disjoint splits as protection against leakage. Compared acoustic condition, speaker ID and vowel category given the available data (LibriSpeech dev-clean, Speech Commands; no phone alignments). Recommended clean vs. reverb, since it reuses the week 8 reverb recipe and contrasts with Exercise A.

---

## 13. Exercise B: scaffolding the probe script

**Prompt:**

> scaffold the probe script

**Response summary:** Wrote `code/b_condition_probe.py`: 10 utterances per speaker from 40 dev-clean speakers, each clean and reverbed with the week 8 synthetic RIR, with RT60 (0.2–0.8 s) and wet mix (0.05–0.5) drawn per utterance so the task isn't trivially easy. It extracts frozen wav2vec2-base features (cnn, 0–12, mean-pooled) plus an MFCC mean/std baseline, caches them to `.npz`, and runs 5-fold `GroupKFold` by speaker (speaker- and recording-disjoint) with StandardScaler + LogisticRegression per feature set. Outputs: accuracy CSV, plot, and out-of-fold per-clip predictions with RT60/mix for error analysis. Smoke-tested on 80 clips in the scratchpad; the full run was left to the user so the prediction could be written first.

---

## 14. Exercise B: interpreting the results

**Prompt:**

> Help me interpret these results
>
> ```
> features   dim        accuracy
>     mfcc    26  0.674 ± 0.025
>      cnn   512  0.831 ± 0.037
>        0   768  0.806 ± 0.041
>        1   768  0.856 ± 0.051
>        2   768  0.895 ± 0.047
>        3   768  0.904 ± 0.042 […]
> ```

**Response summary:** Accuracy rises from cnn to about 0.90 by layers 2–3, then plateaus through layer 10 (differences within fold std), with a slight dip at 11–12. Linked to Exercise A: layer 8 makes clean/reverb most similar but still encodes the condition linearly, so robustness by similarity does not mean the information is removed. A breakdown by mix showed errors concentrated at mix ≤ 0.2 and about 13% of clean clips flagged as reverb. Caveat: the MFCC baseline is a 26-dim time-averaged summary. Noted that no Exercise B prediction was recorded and gave a draft summary.

---

## 15. Exercise C: analyzing three errors

**Prompt:**

> Analyze three errors

**Response summary:** Analyzed out-of-fold predictions comparing clean and reverb partners. (1) `174-50561-0010` clean, flagged at every layer: the false alarms are speaker-level (all 10 clips from speakers 174 and 3170), likely real room acoustics in the source recordings; supported by the slowest word-ending energy decay, though only weakly (r = 0.27). (2) `2277-149896-0011` reverb at mix 0.06: missed by layers 3–12; MFCC and cnn look correct but score the clean partner the same, so their "detection" is a coincidence. (3) `1272-128104-0001` reverb at RT60 0.22: missed with confidence by every layer; a short tail looks like spectral coloration, not smearing. Of the 39 clips where MFCC was right and layer 3 wrong, 28 were clean clips, 25 of them from the five flagged speakers. Suggested a paired P(reverb) difference per utterance.

---

## 16. Writing this log

**Prompt:**

> dump this session including my verbatim prompts (shorten prompts where I paste long content to 50 words) and a short summary of your responses to a file called AI_LOG.md in week09

**Response summary:** Wrote this file in the same format as the week 8 log.

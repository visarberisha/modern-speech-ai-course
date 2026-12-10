# Week 6 — AI interaction log
## Student: Charlie Nicholson

Verbatim prompts from one Claude Code session (2026-10-14), in chronological
order, each followed by a short summary of the assistant's response. The session
was interrupted by an authentication error and resumed in a second Claude Code
session that reloaded the first one's transcript. Both are combined here, and
test prompts ("Hello", "Load context from this file") and the prompts that failed
with the error are left out.

Entries 1-11 are Week 5 work and are also logged, in more detail, in
`week05_features_embeddings_kws/AI_LOG.md`. Entries 12-19 are Week 6: repository
questions (12-14), Exercise B, the one-batch trace (15-16), and Exercise C, the
decoding ablation (17-18). Required by `AI_DEVELOPMENT_PROTOCOL.md`.

---

## Week 5 (summary; see the Week 5 log)

### 1

> Look in speechbrain for the file that can help me answer the question "Where are features normalized, and over which axes/data?" Do not give be the answer, but tell me which file to look in.

- Pointed to `speechbrain/processing/features.py`, class `InputNormalization`, without giving the answer. Supporting files: `recipes/Google-speech-commands/hparams/xvect.yaml:173-175` (the `mean_var_norm` settings) and `train.py:49-56` (where it is called).

### 2

> Point me to the file that can help me answer this: "What changes when the encoder is frozen versus fine-tuned?"

- The Speech Commands recipe trains from scratch, so it doesn't apply. Pointed to the `freeze` / `freeze_feature_extractor` logic in `speechbrain/integrations/huggingface/wav2vec2.py` and to `freeze_model` in the base class `huggingface.py`.

### 3

> I understand that when the models are frozen, no gradients are calculated and the models are not trained with the rest of the pipeline. I dont understand what happens when the models are fine-tuned. Do the models maintaing their pre-trained parameters instead of starting from random parameters?

- Yes: fine-tuning starts from the pre-trained weights and then updates them. Also covered: a new classifier head starts random; `freeze_feature_extractor` is an in-between option; fine-tuning usually uses a smaller learning rate for the encoder.

### 4 — student correction

> This seems contradictory., Do the weights initialize from their pretrained values, or randomly?
> Fine-tuned: the pre-trained weights are the starting point. Gradients from your keyword-spotting loss flow back through the encoder, and the optimizer adjusts its weights along with the classifier head. The encoder slowly shifts from "general speech representation" toward "whatever helps this task."
> Only the head starts from random weights. The classifier layers on top of the encoder are new in both cases, so they begin random either way.

- The previous answer was unclear. Clarified that the encoder always starts pre-trained and the classifier head always starts random; freezing controls only whether the encoder is updated afterward.

### 5

> Create a skeleton of a python file in week05/code to perform this exercise: Train a deliberately small keyword classifier on a small fixed subset. Produce a confusion matrix and report macro accuracy, not only overall accuracy. Do not completely write the python file but implement the structure.

- Created a skeleton of `kws_mfcc_baseline.py` (subset → features → classifier → metrics), with stub functions to fill in.

### 6

> Write the data loading and splitting part of this project.

- Implemented a seeded, speaker-independent subset using the official split lists, silence clips cut from disjoint time regions of the noise files, and a CSV record of the subset. Tested on a synthetic dataset.

### 7

> I ran a 2-epoch smoke test on kws_mfcc_baseline.py and got this output: [output omitted here; see the Week 5 log] Help me debug my script'

- Nothing was broken: full-batch training means 2 epochs = 2 weight updates, so 0.075 is about chance. Suggested mini-batches. The student kept full-batch training and ran 5000 epochs instead.

### 8

> Make this change to kws_mfcc_baseline Replace MFCC summary features with embeddings from a provided pretrained speech encoder. Keep the split and classifier capacity as similar as practical. Run for 2 epochs to confirm it is working.

- Added `--features wav2vec2`: frozen `facebook/wav2vec2-base` embeddings, pooled with mean + std over time, and a fixed `--hidden_dim 17` to keep the classifier's capacity close. Confirmed a 2-epoch run works.

### 9

> review the data pipeline for leakage.

- Found no leakage of speakers, recordings or silence windows across splits, after checking the full dataset. Listed weaknesses that aren't leakage (overlapping silence windows, `unknown` test words also in train, duplicate recordings, choosing settings by test score).

### 10

> Construct a leaky split. split clips at random instead of using the lists. Don't try to train, I will do that to quantify the affect.

- Added `--split_mode random`. Measured the leak: 52% of test word clips share a speaker with train, 8% have the same speaker saying the same word in train, and 0% have an identical copy in train.

### 11

> Dump this converstaion including verbatim prompts and short summaries of the key points in you response to a file in week05 called AI_LOG.md.

- Wrote `week05_features_embeddings_kws/AI_LOG.md`.

---

## Week 6

### 12

> tell me which file to look at to answer In what units are input and output lengths represented at each stage?

- Pointed to the LibriSpeech CTC recipe, `recipes/LibriSpeech/ASR/CTC/train.py` (lines 39-69 for how `wav_lens` flows through the pipeline, lines 74-84 for `tokens_lens` and the CTC loss), without giving the answer.
- Files that show the units: `batch_pad_right` in `speechbrain/utils/data_utils.py:459` (what the lengths are measured against), `ctc_loss` in `speechbrain/nnet/losses.py:228-268` (especially lines 254-255, where they are converted), and the evaluation decoder that `test_searcher` points to.
- Hint: the same `wav_lens` is used before and after the encoder, even though the number of time steps changes. Working out why is the core of the answer.

### 13

> Did I answer the repo questions correctly? Where I was blatantly incorrect, suggest where to look to find the answer. Where I was slightly wrong, provide the correction.

Checked against `train.py` and `hparams/conformer_large.yaml`:
- **Q1, length units: missed the main point.** The answer described each tensor's time axis but not what `wav_lens` / `tokens_lens` are. Pointed again to `batch_pad_right` and `losses.py:254-255`. Small fixes: the CNN front end outputs 4× fewer frames, and the CTC output's time axis is encoder frames (31 scores per frame, including blank), not characters.
- **Q2, downsampling: partly wrong.** No resampling happens at load time, since LibriSpeech is already 16 kHz. The answer missed the biggest reduction, feature extraction (10 ms hop = 160×), and the CNN adds another 4× (`strides: (2, 2)` over 2 blocks), so each encoder frame covers 40 ms. Correction to the "too long" condition: encoder frames ≥ characters + number of adjacent repeated pairs (CTC needs a blank between them). Also noted `zero_infinity=True` (`losses.py:270`), which silently sets an impossible alignment's loss to 0.
- **Q3, blank index: right value, wrong file.** Cite `conformer_large.yaml:111` (`blank_index: 0`), not `train_sb_wav2vec.yaml`, which belongs to a different recipe.
- **Q4, decoding: unanswered.** Pointed to the VALID vs. TEST branches in `train.py:60-67`, `train.py:376-381`, and the `test_beam_search` settings, compared with the LM settings in `train_sb_wav2vec.yaml`.

### 14

> Did I answer question #4 correctly?

- Yes, for the Conformer recipe. Suggested two additions: test decoding uses `CTCBeamSearcher` with `beam_size: 100`, while validation uses `ctc_greedy_decode`; and the beam search uses no LM, because `kenlm_model_path` is not set and defaults to `None` (`speechbrain/decoders/ctc.py:622`).
- Noted that this only holds for this recipe: the wav2vec2 configs have LM settings (`alpha: 0.8`, `kenlm_model_path`), though the path is `null` by default.

### 15

> how do I run  @modern-speech-ai-course/week06_alignment_ctc/code/ctc_batch_dimension_capture.py

- It can't be run on its own: it is a helper module with no `main()`, and `capture_one_batch(brain, batch)` needs a real Brain object and batch from inside the recipe.
- Steps given: install `speechbrain` and `sentencepiece`; download LibriSpeech dev-clean; hook the capture into `train.py` via a `fit_batch` override; and a run command using only dev-clean, `--batch_size 4`, CPU.
- **Course-code issue flagged:** the module's docstring said to call it from `compute_objectives`, but the function itself calls `compute_objectives`, so that would recurse forever.
- Explained what to expect: random-model output, and twice as many CTC rows as input clips, because augmentation with `concat_original: True` doubles the batch.

### 16

> I downloaded the dataset at data/libriSpeech/dev-clean. Make the changes to @modern-speech-ai-course/week06_alignment_ctc/code/ctc_batch_dimension_capture.py  to let me run the command in step 4.

- `ctc_batch_dimension_capture.py`: fixed `_decode_text`, because SpeechBrain's tokenizer keeps `decode_ids` on `.sp`, so decoded text was always `null`. Corrected the docstring to say to call it from `fit_batch`, and to note the batch doubling.
- The recipe's `train.py` (in the speechbrain clone): added the import and a `fit_batch` override that captures the first batch and exits. Delete both before training this recipe for real.
- **Assistant error corrected:** the step-4 command given in entry 15 failed, because `test_csv` hard-codes the test-clean/test-other CSVs. Added `--test_csv '["results/conformer_ctc/dev-clean.csv"]'`.
- The run produced `ctc_batch_capture.json` in about 25 s: waveform `[4, 549808]`, encoder output `[8, 860, 256]`, CTC output `[8, 860, 31]`. This confirms the ~640× time reduction (549,808 / 160 / 4 ≈ 859) and the doubled batch. The loss and decoded text are nonsense because the model is untrained.

### 17

> What is this question asking "Find examples where language plausibility improves but acoustic faithfulness worsens."

(First sent in the original session, where it failed with an authentication error. Answered in the resumed session.)
- Exercise C: decode the same logits with greedy decoding (acoustics only) and with an alternative, typically beam search with a KenLM language model.
- *Language plausibility* = how much the output looks like real English (real words, common phrases). *Acoustic faithfulness* = how well it matches what was said (the frame scores and the reference).
- The task is to find cases where the LM overrules the audio, for example by swapping a rare name or unusual phrase for a common one: more fluent, but more errors and a lower acoustic score.
- Caveat: `ctc_batch_capture.json` came from an untrained model, so its logits can't be used. The exercise needs trained weights and a KenLM model, since `kenlm_model_path` is `null` by default.

### 18

> Write a comparison python file in @modern-speech-ai-course/week06_alignment_ctc/code/ctc_greedy_vs_kenlm.py that compares greedy decoding to kenlm. You can download pretrained weights if needed.

- Downloaded and installed:
  - acoustic model: `facebook/wav2vec2-base-960h`, a character-level CTC model trained on LibriSpeech, about 360 MB
  - language model: the official LibriSpeech pruned 3-gram (OpenSLR 11), saved to `data/librispeech_lm/`
  - packages: `kenlm` (built from source) and `pygtrie` (needed by SpeechBrain's KenLM scorer)
- Wrote `code/ctc_greedy_vs_kenlm.py`:
  - one forward pass per utterance; greedy decoding and SpeechBrain's `CTCBeamSearcher` with KenLM (`--alpha 0.5 --beta 1.5 --beam_size 100`) decode the same log probabilities
  - language plausibility: KenLM sentence log10 score and number of words not in the LM vocabulary
  - acoustic faithfulness: word/character errors against the reference and the CTC log-likelihood log P(text | audio)
  - flags utterances where the LM score goes up but word errors go up too, and writes per-utterance results to `greedy_vs_kenlm.csv`
- Test on 300 dev-clean utterances (about 3 min on CPU):
  - WER 2.90% → 2.37% and CER 0.88% → 0.74% with the LM
  - the LM changed 74 hypotheses, fixed word errors in 46, and made 10 more plausible but less faithful
  - words not in the LM vocabulary dropped from 56 to 16
- Flagged examples, where greedy was exactly right and the LM got worse:
  - compounds split into more common words: BATTLEFIELDS → BATTLE FIELDS, SWEETWATER → SWEET WATER, NEARBY → NEAR BY
  - more common, similar-sounding words swapped in: ENSURED → INSURED, WIT → WITH
  - every flagged case has a lower CTC log-likelihood, so the LM overruled the audio
- Suggested raising `--alpha` to see a stronger effect, but choosing it on dev before reporting results.

### 19

> Dump this session (including my session logged to @2026-10-14-125621-look-in-speechbrain-for-the-file-that-can-help-me.txt  ) to a file AI_LOG.md. Include my verbatim prompts and a short summary of your answer for each prompt. Omit prompts like "hello" that were just for testing this session.

- Wrote this file.

# Week 5 — AI interaction log
## Student: Charlie Nicholson

Verbatim prompts from one Claude Code session, in chronological order, each
followed by a short summary of the assistant's response. Entries 1-4 cover the
repository questions, entries 5-8 cover Exercises A and B (`code/kws_mfcc_baseline.py`),
and entries 9-10 cover Exercise C (leakage). Required by `AI_DEVELOPMENT_PROTOCOL.md`.

---

### 1

> Look in speechbrain for the file that can help me answer the question "Where are features normalized, and over which axes/data?" Do not give be the answer, but tell me which file to look in.

- Pointed to `speechbrain/processing/features.py`, class `InputNormalization` (~line 1265), without giving the answer. Suggested focusing on how its forward pass computes statistics and what the `norm_type` options mean.
- Supporting files: `recipes/Google-speech-commands/hparams/xvect.yaml:173-175` sets up `mean_var_norm` (`norm_type: sentence`, `std_norm: False`), and `recipes/Google-speech-commands/train.py:49-56` shows it is called on different inputs depending on whether LEAF (`xvect_leaf.yaml`) is used.

---

### 2

> Point me to the file that can help me answer this: "What changes when the encoder is frozen versus fine-tuned?"

- The Google Speech Commands recipe doesn't help here: its x-vector model is trained from scratch, and nothing in it freezes anything.
- Pointed to `speechbrain/integrations/huggingface/wav2vec2.py` (the `freeze` / `freeze_feature_extractor` docstring at lines 51-55, construction logic at 99-100, the frozen forward pass at 153-154) and its base class `huggingface.py` (lines 148-153 and `freeze_model` at line 375, including its effect on train/eval mode). `hubert.py` and `wavlm.py` follow the same pattern.

---

### 3

> I understand that when the models are frozen, no gradients are calculated and the models are not trained with the rest of the pipeline. I dont understand what happens when the models are fine-tuned. Do the models maintaing their pre-trained parameters instead of starting from random parameters?

- Yes: fine-tuning starts from the pre-trained checkpoint. The only difference from frozen is whether gradients from the task loss update the encoder afterward.
- Added that the classifier head is new and starts random in both setups. `freeze_feature_extractor=True` with `freeze=False` is an in-between option (the CNN front end stays fixed, the transformer layers are tuned). Encoders are usually fine-tuned with a much smaller learning rate to avoid catastrophic forgetting.
- Trade-off: fine-tuning usually gets higher accuracy with enough data but costs more and overfits small splits more easily; frozen embeddings make the cleaner MFCC comparison that Exercise B asks for.

---

### 4 — student correction

> This seems contradictory., Do the weights initialize from their pretrained values, or randomly?
> Fine-tuned: the pre-trained weights are the starting point. Gradients from your keyword-spotting loss flow back through the encoder, and the optimizer adjusts its weights along with the classifier head. The encoder slowly shifts from "general speech representation" toward "whatever helps this task."
> Only the head starts from random weights. The classifier layers on top of the encoder are new in both cases, so they begin random either way.

- The previous answer was unclear: the two quoted sentences referred to different parts of the model without saying so.
- Clarified with a component table: the **encoder** always starts from pre-trained weights (freezing only controls whether they are updated). The **classifier head** always starts random, because no pre-trained layer exists for the 12 keyword classes, and it is trained in both setups.

---

### 5

> Create a skeleton of a python file in week05/code to perform this exercise: Train a deliberately small keyword classifier on a small fixed subset. Produce a confusion matrix and report macro accuracy, not only overall accuracy. Do not completely write the python file but implement the structure.

- Created `code/kws_mfcc_baseline.py` with argparse, constants (absolute paths), `main()`, and stub functions ending in `raise NotImplementedError`, grouped as: subset → features → classifier → metrics.
- Design choices: the same 12 labels as the SpeechBrain recipe (10 commands + `unknown` + `silence`), per-clip MFCC mean/std summary so Exercise B only needs to swap the feature step, macro accuracy defined as the mean per-class recall, normalization statistics from train only.
- Left questions in docstrings (for example, what pooling over time discards, and whether a noise file can appear in two splits).
- Noted the dataset was not found on disk and that `torchaudio` was not installed.

---

### 6

> Write the data loading and splitting part of this project.

- Found that `data/speech_commands/` only held a Kubeflow pipeline script and metadata YAML, not audio; gave the download command for Speech Commands v0.02.
- Implemented `load_split_lists` (the official `validation_list.txt` / `testing_list.txt`, speaker-independent), `label_for_word`, `read_wav` (scipy, 16 kHz check, int → float in [-1, 1]), `sample_items`, `build_subset` (seeded, fixed count per label, CSV manifest saved to `subset/`), and `load_clip` (pad/crop to 1 s).
- Silence: each background-noise file is cut in time into disjoint regions (first 80% train, next 10% dev, last 10% test), so every split sees every noise type without sharing audio. Silence items are stored as (file, start sample) and read lazily, so the manifest records the exact window.
- Tested on a synthetic dataset: exact per-label counts, deterministic across runs, no clip in two splits, silence regions disjoint, 16000-sample float32 clips.

---

### 7

> I ran a 2-epoch smoke test on kws_mfcc_baseline.py and got this output:
>
> ```
> ./kws_mfcc_baseline.py --epochs 2
> /home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week05_features_embeddings_kws/code/./kws_mfcc_baseline.py:87: WavFileWarning: Chunk (non-data) not understood, skipping it.
>   sample_rate, samples = wavfile.read(path)
> /home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week05_features_embeddings_kws/code/./kws_mfcc_baseline.py:87: WavFileWarning: Chunk (non-data) not understood, skipping it.
>   sample_rate, samples = wavfile.read(path)
> Classifier parameters: 675
> Overall accuracy: 0.075
> Macro accuracy: 0.075
> Per-class recall:
>        yes: 0.000
>         no: 0.033
>         up: 0.100
>       down: 0.300
>       left: 0.133
>      right: 0.233
>         on: 0.000
>        off: 0.100
>       stop: 0.000
>         go: 0.000
>    unknown: 0.000
>    silence: 0.000
> ```
>
> Help me debug my script'

- Diagnosis: nothing was broken. The student's `train()` makes one full-batch gradient step per epoch, so `--epochs 2` meant two Adam updates, leaving the model at essentially random weights. 0.075 is about chance (1/12 ≈ 0.083).
- Verified on the real seed-1234 subset (1200 × 26 features, no NaNs) by training for different lengths: macro accuracy 0.075 at 2 steps, 0.203 at 30, 0.419 at 300, 0.431 at 1000.
- Suggested a mini-batch loop (batch 32, `torch.randperm`), or else ~1000 full-batch epochs. Did not edit the file. (The student kept full-batch training and ran 5000 epochs; see EXPERIMENTS.md.)
- The `WavFileWarning` is harmless: extra metadata chunks that scipy skips. Overall = macro accuracy because the test set is exactly balanced (30 clips per class).

---

### 8

> Make this change to kws_mfcc_baseline Replace MFCC summary features with embeddings from a provided pretrained speech encoder. Keep the split and classifier capacity as similar as practical. Run for 2 epochs to confirm it is working.

- No encoder was provided by the course or installed, so chose `facebook/wav2vec2-base` (the model SpeechBrain's `Wav2Vec2` wrapper loads) and installed `transformers` into `.venv`.
- Added `--features {mfcc,wav2vec2}`, `--encoder_name`, `--encoder_layer` (default -1 = last) and `extract_encoder_features`: frozen encoder (eval mode, no gradients), Hugging Face feature extractor for per-clip waveform normalization, one hidden layer pooled with mean + std over time like `summarize_mfcc` → 1536 dims.
- Capacity: replaced the "hidden = 2/3 of input" rule with a fixed `--hidden_dim 17`. MFCC stays at exactly 675 parameters; wav2vec2 has 26,345, all of the difference in the input layer. Offered PCA to 26 dims on train as a way to match exactly, but didn't add it.
- 2-epoch run worked: feature dim 1536, macro accuracy 0.175 (silence 1.0, others near 0), about 2 minutes, almost all of it encoding on CPU. Confirmed the MFCC path still gives 675 parameters, writing its figure to a scratch directory so existing figures were not overwritten.
- Suggestions: try a middle layer (for example `--encoder_layer 6`) since the last wav2vec2 layer is tuned to its pretraining task; cache embeddings to `.npz` to avoid re-encoding on every run.

---

### 9

> review the data pipeline for leakage.

- Reviewed the code and verified against the real data (all 105,829 clips, 2,618 speakers). No leakage found:
  - no file in both the dev and test lists, and no list entry missing on disk
  - 0 speakers in more than one split, in the full dataset and in the subset (731 / 150 / 147 speakers in train / dev / test)
  - every subset clip is in its official split
  - 0 byte-identical recordings across splits
  - 0 silence windows overlapping between splits
  - test features used only in the final `predict`, and normalization statistics from train only
- Weaknesses that are not leakage:
  1. Test silence comes from ~6 s of each noise file: 27 pairs of test windows overlap, and every noise type is also in train, so silence recall measures familiar noise.
  2. 18 of 19 test `unknown` words also appear in train, so `unknown` measures rejection of seen non-commands only.
  3. 3,527 clips (3.3%) are byte-identical copies from the same speaker and word. They never cross splits or labels, but 2 of 330 test clips duplicate other test clips.
  4. Choosing epochs, hidden width or encoder layer by comparing test results would be process leakage; choose them on dev, or state that they were fixed in advance.
  5. wav2vec2-base was pretrained on LibriSpeech, not Speech Commands (from model documentation, not verified).

---

### 10

> Construct a leaky split. split clips at random instead of using the lists. Don't try to train, I will do that to quantify the affect.

- Added `--split_mode {speaker,random}`. `random` puts each word clip into train/dev/test independently at 80/10/10 using a separate generator (`seed + 1`), so the per-class sampling draws are unchanged. Silence is built the same way in both modes.
- Outputs are kept separate: `subset/subset_random_seed1234.csv` and confusion matrices with a `_randomsplit` suffix. Verified the default mode reproduces the existing `subset_seed1234.csv` byte for byte.
- Measured the leak without training: of 330 test word clips, 172 (52%) share a speaker with train, 25 (8%) have the same speaker saying the same word in train, and 0 have an identical copy in train. Dev is also contaminated (159 speakers shared with train).
- Warned the accuracy effect may be small, since most of the leak is the same voice saying a different word, and with 30 test clips per class it may be hard to tell apart from noise. Offered a stronger variant (splitting within each speaker's repeated recordings of a word).

---

### 11

> Dump this converstaion including verbatim prompts and short summaries of the key points in you response to a file in week05 called AI_LOG.md.

- Wrote this file.

# Week 6 — Alignment, sequence models, and CTC
## Student: Charlie Nicholson

Trace the experiment entry point, tokenizer, acoustic encoder, CTC loss, length handling, decoding, and WER computation. 

## Repository questions

1. In what units are input and output lengths represented at each stage?
- Augmentation/preprocessing: Samples -> samples
- Compute features: samples -> frames
- CNN Frontend: frames -> 4x fewer frames
- CTC Encoder: frames -> frames
- CTC Decoder: frames -> characters


2. Where does time downsampling occur, and when would a target become too long for CTC?
- Samples to frames downsampling occurs at Fbank.
- A target becomes too long for CTC when its length (characters) exceeds the downsampled length (frames) of the input. In reality, the target's blank symbol must also have a frame if the target contains consecutive letters: "hello" requires 6 frames minimum. 

3. Which index is the blank symbol?
- blank_index: 0 (in recipes/LibriSpeech/ASR/CTC/hparams/conformer_large.yaml)

4. Does evaluation use greedy or beam decoding, and is a language model involved?
- Evaluation uses beam decoding called "test_searcher" in code.
- A language model is not involved.



## Excercises

### A. CTC path enumerator

Write a tiny program that enumerates all paths for a three-frame, two-symbol example and confirms which paths collapse to the same transcript. Compare its summed probability with a library CTC loss.

- My output is pasted below. All paths were tested and the summed probability (enumerated) agrees with the libarary CTC loss (exp(-loss)) for each of the transcripts.

```
Path groups (paths are shown as framewise symbols):
  <empty>: ___
           enumerated=0.0900000000, CTC loss=2.4079456087, exp(-loss)=0.0900000000
  a      : __a, _a_, _aa, a__, aa_, aaa
           enumerated=0.2760000000, CTC loss=1.2873544133, exp(-loss)=0.2760000000
  aa     : a_a
           enumerated=0.0240000000, CTC loss=3.7297014486, exp(-loss)=0.0240000000
  ab     : _ab, a_b, aab, ab_, abb
           enumerated=0.2000000000, CTC loss=1.6094379124, exp(-loss)=0.2000000000
  aba    : aba
           enumerated=0.0150000000, CTC loss=4.1997050779, exp(-loss)=0.0150000000
  b      : __b, _b_, _bb, b__, bb_, bbb
           enumerated=0.2460000000, CTC loss=1.4024237430, exp(-loss)=0.2460000000
  ba     : _ba, b_a, ba_, baa, bba
           enumerated=0.0965000000, CTC loss=2.3382122706, exp(-loss)=0.0965000000
  bab    : bab
           enumerated=0.0245000000, CTC loss=3.7090821614, exp(-loss)=0.0245000000
  bb     : b_b
           enumerated=0.0280000000, CTC loss=3.5755507688, exp(-loss)=0.0280000000
Verified 27 paths.
```

### B. Trace one batch

I instrumented a real CTC recipe and logged one batch. The key values are:

- waveform_shape: [4, 549808]
  - This is the raw waveform tensor before feature extraction.
  - 4 = batch size (4 utterances in this logged batch).
  - 549808 = the padded waveform length in samples, i.e. the longest sample sequence in the batch.
  - The actual per-example sample lengths are [549808, 495007, 494321, 516960], so each utterance was padded to the shared batch maximum.

- waveform_lengths_samples: [549808, 495007, 494321, 516960]
  - These are the true sample counts of each utterance before padding.
  - They are the raw signal lengths that the feature extractor converts into frames.

- encoder_output_shape: [8, 860, 256]
  - This is the encoder output after the acoustic stack.
  - 8 = the augmented batch size (x2 augmentation)
  - 860 = the number of output time steps / frames after the encoder's downsampling.
  - 256 = the hidden feature dimension at each frame.

- ctc_output_shape: [8, 860, 31]
  - This is the CTC logit tensor.
  - 8 = batch size in the logged logits.
  - 860 = frame count, matching the encoder time axis.
  - 31 = the CTC vocabulary size, including blank.
  - With blank_id = 0, the non-blank tokens are 1..30.

- ctc_frame_lengths: [860, 774, 773, 809, 819, 737, 736, 770]
  - These are the valid frame counts per example after masking/padding.
  - The padded frame positions beyond each utterance's valid length are ignored by CTC.
  - This is the time-axis length information the CTC loss uses for each example.

- target_shape: [4, 516]
  - 4 = batch size of the text targets.
  - 516 = the maximum transcript length in tokens in this batch.
  - This is the tokenized transcript length, not the acoustic length.

- target_lengths_tokens: [506, 516, 469, 495]
  - These are the valid transcript lengths for each utterance before padding.
  - They tell us how many target tokens are real for each example.
  - These values are much shorter than the frame lengths, which is the expected CTC regime: transcripts are shorter than the downsampled acoustic sequence.

- blank_id: 0
  - The blank symbol is token index 0.
  - In CTC, blank is essential because repeated tokens and blank positions are merged during path collapsing.

- loss: 2185.97900390625
  - This is the batch CTC loss.
  - It is not token-wise cross-entropy; it is the negative log likelihood summed over all valid alignment paths that collapse to the target transcript.
  - A large value is not surprising in a raw batch trace; the point is that it is computed from the valid target lengths and frame lengths.

- greedy_token_ids: list of 8 token sequences
  - This is the raw argmax trajectory from each logit sequence.
  - These are token IDs, not characters.
  - The repeated values such as 7, 12, 19, 21, 27, and 28 are typical raw CTC output before blank/repetition collapsing and decoding cleanup.

- decoded_hypotheses: list of 8 strings
  - These are the tokenizer-decoded strings after converting the token IDs back into text.
  - The strings are not intelligible English, which is consistent with this being a raw recipe trace rather than a final tuned ASR output.
  - The processing chain is: waveform -> feature frames -> encoder -> CTC logits -> greedy token IDs -> collapse repeated/blank tokens -> tokenizer decode -> hypothesis string.

So the logged tensor dimensions line up with the CTC pipeline:

- samples are the raw waveform domain
- features convert samples to frames
- the encoder reduces the frame rate and produces hidden states
- the CTC head outputs framewise logits over a token vocabulary including blank
- target lengths specify valid transcript length per utterance
- the loss aligns acoustic frames to transcript tokens under blank/repetition rules
- greedy decoding produces a candidate token sequence, which is then converted back into text by the tokenizer.




### C. Decoding ablation

Compare greedy decoding with one alternative decoding configuration on the same logits. Find examples where language plausibility improves but acoustic faithfulness worsens.

I compared greedy decoding against KenLM for 100 utterances. KenLM achieved slightly better WER and CER than greedy decoding (2.29% vs 2.00% and 0.64% vs 0.54% respectively). Improved language plausibility corresponds to a higher LM score, whereas higher acoustic faithfulness corresponds to a lower WER/CER. 

Here are two examples where language plausibility improves, but acoustic faithfulness worsens:

*3752-4944-0020  word errors 1 -> 3, LM log10 -108.0 -> -106.5, CTC loglik -20.1 -> -21.1* \
  **REF**    THE REVEREND MEEKIN EYED HIS CLERICAL BROTHER WITH HORROR THE REVEREND MEEKIN WAS NOT ACCUSTOMED TO CLERGYMEN WHO WORE BLACK NECKTIES SMOKED CLAY PIPES CHEWED TOBACCO AND DRANK NEAT BRANDY OUT OF TUMBLERS \
  **greedy** THE REVEREND MEEKIN EYED HIS CLERICAL BROTHER WITH HORROR THE REVEREND MEEKIN WAS NOT ACCUSTOMED TO **[CLERGYMEN -> CLERGYMAN]** WHO WORE BLACK NECKTIES SMOKED CLAY PIPES CHEWED TOBACCO AND DRANK NEAT BRANDY OUT OF TUMBLERS \
  **kenlm**  THE REVEREND **[MEEKIN -> MEKIN]** EYED HIS CLERICAL BROTHER WITH HORROR THE REVEREND **[MEEKIN -> MEKIN]** WAS NOT ACCUSTOMED TO **[CLERGYMEN -> CLERGYMAN]** WHO WORE BLACK NECKTIES SMOKED CLAY PIPES CHEWED TOBACCO AND DRANK NEAT BRANDY OUT OF TUMBLERS \


*8842-302196-0006  word errors 1 -> 2, LM log10 -43.8 -> -42.5, CTC loglik -29.6 -> -30.4* \
  **REF**    AND IF YOU HAVE TIME IT WOULD BE A GREAT SERVICE TO TRANSLATE THE ANALYSES OF THE POEMS WHICH I OMITTED \
  **greedy** AND IF YOU HAVE TIME IT WOULD BE A GREAT SERVICE TO TRANSLATE THE ANALYSES OF THE **[POEMS -> POEM]** WHICH I OMITTED \
  **kenlm**  AND IF YOU HAVE TIME IT WOULD BE A GREAT SERVICE TO TRANSLATE THE **[ANALYSES -> ANALYSIS]** OF THE **[POEMS -> POEM]** WHICH I OMITTED \

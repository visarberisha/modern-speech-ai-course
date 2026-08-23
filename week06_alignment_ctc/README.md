# Week 6 — Alignment, sequence models, and CTC

## Central question

How can a model learn a transcript when the training data does not say which acoustic frame belongs to which output symbol?

## Learning goals

- Explain the alignment problem, blank symbols, valid CTC paths, collapse rules, and conditional independence assumption.
- Relate dynamic programming and CTC to the historical role of HMM alignment.
- Trace tensor shapes and lengths through a real CTC training recipe.
- Distinguish greedy decoding, beam search, acoustic score, and language-model score.

## Read before class

1. Hannun, [Sequence Modeling with CTC](https://distill.pub/2017/ctc/).
2. Graves et al., [Connectionist Temporal Classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf): sections 2–4.
3. Edinburgh ASR, [CTC lecture and reading list](https://opencourse.inf.ed.ac.uk/asr/lectures).

## Clone

Continue with [speechbrain/speechbrain](https://github.com/speechbrain/speechbrain).

Use repository search to locate a current LibriSpeech or Common Voice CTC recipe. Trace the experiment entry point, tokenizer, acoustic encoder, CTC loss, length handling, decoding, and WER computation. Do not rely on a path from an older tutorial without checking the pinned revision.

## Repository questions

1. In what units are input and output lengths represented at each stage?
2. Where does time downsampling occur, and when would a target become too long for CTC?
3. Which index is the blank symbol?
4. Does evaluation use greedy or beam decoding, and is a language model involved?

## Exercises

### A. CTC path enumerator

Write a tiny program that enumerates all paths for a three-frame, two-symbol example and confirms which paths collapse to the same transcript. Compare its summed probability with a library CTC loss.

### B. Trace one batch

Instrument a real recipe to record waveform lengths, encoder output shape, target lengths, loss, and decoded hypothesis for one batch. Explain every dimension.

### C. Decoding ablation

Compare greedy decoding with one alternative decoding configuration on the same logits. Find examples where language plausibility improves but acoustic faithfulness worsens.

## Deliverable

The enumerator with tests, one verified batch trace, a decoding comparison, and a diagram distinguishing alignment during training from decoding during inference.


# Week 9 — Self-supervised speech representations

## Central question

What does a pretrained speech encoder learn from unlabeled or weakly labeled audio, and how can we test what different layers represent?

## Learning goals

- Explain contrastive prediction, masking, quantization/pseudo-labeling, and transfer.
- Distinguish pretraining objective, contextual representation, downstream head, and fine-tuning.
- Extract hidden states and probe them without claiming that decodability proves causal use.
- Compare learned representations with acoustic features from weeks 2–5.

## Read before class

1. Baevski et al., [wav2vec 2.0](https://proceedings.neurips.cc/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html).
2. Hsu et al., [HuBERT](https://arxiv.org/abs/2106.07447): abstract, method overview, and analysis.
3. Stanford CS224S, [foundation-model week](https://web.stanford.edu/class/cs224s/semesters/2025-spring/syllabus).

## Clone

Primary repository: [huggingface/transformers](https://github.com/huggingface/transformers). A sparse checkout or instructor-provided source snapshot is recommended because the repository is large.

Locate the Wav2Vec2 processor, feature encoder, positional/contextual encoder, masking logic, model outputs, task heads, tests, and documentation examples. Record the library and model revisions separately.

## Repository questions

1. Which normalization happens in the processor and which inside the model?
2. How much does the convolutional feature encoder downsample time?
3. How are hidden states exposed, and does indexing include the frontend projection?
4. Which parameters are frozen in common fine-tuning examples?

## Exercises

### A. Layer-by-layer similarity

Create controlled pairs that vary phonetic content, speaker, or noise. Extract several layers and measure pairwise similarity. State a directional prediction before computing it.

### B. Small probe

Train a linear probe for one modest label set, such as speaker, vowel category, or acoustic condition. Use speaker-disjoint or recording-disjoint splits as appropriate.

### C. Representation comparison

Compare the best learned layer with MFCCs on the same probe and data split. Analyze at least three errors instead of reporting only mean accuracy.

## Deliverable

A layer-by-layer plot, probe table, error analysis, and a paragraph separating “information is decodable” from “the ASR system uses this information.”


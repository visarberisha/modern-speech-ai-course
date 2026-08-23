# Week 10 — Speaker embeddings and diarization

## Central question

How does a system turn continuous, overlapping speech into “who spoke when,” and where can errors enter that pipeline?

## Learning goals

- Distinguish verification, identification, embedding, segmentation, clustering, and diarization.
- Explain cosine distance, thresholds, clustering, overlap, and permutation-invariant speaker labels.
- Compute or interpret diarization error components.
- Separate speaker segmentation errors from ASR and name-attribution errors.

## Read before class

1. Bredin et al., [pyannote.audio: Neural Building Blocks for Speaker Diarization](https://arxiv.org/abs/1911.01255).
2. [pyannote.audio repository and Community-1 usage](https://github.com/pyannote/pyannote-audio).
3. SpeechBrain, [speaker verification example](https://speechbrain.readthedocs.io/en/stable/tutorials/basics/what-can-i-do-with-speechbrain.html#speaker-verification).

## Clone

Primary repository: [pyannote/pyannote-audio](https://github.com/pyannote/pyannote-audio). Continue to use Moonshine or Whisper only to create a speaker-attributed transcript after diarization.

Inspect the public pipeline, model/config resolution, preprocessing, segmentation, embeddings, clustering, output structures, and metric package. Note that some model access may require accepting conditions and a Hugging Face token; the instructor should cache an authorized alternative or provide outputs if necessary.

## Repository questions

1. Which pipeline stages are learned and which are algorithmic?
2. Where is the number of speakers estimated or constrained?
3. How are overlapped regions represented?
4. Which diarization decisions are lost when results are reconciled with ASR timestamps?

## Exercises

### A. Controlled conversation

Create or use supplied two-speaker audio with turn changes, short backchannels, silence, and overlap. Produce reference intervals without naming speakers.

### B. Pipeline intervention

Run the pretrained pipeline, then change exactly one meaningful assumption: known speaker count, clustering threshold, minimum duration, or overlap handling. Compare missed speech, false alarm, and confusion.

### C. “Who said what?” audit

Combine diarization with a fixed ASR output. Find three examples where the transcript text is correct but speaker attribution is wrong, or vice versa. Explain which upstream component should own the error.

## Deliverable

A reference annotation, diarization timeline, metric breakdown, attributed transcript, and three cross-component failure analyses.


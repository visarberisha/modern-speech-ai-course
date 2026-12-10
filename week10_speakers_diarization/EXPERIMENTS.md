# Week 10 — Speaker embeddings and diarization
## Student: Charlie Nicholson

## Repository questions

1. Which pipeline stages are learned and which are algorithmic?
- SincConv feature extraction is generally learned (except for the variant where hand engineered MFCC features were picked), VAD is learned, bi-directional LSTM layers are learned, and speaker embedding is learned. 
- Temporal pooling, threshold tuning for probability->label conversion (VAD, speaker change detection, etc.), speaker clustering and count estimation, and averaging prediction scores of overlapping sequences are all algorithmic.

2. Where is the number of speakers estimated or constrained?
- The number of speakers is hypothesized by the diarization pipeline. This occurs in `diarization.py` in `speaker_count()`. You can constrain the min, max, or set num speakers in `set_num_speakers()` of the same file. 


3. How are overlapped regions represented?
- The segmentation model determines a per-frame speaker count and each frame is classified as a subset of the total present speakers. Clustering allows the overlapping speakers in each frame to be attached to global speakers across the clip using top-k estimate where k is the number of speakers present in that frame.

4. Which diarization decisions are lost when results are reconciled with ASR timestamps?
- ASR forces one speaker per segment of text, whereas diarization includes information of multiple speakers or overlapping speech. 
- Diarization output has finer temporal resolution since it makes decisions using ms-length frames. ASR outputs full words which does not preserve quick speech or precise speaker boundaries.

## Exercises

### A. Controlled conversation

Create or use supplied two-speaker audio with turn changes, short backchannels, silence, and overlap. Produce reference intervals without naming speakers.

- I created the recoding using LibriSpeech and audacity to split up the audio. I added my own recorded voice for the short backchannels. I manually created a text file containing the reference intervals. 
<img src="diarization_splits.png" alt="Condition Probe" width="800">


### B. Pipeline intervention

Run the pretrained pipeline, then change exactly one meaningful assumption: known speaker count, clustering threshold, minimum duration, or overlap handling. Compare missed speech, false alarm, and confusion.

- On the first run only 3 speakers were identified (whereas the recording contains 4 speakers). Many of the speaker start/end times are spot on, but the prediction is hard to compare with ground truth, becuase it did not correctly separate the speakers. My voice was identified as other speakers, but the start/end time is correct.

- I forced num_speakers to 4 and reran. The transcript now lists 4 speakers, but still my short utterances were in some cases mislabeled as other speakers. Here is the annotated transcript:
```
Speaker(s), Start Time, End Time
A, 0.3, 4.7
A, 12.5, 12.8 No -> D
A, 25.3, 26.4 No -> D
A, 34.5, 39.3
A, 39.4, 41.9
A, 46.6, 54.0
A, 54.3, 57.6

B, 5.1, 6.7
B, 6.9, 8.8
B, 9.0, 12.9
B, 13.2, 15.7
B, 16.0, 20.3
Correct!	

C, 12.8, 12.9 No -> D
C, 25.1, 37.2
C, 52.1, 52.1 No -> A

D, 40.4, 45.1 No -> C
D, 49.2, 52.1
```

### C. “Who said what?” audit

Combine diarization with a fixed ASR output. Find three examples where the transcript text is correct but speaker attribution is wrong, or vice versa. Explain which upstream component should own the error.

- On speech that is not overlapping, generating a transcript with word-level timestamps and segmenting it into individual speakers based on per-speaker timestamps from diarization works well. However, this method completely fails when speech is overlapping. In this case, the ASR outputs a transcript that combines the two overlapping utterances with high WER. The mixed speech cannot be separated effectively using the diarization because there is no information about which speaker spoke which word preserved in the transcript of diarization. Therefore, the chunk of transcript is assigned to the most likely speaker, and the other speaker does not receive any of the transcript. 

- This is seen in a ground truth vs real comparison of overlapping speech. In the transcription of speaker A, speaker A and C's speech is combined/mixed. 

**Ground Truth:**\
*Speaker A, Start 34.6, End 42.3,* REJOICING THE HEART OF OLD TURNER THE GARDENER WHO SINCE POLLY'S FIRST RAPTUROUS ENTRANCE HAD TAKEN HER INTO HIS GOOD GRACES FOR ALL TIME\
*Speaker C, Start 25.5, End 37.2,* BUT ALREADY AT A POINT IN ECONOMIC EVOLUTION FAR ANTEDATING THE EMERGENCE OF THE LADY SPECIALISED CONSUMPTION OF GOODS AS AN EVIDENCE OF PECUNIARY STRENGTH HAD BEGUN TO WORK OUT IN A MORE OR LESS ELABORATE SYSTEM

**Transcription:**\
*Speaker A, Start 34.5, End 41.6,* BEGUN BEGIN TO SEEK OUT THE MORE OR LESS ELABORATE SYSTEM WHO SENT POLLY'S FIRST RAPTUROUS ENTRANCE HAD TAKEN HER INTO THE UTILITARIAN SYSTEM\
*Speaker C, Start 26.0, End 34.5,* ALREADY AT A POINT IN ECONOMIC EVOLUTION FAREND DATING THE EMERGENCE OF THE LADY SPECIALISED CONSUMPTION OF GOODS AS AN EVIDENCE OF PECUNIARY STRENGTH HAD A

- For many of the errors, the speaker diarization should own the error. The ASR simply tries to create a single transcript for overlapping speech which is not feasible without knowledge that there are multiple overlapping speakers. If the speaker diarization record was fed in to the ASR along with the audio, the ASR would have enough information to try to separate the speech and create multiple concurrent transcripts for each speaker.

## Deliverable

A reference annotation, diarization timeline, metric breakdown, attributed transcript, and three cross-component failure analyses.


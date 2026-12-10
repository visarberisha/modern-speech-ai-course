# Week 14 — Responsible evaluation and deployment
### Student: Charlie Nicholson

## Read before class

1. Koenecke et al., [Racial Disparities in Automated Speech Recognition](https://doi.org/10.1073/pnas.1915768117).
2. Moonshine, [`docs/models/quantization.md`](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/quantization.md) and [`docs/license.md`](https://github.com/moonshine-ai/moonshine/blob/main/docs/license.md).
3. Moonshine repository license and model tables; verify current terms rather than copying an older summary.

## Clone

Primary repositories: [stanford-policylab/asr-disparities](https://github.com/stanford-policylab/asr-disparities) and pinned Moonshine.

Moonshine targets include `LICENSE`, `docs/license.md`, model documentation, quantization documentation and scripts, model catalog metadata, and local-inference examples. The disparities repository is used to inspect how a published audit operationalized groups, normalization, errors, and uncertainty.

## Repository questions

1. Which licenses govern code, English weights, non-English weights, TTS assets, and third-party components?
- The code is under MIT license.
- Every model (except non-english non-streaming models) is MIT license. Non-english non-streaming models are Moonshine's Community License (non-commercial).
- TTS assets are licensed under the terms listed in their readmes and their source repositories.
- Third-party components are licensed according to the terms of the open source projects it originates from, with details in a LICENSE file in each subfolder.

2. What evidence supports “runs locally” and what privacy risks remain?
- The model resides locally, so inference is performed locally.
- The model will still run on an offline device.
- In a device such as a home assistant, it always needs to "listen" for a keyword. Care must be taken not to store private conversations. Care must also be taken when processing prompts not to save any private information.

3. How does per-channel quantization change the accuracy/storage tradeoff, and where is it configured?
- Increasing quantization decreases storage requirements but decreases accuracy. 
- Per-channel quantization took Tiny Streaming from 7.57% to 4.83% WER, Small from 3.03% to 2.61%, and Medium from 2.37% to 2.17%, while adding 0.5% to the download. This choice greatly increased accuracy with minimal impact to storage.
- This is configured in `scripts/quantize-streaming-model.sh.`

4. Which population claims are justified by the available evaluation data?
- The top 5 most popular ASR models (english) have lower accuracy for Black speakers compared to white speakers. 0.35 WER (Black) compared with 0.19 WER (white).


## Exercises

### A. Reproduce one audit statistic

Trace one table or metric from the disparities paper into its code and data preparation. Recompute a small portion or explain precisely why it cannot be reproduced in the course environment.

- I ran 1000 words from a white female Librispeech speaker #1580 (multiple clips) and 1000 words from a Black female speaker (CORAAL database -- ROC_audio_part01_2020.05) through Whisper base.en. LibriSpeech speaker got 2.58% WER while the CORAAL speaker got 8.48% WER. 
- While this minimal test backs up the paper's results, there are confounding factors that prevent directly comparing LibriSpeech recordings and CORAAL recordings. LibriSpeech is very clean speech from one speaker in a professional recording environment (minimal reverb and background noise). CORAAL is an interview setting in which two people are having a conversation. There is sometimes competing speech, more slang used, and more room noise/reverb.

### B. Model choice under constraints

Choose a concrete use case such as captions, assistive communication, clinical documentation, or an offline appliance. Compare at least three model/configuration choices across accuracy, subgroup evidence, memory, latency, license, privacy, and failure cost.

- I choose YouTube captions as my use-case. Captions can be generated while the audio is uploading, so it does not need to run in real time or on-device. However, since there is a high amount of uploads per day, it should run quickly with minimal hardware resources and power. 

- I compare Whisper base.en, Whisper tiny.en and Moonshine base (english). 

| Factor | Whisper base.en | Whisper tiny.en | Moonshine Base (English) |
|---|---|---|---|
| Accuracy | 2.58% WER, LibriSpeech test-clean speaker 1580, 1009 words (Exercise A) | 3.87% WER, LibriSpeech test-clean speaker 1580, 1009 words (Exercise A) | 2.38% WER, LibriSpeech test-clean speaker 1580, 1009 words (Exercise A); 10.07% WER, Open ASR Leaderboard average over 8 datasets (Moonshine `available-models.md`) |
| Subgroup evidence | 2.58% WER LibriSpeech 1580 vs 8.48% WER CORAAL ROC_se0_ag1_f_01 interview (both female; ~1000 words each, one speaker per group; Exercise A) | 3.87% WER LibriSpeech 1580 vs 29.24% WER CORAAL ROC_se0_ag1_f_01 interview (same clips as base.en; Exercise A) | 2.38% WER LibriSpeech 1580 vs 14.81% WER CORAAL ROC_se0_ag1_f_01 interview (same clips as base.en; Exercise A) |
| Memory | 74 M params; ~1 GB VRAM (Whisper README); 145 MB checkpoint on disk | 39 M params; ~1 GB VRAM (Whisper README) | 58 M params (Moonshine `available-models.md`) |
| Latency | ~7x relative speed vs. Whisper large (Whisper README) | ~10x relative speed vs. Whisper large (Whisper README) | |
| License | MIT (code and weights) | MIT (code and weights) | MIT (English weights and code) |
| Privacy | Runs locally after one-time weight download | Runs locally after one-time weight download | Runs locally after one-time weight download; works offline |
| Failure cost | Hallucinated repeated sentences on 2 of 66 clips under 30 s when using `model.transcribe()` (171 inserted words); fixed with single-pass decode (Exercise A) | 176 insertions on the 330 s CORAAL window (vs 8 for base.en), likely a long-form repetition loop; transcript not yet inspected (Exercise A) | |





### C. Red-team the capstone

Create five realistic failure/misuse scenarios. For each, specify detection, mitigation, residual risk, and the evidence still missing. At least one must concern consent or voice identity and one must concern unequal performance.

- Scenario 1: Voice is stored temporarily. A hacker may be able to access the voice and clone it or hear private information. Mitigation is to not store voice, or encrypt voice when it must be stored. Residual risk is that the hacker can access voice before it is encrypted. 

- Scenario 2: Transcription for Black speakers has high WER. It can be detected by comparing black voices to other voices and comparing STT WER. It can be mitigated by including larger amount of Black speech in training data. Residual risk is that large amounts of Black speech are not available. 

- Scenario 3: A YouTuber uploads their video without understanding that their speech will be run through an ASR and converted into text (no consent). The risk is that they are not okay with this transcription. The mitigation is to ask for consent when a video is being uploaded, or add it to the terms of use. A residual risk is that they don't read the terms of use or consent pop-up and are still unhappy with the transcription.

- Scenario 4: STT for a YouTube caption fails by inserting or substituting in a crude word that should not be there. This can be detected by scanning the transcription for a list of crude words. It can be mitigated by blocking crude words from appearing in the transcription and replacing them with *****. The residual risk is that words important to the context of the video will not be maintained, reducing intelligibility for those who rely on captions.

- Scenario 5: Smaller and faster models have a larger racial disparity (Black speech vs white speech). This can be detected by benchmarking them on Black vs white speech. The risk is that edge devices and real-time interfaces that rely on small models are faulty for Black users. A mitigation is to train these models on more Black speech. The residual risk is that large amounts of Black speech are not available. 

## Deliverable

A system card, license table, constrained model-selection matrix, subgroup or reproducibility analysis, and revised capstone plan.


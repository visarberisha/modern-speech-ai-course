# Week 11 — Enhancement, separation, and downstream consequences
# Student: Charlie Nicholson


## Clone

Primary repository: [speechbrain/speechbrain](https://github.com/speechbrain/speechbrain).

Locate a current pretrained enhancement/separation interface, its recipe, YAML configuration, data preparation, loss, and evaluation metrics. Identify sample-rate and channel assumptions before running a model.

## Repository questions
For these questions I will refer to "spectral mask": a speech enhancement model in SpeechBrain.

1. Is the model estimating a mask, a waveform, or both?
- Spectral Mask estimates a mask as the name implies. The mask is over the noisy log-magnitude for each window.

2. How does the recipe match estimated sources with references?
- Spectral Mask estimates one clean signal and compares it to one clean reference, so matching is trivial. It is a speech enhancement model rather than a separation model, so it does not need to handle multiple speakers. 

3. Which losses are optimized, and which metrics are only reported?
- Spectral Mask optimizes MSE on the spectrum by default (between the enhanced signal and reference clean signal). However, passing hparam "waveform_target" causes the model to train using MSE on the waveform. It evaluates and reports on objective intelligibility metric STOI, and objective perceptual quality metric PESQ, but does not use these for training.

4. What mismatch in train vs. test data would likely produce artifacts or suppression of valid speech?
- A mismatch of SNR, noise types, or speaker accents/gender would all cause poor performance. For example, if the model is only trained using SNR of 5 and white noise, but it is tested using SNR of 0 and environmental noise, it will perform poorly. 
- If the training set contains all male speakers, whereas the test set contains all women, the model will mask out everything that does not look like male speech. This may cause valid speech to be dropped. 
- If the training set does not conform to the model's sampling rate expectations, then audio will be effectively slowed down or sped up. A different sampling rate than the convention will not look like speech. 



## Exercises

### A. Controlled corruption

Mix clean speech with supplied noise at three measured SNRs. Preserve the clean reference, mixture, and exact mixing coefficients.

- I randomly selected 10 speech clips from LibriSpeech test-clean. I hand-selected 4 noise clips from MUSAN noise dataset. I defined three noise SNR levels: -5, 0 and 5. I ran each speech clips through every combination of noise clip and SNR (13 combinations including clean). An example comparing clean, noisy, and enhanced spectrograms is shown below. 
<img src="figures/spec_comparison.png" alt="Spectrogram Comparison" width="800">


### B. Enhancement evaluation triangle

Run one pretrained enhancer. Compare at least one signal metric, a small blinded listening judgment, and fixed ASR WER. Find a case in which the metrics disagree.

- I ran the noisy audio through a pre-trained enhancer: speechbrain/metricgan-plus-voicebank. I ran the clean, noised, and enhanced audio through Whisper base.en model and compared the transcript to the LibriSpeech ground truth transcript. I also computed STOI for every clean, noised and enhanced clip. 

- I compare STOI and WER for noisy versus enhanced audio. On average, enhancement decreases STOI and increases WER for -5 dB and 0 dB noise SNR. For 5 dB SNR, WER is still increased by enhancement, but STOI is finally improved. In short, enhancement worsens STOI and WER on average, except for STOI at 5 dB SNR.

- In a listening test, it is clear that the enhancer has trouble isolating the speech from the background noise. The filter applied to the noisy audio seems to effect the noise and speech equally in many cases. The background noise is not completely filtered out and the speech is distorted.
<img src="figures/delta_by_snr.png" alt="STOI and WER Comparison" width="800">

### C. Artifact autopsy

Select one enhanced segment with a conspicuous artifact. Use waveform/spectrogram evidence and repository knowledge to propose two competing explanations. Design one follow-up test.

#### Artifact inspection
- In the following spectrogram comparison, an artifact can be seen within the green box. The clean audio has numerous harmonics shown by parallel horizontal lines. The noisy spectrogram shows that these are effectively masked at higher frequencies. In the enhanced audio, the higher order harmonics are completely absent.
<img src="figures/spec_comparison_box.png" alt="Spectrogram Comparison Artifact" width="800">

#### Hypothesis
- Since the enhancer applies a mask to the spectrogram, speech features that are completely masked by noise are impossible to recover. 
- Alternatively, noise with high temporal variation may not be filtered out effectively because the model relies on information across successive windows (LSTM) to determine the noise versus the speech. Ideally, the noise would be constant while the speech is the only temporally varying signal. However, when noise is also varying it becomes difficult to create an effective mask.

#### Test
Noise characterized as phone "beep" tones in quick succession was added to speech. The 0 dB SNR mixture spectrogram is shown below. The enhancer fails to remove the noise from the speech. I believe this is because the noise varies quickly in time (on and off). The enhancer does best when it can converge on a mask given a long history of noise. In this case, the noise is periodic but to the model it looks sporatic. 
<img src="figures/spec_comp_beeps.png" alt="Spectrogram Comparison Beeps" width="800">




## Deliverable

Paired audio examples, an evaluation triangle table, artifact analysis, and a recommendation about when enhancement should be placed before ASR.


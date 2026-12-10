# Week 4 — Pitch, formants, VAD, and phrase segmentation
## Student: Charlie Nicholson


## Repository questions

1. Where does a frame-level score become “speech started” or “speech ended”?
- In `moonshine/core/voice-activity-detector.cpp`, this all happens in `process_audio_chunk()`. Each frame is assigned a probablility (from silero_vad) of speech and then thresholded to determine when speech is present vs absent. If current is voice and previous is not voice, then speech has started. If current is not voice and previous is voice, then speech has ended. 

2. What state or temporal context prevents rapid toggling?
- The per-frame probability is appended to a probability window containing probabilities from multiple adjacent frames. The window is then averaged to smooth out (LPF) the per-frame variations. 

3. Which parameter most directly trades endpoint latency against accidental truncation?
- The probability window size. Longer window means that the probabilities are more smoothed out, but it will take longer after speech stops (or starts) to properly detect the event. A shorter window could lead to short lapses in speech (breathing or background noise) triggering the speech ended event.

4. Does ASR receive exactly the same audio under both VAD systems?
- No, ASR only receives segments of audio containing voice (and some pre-speech padding). In other words, the raw segmented audio is filtered through VAD before being passed to ASR. 



## Exercises

### A. Classical baseline
Build a simple short-time energy/ZCR detector. Tune it on one file only, then freeze its settings.

I built a energy/ZCR VAD. First, my voice detection logic was too sensitive to ZCR which turns out is not a great metric to determine noise vs speech. The result was a very sporatic detector which classified white noise as speech, but would drop some real speech as non-speech. 

<img src="figures/classic_vad_1,2,0,0p2,0_shakespeare1.png" alt="OG Classical VAD" width="800">

I made some improvements both to my detection logic and threshold scheme. I picked three energy thresholds. One to sit just above the noise floor, one to sit fairly high such that only voiced speech would trigger it, and one to sit in the middle to catch unvoiced speech. Only for the unvoiced speech did I factor in the ZCR score. If it was high, it is speech, if it is low it is non-speech. When non of my conditionals are satisfied, I just adopt whatever the previous window's result is as a default. This produced very good results, but would sometimes detect short silences in speech as non-speech. To make it more continuous, I smoothed multiple frames (10) into a larger window. This smoothed out the detection.

<img src="figures/classic_vad_final_shakespeare1.png" alt="Classical VAD S1" width="800">
<img src="figures/classic_vad_final_shakespeare2.png" alt="Classical VAD S2" width="800">

### B. Three-way comparison

Compare the classical detector, Silero VAD, and Moonshine segmentation on supplied audio containing silence, breaths, fricatives, background noise, and pauses. Measure boundary error and inspect at least five disagreements.


My classical VAD identical to Silero on clean speech. Moonshine has similar performance, but adds padding just before speech onset and just after speech ends. Moonshine also rejects short silence and therefore maintains more continous speech detection. The classical VAD detects that speech has ended slightly sooner than Silero, however, they have identically timed onset detection. 
<img src="figures/vad_comp_shakespeare2.png" alt="VAD Comparison S2" width="800">

On a recording where the is lots of noise from breathing, scratching, hitting the desk, etc with a few words of clean utterance in the middle, my classical VAD performed very poorly and detected most of the noise as speech. Both Silero and Moonshine rejected the noise, but correctly detected the speech in the middle of the recording (9-12 second timestamp). 
<img src="figures/vad_comp_noise_w_voice.png" alt="VAD Comparison noise w/ voice" width="800">


### C. Downstream consequence

Feed segments from two VAD configurations to the same ASR model. Determine whether apparent ASR errors are recognition errors or segmentation errors.

When fed my noise plus short utterance audio, Moonshine VAD+ASR recovered the correct transcript while Silero got close, and the classical VAD gave ASR too much leading noise and chopped the actual audio in half leading to no transcript.

```
Loading Audio: ./../../../personal_artifacts/noise_with_voice.wav
Moonshine ASR (Classical VAD): 
Moonshine ASR (Silero VAD): Hello, this is Charlie Speak.
Moonshine ASR (Moonshine VAD): Hello, this is Charlie speaking.
```

Running on a longer speech segment (Shakespeare2) the different methods performed as follows. Classic VAD made the only mistake on the last two words since it detects speech ending more quickly than the other VAD methods.
```
Loading Audio: ./../../../personal_artifacts/Shakespeare2.wav
Moonshine ASR (Classical VAD): All the world's a stage, and all the men and women merely players. They have their exits and their entrances, and one man in his time plays many parts, his acts being seven-eighths.

Moonshine ASR (Silero VAD): All the world's a stage, and all the men and women merely players. They have their exits and their entrances, and one man in his time plays many parts, his acts being seven ages.

Moonshine ASR (Moonshine VAD): All the world's a stage, and all the men and women merely players. They have their exits and their entrances, and one man in his time plays many parts, his acts being seven ages.

Ground Truth: All the world's a stage,
And all the men and women merely players;
They have their exits and their entrances;
And one man in his time plays many parts,
His acts being seven ages.
```

Running on Shakespeare3, produced the following results. Both Classical and Silero VAD lead to errors at the end of a sentence "unheedy haste" and at the end of the passage "so oft beguil'd" because they detect speech has ended more quickly than Moonshine. However, moonshine VAD still produced minor errors: "pain and blind", "and he haste".
```
Loading Audio: ./../../../personal_artifacts/Shakespeare3.wav
Moonshine ASR (Classical VAD): Love looks not with the eyes, but with the mind, and therefore is winged cupid, painted blind. Nor hath love's mind of any judgment taste, wings and no eyes figure, andhe haste, and therefore is love said to be a child, because in choice he is so oft we came.

Moonshine ASR (Silero VAD): Love looks not with the eyes, but with the mind, and therefore is winged cupid, painted blind. Nor hath love's mind of any judgment taste, wings and no eyes figure, and hehaste, and therefore his love said to be a child, because in choice he is so oft be glad.

Moonshine ASR (Moonshine VAD): Love looks not with the eyes, but with the mind, and therefore is winged cupid, pain and blind, nor hath love's mind of any judgment, taste wings, and no eyes figure, and he haste, and therefore is love said to be a child, because in choice he is so oft beguiled.

Ground Truth: Love looks not with the eyes, but with the mind; And therefore is wing'd Cupid painted blind. Nor hath love's mind of any judgment taste; Wings and no eyes figure unheedy haste: And therefore is love said to be a child, Because in choice he is so oft beguil'd.
```
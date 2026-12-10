# Week 3 - Short-time analysis and speech representations
## Student: Charlie Nicholson

## Reading notes
librosa: Audio and Music Signal Analysis in Python 

- librosa defines many defaults for novice users, but they can be changed in many cases for advanced use cases. 
    - sr = 22050 Hz
    - frame/hop length = 2048/512 samples
- Core has functionality for audio and time-series operations, spectrogram calcs, time and frequency conversion, and pitch operations.
- Spectral features can be analyzes with STFT, Mel spectrogram, or chromagram.
- Includes helper functions for plotting.
- Onsets, tempo, and beats can be detected.
- Musical structure can be estimates through similarity clustering, but it doesn't sound like this works very well.
- Caching can be turned on to speed up programs that make redundant calculations. 


## Repository questions

1. How do centering and padding alter the apparent timing of events?
- Centering means that frame N's center is at N * hop_length rather than it's beginning. Since temporal information is lost when transforming a frame into the frequency domain, centering increases timing accuracy of events that are detected in the frequency domain. Padding is just a necessary trick to make this centering technique work.

2. Which parameters control the number and spacing of frames and frequency bins?
- Given a fixed-length audio clip, the sampling rate, frame width, and hop length all affect the number and spacing of frames. 

3. Where is phase retained, discarded, or reconstructed?
- Phase is present in the time-domain but is discarded when moving to the frequency domain. Generating a time domain signal from the frequency domain requires reconstructing phase information.

4. Why might a learned convolutional frontend be useful for deployment and quantization?
- A convolutional network reduces dimensionality while preserving features that matter to the downstream pipeline. For 16-bit audio, salient speech features can be represented with much less data. A convolutional network can achieve this quantization while preserving the information that matters. Quantization also shrinks the footprint of a network (and the computing required to do inference), so a quantized network can be deployed on constrained hardware.


## Exercises

### A. Implement, compare, verify
I implemented a numpy stft spectrogram plotter `stft.py` with help from Claude code. I also implemented a version that uses the librosa library `stft_librosa.py` with help from Claude code. Using the same matplot settings, the two plots look almost identical, however the librosa plot appears to have better frequency resolution. I thought this is because librosa downsamples to 22050 Hz before finding the 1024-sample windows, but in my case I tell it to keep the 48 kHz rate. This difference may then be attributed to centering or padding.

<img src="figures/stft_spectrogram.png" alt="Numpy Spectrogram" width="300">
<img src="figures/spectrogram_librosa.png" alt="Numpy Spectrogram" width="300">

Top: Numpy spectrogram generated with 48 kHz audio with a rectangular window of width 1024 samples, and a hop size of 256.

Bottom: Librosa spectrogram generated with 1024 sample hanning window and 256 sample hop size. 


### B. Resolution listening lab

Librosa was used to plot STFT of my voice recording with varying window and hop sizes. As window/hop get longer the frequency resolution increases, but the time resolution decreases.
<img src="figures/spectrogram_librosa_shortwindow.png" alt="Short window" width="300">
<img src="figures/spectrogram_librosa_medwindow.png" alt="Medium window" width="300">
<img src="figures/spectrogram_librosa_longwindow.png" alt="Long window" width="300">

Top: 256-sample window with 64-sample hop.

Middle: 1024-sample window with 256-sample hop.

Bottom: 4096-sample window with 1024-sample hop.

Reconstructing the audio from the STFT yields very good acoustic results. I checked a window size of 256 with a hop of 64-samples up to a window of 32768-samples and a hop of 8192-samples. Even with a long window, audio sounded the same as the original, even though the spectrogram could not capture the temporal variations in the frequency content. With the longest window, the end of the reconstructed recording was cut 123 ms short. This corresponds to 5904 samples. Since this is less than the hop length, I predict that the STFT simply truncated the audio when doing the STFT to make it a nice multiple of the hop length.

### C. Representation stress test
For a 14.75 second recording labeled `Shakespeare2.wav` recorded at 48 kHz, there are 2762 frames of length 1024 and hop size of 256.

I expect the compute for STFT to scale linearly with the length of an audio recording given fixed sampling rate and window and hop size. 

I had Claude Code write a `moonshine_timing.py` script to measure how long moonshine takes to do STT (non-streaming). Excluding the model load time (warmup) I measured the following wall-time and moonshine model time durations:

- For a 2.00 second recording: 103 ms/77 ms (wall/model)
- For a 5.29 second recording: 273 ms/204 ms (wall/model)
- For a 10.33 second recording: 460.6 ms/352 ms (wall/model)
- For a 14.75 second recording: 711.8 ms/566 ms (wall/model)
- For a 17.21 second recording: 756.5 ms/610 ms (wall/model)
- For a 30.22 second recording: 1499.5 ms/1218 ms (wall/model)

<img src="figures/moonshine_timing.png" alt="Moonshine STT Timing" width="300">

This plot looks generally linear, but it does not measure the model startup time (generally ~800 ms) which would act as an offset term. 
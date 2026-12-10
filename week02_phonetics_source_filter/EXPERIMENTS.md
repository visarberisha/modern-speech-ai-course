# Week 2 - Production, phonetics, and source-filter intuition
## Student: Charlie Nicholson


## Repository questions
1. Which measurements have dedicated Python objects and which require `parselmouth.praat.call`?
    - Dedicated Python objects: Sound, Formant, Harmonicity, Intensity, MFCC, CC, Pitch, Spectrogram, Spectrum, TextGrid.
    - Must use `parselmouth.praat.call`: Manipulation, Cochleagram, Excitation, Covariance, PointProcess, and many more seemingly obscure measurements. 

2. Where do default pitch floor, ceiling, time step, and formant settings enter?
    - This question was tricky. I attempted an incorrect answer and AI steered me to the correct file. These defaults are given in `src/parselmouth/Sound.cpp` as default argument values.

3. What does Parselmouth implement itself versus expose from Praat? 
    - It appears that Parselmouth adds audio utilities to read audio files and perform batch processing. Other than that Parselmouth just implements python bindings to the underlying C/C++ Pratt algorithms. 

4. How could a plausible default systematically fail for children, high-pitched voices, creaky voice, or noisy recordings?
    - With the help of AI I learned a lot. The pitch floor and ceiling help the F0 estimator find the true fundamental instead of a harmonic by narrowing the plausible range of F0 for a given speaker. However, if these bounds are incorrect, a very high-pitched or very low-pitched voice with a true fundamental frequency outside of the floor/ceiling range will not get correct pitch estimation. 
    - Additionally, the algorithm selects its window duration based on the floor frequency. If the floor is set too low, the window will be long and quick speech patterns will not be differentiable. 

## Exercises
### A. Acoustic inventory
The utterance "pecan pie" was spoken clearly into a laptop microphone. The following figures show the time-domain waveform, pitch, intensity, first two formants, and an annotated spectrogram, respectively.
<img src="figures/waveform.png" alt="Waveform" width="300">
<img src="figures/pitch.png" alt="Pitch" width="300">
<img src="figures/intensity.png" alt="Intensity" width="300">
<img src="figures/formants.png" alt="Formants" width="300">
<img src="figures/spectrogram_annotated.png" alt="Annotated" width="300">


### B. Parameter sensitivity
I followed the Parselmouth documentation for pitch shifting audio one octave up. I adjusted the pitch ceiling parameter from 600 Hz down to 300 Hz because I notices some strange artifacts in the audio when my voice sweeps rapidly toward lower frequencies. The pitch ceiling of 300 Hz seems to help resolve these artifacts. As you can see in the figure below, the pitch has been shifted upward by a factor of 2 (one octave). Interestingly, the spectrogram of the pitch shifted audio does not appear much different than that of the original audio. The pitch shifted spectrogram does appear to look less "smooth" however, indicating that the processing may have left frame-aligned artifacts in the audio.  
<img src="figures/pitch_octave_up.png" alt="Pitch Shifted Pitch" width="300">


### C. AI versus acoustic evidence
I dumped the raw digital values of my "pecan pie" speech recording to a text file. Each line contains two number corresponding to the left and right channel. I prompted Claude Fabel 5.1 operating with "High" effort with the following, "I am going to give you a list of numbers separated by spaces where each pair of number corresponds to the left and right channel of a stereo recording of my voice. The sampling rate is 48kHz. I want you to guess what words I said in this recording.".

Claude responded to this by saying "I can't run a speech recognizer here (no ASR model in the sandbox and no network to fetch one), so this is a manual acoustic-phonetic guess from the waveform, spectrogram, and LPC formant tracks. My best guess is "hot dog" (h-ɑ-t / d-ɔ-g fits the /h/ onset, two open back vowels, a stop between them, and a velar-looking F2 rise at the end)."

Next, I gave it an image of the spectrogram with formants F1 and F2 plotted. I asked it to update its guess based on the new information. Claude replied "My earlier "hot dog" guess had the vowels roughly right but missed the initial syllable and misread the /l/ gap as the vowel's own decay. If it wasn't "Hello Claude," the next most likely shapes are "Hello Todd" or "Hello Dad"."

Next, I told it that the speech was two words that both started with the letter "p". Claude's updated guess was ""Pecan pie." The stress pattern supports it too: the second syllable of the first word is longer and louder than the first (pe‑CAN), and the final syllable is loudest of all. My runner‑up would be "pizza pie," but the 0.18 s event is a ~20 ms burst rather than the sustained high‑frequency frication a /ts/ would leave, and the low‑F1 tail before the second word looks like /n/, not a reduced /ə/."

Correct!

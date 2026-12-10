# Week 1 - Speech AI as a system
## Student: Charlie Nicholson


## AI-assisted Investigation
- What is the smallest public entry point for file transcription?
    - I was pointed to the file `docs/using/transcription.md` which describes how to transcribe live streaming audio vs. audio from a file. The Transcriber class handles audio from a file. You can simulate streaming audio from a file with the full Transcriber class, or a simpler method is to use `transcribe_without_streaming()` to immediately transcribe a file or array of existing audio.

- Where does audio type, channel count, or sample rate become constrained?
    - The expected audio sample format is 32-bit mono PCM in [-1.0, 1.0]. The C library API uses `float` for the sample datatype (32-bit). "Pre-processing" for the C API happens in `language-bindings/python/src/moonshine_voice/utils.py`.
    - The sample rate is arbitrary because the library will automatically convert the user's sample rate to 16kHz before the audio is processed. This happens in `core/transcriber.cpp`. 
    ```cpp
    /* core/transcriber.cpp */
    void TranscriberStream::add_to_new_audio_buffer(const float *audio_data,
                                                uint64_t audio_length,
                                                int32_t sample_rate) {
        this->save_audio_data_to_wav(audio_data, audio_length, sample_rate);
        std::vector<float> audio_vector(audio_data, audio_data + audio_length);
        std::vector<float> resampled_audio =
            resample_audio(audio_vector, sample_rate, INTERNAL_SAMPLE_RATE);
        this->new_audio_buffer.insert(this->new_audio_buffer.end(),
                                        resampled_audio.begin(), resampled_audio.end());
    }
    ```

- Which code belongs to the application layer, library API, model wrapper, and runtime?
    - Application Layer: `language-bindings/python/src` is the src for the python application layer. Specifically the `Transcriber` class in `moonshine_voice/transcriber.py` is what applications use.
    - Library API: `core/moonshine-c-api.h` defines the C API. There are Python bindings for these C functions defined in  `language-bindings/python/src/moonshine_voice/moonshine_api.py` so that the python application layer can access the library.
    - Model Wrapper: `struct MoonshineModel` in `core/moonshine-model.h` wraps the non-streaming model whereas `struct MoonshineStreamingModel` in `moonshine/core/moonshine-streaming-model.h` wraps the streaming model.
    - Runtime: The model is contained in `core` and is written entirely in c++.

- What is downloaded at runtime, and how would you pin it?
    - When calling `load()` for the first time on `MicTranscriber`, the necessary model(s) is/are automatically downloaded. If you already have the model locally, you can point your application to it using `models_from(path)`. Alternatively, when using `Transcriber` you pass in the path to the pre-downloaded model as an argument when constructing the object. You could maintain a pinned version of the downloaded model locally, on a server, or in a versioning system like git.

- Which README claims are measurements, which are design goals, and which are product positioning?
    - Assuming the top level README is the file being referenced...
    - Measurement: "Everything runs on-device — fast, private, and with no account or API keys."
    - Design Goal: "Optimized for live streaming, with low latency", "One core library across many languages/OS"
    - Product Positioning: "Optimized for live streaming, with low latency", "Speech to text models trained from scratch, from higher accuracy than Whisper Large V3 down to tiny 1MB models."


## Excercises
### Black-box smoke test
#### Shakespeare1.wav
- Recording specifications: wav format, stereo, 48kHz, 16bit, recorded on built-in laptop microphone, 17 second duration. 
- Ground Truth: “When he shall die,
Take him and cut him out in little stars,
And he will make the face of heaven so fine
That all the world will be in love with night
And pay no worship to the garish sun.”
- Transcription (**errors bolded**): Transcript: [2.72s - 10.37s] When he shall die, take him and cut him out in little stars, and he will make the face of heaven so fine.
Transcript: [10.21s - 15.78s] That all the world will be in love with night and pay no worship to the garrish sun

#### Shakespeare2.wav
- Recording specifications: wav format, stereo, 48kHz, 16bit, recorded on built-in laptop microphone, 14 second duration. 
- Ground Truth: “All the world's a stage,
And all the men and women merely players;
They have their exits and their entrances;
And one man in his time plays many parts,
His acts being seven ages.”
- Transcription (**errors bolded**): Transcript: [1.22s - 5.31s] All the world's a stage, and all the men and women merely players.
Transcript: [5.15s - 7.87s] They have their exits and their entrances.
Transcript: [7.78s - 10.88s] And one man in his time plays many parts.
Transcript: [10.69s - 11.90s] His **axe**
Transcript: [11.74s - 13.44s] Being seven ages

#### Shakespeare3.wav
- Recording specifications: wav format, stereo, 48kHz, 16bit, recorded on built-in laptop microphone, 18 second duration. 
- Ground Truth: “Love looks not with the eyes, but with the mind; And therefore is wing'd Cupid painted blind. Nor hath love's mind of any judgment taste; Wings and no eyes figure unheedy haste: And therefore is love said to be a child, Because in choice he is so oft beguil'd.”
- Transcription (**errors bolded**): Transcript: [1.18s - 6.75s] Love looks not with the eyes, but with the mind, and therefore is winged cupid, painted blind.
Transcript: [6.85s - 10.18s] Nor hath love's mind of any judgment taste,
Transcript: [10.05s - 13.02s] Wings and no eyes figure, **and he** haste.
Transcript: [13.02s - 18.40s] And therefore **his** love said to be a child, because in choice he is so oft beguiled.


### Repository Map
![Moonshine repository map: application layer, C library API, model wrapper, and runtime](moonshine_repo_diagram.jpg)


### One safe perturbation
- Change: I added a temporal attenuation to `Shakespeare3.wav` that causes my voice to change volume throughout the recording. 
![Shakespeare3_envelope.wav](Shakespeare3_envelope.jpg)

- Effect: The transcript exactly matches the transcript from the audio where no volume envelope effect was applied. This perturbation had no effect.

- Change: I saved `Shakespeare3.wav` with 8kHz sampling rate. This downsampled recording is audibly different and lacks high-frequency content. 

- Effect: The transcript made one extra error from the transcript of the original recording. The difference between the transcripts is **bolded** below.  
Transcript: [1.18s - 6.75s] Love looks not with the eyes, but with the mind, and therefore is winged cupid, painted blind.
Transcript: [6.85s - 10.14s] Nor hath **loved** mind of any judgment taste,
Transcript: [10.05s - 12.96s] Wings and no eyes figure, and he haste.
Transcript: [13.06s - 18.40s] And therefore his love said to be a child, because in choice he is so oft beguiled.

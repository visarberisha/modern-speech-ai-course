# Week 9 — Self-supervised speech representations
## Student: Charlie Nicholson


## Repository questions

1. Which normalization happens in the processor and which inside the model?
- The processor `models/wav2vec2/feature_extraction_wav2vec2.py` includes zero man and unit variance scaling for the input audio.
- The model implements standard layer norm, group norm, and weight norm. 

2. How much does the convolutional feature encoder downsample time?
- In `configuration_wav2vec2.py` the stride for each conv layer is listed: `conv_stride: list[int] | tuple[int, ...] = (5, 2, 2, 2, 2, 2, 2)`
Therefore, the time will be downsampled by `5 * 2 * 2 * 2 * 2 * 2 * 2 = 320`. Since the input is 16 kHz, the final encoded representation will be 50 frames/sec.

3. How are hidden states exposed, and does indexing include the frontend projection?
- You get them by passing output_hidden_states=True, either to forward or in the config. They come back as outputs.hidden_states. The last hidden state is exposed as a torch.FloatTensor of shape (batch_size, sequence_length, hidden_size) in the Wav2Vec2Model forward method, and returned as an encapsulated member of Wav2Vec2BaseModelOutput. It is defined as a sequence of hidden-states at the output of the last layer of the model.
- From `output_capturing.py`: Historically, the first hidden_states output is actually the input of layer 0 (or inputs_embeds), so the hidden_states outputs have length `num_hidden_layers + 1`.
- Yes, the first index includes the frontend projection. 

4. Which parameters are frozen in common fine-tuning examples?
- The feature encoder is generally frozen for fine tuning.



## Exercises

### A. Layer-by-layer similarity

Create controlled pairs that vary phonetic content, speaker, or noise. Extract several layers and measure pairwise similarity. State a directional prediction before computing it.
- Before running: I feed clean and reverberant audio from the same speaker with the same content into the wav2vec2 encoder while extracting hidden states at each layer. I predict that the pairwise similarity will increase as layer count increases since the phonetic content is the same, but the waveform is different.

- After running: It appears that the frame-aligned similarity increases slightly relative to the baseline and peaks at layer 8. After layer 10, the mean-pooled utterance similarity increases, but the frame-aligned similarity is mostly flat. Interestingly, the baseline (similarity between two unrelated frames) increases dramatically after layer 10. Therefore, aligned frames do not achieve much higher similarity than unrelated frames after layer 10. 

- In summary, my prediction is partially supported. It is true until layer 8, but for the final layers which are specialized for the pretraining objective the similarity compared to the baseline plummets.

<img src="figures/a_layer_similarity_clean_vs_reverb.png" alt="Embedding Similarity" width="800">


### B. Small probe

Train a linear probe for one modest label set, such as speaker, vowel category, or acoustic condition. Use speaker-disjoint or recording-disjoint splits as appropriate.

- I trained a linear probe to work on each layer for audio across 40 speakers with one reverb utterance (random decay time and wet/dry blend) created for each speaker. My dev/test sets are speaker- and recording-disjoint. The accuracy of detecting if a clip is reverberant or clean increases until layer 2 where it plateus around 0.89. Unlike in Excercise A where layer 8 showed greatest similarity between reverb and clean recordings, the detection accuracy does not dip at layer 8. Therefore, the reverb representation is preserved through the encoder. 


### C. Representation comparison

Compare the best learned layer with MFCCs on the same probe and data split. Analyze at least three errors instead of reporting only mean accuracy.

- I compared error cases to the wet/dry mixture setting for the audio. Above a wet (reverb) mixture of 20%, the probe can distinguish reverb from clean in every layer. All the variation comes when the reverb is mixed in 20%. This is when the middle layers do best. 

- wav2vec2 beats MFCC by about 0.2 at every layer. Higher-dimensional MFCC statistics would make a more fair baseline. 

- The clean clip 174-50561-0010 was flagged as reverb at every layer. All 10 clean clips from speaker 174 are flagged as reverb, so most of these reverb false alarms come from a handful of speakers who recorded in slightly reverberant spaces.

- Moderate reverb added to clip 1272-128104-0001 is missed by every layer. wav2vec confidently characterizes it as clean, however, MFCC gives it a reverb probability of 0.52 vs the clean version's 0.41. This means MFCC was able to correctly detect the clean vs. reverb difference whereas wav2vec could not. 

<img src="figures/b_condition_probe.png" alt="Condition Probe" width="800">
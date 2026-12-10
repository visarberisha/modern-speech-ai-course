# Week 12 — TTS, text normalization, G2P, and voice generation
## Student: Charlie Nicholson

## Read before class

1. Stanford CS224S, [TTS foundations and deep-learning weeks](https://web.stanford.edu/class/cs224s/semesters/2025-spring/syllabus).
2. Hayashi et al., [ESPnet2-TTS](https://arxiv.org/abs/2110.07840): system overview and supported architectures.
3. Moonshine, [text-to-speech documentation](https://github.com/moonshine-ai/moonshine/blob/main/docs/using/text-to-speech.md).

## Clone

Primary repository: pinned [Moonshine](https://github.com/moonshine-ai/moonshine). Advanced reference: [espnet/espnet](https://github.com/espnet/espnet); use an instructor-provided sparse snapshot or notebook rather than requiring a full build.

Moonshine targets in the current tree include `core/moonshine-tts/src/text-normalize.cpp`, `moonshine-g2p.cpp`, language-specific G2P code, `piper-tts.cpp`, `zipvoice-tts.cpp`, their tests, and `examples/python/text_to_speech.py`.

## Repository questions

1. What happens to numbers, abbreviations, punctuation, heteronyms, and out-of-vocabulary words?
- Numbers are converted to phonmes through a rather complex function in `/moonshine/core/moonshine-tts/src/lang-specific/english-numbers.cpp`. This function handles things like a negative, decimal, fraction, etc. and maps the number to phonmes " negative one-thousand two-hundred thirty four". 
- Common abbreviations are defined in `/moonshine/core/moonshine-tts/src/sentence-splitter.cpp`, but this is just for sentence splitting purposes. The abbreviation is not converted into the correct phonemes here. These are looked up in the dictionary or sent to OOV handler.
- Punctuation is removed (leading or trailing) by `src/text-normalize.cpp`, but `sentence-splitter.cpp` uses punctuation to determine sentence boundaries. 
- English heteronyms are picked by `/moonshine/core/moonshine-tts/src/lang-specific/english.cpp` but context is ignored. Instead it simply picks the first listed pronunciation to use. I confirmed this with Moonshine Voice webapp by having it speak "I read books every day. Yesterday I read about nature. I go bass fishing in the morning and play bass guitar in the afternoon.". In this case, read was pronounced the same both times, and bass was pronounced the same both times.
- OOV words are first sent to `OnnxOovG2p` model in `moonshine/core/moonshine-tts/src/lang-specific/g2p-transformer-model.cpp` and `/moonshine/core/moonshine-tts/src/lang-specific/onnx-g2p-models.cpp`. As a fallback, hand written rules are used to guess phonemes: `/moonshine/core/moonshine-tts/src/lang-specific/english-hand-oov.cpp`.

2. Which stages are language-specific?
- Text normalization is language specific including punctuation. For example, a semicolon is used to express a question in Greek. 
- Graphene to phoneme is very language specific. Each language has its own set of rules. Dialect also changes the output (e.g., US english vs GB english).
- Phoneme to waveform is language specific. There are different models/voice trained for each language/dialect.  

3. Where does voice identity enter?
- The Piper voice engine is attached from `core/moonshine-tts/src/piper-voice-catalog.cpp` and audio is generated using `core/moonshine-tts/src/piper-tts.cpp`.

- The Kororo voice engine is loaded from `kokoro/voices/<id>.kokorovoice` in `core/moonshine-tts/src/moonshine-tts.cpp`.

- The ZipVoice engine (zero-shot voice cloning using a reference audio clip) is built here `core/moonshine-tts/src/zipvoice-tts.cpp`.

4. Which test cases protect linguistic behavior, and what important cases are absent?
- There are a ton of tests in `core/moonshine-tts/tests`. These files protect:
    - Sentence splitting behavior (punctuation rules, titles (Mr., Sr., etc.), initials, etc.). 
    - Text normalization
    - English OOV handling
    - English dialect resolution (e.g. "Tomato" US/UK pronunciation)
    - Mapping IPA into each voice's phoneme set.
- "Tomato" pronunciation by dialect is enforced, but other words with multiple pronunciations are not checked. 
- In `core/moonshine-tts/tests/english-hand-oov-test.cpp` the test checks that "xyzqx" returns something, but does not check that the output is correct.

## Exercises

### A. Frontend adversarial suite

Create 20 short inputs containing dates, currency, units, acronyms, proper names, heteronyms, punctuation, and multilingual text. Predict normalized text and/or pronunciation before synthesis.

- This code is at `code/a_pronunciation_tester.py`.
- My list of sentences with predictions is copied below:
```
"The year is 2016.",  # predict: two-thousand sixteen
"I have $2.60 in my pocket.",   # predict: two point six dollars
"I have a $5 bill.",  # predict: five dollars
"5,280 ft is 1 mile or 160,934.4 cm",  # predict: five-thousand eighty eff tee
"1 drink is 12 oz of beer, 5 oz of wine, or 1.5 fl oz of liquor.",  # predict: twelve oh zee, one point five eff el oh zee. 
"1 mph is 1.46 ft/s.", # predict: em pee aech is one point four six eff tee divided by ess.
"I will be there ASAP after I finish my DIY project.",  # predict: A-S-A-P and D-I-Y letters pronounced
"Good question, IDK about that.",  
"I will have FOMO unless I go to the BOGO sale.", # predict: eff oh em oh ... bee oh gee oh ...
"Ms. Susan B. Anthony was born Feb. 15th, 1820.",  # miz ... born February fifteenth one-thousand eight-hundred twenty
"You know Harry Potter, but do you know J. K. Rowling?",  
"This morning I fished for bass, and now I am playing bass guitar.",  # predict: bass pronounced the same (as in guitar)
"I don't always read, but yesterday I read the newspaper.",  # predict: read pronounced the same (present tense)
"Leave at 6:30 AM and pack these desert essentials: water, sunscreen, and a hat.",  #predict: six thirty ae em
"She made her choice: she accepted the lab role.",  
"The bakery's long hours — 6 a.m. to 6 p.m. -- fit most schedules.",  
"Hola amigo! Is the only español I know.",  
"I took German in high-school. However, ich spreche nicht sehr gut Deutsch.",   
"123,456 is pronounced one-hundred twenty-three thousand, four-hundred fifty-six.",  
"Today's date is 12/02/2026.", # predict: twelve slash zero two slash two-thousand twenty-six
```

### B. Trace and patch

Choose one unexpected frontend result. Trace it through normalization and G2P. Add a focused regression test and, if feasible, a minimal fix on the course branch. Do not make a broad language rule from one example.

**Surprising Result -- '$' symbol does not affect phonemes.**
"I have a $5 bill." -> pronounced "I have a five bill." (ˈaɪ hˈæv ə fˈaɪv bˈɪl)
"I have $2.60 in my pocket." -> pronounced "I have two point six zero in my pocket." ('aɪ hˈæv tˈuˌˈpɔɪntˌˈsɪksˌˈzɪroʊ ɪn mˈaɪ pˈɑkət)

**Code change:**
Check if a token has a leading dollar sign before normalizing.
If so, add suffix of " dollars" (dˈɑlɚz) to token.

**Result:**
"I have a $5 bill." -> pronounced "I have a five dollars bill." (ˈaɪ hˈæv ə fˈaɪv dˈɑlɚz bˈɪl)
"I have $2.60 in my pocket." -> pronounced "I have two point six zero dollars in my pocket." (ˈaɪ hˈæv tˈuˌˈpɔɪntˌˈsɪksˌˈzɪroʊ dˈɑlɚz ɪn mˈaɪ pˈɑkət)


### C. Listening experiment

Compare two voices, frontends, or TTS systems on a randomized subset. Ask one narrow question such as intelligibility of names, naturalness of phrasing, or pronunciation correctness. Preserve audio and test order.

- I tested two female voices from the piper engine: amy-medium and lessac-medium. Amy speaks slightly slower than Lessac making its speech more intelligible, especially when dealing with numbers or units that are squashed onto phonetic pronunciations rather then expanded into their proper name. The naturalness of Amy is slightly better the Lessac who does not pause very long for commas, colons, or em dashes. The pronunciation correctness is identical since they use the same G2P. 

## Deliverable

Adversarial suite, one verified code trace, test/patch or documented blocker, listening-test results, and a consent/license note for every voice used.


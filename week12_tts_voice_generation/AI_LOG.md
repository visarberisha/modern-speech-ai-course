# AI Log: Week 12 (TTS, text normalization, G2P, and voice generation)

Assistant: Claude Code (Claude Opus 5.5), 2026-11-20 to 2026-12-02.
Each entry gives the student's prompt verbatim, followed by a summary of the assistant's response. Where it helps, a context note says what was selected in the editor.

---

## 1. Finding the Moonshine files for Repository Question 1

> **Prompt:** Point me to the moonshine files that answer this question: What happens to numbers, abbreviations, punctuation, heteronyms, and out-of-vocabulary words?

*Context: the selected text was Repository Question 1 in EXPERIMENTS.md.*

**Summary of response:**
- **Main entry point:** `EnglishRuleG2p::text_to_ipa` in `src/lang-specific/english.cpp` handles each word in order: split on whitespace, normalize, number check, dictionary lookup (heteronym pick if several entries), then the OOV model, then hand-written rules. `g2p-word-log.h` tags which path each word took.
- **Punctuation:** `text-normalize.cpp` strips it from word edges, so it never reaches the phonemes. `sentence-splitter.cpp` uses it to find sentence boundaries.
- **Numbers:** `english-numbers.cpp` handles plain integers and decimals only. There is no handling for dates, currency, ordinals or units; `$5` becomes `5`.
- **Abbreviations:** they are only used in `sentence-splitter.cpp` to avoid false sentence breaks. Nothing expands them.
- **Heteronyms:** in English, the pronunciation is picked by dialect (US/UK) or the first entry in sorted order, ignoring context. The English heteronym model was removed, and `heteronym-context.cpp` is unused. Chinese and French do more.
- **OOV:** an ONNX model first (`g2p-transformer-model.cpp`, `onnx-g2p-models.cpp`), then `english-hand-oov.cpp`.
- **Related tests** listed. `text-normalize.cpp` does much less than its name suggests.

---

## 2. Clarifying the heteronym claim

> **Prompt:** What does this mean? It seems implausible "and otherwise takes the first pronunciation in sorted order. So "read" and "lead" always get the same reading."

**Summary of response:**
- **The earlier wording was unclear.** It meant each word always gets the same one of its own pronunciations, whatever the sentence. "Read" and "lead" don't share a pronunciation with each other.
- **Why:** the picker only sees one word's list of pronunciations, never the neighbouring words. "I read daily" and "Yesterday I read" give the same output.
- **The order is plain byte order.** If the entries look like `ɹˈid` vs `ɹˈɛd`, the "reed" reading would sort first. This was unconfirmed, because the dictionary wasn't in the checkout.
- **Suggested test:** present- and past-tense "read" side by side, checking the word log.

---

## 3. Checking the answer to Repository Question 2

> **Prompt:** Check my answer to #2. Offer corrections.

*Context: the selected text was my draft: normalization is language specific (Greek semicolon); grapheme to phoneme is not language specific; phoneme to waveform is not language specific.*

**Summary of response:**
- **Normalization, correct.** `sentence-splitter.cpp` treats `;` as a question mark only for Greek, and it has per-language abbreviation lists. Nuance: `text-normalize.cpp` itself is language-agnostic, and number expansion happens inside each language's G2P.
- **G2P, incorrect.** It is the most language-specific stage: there is a separate implementation per language in `src/lang-specific/`, chosen by `rule-based-g2p-factory.cpp`, and dialect changes the output. Also noted the typo "Graphene" for "Grapheme".
- **Phoneme to waveform, mostly incorrect.** Piper voices are trained per locale, ZipVoice is English-only, and `ipa-postprocess.cpp` maps each language's IPA onto the voice's phoneme set. Only the inference code is shared.
- **Gave a suggested rewrite.**

---

## 4. Checking the answer to Repository Question 3 (file not saved)

> **Prompt:** Check my answer to #3

**Summary of response:**
- **The saved EXPERIMENTS.md had no answer under #3,** and #2 was also empty on disk. Asked me to save the file or paste the answer.

---

## 5. Checking the answer to Repository Question 3

> **Prompt:** saved, check #3 now

**Summary of response:**
- **Bullet 1 incorrect.** `ipa-postprocess.cpp` doesn't add an accent or emphasis. It maps G2P output onto the phoneme symbols the voice model knows (e.g. German `ʁ` → `ɾ`). Suggested dropping it or moving it to #2.
- **Bullet 2 correct but incomplete.** In Piper, each voice is its own model file, and multi-speaker models also take a speaker ID (`sid`).
- **Missing engines:**
  - **Kokoro:** one shared model conditioned on a per-voice style vector (`.kokorovoice`).
  - **ZipVoice:** zero-shot cloning from a reference clip plus its transcript, which raises consent issues.
- **Gave a suggested rewrite.**

---

## 6. Understanding Repository Question 4

> **Prompt:** Point me to files that will help me answer question 4. Currently I don't know what is being asked.

**Summary of response:**
- **Explained the question.** Part 1: find the tests that would fail if language behaviour broke. Part 2: compare them with what a frontend should handle and list the gaps.
- **Listed the relevant test files** in `core/moonshine-tts/tests/`: sentence-splitter (the most thorough, 19 cases), text-normalize, english-hand-oov, english-rule-g2p plus its golden file, heteronym-context (only the unused helper), ipa-postprocess, and the per-language G2P tests.
- **Things to notice:**
  - The wiki comparison test locks in current output rather than checking correctness, e.g. "2011" is read as "two thousand eleven".
  - It silently passes when the data is missing.
  - Weak assertions such as "OOV output is non-empty" count as gaps.

---

## 7. Locating the golden file

> **Prompt:** Where is the golden file located

**Summary of response:**
- **The golden file** is `core/moonshine-tts/tests/data/en_us/rule_g2p_wiki_100.txt`, the file already open.
- **Its inputs are missing.** It is compared against `core/moonshine-tts/data/en_us/wiki-text.txt` and the dictionary, and neither is in the checkout (the folder only has a README). So the test passes without checking anything.
- **The data README confirms** that heteronyms are resolved by "sorting alternatives and taking the first".

---

## 8. Writing the pronunciation tester script

> **Prompt:** Create a script using Piper voice engine to output text normalization and pronunciation for twenty strings of input text. Leave the input text blank.

**Summary of response:**
- **Wrote `code/a_pronunciation_tester.py`** with 20 blank inputs (category hints in comments). For each input it prints:
  - the sentence units from Moonshine's splitter,
  - a per-word table of token → lookup key → IPA,
  - the full IPA,

  and it writes a WAV with a Piper voice (`piper_en_US-lessac-medium`).
- **The lookup key** comes from a Python copy of `normalize_word_for_lookup`, because the Python API doesn't expose that step.
- **Caveat:** the printed IPA is what G2P produces, before Piper's own phoneme adjustments.
- **Tested on two sample inputs.** "3/4/2025" came out as OOV nonsense, and both "read"s were "reed".

---

## 9. Feasibility of a `$` → "dollars" patch

> **Prompt:** Is it feasible to make a patch to moonshine that will follow a number with "dollars" if there is a '$' present before a number? The entire moonshine library will need to be recompiled correct?

*Context: the selected text was my results for "$5 bill" and "$2.60" in EXPERIMENTS.md.*

**Summary of response:**
- **Feasible and small, about 10–15 lines.** In `english.cpp`, the `$` is stripped by `normalize_word_for_lookup` before the number check, but the raw token still has it.
- **Scope:** `$2.60` read as "two dollars and sixty cents" needs more work than just adding "dollars".
- **No full recompile.** An incremental `cmake --build core/build` rebuilds `libmoonshine.so`.
- **Catch:** the venv loads its own pip-installed library. Use `pip install -e` on the Python bindings, or copy the `.so` (fragile because of a version check).

---

## 10. Implementing the `$` → "dollars" patch

> **Prompt:** I want $5 to be "five dollars" and $2.60 to be "two point six zero dollars". Implement this patch in moonshine.

**Summary of response:**
- **Added `token_has_leading_dollar` to `english.cpp`.** When a number word has a leading `$`, "dollars" is appended, using the dictionary entry `dˈɑlɚz`.
- **Added a regression test** to `english-rule-g2p-test.cpp` covering `$5`, `$2.60`, `($5)`, `$5.` and plain `5`.
- **Rebuilt incrementally.** The test passed all 18 assertions, run against the downloaded dictionary.
- **Verified through the Python source bindings:**
  - "I have a $5 bill." → `… fˈaɪv dˈɑlɚz bˈɪl`
  - "I have $2.60 …" → `… tˈuˌˈpɔɪntˌˈsɪksˌˈzɪroʊ dˈɑlɚz …`
- **Known limitations:** `$1` → "one dollars", "$5 bill" → "five dollars bill", and `$5k` is not covered.
- **Repo state:** the changes are uncommitted, and the checkout is on `main`.

---

## 11. Adding a second voice for comparison

> **Prompt:** Add a second voice to a_pronunciation_tester.py. When run, output wavs for each sentence into separate results folders for comparison.

**Summary of response:**
- **Replaced `--voice` with `--voices`.** The defaults are `piper_en_US-lessac-medium` and `piper_en_US-amy-medium`, and any number of Piper voices can be given.
- **One folder per voice:** WAVs go to `pronunciation_wavs/<voice id>/NN.wav`, so the same number means the same input in each folder. The normalization/IPA printout appears once per input.
- **Tested on two inputs.** All four WAVs landed in the right folders.
- **Reminder:** the venv's pip library doesn't include the `$` patch, so set `PYTHONPATH` to the source bindings to hear it.

---

## 12. Writing this log

> **Prompt:** Dump this chat including verbatim prompts and a short summary for each response to AI_LOG.md in week12

**Summary of response:**
- **Wrote this file,** following the format of the earlier weeks' AI logs.

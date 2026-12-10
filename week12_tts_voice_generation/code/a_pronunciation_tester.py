"""
### A. Frontend adversarial suite
Create 20 short inputs containing dates, currency, units, acronyms,
proper names, heteronyms, punctuation, and multilingual text.
Predict normalized text and/or pronunciation before synthesis.

For each input this prints:
  1. Sentence units      - how Moonshine's sentence splitter breaks the text
  2. Per-word table      - raw token -> lookup key -> IPA for that token alone
  3. Full IPA            - G2P output for the whole input
and writes one WAV per input for each Piper voice, into a separate results
folder per voice (<out-dir>/<voice id>/NN.wav) so the voices can be compared.

Usage:
  python a_pronunciation_tester.py
  python a_pronunciation_tester.py --voices piper_en_US-lessac-medium piper_en_US-ryan-medium --out-dir wavs
"""

import argparse
import contextlib
import sys
import wave
from pathlib import Path

from moonshine_voice import TextToSpeech
from moonshine_voice.g2p import GraphemeToPhonemizer
from moonshine_voice.tts import split_say_utterances

# Fill in your 20 test strings. Blank entries are skipped.
INPUTS = [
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
]


def lookup_key(token: str) -> str:
    """Python mirror of ``normalize_word_for_lookup`` in
    core/moonshine-tts/src/text-normalize.cpp: lowercase ASCII, then strip
    leading/trailing characters that are not ASCII alphanumeric. Non-ASCII
    characters count as word characters. Moonshine does not expose this step
    through the Python API, so it is reproduced here for display only.
    """
    s = "".join(c.lower() if ord(c) < 128 else c for c in token)

    def is_word(c: str) -> bool:
        return c.isalnum() if ord(c) < 128 else True

    i, j = 0, len(s)
    while i < j and not is_word(s[i]):
        i += 1
    while i < j and not is_word(s[j - 1]):
        j -= 1
    return s[i:j]


def write_wav(path: Path, samples, sample_rate: int) -> None:
    pcm = bytearray()
    for x in samples:
        v = int(max(-1.0, min(1.0, x)) * 32767)
        pcm += v.to_bytes(2, "little", signed=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(bytes(pcm))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--language", default="en_us")
    parser.add_argument("--voices", nargs="+",
                        default=["piper_en_US-lessac-medium",
                                 "piper_en_US-amy-medium"],
                        help="Piper voice ids (piper_ prefix) to compare")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(__file__).parent / "pronunciation_wavs")
    args = parser.parse_args()

    for voice in args.voices:
        if not voice.startswith("piper_"):
            parser.error(f"{voice}: voices must be Piper voices (start with piper_)")

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    cases = [(n, t) for n, t in enumerate(INPUTS, start=1) if t.strip()]
    if not cases:
        print("All inputs are blank. Fill in INPUTS at the top of this file.")
        return

    g2p = GraphemeToPhonemizer(args.language)

    with contextlib.ExitStack() as stack:
        stack.enter_context(g2p)
        # One synthesizer and one results folder per voice.
        voices = []
        for voice in args.voices:
            tts = TextToSpeech().language(args.language).voice(voice)
            tts.load()
            stack.enter_context(tts)
            voice_dir = args.out_dir / voice
            voice_dir.mkdir(parents=True, exist_ok=True)
            voices.append((tts, voice_dir))

        for n, text in cases:
            print("=" * 72)
            print(f"[{n:02d}] {text}")

            print("  Sentence units:")
            for u in split_say_utterances(text, args.language):
                print(f"    | {u}")

            print("  Per word (token -> lookup key -> IPA):")
            for tok in text.split():
                key = lookup_key(tok)
                ipa = g2p.to_ipa(tok) if key else ""
                shown_key = key if key else "(dropped)"
                print(f"    {tok:<18} {shown_key:<18} {ipa}")

            print(f"  Full IPA: {g2p.to_ipa(text)}")

            for tts, voice_dir in voices:
                samples, sr = tts.synthesize(text)
                wav_path = voice_dir / f"{n:02d}.wav"
                write_wav(wav_path, samples, sr)
                print(f"  WAV: {wav_path}")


if __name__ == "__main__":
    main()

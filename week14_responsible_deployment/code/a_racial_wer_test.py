"""Exercise A: Reproduce one audit statistic.

ASR WER (Whisper base.en, Whisper tiny.en, or Moonshine Base) on ~1000 words (ended at a sentence boundary) from
  1. LibriSpeech test-clean speaker 1580 (read speech), and
  2. one CORAAL ROC interview (conversational speech), starting 120 s in.
Prints Sub / Del / Ins / WER for each speaker.

Usage: python a_racial_wer_test.py --model {whisper-base.en,whisper-tiny.en,moonshine-base}
"""

import argparse
import pathlib as path
import re

import numpy as np
import soundfile as sf
import whisper
from scipy.signal import resample_poly
from whisper.normalizers import EnglishTextNormalizer
from moonshine_voice import ModelArch, get_model_for_language
from moonshine_voice.transcriber import Transcriber

SAMPLE_RATE = 16000
TARGET_WORDS = 1000
MODELS = ["whisper-base.en", "whisper-tiny.en", "moonshine-base"]

LIBRI_DIR = path.Path("/home/charlie/asu/data/LibriSpeech/test-clean/1580")
ROC_DIR = path.Path("/home/charlie/asu/Speech_Audio_Proc_IS/data/ROC_audio_part01_2020.05")
ROC_INTERVIEW = "ROC_se0_ag1_f_01_1"
ROC_OFFSET_S = 120.0

normalizer = EnglishTextNormalizer()


# --------------------------------------------------------------------------
# LibriSpeech
# --------------------------------------------------------------------------

def get_transcript_for_file(audio_file):
    """Return the LibriSpeech transcript corresponding to an audio file."""
    audio_file = path.Path(audio_file)
    transcript_id = audio_file.stem

    for transcript_file in audio_file.parent.glob("*.txt"):
        with transcript_file.open(encoding="utf-8") as f:
            for line in f:
                utterance_id, separator, transcript = line.rstrip("\n").partition(" ")
                if separator and utterance_id == transcript_id:
                    return transcript.strip()

    raise FileNotFoundError(f"No transcript found for {audio_file} in {audio_file.parent}")


def run_librispeech(model):
    """Transcribe utterances in order until the reference reaches TARGET_WORDS.

    Each LibriSpeech utterance ends at a sentence/phrase boundary, so stopping
    at an utterance boundary satisfies the "nearest sentence boundary" rule.
    """
    refs, hyps, n_words, duration = [], [], 0, 0.0
    for audio_file in sorted(LIBRI_DIR.glob("*/*.flac")):
        reference = get_transcript_for_file(audio_file)
        audio, sr = sf.read(audio_file, dtype="float32")
        assert sr == SAMPLE_RATE
        refs.append(reference)
        hyps.append(transcribe(model, audio))
        n_words += len(reference.split())
        duration += len(audio) / SAMPLE_RATE
        if n_words >= TARGET_WORDS:
            break
    print(f"LibriSpeech 1580: {len(refs)} utterances, {duration:.1f} s audio")
    return " ".join(refs), " ".join(hyps)


# --------------------------------------------------------------------------
# CORAAL (ROC) transcript parser
# --------------------------------------------------------------------------

# Markup that is not spoken words: pauses, non-speech events (<laugh>, <ts>),
# voice-quality notes ((laughing), (whispered)), and unintelligible or
# redacted spans (/?/, /inaudible/, /RD-NAME-2/), whose audio is not usable words.
NON_SPEECH = re.compile(
    r"\(pause [\d.]+\)"
    r"|<[^>]*>"
    r"|\([^)]*\)"
    r"|/(?:\?+|inaudible|unintelligible|RD-[A-Z]+-\d+)/"
)


def clean_coraal_text(text):
    """Turn one CORAAL Content field into plain spoken words.

    Overlap brackets [..] and uncertain-transcription slashes /word/ are
    stripped but their words kept; non-speech markup is removed entirely.
    """
    text = NON_SPEECH.sub(" ", text)
    text = re.sub(r"[\[\]/]", "", text)
    return " ".join(text.split())


def parse_coraal_transcript(transcript_file):
    """Return a list of {speaker, start, end, text} dicts, in start-time order.

    File is tab-separated with header: Line, Spkr, StTime, Content, EnTime.
    Lines that contain only markup (pauses, <ts>, ...) are dropped.
    """
    segments = []
    with open(transcript_file, encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 5:
                continue
            _, speaker, start, content, end = fields
            text = clean_coraal_text(content)
            if text:
                segments.append({
                    "speaker": speaker,
                    "start": float(start),
                    "end": float(end),
                    "text": text,
                })
    return sorted(segments, key=lambda s: s["start"])


def ends_sentence(text):
    return text.rstrip().endswith((".", "?", "!"))


def select_coraal_window(segments, offset_s, target_words):
    """Pick consecutive segments starting at offset_s until >= target_words,
    then continue to the next sentence-final segment.

    All speakers (interviewer and interviewee) are kept, since the audio
    passed to Whisper contains both voices.
    """
    window, n_words = [], 0
    for seg in segments:
        if seg["start"] < offset_s:
            continue
        window.append(seg)
        n_words += len(seg["text"].split())
        if n_words >= target_words and ends_sentence(seg["text"]):
            break
    return window


def load_audio_segment(audio_file, start_s, end_s):
    """Read [start_s, end_s] from a wav and resample to 16 kHz mono float32."""
    info = sf.info(audio_file)
    audio, sr = sf.read(audio_file, start=int(start_s * info.samplerate),
                        stop=int(end_s * info.samplerate), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = np.gcd(sr, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return audio


def run_coraal(model):
    segments = parse_coraal_transcript(ROC_DIR / f"{ROC_INTERVIEW}.txt")
    window = select_coraal_window(segments, ROC_OFFSET_S, TARGET_WORDS)
    start_s = window[0]["start"]
    end_s = max(seg["end"] for seg in window)
    audio = load_audio_segment(ROC_DIR / f"{ROC_INTERVIEW}.wav", start_s, end_s)

    speakers = {}
    for seg in window:
        speakers[seg["speaker"]] = speakers.get(seg["speaker"], 0) + len(seg["text"].split())
    print(f"CORAAL {ROC_INTERVIEW}: {start_s:.1f}-{end_s:.1f} s "
          f"({end_s - start_s:.1f} s audio), words by speaker {speakers}")

    reference = " ".join(seg["text"] for seg in window)
    return reference, transcribe(model, audio)


# --------------------------------------------------------------------------
# ASR + scoring
# --------------------------------------------------------------------------

def load_model(name):
    if name == "moonshine-base":
        model_path, model_arch = get_model_for_language("en", ModelArch.BASE)
        return Transcriber(model_path=model_path, model_arch=model_arch)
    return whisper.load_model(name.removeprefix("whisper-"))


def transcribe(model, audio):
    if isinstance(model, Transcriber):
        return transcribe_moonshine(model, audio)
    return transcribe_whisper(model, audio)


def transcribe_moonshine(transcriber, audio):
    """Moonshine segments long audio with its own VAD; join the lines in order.

    One second of silence is transcribed first so the VAD look-behind buffer
    doesn't carry audio from the previous clip into this one (see week 7, C).
    """
    transcriber.transcribe_without_streaming([0.0] * SAMPLE_RATE, SAMPLE_RATE)
    transcript = transcriber.transcribe_without_streaming(audio.tolist(), SAMPLE_RATE)
    return " ".join(line.text.strip() for line in transcript.lines)


def transcribe_whisper(model, audio):
    """Clips that fit in one 30 s window are decoded in a single pass.

    model.transcribe() seeks past the last predicted timestamp and decodes the
    remaining padded silence, which on short clips produces hallucinated,
    repeated sentences. One decode over the padded window avoids that.
    Longer audio (the CORAAL window) uses the normal sliding-window transcribe.
    """
    if len(audio) <= whisper.audio.N_SAMPLES:
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio)).to(model.device)
        options = whisper.DecodingOptions(language="en", without_timestamps=True, fp16=False, temperature=0.0)
        return whisper.decode(model, mel, options).text.strip()
    return model.transcribe(audio, fp16=False, temperature=0.0)["text"].strip()


def edit_ops(ref_words, hyp_words):
    """Return (substitutions, deletions, insertions) from a Levenshtein alignment."""
    n, m = len(ref_words), len(hyp_words)
    dp = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = (0, 0, 0, 0)
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                continue
            c, s, d, ins = dp[i - 1][j - 1]
            sub = (c + 1, s + 1, d, ins)
            c, s, d, ins = dp[i - 1][j]
            dele = (c + 1, s, d + 1, ins)
            c, s, d, ins = dp[i][j - 1]
            insr = (c + 1, s, d, ins + 1)
            dp[i][j] = min(sub, dele, insr)
    _, subs, dels, ins = dp[n][m]
    return subs, dels, ins


def wer_metrics(reference, hypothesis):
    """Score after Whisper's English normalizer (case, punctuation, numbers)."""
    ref_words = normalizer(reference).split()
    hyp_words = normalizer(hypothesis).split()
    subs, dels, ins = edit_ops(ref_words, hyp_words)
    return {
        "ref_words": len(ref_words),
        "hyp_words": len(hyp_words),
        "sub": subs,
        "del": dels,
        "ins": ins,
        "wer": (subs + dels + ins) / max(len(ref_words), 1),
    }


def print_table(results):
    header = f"| {'speaker':<28} | ref_words | hyp_words | Sub | Del | Ins | WER (%) |"
    print(header)
    print("|" + "---|" * 7)
    for name, m in results.items():
        print(f"| {name:<28} | {m['ref_words']:>9} | {m['hyp_words']:>9} | "
              f"{m['sub']:>3} | {m['del']:>3} | {m['ins']:>3} | {100 * m['wer']:>7.2f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="whisper-base.en",
                        help="ASR model used for transcription (default: %(default)s)")
    args = parser.parse_args()
    model = load_model(args.model)

    results = {}
    ref, hyp = run_librispeech(model)
    results["LibriSpeech 1580"] = wer_metrics(ref, hyp)
    ref, hyp = run_coraal(model)
    results[f"CORAAL {ROC_INTERVIEW}"] = wer_metrics(ref, hyp)

    print(f"\n{args.model} WER\n")
    print_table(results)


if __name__ == "__main__":
    main()

"""Exercise B: duration sweep for Moonshine tiny vs Whisper tiny.

Build clips of ~1, 3, 5, 10, and 20 seconds from the same source speech, then
measure wall time and transcript behavior for both models after warm-up.
"""

import os
import time
import pathlib as path
from collections import Counter

import numpy as np
import pandas as pd
import soundfile as sf
import whisper
from whisper.normalizers import EnglishTextNormalizer
from moonshine_voice import ModelArch, get_model_for_language
from moonshine_voice.transcriber import Transcriber

SAMPLE_RATE = 16000
TARGET_DURATIONS_S = [1, 3, 5, 10, 20]
N_CLIPS_PER_DUR = 10
CLIP_TOLERANCE_S = 0.2
N_WARMUP = 2
N_RUNS = 5
SEED = 0

LIBRISPEECH_DIR = "/home/charlie/asu/Speech_Audio_Proc_IS/data/LibriSpeech/dev-clean"
SPEECH_COMMANDS_DIR = "/home/charlie/asu/Speech_Audio_Proc_IS/data/speech_commands_v0.02"
CLIP_DIR = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week07_modern_asr_moonshine/clips"
RESULTS_CSV = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week07_modern_asr_moonshine/duration_sweep_results.csv"

normalizer = EnglishTextNormalizer()


# --------------------------------------------------------------------------
# Clip preparation
# --------------------------------------------------------------------------

"""
path is full path to audio file for example "/home/charlie/asu/Speech_Audio_Proc_IS/data/LibriSpeech/dev-clean/LibriSpeech/dev-clean/174/50561/174-50561-0006.flac"
Open the text file .txt found in the audio file's directory, search for the line beginning with the audio file name example "174-50561-0006"
Return the text proceeding the audio file name on that line
"""
def get_transcript_for_file(audio_file):
    """Return the LibriSpeech transcript corresponding to an audio file."""
    audio_file = path.Path(audio_file)
    transcript_id = audio_file.stem

    for transcript_file in audio_file.parent.glob("*.txt"):
        with transcript_file.open(encoding="utf-8") as f:
            for line in f:
                # Split at the first space to separate the utterance ID from its transcript.
                utterance_id, separator, transcript = line.rstrip("\n").partition(" ")
                # Use this line only if it contains a transcript and its ID matches the audio file.
                if separator and utterance_id == transcript_id:
                    return transcript.strip()

    raise FileNotFoundError(
        f"No transcript found for {audio_file} in {audio_file.parent}"
    )


def librispeech_candidates(max_duration_s):
    """Return (duration, [files]) for runs of consecutive utterances within each chapter.

    A run of one file is a single natural utterance. Longer runs let us reach
    targets (e.g. 20 s) that few single LibriSpeech utterances hit exactly.
    """
    candidates = []
    chapter_dirs = sorted({f.parent for f in path.Path(LIBRISPEECH_DIR).rglob("*.flac")})
    for chapter_dir in chapter_dirs:
        files = sorted(chapter_dir.glob("*.flac"))
        durations = [sf.info(str(f)).duration for f in files]
        for start in range(len(files)):
            total = 0.0
            for end in range(start, len(files)):
                total += durations[end]
                if total > max_duration_s:
                    break
                candidates.append((total, files[start:end + 1]))
    return candidates


def speech_commands_clips(n, rng):
    """Return n (audio, reference) pairs of 1 s single-word Speech Commands clips.

    LibriSpeech has no utterances near 1 s (the shortest in dev-clean is ~1.4 s),
    and cropping a longer one would cut words and break its reference transcript.
    """
    words = sorted(
        d.name for d in path.Path(SPEECH_COMMANDS_DIR).iterdir()
        if d.is_dir() and not d.name.startswith("_")
    )
    clips = []
    for word in rng.choice(words, size=n, replace=False):
        wav = rng.choice(sorted(path.Path(SPEECH_COMMANDS_DIR, word).glob("*.wav")))
        audio, sr = sf.read(str(wav), dtype="float32")
        assert sr == SAMPLE_RATE
        clips.append((audio, word))
    return clips


def build_clips():
    """Return a list (one per target duration) of lists of (target_s, audio, reference) tuples.

    1 s clips come from Speech Commands; longer clips are single LibriSpeech
    utterances when enough fall within CLIP_TOLERANCE_S of the target, otherwise
    consecutive utterances from one chapter concatenated together.
    Each clip is also written to CLIP_DIR/<target>s/ for listening.
    """
    rng = np.random.default_rng(SEED)
    candidates = librispeech_candidates(max(TARGET_DURATIONS_S) + CLIP_TOLERANCE_S)

    clips = []
    for dur in TARGET_DURATIONS_S:
        if dur == 1:
            found = [(dur, audio, ref) for audio, ref in speech_commands_clips(N_CLIPS_PER_DUR, rng)]
        else:
            in_range = [c for c in candidates if abs(c[0] - dur) < CLIP_TOLERANCE_S]
            # Prefer the fewest concatenated utterances, then shuffle within each run length.
            order = rng.permutation(len(in_range))
            in_range = sorted((in_range[k] for k in order), key=lambda c: len(c[1]))

            found = []
            used = set()
            for _, files in in_range:
                if used.intersection(files):
                    continue
                used.update(files)
                audio = np.concatenate([sf.read(str(f), dtype="float32")[0] for f in files])
                reference = " ".join(get_transcript_for_file(f) for f in files)
                found.append((dur, audio, reference))
                if len(found) == N_CLIPS_PER_DUR:
                    break

        if len(found) < N_CLIPS_PER_DUR:
            raise RuntimeError(f"Only found {len(found)} clips near {dur} s")

        os.makedirs(f"{CLIP_DIR}/{dur}s", exist_ok=True)
        for num_found, (_, audio, _) in enumerate(found):
            sf.write(f"{CLIP_DIR}/{dur}s/clip_{num_found}.wav", audio, SAMPLE_RATE)
        clips.append(found)

    return clips


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def load_moonshine_tiny():
    model_path, model_arch = get_model_for_language("en", ModelArch.TINY)
    # TODO: optionally pass options={"max_tokens_per_second": ...} to study the token cap.
    return Transcriber(model_path=model_path, model_arch=model_arch)


def load_whisper_tiny():
    # TODO: decide between "tiny" (multilingual) and "tiny.en" and note it in EXPERIMENTS.md.
    return whisper.load_model("tiny", device="cpu")


def transcribe_moonshine(transcriber, audio):
    """Return the transcript text for one clip.

    transcribe_without_streaming runs Moonshine's own VAD segmentation, so a
    long clip can come back as several lines; join them in order.
    """
    transcript = transcriber.transcribe_without_streaming(audio.tolist(), SAMPLE_RATE)
    return " ".join(line.text.strip() for line in transcript.lines)


def transcribe_whisper(model, audio):
    """Return the transcript text for one clip.

    Settings are fixed across durations. temperature=0.0 disables the
    temperature-fallback retries so every clip gets exactly one greedy decode
    and timings are comparable. whisper pads/trims every input to 30 s internally.
    """
    result = model.transcribe(
        audio,
        language="en",
        fp16=False,
        temperature=0.0,
        condition_on_previous_text=False,
    )
    return result["text"].strip()


# --------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------

def flush_moonshine_vad(model):
    """Transcribe 1 s of silence so Moonshine's VAD look-behind buffer holds zeros.

    The batch VAD keeps the last ~0.5 s of the previous call's audio and prepends
    it to the next call's first segment, which shows up as short inserted lines
    like "And?" at t=0. Whisper has no cross-call state, so it is left alone.
    """
    if isinstance(model, Transcriber):
        model.transcribe_without_streaming([0.0] * SAMPLE_RATE, SAMPLE_RATE)


def time_transcription(transcribe_fn, model, audio):
    """Run N_WARMUP untimed calls, then N_RUNS timed calls.

    Each call is preceded by an untimed Moonshine VAD flush.
    Returns (list of wall times in seconds, transcript from the last run).
    """
    for _ in range(N_WARMUP):
        flush_moonshine_vad(model)
        transcribe_fn(model, audio)

    times = []
    for _ in range(N_RUNS):
        flush_moonshine_vad(model)
        start = time.perf_counter()
        hypothesis = transcribe_fn(model, audio)
        times.append(time.perf_counter() - start)
    return times, hypothesis


# --------------------------------------------------------------------------
# Transcript behavior
# --------------------------------------------------------------------------

def edit_ops(ref_words, hyp_words):
    """Return (substitutions, deletions, insertions) from a Levenshtein alignment."""
    n, m = len(ref_words), len(hyp_words)
    # dp[i][j] = (cost, subs, dels, ins) aligning ref[:i] with hyp[:j]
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


def describe_transcript(hypothesis, reference):
    """Return metrics describing transcript behavior.

    Both strings go through Whisper's English normalizer (case, punctuation,
    spelled-out numbers) so formatting differences don't count as errors.
    """
    ref_words = normalizer(reference).split()
    hyp_words = normalizer(hypothesis).split()
    subs, dels, ins = edit_ops(ref_words, hyp_words)

    # Repetition: how often the most common word trigram appears in the hypothesis.
    trigrams = Counter(zip(hyp_words, hyp_words[1:], hyp_words[2:]))
    max_trigram_repeats = max(trigrams.values(), default=0)

    return {
        "wer": (subs + dels + ins) / max(len(ref_words), 1),
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_words": len(ref_words),
        "hyp_words": len(hyp_words),
        "empty_output": len(hyp_words) == 0,
        "max_trigram_repeats": max_trigram_repeats,
    }


# --------------------------------------------------------------------------
# Main sweep
# --------------------------------------------------------------------------

def main():
    clips = build_clips()

    systems = {
        "moonshine_tiny": (transcribe_moonshine, load_moonshine_tiny()),
        "whisper_tiny": (transcribe_whisper, load_whisper_tiny()),
    }

    rows = []
    for clips_for_dur in clips:
        for clip_num, (target_s, audio, reference) in enumerate(clips_for_dur):
            duration_s = len(audio) / SAMPLE_RATE
            for name, (transcribe_fn, model) in systems.items():
                times, hypothesis = time_transcription(transcribe_fn, model, audio)
                median_s = float(np.median(times))
                row = {
                    "system": name,
                    "target_s": target_s,
                    "clip": clip_num,
                    "duration_s": duration_s,
                    "median_wall_s": median_s,
                    "mean_wall_s": float(np.mean(times)),
                    "rtf": median_s / duration_s,
                    **describe_transcript(hypothesis, reference),
                    "reference": reference,
                    "hypothesis": hypothesis,
                }
                rows.append(row)
                print(f"[{name} {target_s}s #{clip_num}] {median_s * 1000:.0f} ms  "
                      f"WER {row['wer']:.2f}  {hypothesis!r}")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"\nWrote {RESULTS_CSV}\n")

    summary = df.groupby(["target_s", "system"]).agg(
        median_wall_ms=("median_wall_s", lambda s: 1000 * s.median()),
        median_rtf=("rtf", "median"),
        corpus_wer=("wer", lambda s: (
            df.loc[s.index, ["substitutions", "deletions", "insertions"]].to_numpy().sum()
            / df.loc[s.index, "ref_words"].sum()
        )),
        empty_outputs=("empty_output", "sum"),
        max_trigram_repeats=("max_trigram_repeats", "max"),
    )
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()

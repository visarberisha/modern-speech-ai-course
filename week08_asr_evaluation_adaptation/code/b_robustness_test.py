""" Exercise B: Create a factorial test with at least two speakers and three conditions 
such as clean, additive noise, reverberation, compression, distance, or domain vocabulary. 
Use identical references and normalization.
"""

import os
import time
import pathlib as path
from collections import Counter

import numpy as np
import pandas as pd
import soundfile as sf
import whisper
from scipy.signal import fftconvolve
from whisper.normalizers import EnglishTextNormalizer
from moonshine_voice import ModelArch, get_model_for_language
from moonshine_voice.transcriber import Transcriber

SAMPLE_RATE = 16000
N_WARMUP = 0
N_RUNS = 1
SEED = 0

CLIP_DIR = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week08_asr_evaluation_adaptation/clips"
RESULTS_CSV = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week08_asr_evaluation_adaptation/transcription_results.csv"
EXAMPLE_DIR = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week08_asr_evaluation_adaptation/clips/outputs"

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



def load_speaker_clips(speaker_dir):
    """Return a list of (clip_id, audio, reference) tuples for one speaker directory."""
    clips = []
    for audio_file in sorted(path.Path(speaker_dir).glob("*.flac")):
        audio, sr = sf.read(audio_file, dtype="float32")
        if sr != SAMPLE_RATE:
            raise ValueError(f"{audio_file} is {sr} Hz, expected {SAMPLE_RATE} Hz")
        clips.append((audio_file.stem, audio, get_transcript_for_file(audio_file)))
    return clips


def build_clips():
    """Return three lists (one per speaker) of (clip_id, audio, reference) tuples."""
    clips_s1 = load_speaker_clips(os.path.join(CLIP_DIR, "s1"))
    clips_s2 = load_speaker_clips(os.path.join(CLIP_DIR, "s2"))
    clips_s3 = load_speaker_clips(os.path.join(CLIP_DIR, "s3"))
    return clips_s1, clips_s2, clips_s3


# --------------------------------------------------------------------------
# Conditions
# --------------------------------------------------------------------------

TARGET_RMS = 0.05      # ~-26 dBFS, leaves headroom for added noise
NOISE_SNR_DB = 15.0    # additive white noise level relative to the speech
REVERB_RT60_S = 0.6    # decay time of the synthetic room impulse response
REVERB_MIX = 0.5       # 0 = clean (dry) only, 1 = reverb tail (wet) only

rng = np.random.default_rng(SEED)


def rms(audio):
    return np.sqrt(np.mean(audio ** 2))


def normalize_clips(*speakers):
    """Scale every clip to TARGET_RMS so loudness is not a hidden variable."""
    return tuple(
        [(clip_id, audio * (TARGET_RMS / max(rms(audio), 1e-9)), ref)
         for clip_id, audio, ref in clips]
        for clips in speakers
    )


def add_noise(*speakers):
    """Add white Gaussian noise at NOISE_SNR_DB to every clip.

    SNR is measured against the whole clip's RMS (pauses included), so the
    effective SNR during speech is slightly higher than the nominal value.
    """
    noisy = []
    for clips in speakers:
        out = []
        for clip_id, audio, ref in clips:
            noise_rms = rms(audio) / (10 ** (NOISE_SNR_DB / 20))
            noise = rng.normal(0.0, noise_rms, size=audio.shape).astype(np.float32)
            out.append((clip_id, np.clip(audio + noise, -1.0, 1.0), ref))
        noisy.append(out)
    return tuple(noisy)


def synthetic_rir(rt60_s):
    """Exponentially decaying noise tail with no direct path (reverb only).

    Amplitude falls by 60 dB (a factor of 1000, ln 1000 ~ 6.91) over rt60_s.
    """
    n = int(rt60_s * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    rir = rng.normal(0.0, 1.0, size=n) * np.exp(-6.91 * t / rt60_s)
    rir[0] = 0.0
    return rir.astype(np.float32)


def add_reverb(*speakers, mix=REVERB_MIX):
    """Convolve every clip with one shared synthetic RIR, then restore its RMS.

    Using the same room for every clip keeps the condition identical across
    speakers; restoring RMS keeps loudness out of the comparison.

    Mix (0 to 1) determines if the returned audio is completely clean (0) or completly reverb (1).
    Dry and wet are matched to the same RMS before mixing, so mix is an energy-
    independent blend rather than depending on how loud the RIR tail happens to be.
    """
    if not 0.0 <= mix <= 1.0:
        raise ValueError(f"mix must be between 0 and 1, got {mix}")
    rir = synthetic_rir(REVERB_RT60_S)
    reverbed = []
    for clips in speakers:
        out = []
        for clip_id, audio, ref in clips:
            wet = fftconvolve(audio, rir)[: len(audio)]
            wet *= rms(audio) / max(rms(wet), 1e-9)
            mixed = (1.0 - mix) * audio + mix * wet
            mixed *= rms(audio) / max(rms(mixed), 1e-9)
            out.append((clip_id, np.clip(mixed, -1.0, 1.0).astype(np.float32), ref))
        reverbed.append(out)
    return tuple(reverbed)

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def load_moonshine_tiny():
    model_path, model_arch = get_model_for_language("en", ModelArch.TINY)
    # TODO: optionally pass options={"max_tokens_per_second": ...} to study the token cap.
    return Transcriber(model_path=model_path, model_arch=model_arch)


def transcribe_moonshine(transcriber, audio):
    """Return the transcript text for one clip.

    transcribe_without_streaming runs Moonshine's own VAD segmentation, so a
    long clip can come back as several lines; join them in order.
    """
    transcript = transcriber.transcribe_without_streaming(audio.tolist(), SAMPLE_RATE)
    return " ".join(line.text.strip() for line in transcript.lines)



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

def save_example_clips(conditions):
    """Write the first clip of each speaker under each condition to EXAMPLE_DIR.

    The same utterance is used across conditions so they can be compared by ear.
    """
    os.makedirs(EXAMPLE_DIR, exist_ok=True)
    for condition, speakers in conditions.items():
        for speaker, clips in zip(["s1", "s2", "s3"], speakers):
            clip_id, audio, _ = clips[0]
            sf.write(os.path.join(EXAMPLE_DIR, f"{speaker}_{condition}_{clip_id}.wav"), audio, SAMPLE_RATE)
    print(f"Saved example clips to {EXAMPLE_DIR}")


def main():
    # Load many clips from three speakers with transcripts
    print("Building clips...")
    clips_s1, clips_s2, clips_s3 = build_clips()

    # Normalize clips for equal volume
    print("Normalizing...")
    clips_s1, clips_s2, clips_s3 = normalize_clips(clips_s1, clips_s2, clips_s3)

    # For each speaker, create a noisy clip
    print("Adding noise...")
    noisy_s1, noisy_s2, noisy_s3 = add_noise(clips_s1, clips_s2, clips_s3)

    # For each speaker, create a reverb clip
    print("Adding reverb...")
    reverb_s1, reverb_s2, reverb_s3 = add_reverb(clips_s1, clips_s2, clips_s3)

    conditions = {
        "clean": (clips_s1, clips_s2, clips_s3),
        "noise": (noisy_s1, noisy_s2, noisy_s3),
        "reverb": (reverb_s1, reverb_s2, reverb_s3),
    }

    # Save one example per speaker x condition for listening
    save_example_clips(conditions)

    # Run each clip through Moonshine and save results to RESULTS_CSV
    print("Running transcription...")
    system, (transcribe_fn, model) = "moonshine_tiny", (transcribe_moonshine, load_moonshine_tiny())

    rows = []
    for condition, speakers in conditions.items():
        for speaker, clips in zip(["s1", "s2", "s3"], speakers):
            for clip_id, audio, reference in clips:
                times, hypothesis = time_transcription(transcribe_fn, model, audio)
                duration = len(audio) / SAMPLE_RATE
                rows.append({
                    "system": system,
                    "speaker": speaker,
                    "condition": condition,
                    "clip_id": clip_id,
                    "duration_s": duration,
                    "median_time_s": float(np.median(times)),
                    "rtf": float(np.median(times)) / duration,
                    **describe_transcript(hypothesis, reference),
                    "reference": reference,
                    "hypothesis": hypothesis,
                })
            print(f"{condition:>6} {speaker}: {len(clips)} clips done")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"Wrote {len(df)} rows to {RESULTS_CSV}\n")

    # Compare transcript to ground truth for each clip and visualize/print results
    print_summary(df)


def corpus_metrics(group):
    """Pool errors over a group of clips (corpus WER, not the mean of clip WERs)."""
    ref = group["ref_words"].sum()
    return pd.Series({
        "clips": len(group),
        "ref_words": ref,
        "wer": (group["substitutions"] + group["deletions"] + group["insertions"]).sum() / ref,
        "sub_rate": group["substitutions"].sum() / ref,
        "del_rate": group["deletions"].sum() / ref,
        "ins_rate": group["insertions"].sum() / ref,
        "empty_outputs": int(group["empty_output"].sum()),
        "median_rtf": group["rtf"].median(),
    })


def to_markdown(df):
    """Render a DataFrame as a markdown table (avoids the tabulate dependency)."""
    df = df.reset_index()
    lines = ["| " + " | ".join(map(str, df.columns)) + " |",
             "|" + "---|" * len(df.columns)]
    for row in df.itertuples(index=False):
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def print_summary(df):
    order = ["clean", "noise", "reverb"]

    # Speaker x condition WER matrix, with pooled row/column.
    speakers = sorted(df.speaker.unique())
    matrix = pd.DataFrame({
        c: [corpus_metrics(df[(df.speaker == s) & (df.condition == c)])["wer"] for s in speakers]
           + [corpus_metrics(df[df.condition == c])["wer"]]
        for c in order
    }, index=pd.Index(speakers + ["all"], name="speaker"))
    print("WER (%) by speaker x condition\n")
    print(to_markdown(matrix * 100))

    # Error breakdown per cell.
    detail = df.groupby(["speaker", "condition"]).apply(corpus_metrics, include_groups=False)
    detail = detail.reindex(order, level="condition")
    detail = detail.astype({"clips": int, "ref_words": int, "empty_outputs": int})
    print("\nError breakdown by speaker x condition\n")
    print(to_markdown(detail))

if __name__ == "__main__":
    main()

"""Segment a word-timestamped transcript into per-speaker utterances.

Inputs
------
- diarization: "Speaker, Start, End" lines (header + blank lines allowed), e.g. the
  output of b_diarization_intervention.py or the ground-truth splits file.
- words: Moonshine `--word-timestamps` output, i.e. lines like
  "  Here [0.064s - 0.534s] (conf: 1.00)". Non-matching lines are ignored.

Method
------
1. Each word is assigned to the diarization speaker whose turns overlap it most.
   A word overlapping no turn goes to the nearest turn within --tolerance seconds,
   otherwise to "UNK". Overlapped speech therefore collapses to ONE speaker per word.
2. Consecutive words with the same speaker are joined into an utterance; a new
   utterance also starts when the silence between words exceeds --max-gap.

Output uses the same layout as transcripts.txt:
"Speaker(s), Start Time, End Time, Transcript", grouped by speaker.
"""

import argparse
import re
import string
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path("/home/charlie/asu/Speech_Audio_Proc_IS/personal_artifacts/diarization")

WORD_LINE = re.compile(
    r"^\s+(?P<word>\S+)\s+\[(?P<start>[\d.]+)s\s*-\s*(?P<end>[\d.]+)s\]"
)


@dataclass
class Word:
    text: str
    start: float
    end: float
    speaker: str = "UNK"
    competing: list[str] = field(default_factory=list)  # other overlapping speakers


@dataclass
class Utterance:
    speaker: str
    words: list[Word]

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end


def load_turns(path: Path) -> list[tuple[str, float, float]]:
    turns = []
    for line in path.read_text().splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        speaker, start, end = (f.strip() for f in line.split(",")[:3])
        turns.append((speaker, float(start), float(end)))
    return turns


def load_words(path: Path) -> list[Word]:
    words = []
    for line in path.read_text().splitlines():
        m = WORD_LINE.match(line)
        if m:
            words.append(Word(m["word"], float(m["start"]), float(m["end"])))
    return sorted(words, key=lambda w: w.start)


def assign_speakers(words: list[Word], turns, tolerance: float) -> None:
    for word in words:
        overlap = defaultdict(float)
        for speaker, start, end in turns:
            o = min(word.end, end) - max(word.start, start)
            if o > 0:
                overlap[speaker] += o

        if overlap:
            ranked = sorted(overlap, key=overlap.get, reverse=True)
            word.speaker, word.competing = ranked[0], ranked[1:]
            continue

        # no overlapping turn: fall back to the nearest turn edge
        distance, speaker = min(
            (max(start - word.end, word.start - end), speaker)
            for speaker, start, end in turns
        )
        if distance <= tolerance:
            word.speaker = speaker


def group_utterances(words: list[Word], max_gap: float) -> list[Utterance]:
    utterances: list[Utterance] = []
    for word in words:
        current = utterances[-1] if utterances else None
        if (
            current is not None
            and current.speaker == word.speaker
            and word.start - current.end <= max_gap
        ):
            current.words.append(word)
        else:
            utterances.append(Utterance(word.speaker, [word]))
    return utterances


def normalize(text: str) -> str:
    """Match transcripts.txt style: upper case, no punctuation except apostrophes."""
    keep = string.punctuation.replace("'", "")
    return text.translate(str.maketrans("", "", keep)).upper()


def format_utterances(utterances: list[Utterance], raw: bool) -> str:
    by_speaker = defaultdict(list)
    for u in utterances:
        by_speaker[u.speaker].append(u)

    blocks = []
    for speaker in sorted(by_speaker):
        rows = []
        for u in by_speaker[speaker]:
            text = " ".join(w.text for w in u.words)
            rows.append(
                f"{speaker}, {u.start:.1f}, {u.end:.1f}, "
                f"{text if raw else normalize(text)}"
            )
        blocks.append("\n".join(rows))
    return "Speaker(s), Start Time, End Time, Transcript\n" + "\n\n".join(blocks) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--diarization", type=Path, default=DATA_DIR / "speech_diarization_hypothesis.txt"
    )
    parser.add_argument("--words", type=Path, default=DATA_DIR / "asr_words.txt")
    parser.add_argument(
        "--output", type=Path, default=DATA_DIR / "attributed_transcript.txt"
    )
    parser.add_argument(
        "--max-gap", type=float, default=1.0,
        help="start a new utterance after this much silence (s) within one speaker",
    )
    parser.add_argument(
        "--tolerance", type=float, default=0.25,
        help="max distance (s) to the nearest turn for words outside every turn",
    )
    parser.add_argument(
        "--raw", action="store_true", help="keep ASR casing and punctuation"
    )
    args = parser.parse_args()

    turns = load_turns(args.diarization)
    words = load_words(args.words)
    if not words:
        raise SystemExit(f"No word timestamps found in {args.words}")

    assign_speakers(words, turns, args.tolerance)
    utterances = group_utterances(words, args.max_gap)

    text = format_utterances(utterances, args.raw)
    args.output.write_text(text)

    # chronological view: easier to read against the audio
    print("Chronological:")
    for u in utterances:
        print(f"  [{u.start:6.2f} - {u.end:6.2f}] {u.speaker}: "
              + " ".join(w.text for w in u.words))

    # decisions lost by forcing one speaker per word (relevant to Q4 / exercise C)
    collapsed = [w for w in words if w.competing]
    unassigned = [w for w in words if w.speaker == "UNK"]
    print(f"\n{len(words)} words, {len(utterances)} utterances")
    print(f"{len(collapsed)} words overlapped more than one speaker (kept only the top one)")
    for w in collapsed:
        print(f"  {w.start:6.2f}s {w.text!r}: {w.speaker} over {', '.join(w.competing)}")
    print(f"{len(unassigned)} words fell outside every diarization turn (UNK)")
    for w in unassigned:
        print(f"  {w.start:6.2f}s {w.text!r}")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()

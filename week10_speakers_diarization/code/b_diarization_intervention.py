from collections import defaultdict
from pathlib import Path

import torch
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

DATA_DIR = Path("/home/charlie/asu/Speech_Audio_Proc_IS/personal_artifacts/diarization")
AUDIO = DATA_DIR / "speech_diarization_test.wav"
REFERENCE = DATA_DIR / "speech_diarization_splits.txt"
HYPOTHESIS = DATA_DIR / "speech_diarization_hypothesis.txt"


def load_reference(path: Path) -> Annotation:
    """Parse 'Speaker, Start, End' lines (header and blank lines skipped)."""
    reference = Annotation(uri=AUDIO.stem)
    for line in path.read_text().splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        speaker, start, end = (field.strip() for field in line.split(","))
        reference[Segment(float(start), float(end))] = speaker
    return reference


def format_like_reference(annotation: Annotation) -> str:
    """Same layout as the ground-truth file: grouped by speaker, sorted by start."""
    by_speaker = defaultdict(list)
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        by_speaker[speaker].append(turn)

    blocks = []
    for speaker in sorted(by_speaker):
        turns = sorted(by_speaker[speaker], key=lambda t: t.start)
        blocks.append(
            "\n".join(f"{speaker}, {t.start:.1f}, {t.end:.1f}" for t in turns)
        )
    return "Speaker(s), Start Time, End Time\n" + "\n\n\n".join(blocks) + "\n"


# Community-1 open-source speaker diarization pipeline
pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")

# send pipeline to GPU (when available)
pipeline.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

# apply pretrained pipeline (with optional progress hook)
with ProgressHook() as hook:
    output = pipeline(str(AUDIO), hook=hook, num_speakers=4)

hypothesis = output.speaker_diarization
reference = load_reference(REFERENCE)

# rename SPEAKER_00, SPEAKER_01, ... to the reference letters (A, B, ...) using the
# same optimal mapping DER uses; extra hypothesis speakers keep their SPEAKER_xx name
metric = DiarizationErrorRate()
mapping = metric.optimal_mapping(reference, hypothesis)
hypothesis = hypothesis.rename_labels(mapping=mapping)

text = format_like_reference(hypothesis)
HYPOTHESIS.write_text(text)
print(text)
print(f"Speaker mapping (hypothesis -> reference): {mapping}")
print(f"Wrote {HYPOTHESIS}\n")

# error breakdown for comparison (no collar, overlap included)
details = metric(reference, hypothesis, detailed=True)
total = details["total"]
print(f"DER          {details['diarization error rate']:.1%}")
for name in ("missed detection", "false alarm", "confusion"):
    print(f"{name:<13}{details[name] / total:.1%}  ({details[name]:.2f}s)")

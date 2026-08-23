# Modern Speech Processing and Speech AI

This is a 15-week, repository-centered course for students who have completed a DSP course. The course treats open-source systems as experimental objects: students clone real repositories, use AI to learn their structure, form hypotheses from class concepts, make small controlled changes, and explain the results.

The organizing question is:

> How is information represented in speech, how do machines extract or generate it, and how do we know whether a system works?

## Weekly rhythm

Each week follows the same workflow.

1. **Concept:** lecture, listening examples, and one or two focused readings.
2. **Repository reconnaissance:** clone or update the assigned repository and pin the assigned commit.
3. **AI-assisted code reading:** ask AI to map concepts to code, then verify every material claim with file paths, symbols, tests, or runtime evidence.
4. **Small experiment:** change one meaningful variable and preserve a baseline.
5. **Explanation:** submit the result, a plot or listening example, failure analysis, and an AI-use log.

Students do not submit copies of upstream repositories. They submit a small patch or script, an experiment report, and the exact upstream commit SHA.

## Weekly map

| Week | Topic | Primary repository |
|---|---|---|
| 1 | Speech AI as a system; Git and AI workflow | [Moonshine](https://github.com/moonshine-ai/moonshine) |
| 2 | Production, phonetics, and source-filter intuition | [Parselmouth](https://github.com/YannickJadoul/Parselmouth) |
| 3 | Short-time analysis and representations | [librosa](https://github.com/librosa/librosa) |
| 4 | Pitch, formants, VAD, and segmentation | Moonshine + [Silero VAD](https://github.com/snakers4/silero-vad) |
| 5 | Engineered features, learned embeddings, keyword spotting | [SpeechBrain](https://github.com/speechbrain/speechbrain) |
| 6 | Alignment, sequence models, and CTC | SpeechBrain |
| 7 | Modern ASR and Moonshine architecture | Moonshine + [Whisper](https://github.com/openai/whisper) |
| 8 | WER, robustness, adaptation, and benchmarks | Moonshine |
| 9 | Self-supervised speech representations | [Transformers](https://github.com/huggingface/transformers) |
| 10 | Speaker embeddings and diarization | [pyannote.audio](https://github.com/pyannote/pyannote-audio) |
| 11 | Enhancement, separation, and downstream consequences | SpeechBrain |
| 12 | TTS, text normalization, G2P, and voice generation | Moonshine TTS + [ESPnet](https://github.com/espnet/espnet) |
| 13 | Neural codecs, streaming, and voice agents | [EnCodec](https://github.com/facebookresearch/encodec) + [Moshi](https://github.com/kyutai-labs/moshi) |
| 14 | Fairness, privacy, licensing, and deployment | [ASR Disparities](https://github.com/stanford-policylab/asr-disparities) + Moonshine |
| 15 | Capstone demonstrations | Student-selected pinned repositories |

## Moonshine as the recurring anchor

Moonshine is revisited at increasing levels of depth:

- Week 1: run it and map the system as a black box.
- Week 3: contrast its learned convolutional frontend with hand-designed log-Mel features.
- Week 4: investigate phrase segmentation and VAD.
- Week 7: connect the original encoder-decoder architecture to current inference code.
- Week 8: reproduce and critique its Moonshine-versus-Whisper benchmark.
- Week 12: trace the TTS text-normalization and G2P pipeline.
- Week 13: measure streaming latency and build a small event-driven voice interaction.
- Week 14: audit model licenses, privacy claims, quantization choices, and deployment tradeoffs.

The repository has changed substantially since the original 2024 paper. Before teaching, pin one tested course commit and update all paths against that snapshot.

## Assessment suggestion

- Weekly repository investigations: 30%
- Three synthesis assignments: 20%
- Concept checks and code walkthroughs: 10%
- Capstone proposal, milestones, demonstration, and report: 35%
- Constructive code review: 5%

## Course files

- [AI_DEVELOPMENT_PROTOCOL.md](AI_DEVELOPMENT_PROTOCOL.md): required workflow for using AI without outsourcing understanding.
- [REPOSITORY_POLICY.md](REPOSITORY_POLICY.md): cloning, pinning, licenses, and reproducibility.
- [UPSTREAM_SNAPSHOTS.md](UPSTREAM_SNAPSHOTS.md): research date, verified Moonshine snapshot, and pre-semester pinning checklist.
- [common/templates/EXPERIMENT_REPORT.md](common/templates/EXPERIMENT_REPORT.md): weekly submission template.
- [common/templates/AI_LOG.md](common/templates/AI_LOG.md): short AI-use record.
- Each `weekNN_*` directory contains readings, repository targets, exercises, and deliverables.

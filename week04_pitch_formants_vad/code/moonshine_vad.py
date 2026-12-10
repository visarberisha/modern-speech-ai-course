#!/usr/bin/env python3

"""Moonshine's voice activity detector, without the ASR.

The ``moonshine_voice`` package exposes no standalone VAD symbol: the detector
lives in C++ (``moonshine/core/voice-activity-detector.cpp``) and is only
reachable through ``Transcriber``.  Passing the undocumented C API option
``skip_transcription`` sets the transcriber's model source to NONE, so no
speech-to-text model is loaded and every transcript line is a bare VAD segment:
``start_time`` and ``duration`` come straight from ``VoiceActivitySegment`` and
``text`` is empty.  Because no model is loaded, ``model_path`` is never read.

Usage mirrors the Silero helpers:

    from moonshine_vad import load_vad

    vad = load_vad()
    segments = vad(audio)           # [{"start": s, "end": s, "is_complete": b}, ...]

Times are seconds, not sample indices.
"""

import numpy as np

from moonshine_voice.transcriber import Transcriber


class MoonshineVAD:
    """Moonshine's Silero-backed segmenter, run in VAD-only mode.

    The defaults match ``TranscriberOptions`` in
    ``moonshine/core/transcriber.h`` so this reproduces what Moonshine's ASR
    actually sees.  Every one of them is a knob the comparison can sweep:

    threshold
        Speech probability threshold, applied to the *smoothed* probability.
        0.0 means "always voice", which turns the detector into a plain chunker.
    window_duration
        Length of the moving-average window over per-chunk probabilities, in
        seconds.  This is Moonshine's only anti-toggling mechanism; there is no
        hysteresis and no minimum speech or silence duration.
    hop_size
        Samples per Silero inference call at 16 kHz.  512 is what the model
        expects.
    look_behind_sample_count
        Pre-roll prepended to each segment, in samples at 16 kHz.  8192 is
        512 ms, and it is backdated into the reported start time.
    max_segment_duration
        Long segments are force-closed by fading the probability down.
    """

    def __init__(
        self,
        threshold=0.5,
        window_duration=0.5,
        hop_size=512,
        look_behind_sample_count=8192,
        max_segment_duration=15.0,
        model_path="",
    ):
        self.threshold = threshold
        self.window_duration = window_duration
        self.hop_size = hop_size
        self.look_behind_sample_count = look_behind_sample_count
        self.max_segment_duration = max_segment_duration

        self.transcriber = Transcriber(
            model_path,
            options={
                # Presence of the key is what matters; the value is ignored.
                "skip_transcription": True,
                "vad_threshold": threshold,
                "vad_window_duration": window_duration,
                "vad_hop_size": hop_size,
                "vad_look_behind_sample_count": look_behind_sample_count,
                "vad_max_segment_duration": max_segment_duration,
            },
        )

    def run(self, audio, sample_rate=16000):
        """Return the speech segments as dicts of seconds.

        ``audio`` may be a numpy array, a torch tensor, or a list of floats in
        [-1, 1].  Moonshine resamples to 16 kHz internally, so ``sample_rate``
        only has to describe what is being passed in.
        """
        samples = np.asarray(audio, dtype=np.float32).ravel()
        transcript = self.transcriber.transcribe_without_streaming(
            samples.tolist(), sample_rate
        )
        return [
            {
                "start": line.start_time,
                "end": line.start_time + line.duration,
                "is_complete": bool(line.is_complete),
            }
            for line in transcript.lines
        ]

    def __call__(self, audio, sample_rate=16000):
        return self.run(audio, sample_rate)

    def close(self):
        self.transcriber.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def load_vad(**kwargs):
    """Build a VAD-only Moonshine detector.  Named to match load_silero_vad."""
    return MoonshineVAD(**kwargs)

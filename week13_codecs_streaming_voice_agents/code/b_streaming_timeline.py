"""
### B. Streaming instrumentation
Instrument Moonshine's example flow to log speech start, first partial
transcript, phrase end, final transcript, response start, first synthesized
audio, and completion. Use monotonic timestamps.

Runs the flows from moonshine/examples/python/agent_flow.py ("set up wifi",
"onboard me", "set the timezone") under AgentFlow, and logs every event with
time.monotonic(), in seconds since listening started.

Two input modes:
  --mic         Live microphone and speaker (needs PortAudio:
                `sudo apt install libportaudio2`).
  --wav FILE    Feed a recording through the same streaming transcriber in
                real time, 0.1 s per chunk. TTS is synthesized but not played;
                "playback" is simulated by sleeping for the audio's duration.
                The feed pauses while the assistant talks, as a muted mic would.

Events:
  speech_start      Speech onset in the audio (line start_time mapped to wall time)
  line_started      LineStarted event fired (VAD detected speech)
  first_partial     First LineTextChanged with non-empty text for the line
  phrase_end        Speech offset in the audio (line end mapped to wall time)
  final_transcript  LineCompleted event fired
  response_start    The runner starts speaking a prompt
  first_audio       First synthesized speech audio reaches playback
                    (--wav: first sentence finished synthesizing)
  completion        The prompt finished playing

speech_start and phrase_end come from the transcript's audio timestamps. They
are mapped to wall time using when each audio block was handed to the
transcriber, so they are estimates. The other events are wall-clock times
measured when the code saw them.

Usage:
  python b_streaming_timeline.py --wav dialogue.wav
  python b_streaming_timeline.py --mic
"""

import argparse
import csv
import sys
import threading
import time
import types
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# moonshine_voice imports sounddevice at import time, which fails without the
# PortAudio system library. --wav never opens an audio device, so stand in an
# empty module; --mic checks for it and exits.
try:
    import sounddevice  # noqa: F401
    HAVE_PORTAUDIO = True
except OSError:
    _stub = types.ModuleType("sounddevice")
    _stub.InputStream = _stub.OutputStream = object  # used in type annotations
    sys.modules["sounddevice"] = _stub
    HAVE_PORTAUDIO = False

from moonshine_voice import (
    AgentFlow,
    TextToSpeech,
    Transcriber,
    TranscriptEventListener,
    get_model_for_language,
    get_spelling_model_path,
)
from moonshine_voice.tts import split_say_utterances

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[2] / "moonshine" / "examples" / "python"
sys.path.insert(0, str(EXAMPLES))
from agent_flow import full_onboarding, set_timezone, setup_wifi  # noqa: E402

FEED_RATE = 16000
CHUNK_SECONDS = 0.1


class EventLog:
    """Thread-safe event log with monotonic timestamps relative to t0."""

    def __init__(self) -> None:
        self.t0 = time.monotonic()
        self.rows = []  # (t, event, turn, text)
        self.turn = "-"  # number of the most recent completed user line
        self._turn_numbers = {}  # Moonshine line_id -> 1, 2, 3, ...
        self._lock = threading.Lock()

    def turn_of(self, line_id) -> int:
        return self._turn_numbers.setdefault(line_id, len(self._turn_numbers) + 1)

    def now(self) -> float:
        return time.monotonic() - self.t0

    def log(self, event: str, turn=None, text: str = "", t: float = None) -> None:
        with self._lock:
            t = self.now() if t is None else t
            turn = self.turn if turn is None else turn
            self.rows.append((t, event, turn, text))
            print(f"{t:8.3f}s  turn {turn!s:>2}  {event:<17} {text}", flush=True)


class AudioClock:
    """Maps audio-stream time (seconds of audio fed) to monotonic wall time.

    Wraps a stream's add_audio and records, for each call, the total audio fed
    so far and when the call started. Muted audio is never fed, so it doesn't
    shift the mapping.
    """

    def __init__(self, log: EventLog) -> None:
        self.log = log
        self.marks = []  # (audio_seconds_after_call, wall_time_of_call)
        self.fed = 0.0

    def wrap(self, stream) -> None:
        original = stream.add_audio

        def add_audio(audio_data, sample_rate=FEED_RATE):
            self.fed += len(audio_data) / sample_rate
            self.marks.append((self.fed, self.log.now()))
            return original(audio_data, sample_rate)

        stream.add_audio = add_audio

    def to_wall(self, audio_t: float) -> float:
        # The block containing audio_t ended at audio time `end` and was handed
        # over at wall time `wall`, so audio_t was captured (end - audio_t) earlier.
        for end, wall in self.marks:
            if end >= audio_t:
                return wall - (end - audio_t)
        end, wall = self.marks[-1]
        return wall - (end - audio_t)


class TimelineListener(TranscriptEventListener):
    """Logs transcript events: line start, first partial, completion."""

    def __init__(self, log: EventLog, clock: AudioClock) -> None:
        self.log = log
        self.clock = clock
        self.partial_seen = set()

    def on_line_started(self, event) -> None:
        line = event.line
        turn = self.log.turn_of(line.line_id)
        self.log.log("speech_start", turn=turn, t=self.clock.to_wall(line.start_time))
        self.log.log("line_started", turn=turn)

    def on_line_text_changed(self, event) -> None:
        line = event.line
        if line.line_id not in self.partial_seen and line.text.strip():
            self.partial_seen.add(line.line_id)
            self.log.log("first_partial", turn=self.log.turn_of(line.line_id), text=line.text)

    def on_line_completed(self, event) -> None:
        line = event.line
        turn = self.log.turn_of(line.line_id)
        self.log.log("phrase_end", turn=turn,
                     t=self.clock.to_wall(line.start_time + line.duration))
        self.log.turn = turn
        self.log.log("final_transcript", turn=turn, text=line.text)


def attach_first(stream, listener) -> None:
    """Register listener ahead of AgentFlow's.

    AgentFlow runs the flow, including speaking the reply, synchronously inside
    its LineCompleted handler. A listener behind it would log the final
    transcript only after the reply finished playing.
    """
    stream.add_listener(listener)
    stream._listeners.remove(listener)
    stream._listeners.insert(0, listener)


def instrument_speech(runner: AgentFlow, log: EventLog) -> dict:
    """Wrap the runner's _speak to log response_start and completion.

    Returns a dict whose "first_audio_pending" flag the TTS hooks clear when
    they log first_audio for the current response.
    """
    state = {"first_audio_pending": False}
    original_speak = runner._speak

    def speak(text: str) -> None:
        if not text:
            return original_speak(text)
        state["first_audio_pending"] = True
        log.log("response_start", text=text)
        try:
            original_speak(text)
        finally:
            log.log("completion")

    runner._speak = speak
    return state


def hook_tts_playback(tts: TextToSpeech, log: EventLog, state: dict) -> None:
    """--mic: log first_audio when the first synthesized speech starts playing.

    Beeps share the play queue, so speech items are tagged on the synthesis
    thread and only tagged items count.
    """
    original_synth = tts._synthesize_one
    original_play = tts._play_one

    def synthesize_one(req, np_mod):
        item = original_synth(req, np_mod)
        item._is_speech = True
        return item

    def play_one(item, sd, np_mod):
        if getattr(item, "_is_speech", False) and state["first_audio_pending"]:
            state["first_audio_pending"] = False
            log.log("first_audio")
        return original_play(item, sd, np_mod)

    tts._synthesize_one = synthesize_one
    tts._play_one = play_one


def make_simulated_speaker(tts: TextToSpeech, log: EventLog, state: dict):
    """--wav: synthesize each sentence, then sleep for its duration."""

    def speak(text: str) -> None:
        for sentence in split_say_utterances(text, "en"):
            samples, sr = tts.synthesize(sentence)
            if state["first_audio_pending"]:
                state["first_audio_pending"] = False
                log.log("first_audio")
            time.sleep(len(samples) / sr)

    return speak


def build_runner() -> AgentFlow:
    """Same flows as the example's run_live()."""
    return (
        AgentFlow()
        .language("en")
        .on_progress(lambda f, name: print(f"Loading {name}... {f:.0%}", file=sys.stderr))
        .on_heard(lambda text: None)
        .listen_for("set up wifi", setup_wifi)
        .listen_for("configure wifi", setup_wifi)
        .listen_for("onboard me", full_onboarding)
        .listen_for("set the timezone", set_timezone)
    )


def load_wav_16k_mono(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != FEED_RATE:
        g = np.gcd(sr, FEED_RATE)
        mono = resample_poly(mono, FEED_RATE // g, sr // g).astype(np.float32)
    return mono


def run_wav(wav_path: Path, log: EventLog) -> None:
    model_path, model_arch = get_model_for_language("en")
    transcriber = Transcriber(model_path, model_arch,
                              spelling_model_path=get_spelling_model_path("en"))
    stream = transcriber.get_default_stream()

    tts = TextToSpeech().language("en")
    tts.load()

    runner = build_runner()
    state = instrument_speech(runner, log)
    runner.speak_with(make_simulated_speaker(tts, log, state))
    runner.use_mic_transcriber(stream)
    runner.load()

    clock = AudioClock(log)
    clock.wrap(stream)
    attach_first(stream, TimelineListener(log, clock))

    audio = load_wav_16k_mono(wav_path)
    chunk = int(CHUNK_SECONDS * FEED_RATE)
    print(f"\nFeeding {wav_path.name} ({len(audio) / FEED_RATE:.1f} s) in real time\n",
          file=sys.stderr)
    log.t0 = time.monotonic()
    runner.start_listening()
    for i in range(0, len(audio), chunk):
        # Sleep first so each block is "captured" by the time it is fed.
        time.sleep(CHUNK_SECONDS)
        stream.add_audio(audio[i:i + chunk].tolist(), FEED_RATE)
    runner.stop_listening()  # flushes the last line
    runner.close()
    tts.close()
    transcriber.close()


def run_mic(log: EventLog) -> None:
    if not HAVE_PORTAUDIO:
        sys.exit("--mic needs PortAudio: sudo apt install libportaudio2")
    runner = build_runner()
    state = instrument_speech(runner, log)
    runner.load()
    runner._mic.mic_stream._update_interval = 0.25
    hook_tts_playback(runner._tts, log, state)

    clock = AudioClock(log)
    clock.wrap(runner._mic.mic_stream)
    attach_first(runner._mic.mic_stream, TimelineListener(log, clock))

    print("\nReady. Say 'set the timezone', 'set up wifi' or 'onboard me'. "
          "Ctrl+C to stop.\n", file=sys.stderr)
    log.t0 = time.monotonic()
    runner.start_listening()
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping...", file=sys.stderr)
    finally:
        runner.close()


def summarize(rows) -> list:
    """One row per user line: first time of each event, and key intervals."""
    turns = {}
    for t, event, turn, _ in rows:
        if turn == "-":
            continue
        ev = turns.setdefault(turn, {})
        if event == "completion":
            ev[event] = t  # keep the last completion in the turn
        else:
            ev.setdefault(event, t)

    def d(ev, a, b):
        return ev[b] - ev[a] if a in ev and b in ev else None

    summary = []
    for turn, ev in turns.items():
        summary.append({
            "turn": turn,
            "onset_to_first_partial": d(ev, "speech_start", "first_partial"),
            "phrase_end_to_final": d(ev, "phrase_end", "final_transcript"),
            "final_to_response_start": d(ev, "final_transcript", "response_start"),
            "response_start_to_first_audio": d(ev, "response_start", "first_audio"),
            "phrase_end_to_first_audio": d(ev, "phrase_end", "first_audio"),
            "phrase_end_to_completion": d(ev, "phrase_end", "completion"),
        })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wav", type=Path, help="recorded dialogue to feed in real time")
    source.add_argument("--mic", action="store_true", help="live microphone and speaker")
    parser.add_argument("--out-dir", type=Path, default=HERE / "timeline_outputs")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    log = EventLog()
    if args.mic:
        run_mic(log)
    else:
        run_wav(args.wav, log)

    rows = sorted(log.rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    events_path = args.out_dir / f"events_{stamp}.csv"
    with open(events_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_seconds", "event", "turn", "text"])
        w.writerows((f"{t:.3f}", e, turn, text) for t, e, turn, text in rows)

    summary = summarize(rows)
    summary_path = args.out_dir / f"latency_{stamp}.csv"
    if summary:
        cols = list(summary[0])
        with open(summary_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for row in summary:
                w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v)
                            for k, v in row.items()})
        print("\nLatency per user line (seconds)")
        print(" | ".join(cols))
        for row in summary:
            print(" | ".join(
                f"{row[c]!s:>{len(c)}}" if row[c] is None or c == "turn"
                else f"{row[c]:>{len(c)}.3f}"
                for c in cols))
    print(f"\nWrote {events_path.name} and {summary_path.name} to {args.out_dir}")


if __name__ == "__main__":
    main()

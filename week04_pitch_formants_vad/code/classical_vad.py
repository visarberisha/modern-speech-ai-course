#!/usr/bin/env python3

import argparse
import os

import numpy as np
from scipy.signal.windows import hamming
from scipy.io import wavfile
import matplotlib.pyplot as plt

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute STFT of audio file and plot as spectrogram."
    )

    parser.add_argument(
        "--audio_path",
        help="Absolute path to audio file.",
        required=True
    )
    return parser.parse_args()


class ClassicalVAD:
    """Energy + zero-crossing-rate voice activity detector.

    The analysis parameters live on the instance, so another file can build a
    detector once and reuse it:

        vad = ClassicalVAD()
        result = vad.run("/absolute/path/to/speech.wav")
        result["vad"]        # per-frame speech decisions

    Every stage is also available on its own (load_audio, frame_signal,
    calculate_energy, ...) for callers that want to drive the pipeline
    themselves.
    """

    def __init__(
        self,
        sample_rate=16000,
        window_length=400,
        hop_length=160,
        window_type="rect",
        hp_corner_freq=300,
        lp_corner_freq=3400,
        frame_smoothing_length=10,
        noise_floor_percentile=20,
        energy_low_offset=6.0,
        zcr_gate_offset=3.0,
        energy_high_offset=18.0,
        zcr_thresh=0.25,
    ):
        self.sample_rate = sample_rate
        self.window_length = window_length
        self.hop_length = hop_length
        self.window_type = window_type
        self.hp_corner_freq = hp_corner_freq
        self.lp_corner_freq = lp_corner_freq
        self.frame_smoothing_length = frame_smoothing_length
        self.noise_floor_percentile = noise_floor_percentile
        self.energy_low_offset = energy_low_offset
        self.zcr_gate_offset = zcr_gate_offset
        self.energy_high_offset = energy_high_offset
        self.zcr_thresh = zcr_thresh

    @staticmethod
    def load_audio(path):
        """Return (samples as float array in [-1, 1], sample_rate)."""

        audio_extensions = (".wav", ".mp3")

        # Handle single images file given as path
        if os.path.isfile(path):
            ext = os.path.splitext(path)[1].lower()
            if ext not in audio_extensions:
                 raise ValueError(f"File is not a supported audio type: {ext} is not in {audio_extensions}")
        else:
            raise ValueError(f"File does not exist: {path}")


        print(f"Loading Audio: {path}")
        # read the file (e.g. scipy.io.wavfile or soundfile)
        sr, x = wavfile.read(path)

        # Record the PCM dtype up front: the mono mixdown and the cast below both
        # change it, so checking it later always reports a float type instead
        pcm_dtype = x.dtype

        # if stereo, mix down to mono
        if x.ndim > 1:
            x = x.mean(axis=-1)

        # convert integer PCM to float and normalize
        x = x.astype(np.float32)
        if pcm_dtype == np.int16:
            x /= 32768.0
        elif pcm_dtype == np.int32:
            x /= 2147483648.0

        return x, sr

    @staticmethod
    def resample_audio(audio, orig_sr, target_sr):
        """Resample audio to target sample rate."""
        if orig_sr == target_sr:
            return audio
        else:
            # Use scipy's resample function
            from scipy.signal import resample
            num_samples = int(len(audio) * float(target_sr) / orig_sr)
            resampled_audio = resample(audio, num_samples)
            return resampled_audio

    @staticmethod
    def lp_filter(audio, corner_freq, fs):
        """Apply a low-pass filter to the audio signal."""
        from scipy.signal import butter, filtfilt

        nyquist = 0.5 * fs
        normal_cutoff = corner_freq / nyquist
        b, a = butter(1, normal_cutoff, btype='low', analog=False)
        filtered_audio = filtfilt(b, a, audio)
        return filtered_audio

    @staticmethod
    def hp_filter(audio, corner_freq, fs):
        """Apply a high-pass filter to the audio signal."""
        from scipy.signal import butter, filtfilt

        nyquist = 0.5 * fs
        normal_cutoff = corner_freq / nyquist
        b, a = butter(1, normal_cutoff, btype='high', analog=False)
        filtered_audio = filtfilt(b, a, audio)
        return filtered_audio

    @staticmethod
    def build_window(window_type, window_length):
        """Build a window function of the specified type and length."""
        if window_type == "hann":
            return np.hanning(window_length)
        elif window_type == "hamming":
            return hamming(window_length)
        elif window_type == "rect":
            return np.ones(window_length)
        else:
            raise ValueError(f"Unsupported window type: {window_type}")

    def frame_signal(self, audio, window_length=None, hop_length=None, window_type=None):
        """Slice audio into overlapping frames of shape (n_frames, n_fft)."""
        window_length = self.window_length if window_length is None else window_length
        hop_length = self.hop_length if hop_length is None else hop_length
        window_type = self.window_type if window_type is None else window_type

        # compute n_frames from len(audio), n_fft, hop_length
        n_frames = 1 + (len(audio) - window_length) // hop_length
        window = self.build_window(window_type, window_length)
        frames = []

        for i in range(n_frames):
            start = i * hop_length
            end = start + window_length
            frames.append(audio[start:end] * window)

        return np.stack(frames)

    @staticmethod
    def calculate_energy(frames):
        """Calculate the short-time energy of each frame."""
        energy = np.sum(frames ** 2, axis=1)
        return energy

    @staticmethod
    def calculate_zcr(frames):
        """Calculate the zero-crossing rate (crossings per sample) of each frame."""
        zcr = []
        for f in frames:
            signs = np.sign(f)
            # Treat exact zeros as positive, otherwise one zero sample counts as two crossings
            signs[signs == 0] = 1
            # Compare each sample's sign against the next sample's sign
            crossings = np.count_nonzero(signs[1:] != signs[:-1])
            zcr.append(crossings / (len(f) - 1))

        return np.asarray(zcr)

    # def determine_speech(energy, zcr, frame_smoothing_length, energy_threshold, energy_hysteresis, zcr_threshold, zcr_hysteresis):
    # def determine_speech(energy, zcr, frame_smoothing_length, energy_low_thresh, energy_high_thresh, zcr_thresh):
    def determine_speech(self, energy, zcr, frame_smoothing_length, energy_low_thresh, energy_high_thresh, zcr_gate, zcr_thresh):
        # Smooth around each frame, rather than assigning a window beginning at
        # frame i to frame i.  Keeping the output the same length as the input is
        # important: frame i must still be plotted/returned at frame i's time.
        if frame_smoothing_length < 1:
            raise ValueError("frame_smoothing_length must be at least 1")

        frame_smoothing_length = min(frame_smoothing_length, len(energy))
        left = (frame_smoothing_length - 1) // 2
        right = frame_smoothing_length - 1 - left
        energy_padded = np.pad(energy, (left, right), mode="edge")
        zcr_padded = np.pad(zcr, (left, right), mode="edge")
        smoothed_energy = np.convolve(
            energy_padded, np.ones(frame_smoothing_length) / frame_smoothing_length,
            mode="valid"
        )
        smoothed_zcr = np.convolve(
            zcr_padded, np.ones(frame_smoothing_length) / frame_smoothing_length,
            mode="valid"
        )
        speech_activity = []
        speech = False
        for i in range(len(energy)):
            smoothed_energy_window = smoothed_energy[i]
            smoothed_zcr_window = smoothed_zcr[i]

            # Determine speech presence in window 
            if smoothed_energy_window > energy_high_thresh:
                speech = True                                    # proof
            elif smoothed_energy_window > zcr_gate and smoothed_zcr_window > zcr_thresh:
                speech = True                                    # fricative rescue, below the silence line
            elif smoothed_energy_window < energy_low_thresh:
                speech = False                                   # silence
            else:
                pass                                             # inherit from prior   
            speech_activity.append(speech)

        return speech_activity

    def compute_thresholds(self, edb):
        """Derive the dB-domain decision thresholds from a noise floor estimate."""
        floor = np.percentile(edb, self.noise_floor_percentile)   # noise floor estimate

        energy_low_thresh  = floor + self.energy_low_offset      # below this: silence
        zcr_gate           = floor + self.zcr_gate_offset        # fricatives may start here
        energy_high_thresh = floor + self.energy_high_offset     # above this: definitely speech
        zcr_thresh         = self.zcr_thresh                     # unitless, stays absolute
        print(f"floor={floor:.2f}")
        print(f"energy_low_thresh={energy_low_thresh:.2f}")
        print(f"energy_high_thresh={energy_high_thresh:.2f}")
        print(f"zcr_gate={zcr_gate:.2f}")
        print(f"zcr_thresh={zcr_thresh:.2f}")

        return {
            "floor": floor,
            "energy_low_thresh": energy_low_thresh,
            "zcr_gate": zcr_gate,
            "energy_high_thresh": energy_high_thresh,
            "zcr_thresh": zcr_thresh,
        }

    def preprocess(self, audio, orig_sr):
        """Resample to the analysis rate and band-limit to the speech band."""
        audio = self.resample_audio(audio, orig_sr, self.sample_rate)
        # Remove DC offset
        audio = self.hp_filter(audio, corner_freq=self.hp_corner_freq, fs=self.sample_rate)
        audio = self.lp_filter(audio, self.lp_corner_freq, self.sample_rate)
        return audio

    def run(self, audio_path):
        """Load a file, run the full pipeline, and return every intermediate."""
        audio, og_sr = self.load_audio(audio_path)
        audio = self.preprocess(audio, og_sr)

        frames = self.frame_signal(audio)

        energy = self.calculate_energy(frames)
        zcr = self.calculate_zcr(frames)

        # Determine thresholds
        edb = 10 * np.log10(energy / self.window_length + 1e-12)   # use edb in place of energy
        thresholds = self.compute_thresholds(edb)

        # vad = self.determine_speech(energy, zcr, 10, energy_threshold=2, energy_hysteresis=0, zcr_threshold=0.2, zcr_hysteresis=0)
        # vad = self.determine_speech(energy, zcr, 10, 0.05, 2, 0.1)
        # Apply thresholds to the same dB-scaled energy used to compute them.
        vad = self.determine_speech(
            edb,
            zcr,
            self.frame_smoothing_length,
            thresholds["energy_low_thresh"],
            thresholds["energy_high_thresh"],
            thresholds["zcr_gate"],
            thresholds["zcr_thresh"],
        )

        return {
            "audio": audio,
            "sr": self.sample_rate,
            "frames": frames,
            "energy": energy,
            "edb": edb,
            "zcr": zcr,
            "thresholds": thresholds,
            "vad": vad,
        }

    def plot_energy_zcr(self, audio, energy, zcr, sr=None, hop_length=None):
        # Plot in a stacked graph: audio vs time waveform, energy vs time, and zcr vs time
        sr = self.sample_rate if sr is None else sr
        hop_length = self.hop_length if hop_length is None else hop_length

        audio = np.asarray(audio)
        energy = np.atleast_1d(energy)
        zcr = np.atleast_1d(zcr)

        audio_time = np.arange(len(audio)) / sr
        frame_time_energy = np.arange(len(energy)) * hop_length / sr
        frame_time_zcr = np.arange(len(zcr)) * hop_length / sr

        fig, axes = plt.subplots(3, 1, figsize=(12, 8))

        axes[0].plot(audio_time, audio)
        axes[0].set_title("Audio waveform")
        axes[0].set_ylabel("Amplitude")

        axes[1].plot(frame_time_energy, energy)
        axes[1].set_title("Short-time energy")
        axes[1].set_ylabel("Energy")

        axes[2].plot(frame_time_zcr, zcr)
        axes[2].set_title("Zero-crossing rate")
        axes[2].set_xlabel("Time (s)")
        axes[2].set_ylabel("ZCR")

        fig.tight_layout()
        plt.show()

    def plot_vad(self, audio, energy, zcr, vad, sr=None, hop_length=None):
        # Plot the waveform, frame-level features, and voice activity decision.
        sr = self.sample_rate if sr is None else sr
        hop_length = self.hop_length if hop_length is None else hop_length

        audio = np.asarray(audio)
        energy = np.atleast_1d(energy)
        zcr = np.atleast_1d(zcr)
        vad = np.asarray(vad)

        audio_time = np.arange(len(audio)) / sr
        frame_time_energy = np.arange(len(energy)) * hop_length / sr
        frame_time_zcr = np.arange(len(zcr)) * hop_length / sr
        frame_time_vad = np.arange(len(vad)) * hop_length / sr

        fig, axes = plt.subplots(4, 1, figsize=(12, 10))

        axes[0].plot(audio_time, audio)
        axes[0].set_title("Audio waveform")
        axes[0].set_ylabel("Amplitude")

        axes[1].plot(frame_time_energy, energy)
        axes[1].set_title("Short-time energy")
        axes[1].set_ylabel("Energy")

        axes[2].plot(frame_time_zcr, zcr)
        axes[2].set_title("Zero-crossing rate")
        axes[2].set_ylabel("ZCR")

        axes[3].step(frame_time_vad, vad, where="post")
        axes[3].set_title("Voice activity detection")
        axes[3].set_ylabel("Speech")
        axes[3].set_xlabel("Time (s)")
        axes[3].set_ylim(-0.1, 1.1)

        fig.tight_layout()
        plt.show()


def main():
    args = parse_args()
    detector = ClassicalVAD(
        sample_rate=16000,
        window_length=400,
        hop_length=160,
        window_type="rect",
    )

    result = detector.run(args.audio_path)

    # detector.plot_energy_zcr(result["audio"], result["energy"], result["zcr"])

    detector.plot_vad(result["audio"], result["energy"], result["zcr"], result["vad"])


if __name__ == "__main__":
    main()

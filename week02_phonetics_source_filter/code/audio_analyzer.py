import os

import matplotlib
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")  # must come before pyplot is imported

import parselmouth

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



def draw_spectrogram(spectrogram, dynamic_range=70):
    X, Y = spectrogram.x_grid(), spectrogram.y_grid()
    sg_db = 10 * np.log10(spectrogram.values)
    plt.pcolormesh(X, Y, sg_db, vmin=sg_db.max() - dynamic_range, cmap='afmhot')
    plt.ylim([spectrogram.ymin, spectrogram.ymax])
    plt.xlabel("time [s]")
    plt.ylabel("frequency [Hz]")

def draw_intensity(intensity):
    plt.plot(intensity.xs(), intensity.values.T, linewidth=3, color='w')
    plt.plot(intensity.xs(), intensity.values.T, linewidth=1)
    plt.grid(False)
    plt.ylim(0)
    plt.ylabel("intensity [dB]")

def draw_pitch(pitch):
    # Extract selected pitch contour, and
    # replace unvoiced samples by NaN to not plot
    pitch_values = pitch.selected_array['frequency']
    pitch_values[pitch_values==0] = np.nan
    plt.plot(pitch.xs(), pitch_values, 'o', markersize=5, color='w')
    plt.plot(pitch.xs(), pitch_values, 'o', markersize=2)
    plt.grid(False)
    plt.ylim(0, pitch.ceiling * 0.9)
    plt.ylabel("fundamental frequency [Hz]")


def draw_formants(formant, which=(1, 2), pitch=None, colors=('#00e5ff', '#ffe000')):

    # Extract the time axis from the formant object, and determine which frames are voiced based on the pitch object (if provided). If no pitch is provided, assume all frames are voiced.
    times = formant.xs()
    if pitch is not None:
        voiced = np.array([pitch.get_value_at_time(t) for t in times])
        voiced = ~np.isnan(voiced)
    else:
        # If no pitch object is provided, assume all frames are voiced
        voiced = np.ones(len(times), dtype=bool)

    # Plot each formant with the specifid colors
    for n, color in zip(which, colors):
        values = np.array([formant.get_value_at_time(n, t) for t in times])
        values[~voiced] = np.nan
        plt.plot(times, values, linewidth=3, color='k')
        plt.plot(times, values, linewidth=1.5, color=color, label=f"F{n}")
    plt.grid(False)
    plt.legend(loc='upper right')






sns.set() # Use seaborn's default style to make attractive graphs
plt.rcParams['figure.dpi'] = 100 # Show nicely large images in this notebook

snd = parselmouth.Sound("/home/charlie/asu/Speech_Audio_Proc_IS/personal_artifacts/pecan_pie_crop.wav")
# fmt = parselmouth.Formant()

# Save raw audio samples to a text file
np.savetxt("/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week02_phonetics_source_filter/code/audio_samples.txt", snd.values.T, fmt='%.6f')

# Plot the waveform
plt.figure()
plt.plot(snd.xs(), snd.values.T)
plt.xlim([snd.xmin, snd.xmax])
plt.xlabel("time [s]")
plt.ylabel("amplitude")
plt.savefig("/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week02_phonetics_source_filter/code/waveform.png", bbox_inches="tight")
plt.show()

# Plot the spectrogram with intensity
intensity = snd.to_intensity()
spectrogram = snd.to_spectrogram()
plt.figure()
draw_spectrogram(spectrogram)
plt.twinx()
draw_intensity(intensity)
plt.xlim([snd.xmin, snd.xmax])
plt.savefig("/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week02_phonetics_source_filter/code/intensity.png", bbox_inches="tight")
plt.show()

# Plot the spectrogram with pitch
pitch = snd.to_pitch()
plt.figure()
draw_spectrogram(spectrogram)
plt.twinx()
draw_pitch(pitch)
plt.xlim([snd.xmin, snd.xmax])
plt.savefig("/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week02_phonetics_source_filter/code/pitch.png", bbox_inches="tight")
plt.show()


# --- Spectrogram with F1/F2 overlaid -----------------------------------
formants = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=5000)

plt.figure()
draw_spectrogram(spectrogram)
draw_formants(formants, pitch=pitch)
plt.xlim([snd.xmin, snd.xmax])
plt.savefig("/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week02_phonetics_source_filter/code/formants.png", bbox_inches="tight")
plt.show()

import os

import matplotlib
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")  # must come before pyplot is imported

import parselmouth
from parselmouth.praat import call

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import Audio


sns.set() # Use seaborn's default style to make attractive graphs
plt.rcParams['figure.dpi'] = 100 # Show nicely large images in this notebook

snd = parselmouth.Sound("/home/charlie/asu/Speech_Audio_Proc_IS/personal_artifacts/pecan_pie_crop.wav")

# args: sound, time_step, pitch_floor, pitch_ceiling
manipulation = call(snd, "To Manipulation", 0.01, 75, 300)

pitch_tier = call(manipulation, "Extract pitch tier")

call(pitch_tier, "Multiply frequencies", snd.xmin, snd.xmax, 2)

call([pitch_tier, manipulation], "Replace pitch tier")
sound_octave_up = call(manipulation, "Get resynthesis (overlap-add)")

type(sound_octave_up)

Audio(data=sound_octave_up.values, rate=sound_octave_up.sampling_frequency)
sound_octave_up.save("pecan_pie_octave_up.wav", "WAV")
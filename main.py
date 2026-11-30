#Your file converted to .py @STAN

#TO DO
#Get all functions to the top, create a main run fucntion then call that.
#Import all three different models, then run them
#WHat needs doing after?

%pip install soundfile
%pip install huggingface_hub
%pip install datasets
%pip install librosa 
%pip install torch
%pip install torchcodec
%pip install pedalboard

import soundfile as sf
import IPython
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import pickle
import sklearn
import torch
import torchcodec
from datasets import load_dataset
from datasets import Audio
from os.path import join
import os
from tqdm import tqdm
from pedalboard import Pedalboard, Distortion, Clipping, Bitcrush
from pedalboard.io import AudioFile
import librosa
import random

import knn.py as knn

# This cell is for data loading and inspecting the dataset

# The dataset was already split into test train and val, but we want to do this ourselves
dataset_path = "guitar_jam"

train_files = glob(join(dataset_path, "train", "*.wav"))
test_files = glob(join(dataset_path, "test", "*.wav"))
val_files = glob(join(dataset_path, "val", "*.wav"))

# Combine all file paths into one list
combined_files = train_files + test_files + val_files

# Inspect sample rates 
sample_rates = []

for file_path in combined_files:
    info = sf.info(file_path)
    sample_rates.append(info.samplerate)

print("Unique sample rates:", np.unique(sample_rates))
print("Total number of recordings:", len(combined_files))
print()

# Inspect duration of files

durations = []

for file_path in combined_files:
    info = sf.info(file_path)
    durations.append(info.duration)

print(f"Minimum duration: {np.min(durations):.2f} seconds")
print(f"Maximum duration: {np.max(durations):.2f} seconds")
print(f"Mean duration: {np.mean(durations):.2f} seconds")
print()

plt.hist(durations, bins=30)
plt.xlabel('Length in Seconds')
plt.ylabel('Number of occurrences')

# Audio clips are of varied lengths so we should split to make them the same length

def audio_splitter(audio_array, sample_rate):

    samples_per_clip = int(sample_rate * 5)

    num_clips = len(audio_array) // samples_per_clip

    split_audio = []

    for i in range(num_clips):

        # Calculate starting and ending samples
        start = i * samples_per_clip
        end = start + samples_per_clip

        # Extract audio section
        clip = audio_array[start:end]

        split_audio.append(clip)

    return split_audio

dataset = []
i = 0

for sample in combined_files:
    
    # Load audio
    audio_array, sr = sf.read(sample)

    # Split into 5-second clips
    clips = audio_splitter(audio_array, sr)
    # Keep original file name in case needed
    filename = sample.split(os.sep)[2]

    for clip in clips:
        dataset.append({
            "audio": clip,
            "filename": filename,
            "clip_number": i
        })

        i += 1

print("Total 5-second clips:", len(dataset))  

# Calculate duration of every processed clip
clip_durations = []

for clip in dataset:
    duration = len(clip) / sr
    clip_durations.append(duration)

x = dataset[678]["audio"]
display(IPython.display.Audio(data = x, rate=sr))

def plot_waveform(audio, sr, title) :
    t = np.linspace(0, len(audio)/sr, num=len(audio))
    plt.figure(figsize=(7, 2.5))
    plt.plot(t, audio, linewidth=0.8)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title(f"{title}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

plot_waveform(x, sr, "Clean waveform")

#--------------------------------------------------------
#Part 2

# Experimenting with different distortion techniques and how they effect waveform

# First effect is 'Distortion'
# From testing I would use drive as 30, 40 and 50 for light, medium, heavy distortion
dist_sett = [30, 40, 50]

def distortion_algo:
    distortion = Distortion(drive_db=dist_sett[2])
    
    board = Pedalboard([
        distortion
    ])
    
    distortion_audio = board(x, sr)
    print("Distorted audio")
    display(IPython.display.Audio(distortion_audio, rate=sr))
    
    plot_waveform(distortion_audio, sr, "Distorted waveform")



# The second effect is 'Clipping'
# I would use the threshold as -30, -40, -50

clipping = Clipping(threshold_db=-50)

# Create an effects chain
board = Pedalboard([
    clipping
])

clipped_audio = board(x, sr)
print("Clipped audio")
display(IPython.display.Audio(data = clipped_audio, rate=sr))

plot_waveform(clipped_audio, sr, "Clipped waveform")

# The third effect is 'Bitcrushing'
# I'd use bit depth 7, 5.5, 4 for light, medium, heavy

bitcrushing = Bitcrush(bit_depth=4)

board = Pedalboard([
    bitcrushing
])

bitcrushed_audio = board(x, sr)
print("Bitcrushed audio")
display(IPython.display.Audio(data = bitcrushed_audio, rate=sr))

plot_waveform(bitcrushed_audio, sr, "Bitcrushed Waveform")

# Define different strengths of distortion

# First effect is 'Distortion'

def apply_distortion(x, sr, strength) : 

    if strength == "LIGHT" :
        s = 30
    elif strength == "MEDIUM" :
        s = 40
    elif strength == "HEAVY" :
        s = 50
    
    distortion = Distortion(drive_db=s)

    board = Pedalboard([
        distortion
    ])

    distortion_audio = board(x, sr)

    return distortion_audio


def apply_clipping(x, sr, strength) : 

    if strength == "LIGHT" :
        s = -30
    elif strength == "MEDIUM" :
        s = -40
    elif strength == "HEAVY" :
        s = -50
    
    clipping = Clipping(threshold_db=s)

    # Create an effects chain
    board = Pedalboard([
        clipping
    ])

    clipped_audio = board(x, sr)

    return clipped_audio

    
def apply_bit_crushing(x, sr, strength) : 

    if strength == "LIGHT" :
        s = 7
    elif strength == "MEDIUM" :
        s = 5.5
    elif strength == "HEAVY" :
        s = 4
    
    bitcrushing = Bitcrush(bit_depth=s)

    board = Pedalboard([
        bitcrushing
    ])

    bit_crushed_audio = board(x, sr)
    
    return bit_crushed_audio

#-------------------------------------------------
#PArt 5
# This cell is for splitting the dataset

# Split original clean recordings and add distortion after to avoid data leakage

from sklearn.model_selection import train_test_split

train_data, temp_data = train_test_split(
    dataset,
    test_size=0.30,
    random_state=42,
    shuffle=True
)

val_data, test_data = train_test_split(
    temp_data,
    test_size=0.50,
    random_state=42,
    shuffle=True
)


def apply_distortions(data) :

    distorted_data = []
    algorithm = ["Distortion", "Clipping", "Bitcrushing"]
    strength = ["LIGHT", "MEDIUM", "HEAVY"]  
    l = int(len(data)/2)

    for n in data :
        audio = n["audio"]

        if n["clip_number"]%2 == 0 :
            a = random.choice(algorithm)
            b = random.choice(strength)
    

            if a == "Distortion" :
                distorted_audio = apply_distortion(audio, sr, b)
            elif a == "Clipping" :
                distorted_audio = apply_clipping(audio, sr, b)
            elif a == "Bitcrushing" :
                distorted_audio = apply_bit_crushing(audio, sr, b)
            
            # Store distorted recording
            distorted_data.append({
                "audio": distorted_audio,
                "clip_number": n["clip_number"],
                "filename": n["filename"],
                "label": 1, "dist_type": a,
                "Distortion_str": b
                })
        else :
            distorted_data.append({
                "audio": n["audio"],
                "clip_number": n["clip_number"],
                "filename": n["filename"],
                "label": 0
                })

    return distorted_data


x = apply_distortions(train_data)
#-----------------------------------------
#Part 6

# This cell is for feature extraction
def label_list_create(labels)
    label_list = {}
    count = 0
    for label in labels:
        label_list[label] = count
        count+= 1
    return label_list
# Define function to extract each feature using librosa

def extract_features(x, sr):
    x = np.asarray(x, dtype=np.float32)

    label_map = {'clean':0,'distortion':1}

    centroid = librosa.feature.spectral_centroid(y=x, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=x, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=x, sr=sr, roll_percent=0.85)
    flatness = librosa.feature.spectral_flatness(y=x)
    contrast = librosa.feature.spectral_contrast(y=x, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y=x)
    rms = librosa.feature.rms(y=x)

    # Get mean of features
    features = [
        np.mean(centroid), np.std(centroid),
        np.mean(bandwidth), np.std(bandwidth),
        np.mean(rolloff), np.std(rolloff),
        np.mean(flatness), np.std(flatness),        
        np.mean(contrast), np.std(contrast),
        np.mean(zcr), np.std(zcr),
        np.mean(rms), np.std(rms),        
    ]

    return np.stack(features)

feature_list = []
label_list = []
file_id_list = []

# iterate over the audio array contained in each dictionary of the dataset
for n in tqdm(dataset):

    # Save features to feature_list
    feature_list.append(extract_features(n["audio"], sr))

    num = n["clip_number"]
    file_id_list.append(n["filename"])
    label_list.append(num)

X = np.stack(feature_list)

print(f'X contains {X.shape[0]} data examples, and {X.shape[1]} features')

import pandas as pd

feature_names = [
    'mean_centroid', 'std_centroid',
    'mean_bandwidth', 'std_bandwidth',
    'mean_rolloff', 'std_rolloff',
    'mean_flatness', 'std_flatness',
    'mean_contrast', 'std_contrast',
    'mean_zcr', 'std_zcr',
    'mean_rms', 'std_rms',
]

df = pd.DataFrame(X, columns = feature_names)

df.head()

#--------------------------------------------------
#Part 7
#Run each model




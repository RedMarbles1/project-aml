from pathlib import Path

import soundfile as sf
import IPython
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import pickle
import pandas as pd
import sklearn
import torch
import torchcodec
from datasets import load_from_disk, load_dataset, concatenate_datasets, Audio
from os.path import join
import os

from soundfile import SoundFile
from sympy import false
from tqdm import tqdm
from pedalboard import Pedalboard, Distortion, Clipping, Bitcrush
from pedalboard.io import AudioFile
import librosa
import random
from sklearn.dummy import DummyClassifier
np.random.seed(42)

import logistic_regression as LR
import knn
import cnn
import data_extraction as de
import dummy as dum
STRENGTHS = ["LIGHT", "MEDIUM", "HEAVY"]

#To DO:
#Modularise
#DISPLAY EXAMPLE CLIP: make it a random numebr?



# -------------- This is for data loading and inspecting the dataset

# inspects the data and then returns the whole dataset as 5 second clips

# Splits the dataset into train test and val






# ----------  Scale the data and apply dummy classifier


def run_main():
    dataset = de.prepare_data()
    train_data, val_data, test_data = de.split_train_val_test_data(dataset)
    train_data = de.generate_clips(train_data, 16000)
    test_data = de.generate_clips(test_data, 16000)
    val_data = de.generate_clips(val_data, 16000)

    X_train, y_train, train_ids, train_types, train_strengths, train_mels = de.process_data(train_data, 16000)
    X_val, y_val, val_ids, val_types, val_strengths, val_mels = de.process_data(val_data, 16000)
    X_test, y_test, test_ids, test_types, test_strengths, test_mels  = de.process_data(test_data, 16000)

    de.label_data(train_types, train_strengths)

    print(f'X_train contains {X_train.shape[0]} data examples, and {X_train.shape[1]} features')
    print(f'X_val contains {X_val.shape[0]} data examples, and {X_val.shape[1]} features')
    print(f'X_test contains {X_test.shape[0]} data examples, and {X_test.shape[1]} features')


    plot_features(X_train, y_train, 0, 4, "mean centroid", "mean roll-off")


    feature_names = ['mean_centroid', 'std_centroid','mean_bandwidth', 'std_bandwidth','mean_rolloff', 'std_rolloff','mean_flatness', 'std_flatness','mean_contrast', 'std_contrast','mean_zcr', 'std_zcr','mean_rms', 'std_rms',]
    
    df = pd.DataFrame(X_train, columns = feature_names)
    
    df.head()

    Path("results").mkdir(parents=True, exist_ok=True)
    comparison_rows = []

    for held_out in de.ALGORITHMS:
        train_mask = train_types != held_out
        val_mask = val_types != held_out
        test_mask = (test_types == "Clean") | (test_types == held_out)

        X_train_fold, y_train_fold = X_train[train_mask], y_train[train_mask]
        X_val_fold, y_val_fold = X_val[val_mask], y_val[val_mask]
        X_test_fold, y_test_fold = X_test[test_mask], y_test[test_mask]

        def record_result(name, model, scaler, params, val_score, X_test_input):
            if scaler is not None:
                X_test_input = scaler.transform(X_test_input)
            predictions = model.predict(X_test_input)
            comparison_rows.append({
                "held_out_distortion": held_out,
                "model": name,
                "parameters": str(params),
                "validation_balanced_accuracy": val_score,
                "test_accuracy": sklearn.metrics.accuracy_score(y_test_fold, predictions),
                "test_balanced_accuracy": sklearn.metrics.balanced_accuracy_score(
                    y_test_fold, predictions
                ),
            })

        print(f"\n=== Held out: {held_out} ===")
        for name, run_model in (
            ("dummy", dum.dummy_classifier),
            ("knn", knn.run_knn),
            ("logistic_regression", LR.run_LR),
        ):
            model, scaler, params, val_score = run_model(
                X_train_fold, y_train_fold, X_val_fold, y_val_fold
            )
            record_result(name, model, scaler, params, val_score, X_test_fold)

        model, scaler, params, val_score = cnn.run_cnn(
            train_mels[train_mask], y_train_fold,
            val_mels[val_mask], y_val_fold
        )
        record_result(
            "cnn", model, scaler, params, val_score, test_mels[test_mask]
        )

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv("results/held_out_comparison.csv", index=False)
    print("\nHeld-out distortion results:")
    print(comparison.to_string(index=False))

#put dummy_classifier in it's own file too.



# ------------- This is just experimenting with different distortion techniques and how they effect waveform

# We could also randomise the strength of distortion used, but this would change our approach a lot

# First effect is 'Distortion'
# From testing I would use drive as 30, 40 and 50 for light, medium, heavy distortion

def example_proccessing():

    distortion = Distortion(drive_db=50)
    
    board = Pedalboard([
        distortion
    ])
    
    distortion_audio = board(x, 16000)
    print("Distorted audio")
    IPython.display.Audio(distortion_audio, rate=16000)
    de.plot_waveform(distortion_audio, 16000, "Distorted waveform")
    
    
    
    # The second effect is 'Clipping'
    # I would use the threshold as -30, -40, -50
    
    clipping = Clipping(threshold_db=-50)
    
    # Create an effects chain
    board = Pedalboard([
        clipping
    ])
    
    clipped_audio = board(x, 16000)
    print("Clipped audio")
    display(IPython.display.Audio(data = clipped_audio, rate=16000))
    
    plot_waveform(clipped_audio, 16000, "Clipped waveform")
    
    
    
    # Ive kept bitcrushing in for now so the code runs, but we need to change this to our algorithm
    
    
    # The third effect is 'Bitcrushing'
    # I'd use bit depth 7, 5.5, 4 for light, medium, heavy
    
    bitcrushing = Bitcrush(bit_depth=4)
    
    board = Pedalboard([
        bitcrushing
    ])
    
    bitcrushed_audio = board(x, 16000)
    print("Bitcrushed audio")
    display(IPython.display.Audio(data = bitcrushed_audio, rate=16000))
    
    plot_waveform(bitcrushed_audio, 16000, "Bitcrushed Waveform")
    
    
    
    


# ------------- This defines different strengths of distortion
    
    # First effect is 'Distortion'

def apply_distortion(x, sr, strength) : 
    # Create different strengths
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

    board = Pedalboard([
        clipping
    ])

    clipped_audio = board(x, sr)

    return clipped_audio

    # We need to change this to the new algorithm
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



# ----------- This is for splitting the dataset and adding distortions to dataset

# This needs to be changed as it doesnt take into account the unseen algorithm.
# We just need to split the sample into 4 instead of 3, and decide what size each should be

# Split original clean recordings and add distortion after to avoid data leakage

from sklearn.model_selection import train_test_split

def split_train_val_data():
    train_data, temp_data = train_test_split(dataset,test_size=0.30, random_state=42,shuffle=True)
    val_data, test_data = train_test_split(  temp_data, test_size=0.50,random_state=42,shuffle=True)
    return train_data, val_data, test_data

# this function applies distortion to have the dataset
def apply_distortions(data) :

    distorted_data = []
    algorithm = ["Distortion", "Clipping", "Bitcrushing"]
    strength = ["LIGHT", "MEDIUM", "HEAVY"]  
    l = int(len(data)/2)

    for n in data :
        audio = n["audio"]
        # select half the dataset to apply distortion to
        # if we want to change the amount of smaples we distort, change it here
        if n["clip_number"]%2 == 0 :
            a = random.choice(algorithm)
            b = random.choice(strength)
            # This method could do with changing
            # it gives a random chance, which gives close but different amounts of each class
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
                "dist_strength": b
                })
            # Store undistorted recording
        else :
            distorted_data.append({
                "audio": n["audio"],
                "clip_number": n["clip_number"],
                "filename": n["filename"],
                "label": 0
                })

    return distorted_data

# apply distortions to train val and test data


# this last part is just to illustrate that the way the function chooses what class of distortion to apply needs changing
# we can delete this once its done


def label_data(train_data):
    distort = 0
    clip= 0
    butt = 0
    heavy = 0
    medium = 0
    light = 0
    
    for i in train_data :
        if i["label"] == 1 :
            if i["dist_strength"] == "HEAVY" :
                heavy += 1
            elif i["dist_strength"] == "MEDIUM" :
                medium += 1
            elif i["dist_strength"] == "LIGHT" :
                light += 1
        else :
            pass
        if i["label"] == 1 :
            if i["dist_type"] == "Distortion" :
                distort += 1
            elif i["dist_type"] == "Clipping" :
                clip += 1
            elif i["dist_type"] == "Bitcrushing" :
                butt += 1
        else : 
            pass
    print(f"instances of heavy: {heavy}")
    print(f"instances of medium: {medium}")
    print(f"instances of light: {light}")
    print(f"instances distortion: {distort}")
    print(f"instances of clipping: {clip}")
    print(f"instances of bitcrushing: {butt}")
    
    return [distort, clip, butt, heavy, medium, light]

# ---------- This does the feature extraction

# Define function to extract each feature using librosa

def extract_features(x, sr):
    x = np.asarray(x, dtype=np.float32)

    centroid = librosa.feature.spectral_centroid(y=x, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=x, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=x, sr=sr, roll_percent=0.85)
    flatness = librosa.feature.spectral_flatness(y=x)
    contrast = librosa.feature.spectral_contrast(y=x, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y=x)
    rms = librosa.feature.rms(y=x)

    # Get mean and standard deviation of features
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

# iterate over the audio array contained in each dictionary of the dataset

def process_data(data, sr):

    feature_list = []
    label_list = []
    file_id_list = []

    for n in tqdm(data):
        # Extract audio features
        features = extract_features(n["audio"], sr)
        feature_list.append(features)

        # Store labels and filenames
        label_list.append(n["label"])
        file_id_list.append(n["filename"])

    # Convert features into numpy array
    X = np.stack(feature_list)

    return X, label_list, file_id_list





# this is just a function to plot the features of distorted against undistorted
# we can use this where relevant to investigate which features are important

def plot_features(X_train, y_train, feature_x, feature_y,
                  xlabel, ylabel):
    # convert labels into a numpy array
    y_train = np.array(y_train)

    # Seperate the two classes
    class_1 = X_train[y_train == 0]
    class_2 = X_train[y_train == 1]

    plt.figure(figsize=(6, 4))

    plt.scatter(class_1[:, feature_x], class_1[:, feature_y],
                label="Undistorted")

    plt.scatter(class_2[:, feature_x], class_2[:, feature_y],
                label="Distorted")

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    plt.grid()
    plt.legend()
    plt.show()

if __name__ == "__main__":
    run_main()


    

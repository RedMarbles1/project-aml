import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from os.path import join
import os
from tqdm import tqdm
from pedalboard import Pedalboard, Distortion, Clipping
import librosa


TARGET_SR = 16000
ALGORITHMS = ["Clipping", "Distortion", "Asymmetric"]
STRENGTHS = ["LIGHT", "MEDIUM", "HEAVY"]
FEATURE_NAMES = ["mean_centroid","std_centroid","mean_bandwidth", "std_bandwidth","mean_rolloff","std_rolloff","mean_flatness","std_flatness","mean_contrast","std_contrast","mean_zcr","std_zcr","mean_rms","std_rms"]



# The dataset was already split into test train and val, but we want to do this ourselves
def get_data():
    dataset_path = "guitar_jam"

    train_files = glob(join(dataset_path, "train", "*.wav"))
    test_files = glob(join(dataset_path, "test", "*.wav"))
    val_files = glob(join(dataset_path, "val", "*.wav"))

    # Combine all file paths into one list
    combined_files = sorted(train_files + test_files + val_files)
    return combined_files

def inspect_data(combined_files):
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


    plt.figure()
    plt.hist(durations, bins=30)
    plt.xlabel('Length in Seconds')
    plt.ylabel('Number of occurrences')
    plt.savefig("results/duration_histogram.png")
    plt.close()
    
    # Audio clips are of varied lengths so we should split to make them the same length



def audio_splitter(audio_array, sample_rate):

    samples_per_clip = int(sample_rate * 4.9)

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


def split_audio(combined_files):
    dataset = []
    i = 0
    
    for sample in combined_files:
    
        # Load audio
        audio_array, sr = sf.read(sample)
    
        if audio_array.ndim == 2:  # Convert stereo to mono
            audio_array = audio_array.mean(axis=1) 
        audio_array = audio_array - np.mean(audio_array) # Remove DC offset
        audio_array = audio_array / np.max(np.abs(audio_array)) # Peak normalise

        # Split into 5-second clips
        clips = audio_splitter(audio_array, sr)

        # Keep original file name in case needed
        filename = os.path.basename(sample)
    
        for clip in clips:
            if np.sqrt(np.mean(clip**2)) < 10 ** (-50/20): # Skips clip if it is quieter than -50 decibels (RMS)
                continue
            dataset.append({
                "audio": clip,
                "filename": filename,
                "clip_number": i
            })
    
            i += 1

    # Calculate duration of every processed clip
    clip_durations = []

    for clip in dataset:
        duration = len(clip["audio"]) / sr
        clip_durations.append(duration)
        
    print("Total 5-second clips:", len(dataset))  

    return dataset, clip_durations, sr
    
def plot_waveform(audio, sr, title) :
    t = np.linspace(0, len(audio)/sr, num=len(audio))
    plt.figure(figsize=(7, 2.5))
    plt.plot(t, audio, linewidth=0.8)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title(f"{title}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"results/{title}.png")
    plt.close()
    

# ------------- This is just experimenting with different distortion techniques and how they effect waveform

# We could also randomise the strength of distortion used, but this would change our approach a lot

# First effect is 'Distortion'
def example_processing(x,sr):

    distortion = Distortion(drive_db=30)
    
    board = Pedalboard([
        distortion
    ])
    
    distortion_audio = board(x, sr)
    print("Distorted audio")
        
    plot_waveform(distortion_audio, sr, "Distorted waveform")
    
    
    
    
    clipping = Clipping(threshold_db=-30)
    
    # Create an effects chain
    board = Pedalboard([
        clipping
    ])
    
    clipped_audio = board(x, sr)
    print("Clipped audio")
    
    plot_waveform(clipped_audio, sr, "Clipped waveform")
    asymmetric_audio = apply_asymmetric(x, sr, "HEAVY")
    print("Asymmetric audio")

    plot_waveform(asymmetric_audio, sr, "Asymmetric waveform")

    # Listening examples
    for n in apply_distortions([{"audio": x, "clip_number": 0, "filename": "example"}], sr):
        sf.write("results/" + n["dist_type"] + "_" + n["dist_strength"] + ".wav", n["audio"], TARGET_SR)
    
    
    


# ------------- This defines different strengths of distortion
    
    # First effect is 'Distortion'

def apply_distortion(x, sr, strength) : 
    # Create different strengths
    if strength == "LIGHT" :
        s = 10
    elif strength == "MEDIUM" :
        s = 20
    elif strength == "HEAVY" :
        s = 30

    distortion = Distortion(drive_db=s)

    board = Pedalboard([
        distortion
    ])

    distortion_audio = board(x, sr)

    return distortion_audio


def apply_clipping(x, sr, strength) : 

    if strength == "LIGHT" :
        s = -10
    elif strength == "MEDIUM" :
        s = -20
    elif strength == "HEAVY" :
        s = -30

    clipping = Clipping(threshold_db=s)

    board = Pedalboard([
        clipping
    ])

    clipped_audio = board(x, sr)

    return clipped_audio


def apply_asymmetric(x, sr, strength) : 

    # Creates asymmetric waveshaping which is essentially distortion where positive and negative peaks are treated differently
    if strength == "LIGHT" :
        s = 10
    elif strength == "MEDIUM" :
        s = 20
    elif strength == "HEAVY" :
        s = 30

    drive = 10 ** (s/20)

    asymmetric_audio = np.where(x >= 0, np.tanh(drive * x), np.tanh(0.6 * drive * x))
    asymmetric_audio = asymmetric_audio - np.mean(asymmetric_audio) # Remove DC offset
    return asymmetric_audio

# ----------- This is for splitting the dataset and adding distortions to dataset

# We just need to split the sample into 4 instead of 3, and decide what size each should be

# Split original clean recordings and add distortion after to avoid data leakage

from sklearn.model_selection import train_test_split

def split_train_val_data(combined_files):
    train_data, temp_data = train_test_split(combined_files,test_size=0.30, random_state=42,shuffle=True)
    val_data, test_data = train_test_split(  temp_data, test_size=0.50,random_state=42,shuffle=True)
    return train_data, val_data, test_data

def rms_match(distorted, clean):
    return distorted * np.sqrt(np.mean(clean ** 2)) / np.sqrt(np.mean(distorted ** 2))

# this function applies distortion to have the dataset
def apply_distortions(data, sr) :

    distorted_data = []
    algorithm = ["Distortion", "Clipping", "Asymmetric"]
    strength = ["LIGHT", "MEDIUM", "HEAVY"]  
    l = int(len(data)/2)

    for n in data :
        audio = n["audio"]
        clean_audio = librosa.resample(audio, orig_sr = sr, target_sr = TARGET_SR)

        # Store undistorted recording    
        distorted_data.append({
                "audio": clean_audio,
                "clip_number": n["clip_number"],
                "filename": n["filename"],
                "label": 0, "dist_type": "Clean",
                "dist_strength": "NONE"
                })

        for a in algorithm:
            for b in strength:
                if a == "Distortion":
                    distorted_audio = apply_distortion(audio,sr,b)
                elif a == "Clipping":
                    distorted_audio = apply_clipping(audio, sr, b)
                elif a == "Asymmetric":
                    distorted_audio = apply_asymmetric(audio, sr, b)

                distorted_audio = librosa.resample(distorted_audio, orig_sr=sr, target_sr=TARGET_SR)
                distorted_audio = rms_match(distorted_audio, clean_audio)

                # Store distorted recording
                distorted_data.append({
                    "audio": distorted_audio,
                    "clip_number": n["clip_number"],
                    "filename": n["filename"],
                    "label": 1, "dist_type": a,
                    "dist_strength": b
                    })

    return distorted_data

# apply distortions to train val and test data






def label_data(dist_types, dist_strengths):
    train_data = [{"label": int(t != "Clean"), "dist_type": t, "dist_strength": st}
                  for t, st in zip(dist_types, dist_strengths)]
    distort = 0
    clip= 0
    butt = 0
    heavy = 0
    medium = 0
    light = 0
    clean = 0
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
            elif i["dist_type"] == "Asymmetric" :
                butt += 1
        else :
            clean += 1 

    print(f"instances of heavy: {heavy}")
    print(f"instances of medium: {medium}")
    print(f"instances of light: {light}")
    print(f"instances distortion: {distort}")
    print(f"instances of clipping: {clip}")
    print(f"instances of asymmetric: {butt}")
    print(f"instances of clean: {clean}")
    
    return [distort, clip, butt, heavy, medium, light, clean]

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

def extract_mel(x, sr):
    mel = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=1024, hop_length=512, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80)
    return ((mel_db + 80) / 80)

# iterate over the audio array contained in each dictionary of the dataset

def process_data(data, sr):

    feature_list = []
    label_list = []
    file_id_list = []
    type_list = []
    strength_list = []
    mel_list = []

    for clip in tqdm(data):
        for n in apply_distortions([clip], sr):

            # Extract audio features
            features = extract_features(n["audio"], TARGET_SR)
            feature_list.append(features)
            mel_list.append(extract_mel(n["audio"], TARGET_SR))

            # Store labels and filenames
            label_list.append(n["label"])
            file_id_list.append(n["filename"])
            type_list.append(n["dist_type"])
            strength_list.append(n["dist_strength"])

    # Convert features into numpy array
    X = np.stack(feature_list)

    return X, np.array(label_list), np.array(file_id_list), np.array(type_list), np.array(strength_list), np.stack(mel_list)

# process all the data!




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
    plt.savefig(f"results/{xlabel}_vs_{ylabel}.png")
    plt.close()


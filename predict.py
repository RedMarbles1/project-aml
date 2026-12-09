import sys
import pickle
import numpy as np
import soundfile as sf
import librosa
import data_extraction as de

# predict.py - runs our final model on any audio file and says if it's clean or distorted
# The brief says we need code that loads data from a file and does inference with our final model, this is that.
# Usage: python predict.py some_recording.wav



saved = pickle.load(open("results/final_model.pkl", "rb"))
name, model, scaler = saved["name"], saved["model"], saved["scaler"]

# Same preprocessing as the training data: mono, 16 kHz, DC removed, peak normalised, 5 s clips
audio, sr = sf.read(sys.argv[1])
if audio.ndim == 2:
    audio = audio.mean(axis=1)
audio = librosa.resample(audio, orig_sr=sr, target_sr=de.TARGET_SR)
audio = audio - np.mean(audio)
audio = audio / np.max(np.abs(audio))
clips = de.generate_clips([{"audio": audio, "filename": sys.argv[1]}], de.TARGET_SR)

predictions = []
for clip in clips:
    if name == "cnn":
        x = de.extract_mel(clip["audio"], de.TARGET_SR)   # (1, 64, T)
    else:
        x = de.extract_features(clip["audio"], de.TARGET_SR).reshape(1, -1)
        if scaler is not None:
            x = scaler.transform(x)
    predictions.append(model.predict(x)[0])

print("Model:", saved["name"])
print(sum(predictions), "of", len(predictions), "clips predicted distorted")
print("Verdict:", "DISTORTED" if np.mean(predictions) >= 0.5 else "CLEAN")
# Stress test for the lecturer's feedback; how do the trained models react to audio they were never built for?
# Run after main.py Uses the same test recordings as main.py (same seed).
import pickle
import numpy as np
import pandas as pd
import librosa
from pedalboard import Pedalboard, Compressor, LowpassFilter, Bitcrush, Clipping
import data_extraction as de

dataset = de.prepare_data()
train_data, val_data, test_data = de.split_train_val_test_data(dataset)
test_data = de.generate_clips(test_data, de.TARGET_SR)
sr = de.TARGET_SR

effects = {
    "Low-pass filter (not distortion: removes high frequencies)": LowpassFilter(cutoff_frequency_hz=2000),
    "Compressor (not distortion: evens out loud and quiet parts)": Compressor(threshold_db=-20, ratio=4),
    "Bitcrush (distortion type never seen in training)": Bitcrush(bit_depth=6),
    "Mild clipping at -3 dB (recording level set slightly too high)": Clipping(threshold_db=-3),
}

rows = []
for effect_name, effect in effects.items():
    X = []
    for clip in test_data:
        clean = clip["audio"]
        up = librosa.resample(clean, orig_sr=sr, target_sr=4 * sr)          # same 4x oversampling as training
        y = Pedalboard([effect])(up.astype(np.float32), 4 * sr)
        y = librosa.resample(y, orig_sr=4 * sr, target_sr=sr)
        y = de.rms_match(y, clean)                                            # same loudness (RMS) as the clean clip
        X.append(de.extract_features(y, sr))
    X = np.array(X)

    for held_out in ["Clipping", "Distortion", "Asymmetric", "None"]:
        models = pickle.load(open(f"results/models_heldout_{held_out}.pkl", "rb"))
        for name, (model, scaler, param, val_score) in models.items():
            pred = model.predict(scaler.transform(X))
            rows.append({"effect": effect_name, "held_out": held_out, "model": name,
                         "percent_predicted_distorted": 100 * pred.mean()})

results = pd.DataFrame(rows)
results.to_csv("results/stress_test.csv", index=False)
print(results.pivot_table(index="effect", columns="model", values="percent_predicted_distorted").round(1))
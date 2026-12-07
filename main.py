from pathlib import Path
import IPython
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.metrics import ConfusionMatrixDisplay
from tqdm import tqdm
from pedalboard import Pedalboard, Distortion, Clipping, Bitcrush
import librosa
import random
np.random.seed(42)

import logistic_regression as LR
import knn
import cnn
import data_extraction as de
import dummy as dum
STRENGTHS = ["LIGHT", "MEDIUM", "HEAVY"]
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

#To DO:
#Modularise
#DISPLAY EXAMPLE CLIP: make it a random numebr?



# -------------- This is for data loading and inspecting the dataset

# inspects the data and then returns the whole dataset as 5 second clips

# Splits the dataset into train test and val


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=300)
    plt.close(fig)

def plot_feature_distributions(X, y, feature_names):
    y = np.asarray(y)
    fig, axes = plt.subplots(4, 4, figsize=(14, 12))
    for i, ax in enumerate(axes.flat):
        if i >= len(feature_names):
            ax.axis("off"); continue
        ax.boxplot([X[y == 0, i], X[y == 1, i]])
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["clean", "distorted"])
        ax.set_title(feature_names[i])
        ax.grid(alpha=0.3)
    save(fig, "feature_boxplots.png")

def plot_correlation(X, feature_names):
    corr = pd.DataFrame(X, columns=feature_names).corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im)
    ax.set_xticks(range(len(feature_names))); ax.set_xticklabels(feature_names, rotation=90)
    ax.set_yticks(range(len(feature_names))); ax.set_yticklabels(feature_names)
    save(fig, "feature_correlation.png")

def plot_class_counts(types, strengths):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    pd.Series(types).value_counts().plot.bar(ax=axes[0], title="clips per distortion type")
    pd.Series(strengths).value_counts().plot.bar(ax=axes[1], title="clips per strength")
    axes[0].set_ylabel("count")
    save(fig, "class_distribution.png")

def plot_confusion(y_true, y_pred, name, held_out):
    plt.title(f"Confusion Matrix for {name} with {held_out} held out")
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["clean", "distorted"],
        cmap="Blues", ax=ax)
    save(fig, f"confusion_{name}_{held_out}.png")

def plot_mel_examples(mels, types, strengths):
    rows = ["Clean", "Distortion", "Clipping", "Asymmetric"]
    cols = ["NONE", "LIGHT", "MEDIUM", "HEAVY"]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(12, 8))
    for r, t in enumerate(rows):
        for c, st in enumerate(cols):
            ax = axes[r, c]
            ax.axis("off")
            idx = np.where((types == t) & (strengths == st))[0]
            if len(idx):
                ax.imshow(mels[idx[0]], origin="lower", aspect="auto", cmap="magma")
            ax.set_title(f"{t} / {st}", fontsize=8)
    save(fig, "mel_examples.png")

def plot_strength_breakdown(strength_rows):
    strength_df = pd.DataFrame(strength_rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, (held_out, sub) in zip(axes, strength_df.groupby("held_out_distortion")):
        for model_name, m in sub.groupby("model"):
            m = m.sort_values("strength")
            ax.plot(m.strength, m.balanced_accuracy, marker="o", label=model_name)
        ax.set_title(f"held out: {held_out}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("balanced accuracy")
    axes[0].legend(fontsize=8)
    save(fig, "strength_breakdown.png")

# This is the function from one of the old main.py files adapted to work here so we get graphs
def plot_distortion_examples(examples):

    clean = next(e["audio"] for e in examples if e["dist_type"] == "Clean")
    lookup = {(e["dist_type"], e["dist_strength"]): e["audio"]
              for e in examples if e["dist_type"] != "Clean"}

    # Find the loudest 0.08-second section of the clean audio.
    window = int(0.08 * 16000)
    best_start = 0
    best_rms = 0

    for start in range(0, len(clean) - window, window // 4):
        section = clean[start:start + window]
        rms = np.sqrt(np.mean(section ** 2))
        if rms > best_rms:
            best_rms = rms
            best_start = start

    end = best_start + window
    time = np.arange(window) / 16000
    clean_section = clean[best_start:end]

    # Use the same amplitude scale for all nine graphs (clean included).
    amplitude_limit = max(
        np.max(np.abs(clean_section)),
        max(np.max(np.abs(audio[best_start:end])) for audio in lookup.values()),
    )

    grid = [(a, s) for a in ("Distortion", "Clipping", "Asymmetric")
            for s in ("LIGHT", "MEDIUM", "HEAVY") if (a, s) in lookup]

    plt.figure(figsize=(12, 8))

    for i, (algorithm, strength) in enumerate(grid):
        audio = lookup[(algorithm, strength)]

        plt.subplot(3, 3, i + 1)
        plt.plot(time, clean_section, label="Clean")
        plt.plot(time, audio[best_start:end], label="Distorted")
        plt.title(f"{algorithm} - {strength}")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Amplitude")
        plt.ylim(-amplitude_limit, amplitude_limit)

        if i == 0:
            plt.legend()

    plt.tight_layout()

    # Save the graph as well as displaying it.
    Path("results").mkdir(parents=True, exist_ok=True)
    plt.savefig("results/distortion_comparison.png", dpi=300)

# ----------  Scale the data and apply dummy classifier


def run_main():
    dataset = de.prepare_data()
    train_data, val_data, test_data = de.split_train_val_test_data(dataset)
    train_data = de.generate_clips(train_data, 16000)
    test_data = de.generate_clips(test_data, 16000)
    val_data = de.generate_clips(val_data, 16000)

    clip = train_data[0]  # one 5-second clip dict
    examples = de.apply_distortions([clip], 16000)
    plot_distortion_examples(examples)

    X_train, y_train, train_ids, train_types, train_strengths, train_mels = de.process_data(train_data, 16000)
    X_val, y_val, val_ids, val_types, val_strengths, val_mels = de.process_data(val_data, 16000)
    X_test, y_test, test_ids, test_types, test_strengths, test_mels  = de.process_data(test_data, 16000)

    de.label_data(train_types, train_strengths)

    print(f'X_train contains {X_train.shape[0]} data examples, and {X_train.shape[1]} features')
    print(f'X_val contains {X_val.shape[0]} data examples, and {X_val.shape[1]} features')
    print(f'X_test contains {X_test.shape[0]} data examples, and {X_test.shape[1]} features')


    plot_features(X_train, y_train, 0, 4, "mean centroid", "mean roll-off")


    feature_names = ['mean_centroid', 'std_centroid','mean_bandwidth', 'std_bandwidth','mean_rolloff', 'std_rolloff','mean_flatness', 'std_flatness','mean_contrast', 'std_contrast','mean_zcr', 'std_zcr','mean_rms', 'std_rms',]

    plot_feature_distributions(X_train, y_train, feature_names)
    plot_correlation(X_train, feature_names)
    plot_class_counts(train_types, train_strengths)
    df = pd.DataFrame(X_train, columns = feature_names)
    
    df.head()
    comparison_rows = []
    strength_rows = []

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
                ),})
            strengths = test_strengths[test_mask]  # <-- add
            for s in ("LIGHT", "MEDIUM", "HEAVY"):
                mask = (strengths == s) | (strengths == "NONE")
                if len(np.unique(y_test_fold[mask])) < 2:
                    continue
                strength_rows.append({
                    "held_out_distortion": held_out,
                    "model": name,
                    "strength": s,
                    "balanced_accuracy": sklearn.metrics.balanced_accuracy_score(
                        y_test_fold[mask], predictions[mask]),
                })
            plot_confusion(y_test_fold, predictions, name, held_out)

        classical_models = (("dummy", dum.dummy_classifier), ("knn", knn.run_knn), ("logistic_regression", LR.run_LR))

        print(f"Held out: {held_out}")
        for name, run_model in classical_models:
            model, scaler, params, val_score = run_model(
                X_train_fold, y_train_fold, X_val_fold, y_val_fold
            )
            record_result(name, model, scaler, params, val_score, X_test_fold)

        model, scaler, params, val_score = cnn.run_cnn(
            train_mels[train_mask], y_train_fold,
            val_mels[val_mask], y_val_fold, held_out
        )
        record_result(
            "cnn", model, scaler, params, val_score, test_mels[test_mask]
        )

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv("results/held_out_comparison.csv", index=False)
    pivot = comparison.pivot(index="held_out_distortion", columns="model", values="validation_balanced_accuracy")
    ax = pivot.plot.bar(figsize=(10, 4), alpha=0.85)
    ax.set_ylabel("Test balanced accuracy")
    ax.set_xlabel("Held out distortion")
    ax.grid(axis="y", alpha=0.3)
    save(ax.figure, "model_comparison.png")

    plot_strength_breakdown(strength_rows)
    print("\nHeld-out distortion results:")
    print(comparison.to_string(index=False))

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


    

import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.metrics import ConfusionMatrixDisplay
np.random.seed(42)
import pickle
import logistic_regression as LR
import knn
import cnn
import data_extraction as de
import dummy as dum

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

# Determines if the dataset preparation for model training should be done, or should the saved datasets from a previous
# run be used.
USE_SAVED_SETS=False

# Functions for the various types of plots generated

def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=300)
    plt.close(fig)

def plot_feature_distributions(X, y, feature_names, train_types):
    y = np.asarray(y)
    for dist_type in de.ALGORITHMS:
        train_mask = train_types == dist_type
        fig, axes = plt.subplots(4, 4, figsize=(14, 12))
        for i, ax in enumerate(axes.flat):
            if i >= len(feature_names):
                ax.axis("off"); continue
            ax.boxplot([X[y == 0, i], X[train_mask, i]])
            ax.set_xticks([1, 2])
            ax.set_xticklabels(["clean", dist_type])
            ax.set_title(feature_names[i])
            ax.set_ylabel(feature_names[i])
            ax.grid(alpha=0.3)
        save(fig, f"feature_boxplots_{dist_type}.png")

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

def plot_confusion(y_true, y_pred, name, held_out, subset):

    fig, ax = plt.subplots(figsize=(4, 3.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["clean", "distorted"],
        cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix for {name} with {held_out} held out ({subset})")
    save(fig, f"confusion_{name}_{held_out}_{subset}.png")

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
    window = int(0.04 * 16000)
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
    plt.close()

# External evaluation
def evaluate_ext(models, X_ext, y_ext, ext_mels, ext_ids):
    rows = []
    file_rows = []
    for (held_out, name), (model, scaler) in models.items():
        if name == "cnn":
            X_in = ext_mels
        else:
            X_in = X_ext if scaler is None else scaler.transform(X_ext)
        preds = model.predict(X_in)
        tn, fp, fn, tp = sklearn.metrics.confusion_matrix(y_ext, preds, labels=[0, 1]).ravel()
        rows.append({
            "held_out_distortion": held_out,
            "model": name,
            "ext_accuracy": sklearn.metrics.accuracy_score(y_ext, preds),
            "ext_balanced_accuracy": sklearn.metrics.balanced_accuracy_score(y_ext, preds),
            "recall_distorted": tp / (tp + fn),
            "false_positive_rate": fp / (fp + tn),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })
        # Failure analysis: % of each recording's clips predicted distorted
        for f in np.unique(ext_ids):
            file_rows.append({"held_out_distortion": held_out, "model": name, "file": f,
                              "true_label": int(y_ext[ext_ids == f][0]),
                              "percent_predicted_distorted": 100 * np.mean(preds[ext_ids == f])})
    pd.DataFrame(file_rows).to_csv("results/ext_per_file.csv", index=False)
    return pd.DataFrame(rows)

def run_main():
    if USE_SAVED_SETS == False:
        dataset = de.prepare_data()
        train_data, val_data, test_data = de.split_train_val_test_data(dataset)
        train_data = de.generate_clips(train_data, 16000)
        test_data = de.generate_clips(test_data, 16000)
        val_data = de.generate_clips(val_data, 16000)
        de.example_processing(test_data[0]["audio"], 16000)

        clip = train_data[0]  # one 5-second clip dict
        examples = de.apply_distortions([clip], 16000)
        plot_distortion_examples(examples)

        X_train, y_train, train_ids, train_types, train_strengths, train_mels = de.process_data(train_data, 16000)
        X_val, y_val, val_ids, val_types, val_strengths, val_mels = de.process_data(val_data, 16000)
        X_test, y_test, test_ids, test_types, test_strengths, test_mels  = de.process_data(test_data, 16000)

        if (os.path.exists("train_sets.pkl") and os.path.exists("val_sets.pkl") and os.path.exists("test_sets.pkl")) == False:
            pickle.dump((X_train, y_train, train_ids, train_types, train_strengths, train_mels), open("train_sets.pkl", "wb"))
            pickle.dump((X_val, y_val, val_ids, val_types, val_strengths, val_mels), open("val_sets.pkl", "wb"))
            pickle.dump((X_test, y_test, test_ids, test_types, test_strengths, test_mels), open("test_sets.pkl", "wb"))
    elif USE_SAVED_SETS == True:
        X_train, y_train, train_ids, train_types, train_strengths, train_mels = pickle.load(open("train_sets.pkl", "rb"))
        X_val, y_val, val_ids, val_types, val_strengths, val_mels = pickle.load(open("val_sets.pkl", "rb"))
        X_test, y_test, test_ids, test_types, test_strengths, test_mels  = pickle.load(open("test_sets.pkl", "rb"))

    de.label_data(train_types, train_strengths)

    print(f'X_train contains {X_train.shape[0]} data examples, and {X_train.shape[1]} features')
    print(f'X_val contains {X_val.shape[0]} data examples, and {X_val.shape[1]} features')
    print(f'X_test contains {X_test.shape[0]} data examples, and {X_test.shape[1]} features')


    de.plot_features(X_train, y_train, 0, 4, "mean centroid", "mean roll-off")


    feature_names = ['mean_centroid', 'std_centroid','mean_bandwidth', 'std_bandwidth','mean_rolloff', 'std_rolloff','mean_flatness', 'std_flatness','mean_contrast', 'std_contrast','mean_zcr', 'std_zcr','mean_rms', 'std_rms',]

    plot_feature_distributions(X_train, y_train, feature_names, train_types)
    plot_correlation(X_train, feature_names)
    plot_class_counts(train_types, train_strengths)
    plot_mel_examples(train_mels, train_types, train_strengths)
    df = pd.DataFrame(X_train, columns = feature_names)
    
    df.head()
    comparison_rows = []
    strength_rows = []
    trained_models = {}

    for held_out in de.ALGORITHMS + ["None"]:
        train_mask = train_types != held_out
        val_mask = val_types != held_out
        test_masks = {"familiar": test_types != held_out}
        if held_out != "None":
            test_masks["unseen"] = (test_types == "Clean") | (test_types == held_out)

        X_train_fold, y_train_fold = X_train[train_mask], y_train[train_mask]
        X_val_fold, y_val_fold = X_val[val_mask], y_val[val_mask]
        def record_result(name, model, scaler, params, val_score, X_test_input, y_test_fold, subset, test_mask):
            if scaler is not None:
                X_test_input = scaler.transform(X_test_input)
            predictions = model.predict(X_test_input)
            tn, fp, fn, tp = sklearn.metrics.confusion_matrix(y_test_fold, predictions, labels=[0, 1]).ravel()
            comparison_rows.append({
                "held_out_distortion": held_out,
                "model": name,
                "subset": subset,
                "parameters": str(params),
                "validation_balanced_accuracy": val_score,
                "test_accuracy": sklearn.metrics.accuracy_score(y_test_fold, predictions),
                "test_balanced_accuracy": sklearn.metrics.balanced_accuracy_score(
                    y_test_fold, predictions
                ),
                "recall_distorted": tp / (tp + fn),
                "false_positive_rate": fp / (fp + tn),
                "TN": tn, "FP": fp, "FN": fn, "TP": tp,})
            strengths = test_strengths[test_mask]
            for s in ("LIGHT", "MEDIUM", "HEAVY"):
                mask = (strengths == s) | (strengths == "NONE")
                if len(np.unique(y_test_fold[mask])) < 2:
                    continue
                strength_rows.append({
                    "held_out_distortion": held_out,
                    "model": name,
                    "subset": subset,
                    "strength": s,
                    "balanced_accuracy": sklearn.metrics.balanced_accuracy_score(
                        y_test_fold[mask], predictions[mask]),
                })
            plot_confusion(y_test_fold, predictions, name, held_out, subset)

        classical_models = ({"dummy": dum.dummy_classifier, "knn": knn.run_knn, "logistic_regression": LR.run_LR})

        print(f"Held out: {held_out}")
        models = {}
        for name, run_model in classical_models.items():
            model, scaler, params, val_score = run_model(
                X_train_fold, y_train_fold, X_val_fold, y_val_fold
            )
            for subset, test_mask in test_masks.items():
                record_result(name, model, scaler, params, val_score,
                              X_test[test_mask], y_test[test_mask], subset, test_mask)
            trained_models[(held_out, name)] = (model, scaler)
            models[name] = (model, scaler, params, val_score)

        # --- CNN: mel spectrograms, not the 14-D features ---
        cnn_model, cnn_scaler, cnn_params, cnn_val = cnn.run_cnn(
            train_mels[train_mask], y_train_fold,
            val_mels[val_mask], y_val_fold, held_out
        )
        for subset, test_mask in test_masks.items():
            record_result("cnn", cnn_model, cnn_scaler, cnn_params, cnn_val,
                          test_mels[test_mask], y_test[test_mask], subset, test_mask)

        cnn_model.cpu()  # so the pickle loads without CUDA/MPS
        trained_models[(held_out, "cnn")] = (cnn_model, cnn_scaler)
        models["cnn"] = (cnn_model, cnn_scaler, cnn_params, cnn_val)

        # serialise ALL FOUR models — previously done before the CNN existed
        pickle.dump(models, open(f"results/models_heldout_{held_out}.pkl", "wb"))

        if held_out == "None":
            best = max(models, key=lambda m: models[m][3])  # val balanced accuracy
            print("Final model selected on validation:", best)
            pickle.dump({"name": best,
                         "model": models[best][0],
                         "scaler": models[best][1]},
                        open("results/final_model.pkl", "wb"))
        trained_models[(held_out, "cnn")] = (model, scaler)


    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv("results/held_out_comparison.csv", index=False)
    unseen = comparison[comparison["subset"] == "unseen"]
    pivot = unseen.pivot(index="held_out_distortion", columns="model", values="test_balanced_accuracy")
    ax = pivot.plot.bar(figsize=(10, 4), alpha=0.85)
    ax.set_ylabel("Test balanced accuracy")
    ax.set_xlabel("Held out distortion")
    ax.grid(axis="y", alpha=0.3)
    save(ax.figure, "model_comparison.png")

    plot_strength_breakdown([r for r in strength_rows if r["subset"] == "unseen"])
    pd.DataFrame(strength_rows).to_csv("results/strength_breakdown.csv", index=False)
    print("\nHeld-out distortion results:")
    print(comparison.to_string(index=False))

    # Generalisation gap = familiar - unseen balanced accuracy
    gap = comparison.pivot_table(index=["held_out_distortion", "model"], columns="subset",
                                 values="test_balanced_accuracy")
    gap["generalisation_gap"] = gap["familiar"] - gap["unseen"]
    gap.to_csv("results/generalisation_gap.csv")
    print(gap)

    # External evaluation
    ext = de.load_ext()
    X_ext, y_ext, ext_ids, ext_mels = de.process_ext_data(ext, 16000)
    ext_comparison = evaluate_ext(trained_models, X_ext, y_ext, ext_mels, ext_ids)
    ext_comparison.to_csv("results/ext_comparison.csv", index=False)
    print("\nExternal audio results:")
    print(ext_comparison.to_string(index=False))


if __name__ == "__main__":
    run_main()
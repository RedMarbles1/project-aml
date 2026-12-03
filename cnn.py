""" I did not rewrite this file to work with the new main.py file, so everything will probably be broken.
    The training will take a long time if you don't either have an nvidia graphics card or a macbook (I hope its faster on macbooks it should be if the implementation is correct
"""

import copy, json, os, sys, importlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, TensorDataset
sys.path.append("Main.py file (code + examples)")
main_py = importlib.import_module("main")


MODEL = "cnn" 
LEARNING_RATES = [0.001, 0.0003]
MAX_EPOCHS = 20
BATCH_SIZE = 64
SETTINGS_FILE = "models/cnn_settings.json"

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 1))
        self.out = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4, 1))

    def forward(self, x):
        return self.out(self.pool(self.conv(x))).squeeze(1)


def make_loader(X, y, mask, shuffle):
    mask = torch.as_tensor(mask, dtype=torch.bool)
    return DataLoader(TensorDataset(X[mask], y[mask]),
                      batch_size=BATCH_SIZE, shuffle=shuffle)

@torch.no_grad()
def predict(model, X, y, mask, device):
    model.eval()
    chunks = []
    for x_batch, _ in make_loader(X, y, mask, False):
        chunks.append(torch.sigmoid(model(x_batch.to(device))).cpu().numpy())
    return np.concatenate(chunks)

def fit(X, y, data, train_mask, val_mask, learning_rate, epochs, device):

    torch.manual_seed(main_py.RANDOM_SEED)
    labels = data["y"][train_mask]
    n_clean, n_dist = int((labels == 0).sum()), int((labels == 1).sum())

    # Initialise loss function. Used BCEWithLogitsLoss because this is a binary classificaiton problem
    # pos_weight changes the weight of the distorted examples by 1/6x to counteract the 6x distorted data we have
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(n_clean / n_dist, device=device))

    # model initialisation
    model = CNN().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loader = make_loader(X, y, train_mask, True)

    best_score, best_epoch, best_state = -1.0, epochs, None
    history = []

    # model training, each epoch is just one pass through all data
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        # for each batch calculate loss and do the backward pass
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimiser.zero_grad()
            loss = loss_fn(model(x_batch), y_batch)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(y_batch)
        row = {"epoch": epoch, "train_loss": total / len(loader.dataset)}

        # validation part: calculates the predictions for the validation dataset and if it performs better than previous
        # saves model data as the best one

        if val_mask is not None:
            preds = (predict(model, X, y, val_mask, device) >= 0.5).astype(int)
            score = balanced_accuracy_score(data["y"][val_mask], preds)
            row["val_balanced_accuracy"] = score
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = copy.deepcopy(model.state_dict())
            print(f"    epoch {epoch:02d}  loss {row['train_loss']:.4f}  val {score:.4f}")
            if epoch - best_epoch >= 5:      # stop if no improvement for 5 epochs because it takes too long otherwise
                history.append(row)
                break
        else:
            print(f"    epoch {epoch:02d}  loss {row['train_loss']:.4f}")

        history.append(row)

    if best_state is not None:
        model.load_state_dict(best_state)    # rewind to the best epoch
    return model, history, best_epoch, best_score

def save_curve(history, held_out, path):
    plt.figure(figsize=(6, 3.5))
    e = [r["epoch"] for r in history]
    plt.plot(e, [r["train_loss"] for r in history], label="training loss")
    if "val_balanced_accuracy" in history[0]:
        plt.plot(e, [r["val_balanced_accuracy"] for r in history],
                 label="validation balanced accuracy")
    plt.xlabel("Epoch"); plt.legend(); plt.grid(alpha=0.3)
    plt.title(f"CNN — held out: {held_out}")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

def external_evaluation():
    # evaluate the model on external audio (which we do not have yet)
    if torch.backends.cuda.is_available(): # For nvidia gpu (makes it much faster)
        device = "cuda"
    elif torch.backends.mps.is_available(): # For macbooks (should make it faster?)
        device = "mps"
    else:
        device = "cpu" #This WILL be slow
    data = main_py.load_external_data("mel")
    X = torch.from_numpy(data["X"]).unsqueeze(1)
    y = torch.from_numpy(data["y"].astype(np.float32))

    results, predictions = [], []
    for held_out in main_py.ALGORITHMS:
        model = CNN().to(device)
        model.load_state_dict(torch.load(f"models/cnn_test_{held_out}.pt",
                                         map_location=device))
        model.eval()
        algorithm = data["algorithm"]
        masks = {
            "external_seen": algorithm != held_out,
            "external_unseen": (algorithm == "clean") | (algorithm == held_out),
        }
        for subset, mask in masks.items():
            preds = (predict(model, X, y, mask, device) >= 0.5).astype(int)
            results.append(main_py.get_scores(MODEL, held_out, subset, data["y"][mask], preds))
            predictions.append(main_py.get_predictions(data, mask, preds, MODEL, held_out, subset))

    main_py.save_results(results, "cnn_external.csv")
    main_py.save_predictions(predictions, "cnn_external.csv")

def main():
    global result_file
    if len(sys.argv) > 1 :
        stage = sys.argv[1]
    else:
        stage = "validation"

    if torch.backends.cuda.is_available(): # For nvidia gpu (makes it much faster)
        device = "cuda"
    elif torch.backends.mps.is_available(): # For macbooks (should make it faster? Can't test)
        device = "mps"
    else:
        device = "cpu" #This WILL be slow
    os.makedirs("models", exist_ok=True)
    print("Device:", device)

    data = main_py.load_data("mel", stage)
    X = torch.from_numpy(data["X"]).unsqueeze(1)         # add a channel dimension otherwise it doesnt work
    y = torch.from_numpy(data["y"].astype(np.float32))

    settings = {}
    if stage == "test":
        settings = json.load(open(SETTINGS_FILE))        # frozen choices to reuse in testing

    results, predictions, search_rows = [], [], []

    for held_out in main_py.ALGORITHMS:                          # hard, soft, asymmetric
        print(f"\n=== Held out: {held_out} ===")
        train_mask, eval_masks = main_py.get_masks(data, held_out, stage)

        if stage == "validation":
            val_mask = eval_masks["seen_validation"]
            winner = None
            for learning_rate in LEARNING_RATES:
                print(f"  learning rate {learning_rate}")
                model, hist, epoch, score = fit(X, y, data, train_mask, val_mask,
                                                learning_rate, MAX_EPOCHS, device)
                search_rows.append({"held_out": held_out, "learning_rate": learning_rate,
                                    "epochs_run": len(hist), "selected_epoch": epoch,
                                    "val_balanced_accuracy": score})
                save_curve(hist, held_out, f"results/cnn_curve_{held_out}_learning_rate{learning_rate}.png")
                if winner is None or score > winner["score"]:
                    winner = {"score": score, "model": model, "learning_rate": learning_rate, "epoch": epoch}
            settings[held_out] = {"learning_rate": winner["learning_rate"], "epochs": winner["epoch"]}

            model, masks = winner["model"], {"seen_validation": val_mask}
            result_file = "cnn_validation.csv"

        else:

            s = settings[held_out]
            print(f"  fixed settings: learning_rate={s['learning_rate']}, epochs={s['epochs']}")
            model, hist, _, _ = fit(X, y, data, train_mask, None, s["learning_rate"], s["epochs"], device)
            masks = eval_masks                           # 5 test subsets
            save_curve(hist, held_out, f"results/cnn_test_curve_{held_out}.png")
            result_file = "cnn_test.csv"

        for subset, mask in masks.items():
            preds = (predict(model, X, y, mask, device) >= 0.5).astype(int)
            results.append(main_py.get_scores(MODEL, held_out, subset, data["y"][mask], preds))
            predictions.append(main_py.get_predictions(data, mask, preds, MODEL, held_out, subset))

        torch.save(model.state_dict(), f"models/cnn_{held_out}.pt")

    main_py.save_results(results, result_file)
    main_py.save_predictions(predictions, result_file)

    if stage == "validation":
        json.dump(settings, open(SETTINGS_FILE, "w"), indent=2)
        mean_score = np.mean([r["balanced_accuracy"] for r in results])
        pd.DataFrame(search_rows).to_csv("results/cnn_hyperparameters.csv", index=False)
        print(f"\nMean validation balanced accuracy: {mean_score:.4f}")
        print("Settings frozen in", SETTINGS_FILE)


if __name__ == "__main__":
    main()
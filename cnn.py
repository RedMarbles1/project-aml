import copy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, TensorDataset
import os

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

    @torch.no_grad()
    def predict(self, X):
        X = torch.as_tensor(X, dtype=torch.float32)
        if X.ndim == 3:
            X = X.unsqueeze(1)
        if X.ndim != 4 or X.shape[1] != 1:
            raise ValueError("CNN input must have shape (n, 64, frames) or (n, 1, 64, frames)")

        device = next(self.parameters()).device
        self.eval()
        probabilities = []
        for start in range(0, len(X), BATCH_SIZE):
            batch = X[start:start + BATCH_SIZE].to(device)
            probabilities.append(torch.sigmoid(self(batch)).cpu().numpy())
        return (np.concatenate(probabilities) >= 0.5).astype(int)


def make_loader(X, y, shuffle):
    return DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE, shuffle=shuffle)

@torch.no_grad()
def predict_proba(model, X, device):
    model.eval()
    chunks = []
    for (x_batch,) in DataLoader(TensorDataset(X), batch_size=BATCH_SIZE):
        chunks.append(torch.sigmoid(model(x_batch.to(device))).cpu().numpy())
    return np.concatenate(chunks)

def fit(X_train, y_train, X_val, y_val, learning_rate, epochs, device):

    torch.manual_seed(42)
    n_clean = int((y_train == 0).sum())
    n_dist = int((y_train == 1).sum())
    if n_clean == 0 or n_dist == 0:
        raise ValueError("CNN training requires both clean and distorted examples")

    # Initialise loss function. Used BCEWithLogitsLoss because this is a binary classificaiton problem
    # pos_weight changes the weight of the distorted examples by 1/6x to counteract the 6x distorted data we have
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(n_clean / n_dist, device=device))

    # model initialisation
    model = CNN().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loader = make_loader(X_train, y_train, True)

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

        preds = (predict_proba(model, X_val, device) >= 0.5).astype(int)
        score = balanced_accuracy_score(y_val.numpy(), preds)
        row["val_balanced_accuracy"] = score
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f"    epoch {epoch:02d}  loss {row['train_loss']:.4f}  val {score:.4f}")
        if epoch - best_epoch >= 5:
            history.append(row)
            break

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


def run_cnn(X_train, y_train, X_val, y_val, held_out):
    X_train = torch.as_tensor(X_train, dtype=torch.float32)
    X_val = torch.as_tensor(X_val, dtype=torch.float32)
    if X_train.ndim == 3:
        X_train = X_train.unsqueeze(1)
    if X_val.ndim == 3:
        X_val = X_val.unsqueeze(1)
    if (X_train.ndim != 4 or X_val.ndim != 4
            or X_train.shape[1] != 1 or X_val.shape[1] != 1):
        raise ValueError("CNN expects mel spectrograms shaped (n, 64, frames)")

    y_train = np.asarray(y_train, dtype=np.float32).reshape(-1)
    y_val = np.asarray(y_val, dtype=np.float32).reshape(-1)
    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("Each mel spectrogram must have one corresponding label")
    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("CNN requires non-empty training and validation data")
    y_train = torch.as_tensor(y_train, dtype=torch.float32)
    y_val = torch.as_tensor(y_val, dtype=torch.float32)

    if torch.cuda.is_available(): # For nvidia gpu (makes it much faster)
        device = "cuda"
    elif torch.backends.mps.is_available(): # For macbooks (should make it faster? Can't test)
        device = "mps"
    else:
        device = "cpu" #This WILL be slow
    print("Device:", device)
    os.makedirs("results/cnn_curves", exist_ok=True)
    winner = None
    for learning_rate in LEARNING_RATES:
        print(f"Learning rate {learning_rate}")
        model, history, epoch, score = fit(
            X_train, y_train, X_val, y_val, learning_rate, MAX_EPOCHS, device
        )
        save_curve(history, held_out, f"results/cnn_curves/cnn_curve_lr{learning_rate}_{epoch}_{held_out}.png")
        print(f"  best epoch {epoch}; validation balanced accuracy {score:.4f}")
        if winner is None or score > winner["score"]:
            winner = {
                "model": model,
                "score": score,
                "learning_rate": learning_rate,
                "epoch": epoch,
            }

    best_model = winner["model"]
    best_params = {
        "learning_rate": winner["learning_rate"],
        "epochs": winner["epoch"],
    }
    return best_model, None, best_params, winner["score"]

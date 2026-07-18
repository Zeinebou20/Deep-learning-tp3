"""Partie 3 — Pipeline de classification d'images (CNN from scratch).

Ex4 : Architecture CNN identique dans les deux frameworks :
    Conv(32, 3x3, ReLU) -> MaxPool(2x2) -> Flatten -> FC(128, ReLU) -> FC(10, logits)
Ex5 : Boucle d'entraînement PERSONNALISÉE (sans model.fit / Trainer) :
    forward -> loss -> zero-grad -> backward -> step (Adam, eta=0.001)

Données : FashionMNIST via keras.datasets (mêmes tableaux NumPy pour les 2 frameworks).
Convention canaux : PyTorch = NCHW (N,1,28,28) | TensorFlow = NHWC (N,28,28,1).

Exécution : uv run python part3_cnn.py
"""
import sys

import numpy as np
import tensorflow as tf
import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEED = 42
LR = 0.001
BATCH = 64
N_TRAIN = 6000   # sous-ensemble pour une démonstration rapide sur CPU
N_TEST = 1000
EPOCHS = 1


# --------------------------------------------------------------------------- #
#  Données
# --------------------------------------------------------------------------- #
def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Charge FashionMNIST (repli synthétique si pas de connexion)."""
    try:
        (x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.fashion_mnist.load_data()
    except Exception:
        print("Téléchargement impossible -> données synthétiques.")
        rng = np.random.default_rng(SEED)
        x_tr = rng.integers(0, 256, (N_TRAIN, 28, 28), dtype=np.uint8)
        y_tr = rng.integers(0, 10, (N_TRAIN,), dtype=np.int64)
        x_te = rng.integers(0, 256, (N_TEST, 28, 28), dtype=np.uint8)
        y_te = rng.integers(0, 10, (N_TEST,), dtype=np.int64)

    # Normalisation [0,1] + sous-échantillonnage
    x_tr = (x_tr[:N_TRAIN] / 255.0).astype(np.float32)
    y_tr = y_tr[:N_TRAIN].astype(np.int64)
    x_te = (x_te[:N_TEST] / 255.0).astype(np.float32)
    y_te = y_te[:N_TEST].astype(np.int64)
    return x_tr, y_tr, x_te, y_te


# --------------------------------------------------------------------------- #
#  PyTorch
# --------------------------------------------------------------------------- #
class CNNTorch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.fc1 = nn.Linear(32 * 13 * 13, 128)  # 28->26 (conv) ->13 (pool)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv(x))
        x = self.pool(x)
        x = torch.flatten(x, start_dim=1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)  # logits


def train_torch(x_tr, y_tr, x_te, y_te) -> float:
    torch.manual_seed(SEED)
    model = CNNTorch()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()  # attend des logits + labels entiers

    xb_all = torch.tensor(x_tr).unsqueeze(1)  # (N,1,28,28)
    yb_all = torch.tensor(y_tr)

    model.train()
    for epoch in range(EPOCHS):
        perm = torch.randperm(len(xb_all))
        running = 0.0
        for i in range(0, len(xb_all), BATCH):
            idx = perm[i : i + BATCH]
            xb, yb = xb_all[idx], yb_all[idx]

            logits = model(xb)          # 1. forward
            loss = loss_fn(logits, yb)  # 2. loss
            optimizer.zero_grad()       # 3. zero-grad
            loss.backward()             # 4. backward
            optimizer.step()            # 5. step (Adam)
            running += float(loss)
        print(f"[PyTorch]    epoch {epoch + 1} | loss moy {running / (len(xb_all) // BATCH):.4f}")

    # Évaluation
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(x_te).unsqueeze(1)).argmax(dim=1)
    return float((preds == torch.tensor(y_te)).float().mean())


# --------------------------------------------------------------------------- #
#  TensorFlow
# --------------------------------------------------------------------------- #
def build_tf() -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input((28, 28, 1)),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(10),  # logits
        ]
    )


def train_tf(x_tr, y_tr, x_te, y_te) -> float:
    tf.random.set_seed(SEED)
    model = build_tf()
    optimizer = tf.keras.optimizers.Adam(LR)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    xb_all = x_tr[..., np.newaxis]  # (N,28,28,1)

    for epoch in range(EPOCHS):
        perm = np.random.permutation(len(xb_all))
        running = 0.0
        for i in range(0, len(xb_all), BATCH):
            idx = perm[i : i + BATCH]
            xb, yb = xb_all[idx], y_tr[idx]

            with tf.GradientTape() as tape:       # 1. forward (enregistré)
                logits = model(xb, training=True)
                loss = loss_fn(yb, logits)        # 2. loss
            grads = tape.gradient(loss, model.trainable_variables)  # 4. backward
            optimizer.apply_gradients(zip(grads, model.trainable_variables))  # 5. step
            running += float(loss)
        print(f"[TensorFlow] epoch {epoch + 1} | loss moy {running / (len(xb_all) // BATCH):.4f}")

    logits = model(x_te[..., np.newaxis], training=False)
    preds = tf.argmax(logits, axis=1).numpy()
    return float(np.mean(preds == y_te))


if __name__ == "__main__":
    x_tr, y_tr, x_te, y_te = load_data()
    print(f"Données : {len(x_tr)} train / {len(x_te)} test\n")

    acc_torch = train_torch(x_tr, y_tr, x_te, y_te)
    print(f"-> Exactitude test PyTorch    : {acc_torch:.3f}\n")

    acc_tf = train_tf(x_tr, y_tr, x_te, y_te)
    print(f"-> Exactitude test TensorFlow : {acc_tf:.3f}")

"""Partie 1 — Fondations et algèbre tensorielle.

Ex1 : Initialisation comparée (zeros, identité, normale N(0,1), seed).
Ex2 : Typage, interopérabilité NumPy et reshaping (partage mémoire vs copie).

Exécution : uv run python part1_tensors.py
"""
import sys

import numpy as np
import tensorflow as tf
import torch

# Force la sortie UTF-8 (la console Windows cp1252 ne gère pas certains caractères).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEED = 42


def exercice_1() -> None:
    print("=" * 60)
    print("EXERCICE 1 — Initialisation comparée")
    print("=" * 60)

    # --- 4. Graine aléatoire fixe des deux côtés (reproductibilité) ---
    torch.manual_seed(SEED)
    tf.random.set_seed(SEED)

    # --- 1. Tenseur 3x4 de zéros ---
    z_torch = torch.zeros(3, 4)
    z_tf = tf.zeros((3, 4))
    print("\n[1] Zéros 3x4")
    print("PyTorch    :\n", z_torch)
    print("TensorFlow :\n", z_tf.numpy())

    # --- 2. Matrice identité 5x5 ---
    id_torch = torch.eye(5)
    id_tf = tf.eye(5)
    print("\n[2] Identité 5x5 — égales ?",
          np.allclose(id_torch.numpy(), id_tf.numpy()))

    # --- 3. Tenseur aléatoire normal N(0,1) de taille 2x3x3 ---
    rand_torch = torch.randn(2, 3, 3)
    rand_tf = tf.random.normal((2, 3, 3))
    print("\n[3] Aléatoire N(0,1) 2x3x3")
    print("PyTorch    shape :", tuple(rand_torch.shape),
          "| moyenne ~", round(float(rand_torch.mean()), 3))
    print("TensorFlow shape :", tuple(rand_tf.shape),
          "| moyenne ~", round(float(tf.reduce_mean(rand_tf)), 3))


def exercice_2() -> None:
    print("\n" + "=" * 60)
    print("EXERCICE 2 — Typage, interopérabilité NumPy, reshaping")
    print("=" * 60)

    arr = np.arange(1, 13).reshape(3, 4).astype(np.float32)
    print("\nNumPy initial :\n", arr)

    # --- 1. Conversion en tenseurs natifs float32 ---
    # torch.from_numpy PARTAGE la mémoire avec le tableau NumPy.
    t_torch = torch.from_numpy(arr)
    # tf.convert_to_tensor COPIE les données (les tenseurs TF sont immuables).
    t_tf = tf.convert_to_tensor(arr)
    print("\n[1] dtypes -> torch:", t_torch.dtype, "| tf:", t_tf.dtype)

    # --- 2. Modifier le NumPy initial et observer partage vs copie ---
    arr[0, 0] = 999.0
    print("\n[2] Après arr[0,0] = 999 :")
    print("PyTorch (from_numpy) partage la mémoire -> t_torch[0,0] =",
          float(t_torch[0, 0]), "(MODIFIÉ)")
    print("TensorFlow (convert_to_tensor) a copié   -> t_tf[0,0]    =",
          float(t_tf[0, 0]), "(INCHANGÉ)")

    # --- 3. Reshape 2x6 puis flatten 1D ---
    arr[0, 0] = 1.0  # on restaure
    r_torch = t_torch.reshape(2, 6)   # ou t_torch.view(2, 6)
    r_tf = tf.reshape(t_tf, (2, 6))
    f_torch = r_torch.flatten()       # ou r_torch.reshape(-1)
    f_tf = tf.reshape(r_tf, (-1,))
    print("\n[3] Reshape 2x6 -> shapes torch:", tuple(r_torch.shape),
          "| tf:", tuple(r_tf.shape))
    print("    Flatten 1D  -> shapes torch:", tuple(f_torch.shape),
          "| tf:", tuple(f_tf.shape))


if __name__ == "__main__":
    exercice_1()
    exercice_2()

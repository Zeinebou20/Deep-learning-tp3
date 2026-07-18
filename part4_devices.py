"""Partie 4 — Gestion avancée du matériel (Ex6).

1. PyTorch : détection du meilleur device (cuda > mps > cpu) + transfert.
2. TensorFlow : placement implicite + contexte tf.device('/GPU:0').
3. Question de réflexion : conversion tenseur GPU -> NumPy.

Exécution : uv run python part4_devices.py
"""
import sys

import tensorflow as tf
import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def best_torch_device() -> torch.device:
    """Détecte le meilleur périphérique disponible."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def demo_torch() -> None:
    print("=" * 60)
    print("PyTorch — placement EXPLICITE (.to(device))")
    print("=" * 60)
    device = best_torch_device()
    print("Device sélectionné :", device)

    # On transfère le modèle ET les mini-batches sur le device.
    model = nn.Linear(10, 2).to(device)
    batch = torch.randn(64, 10).to(device)
    out = model(batch)
    print("Sortie sur device  :", out.device, "| shape", tuple(out.shape))

    # Conversion vers NumPy : il FAUT rapatrier sur CPU d'abord.
    # Sur GPU, out.numpy() lèverait une erreur -> out.cpu().numpy() est obligatoire.
    arr = out.detach().cpu().numpy()
    print("Vers NumPy via .detach().cpu().numpy() -> shape", arr.shape)


def demo_tf() -> None:
    print("\n" + "=" * 60)
    print("TensorFlow — placement IMPLICITE (+ tf.device explicite)")
    print("=" * 60)
    gpus = tf.config.list_physical_devices("GPU")
    print("GPU détecté(s) :", gpus if gpus else "aucun (CPU)")

    # Placement implicite : TF choisit automatiquement le GPU s'il existe.
    a = tf.random.normal((64, 10))
    print("Placement implicite du tenseur :", a.device)

    # Placement forcé via contexte (retombe sur CPU si pas de GPU).
    target = "/GPU:0" if gpus else "/CPU:0"
    with tf.device(target):
        b = tf.matmul(a, tf.random.normal((10, 2)))
    print(f"Placement forcé (with tf.device('{target}')) :", b.device)

    # Conversion vers NumPy : transparente sous TF (rapatriement automatique).
    print("Vers NumPy via .numpy() -> shape", b.numpy().shape)


def reflexion() -> None:
    print("\n" + "=" * 60)
    print("QUESTION DE RÉFLEXION")
    print("=" * 60)
    print(
        "PyTorch : un tenseur sur GPU vit dans la VRAM. NumPy ne connaît que la\n"
        "RAM hôte. torch REFUSE la conversion implicite (tensor.numpy() lève une\n"
        "erreur) pour éviter un transfert VRAM->RAM coûteux et caché. On doit donc\n"
        "expliciter le rapatriement avec .cpu() : tensor.cpu().numpy().\n\n"
        "TensorFlow : .numpy() effectue ce rapatriement AUTOMATIQUEMENT (transfert\n"
        "implicite device->hôte). Plus pratique, mais masque le coût du transfert,\n"
        "ce qui peut cacher un goulot d'étranglement de performance."
    )


if __name__ == "__main__":
    demo_torch()
    demo_tf()
    reflexion()

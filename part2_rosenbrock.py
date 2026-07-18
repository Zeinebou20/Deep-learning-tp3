"""Partie 2 — Graphes de calcul et différenciation automatique.

Ex3 : Minimisation de la fonction de Rosenbrock par descente de gradient.
    f(x, y) = (a - x)^2 + b(y - x^2)^2,  a=1, b=100,  min global en (1, 1).
    Départ (0, 0), pas eta=0.002, 100 itérations.

Paradigmes comparés :
  - PyTorch    : graphe DYNAMIQUE (Autograd) — backward() accumule les gradients.
  - TensorFlow : Eager + tf.GradientTape() qui « enregistre » les opérations.

Exécution : uv run python part2_rosenbrock.py
"""
import sys

import tensorflow as tf
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

A, B = 1.0, 100.0
ETA = 0.002
N_ITER = 100


def rosenbrock_torch() -> tuple[float, float, float]:
    # requires_grad=True : ces feuilles seront suivies par le graphe Autograd.
    x = torch.tensor(0.0, requires_grad=True)
    y = torch.tensor(0.0, requires_grad=True)

    for _ in range(N_ITER):
        f = (A - x) ** 2 + B * (y - x**2) ** 2
        f.backward()                     # calcule df/dx et df/dy -> x.grad, y.grad
        with torch.no_grad():            # mise à jour hors du graphe
            x -= ETA * x.grad
            y -= ETA * y.grad
        x.grad.zero_()                   # remise à zéro (sinon accumulation)
        y.grad.zero_()

    with torch.no_grad():
        fx = (A - x) ** 2 + B * (y - x**2) ** 2
    return x.item(), y.item(), fx.item()


def rosenbrock_tf() -> tuple[float, float, float]:
    # tf.Variable : état mutable que le GradientTape peut suivre.
    x = tf.Variable(0.0)
    y = tf.Variable(0.0)

    for _ in range(N_ITER):
        with tf.GradientTape() as tape:
            f = (A - x) ** 2 + B * (y - x**2) ** 2
        dx, dy = tape.gradient(f, [x, y])   # dérivées partielles
        x.assign_sub(ETA * dx)              # x <- x - eta*dx
        y.assign_sub(ETA * dy)

    fx = (A - x) ** 2 + B * (y - x**2) ** 2
    return float(x), float(y), float(fx)


if __name__ == "__main__":
    xt, yt, ft = rosenbrock_torch()
    xf, yf, ff = rosenbrock_tf()

    print("Rosenbrock — minimum théorique en (1, 1)\n")
    print(f"PyTorch    : x={xt:.4f}, y={yt:.4f}, f={ft:.4e}")
    print(f"TensorFlow : x={xf:.4f}, y={yf:.4f}, f={ff:.4e}")
    print(
        "\nNote : avec eta=0.002 et 100 itérations, la descente progresse vers "
        "(1,1)\nsans y converger totalement — la vallée de Rosenbrock est "
        "notoirement difficile."
    )

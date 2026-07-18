"""Partie 0 — Vérification de l'environnement (versions + matériel).

Exécution : uv run python part0_check_env.py
"""
import numpy as np
import torch

print(f"NumPy Version      : {np.__version__}")
print(
    f"PyTorch Version    : {torch.__version__} | "
    f"CUDA Available : {torch.cuda.is_available()} | "
    f"MPS Available : {torch.backends.mps.is_available()}"
)

try:
    import tensorflow as tf

    print(
        f"TensorFlow Version : {tf.__version__} | "
        f"GPU Detected : {tf.config.list_physical_devices('GPU')}"
    )
except ImportError:
    print("TensorFlow         : NON INSTALLÉ")

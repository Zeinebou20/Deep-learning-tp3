# TP 3 — Ingénierie Deep Learning : TensorFlow vs PyTorch

**Cycle Ph.D. D1 — Session 2026.** Comparaison rigoureuse des deux écosystèmes majeurs du
Deep Learning : algèbre tensorielle, différenciation automatique, pipeline CNN et gestion
du matériel — chaque exercice implémenté **en parallèle** sous PyTorch et TensorFlow.

## Structure

| Fichier | Partie | Contenu |
|---------|--------|---------|
| `part0_check_env.py` | 0 | Vérification des versions et du matériel (CPU/GPU) |
| `part1_tensors.py` | 1 | Ex1 initialisation (zeros, identité, N(0,1), seed) · Ex2 typage, interop NumPy, reshape |
| `part2_rosenbrock.py` | 2 | Ex3 descente de gradient sur Rosenbrock (`backward()` vs `GradientTape`) |
| `part3_cnn.py` | 3 | Ex4 CNN *from scratch* · Ex5 boucle d'entraînement personnalisée |
| `part4_devices.py` | 4 | Ex6 migration multi-device CPU↔GPU |
| `REPONSES.md` | — | Tableaux comparatifs + réponses aux questions théoriques |

## Concept central

**Graphe dynamique (PyTorch/Autograd) vs graphe statique émulé (TensorFlow/Eager + `@tf.function`).**
Le même algorithme, écrit deux fois, met en évidence les différences de paradigme, de syntaxe
et de gestion mémoire.

## Installation et exécution

```bash
# Environnement (Python 3.12 requis pour la compatibilité TensorFlow)
uv sync

# Exécuter chaque partie
uv run python part0_check_env.py
uv run python part1_tensors.py
uv run python part2_rosenbrock.py
uv run python part3_cnn.py
uv run python part4_devices.py
```

## Dépendances

`numpy`, `torch`, `tensorflow` — gérées via `uv` (verrouillage déterministe dans `uv.lock`).

> **Note :** TensorFlow ne publie pas de wheel pour Python 3.13 ; le projet est donc épinglé
> sur Python 3.12 (`.python-version`). Sur Windows, TensorFlow ≥ 2.11 s'exécute en CPU
> (le support GPU natif Windows est déprécié — utiliser WSL2 ou un runner Linux pour le GPU).

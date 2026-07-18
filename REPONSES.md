# TP 3 — Réponses et synthèse : TensorFlow vs PyTorch

## Paradigme d'exécution (le concept central du TP)

| | PyTorch | TensorFlow |
|---|---------|------------|
| **Graphe** | **Dynamique** (define-by-run) : le graphe se construit à chaque passage forward | **Statique à l'origine**, aujourd'hui **Eager par défaut**, compilable en graphe statique via `@tf.function` |
| **Différenciation** | `Autograd` : `tensor.backward()` remonte le graphe | `tf.GradientTape()` : « enregistre » les opérations dans un contexte |
| **État mutable** | tenseur `requires_grad=True` mis à jour sous `torch.no_grad()` | `tf.Variable` mis à jour via `.assign_sub()` |
| **Débogage** | naturel (Python pur, `print`/`pdb` partout) | facile en Eager, plus opaque une fois `@tf.function` compilé |

---

## Exercice 4 — Tableau comparatif des déclarations structurelles

| Composant | PyTorch (`nn.Module`) | TensorFlow (`tf.keras`) |
|-----------|-----------------------|-------------------------|
| Couche convolutive | `nn.Conv2d(in_channels, out_channels, kernel_size)` | `tf.keras.layers.Conv2D(filters, kernel_size, activation=...)` |
| Activation ReLU | `torch.relu(x)` / `nn.ReLU()` | argument `activation="relu"` ou `tf.keras.layers.ReLU()` |
| Max Pooling | `nn.MaxPool2d(2)` | `tf.keras.layers.MaxPooling2D(2)` |
| Aplatissement | `torch.flatten(x, 1)` | `tf.keras.layers.Flatten()` |
| Couche dense | `nn.Linear(in_features, out_features)` | `tf.keras.layers.Dense(units)` |
| Mode entraînement | `model.train()` / `model.eval()` | argument `training=True` / `False` au forward |
| Fonction de perte | `nn.CrossEntropyLoss()` (logits + labels entiers) | `tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)` |
| Optimiseur Adam | `torch.optim.Adam(model.parameters(), lr=1e-3)` | `tf.keras.optimizers.Adam(1e-3)` |

**Convention des canaux (piège classique) :**
- PyTorch : **NCHW** → `(N, 1, 28, 28)`
- TensorFlow : **NHWC** → `(N, 28, 28, 1)`

---

## Exercice 5 — Anatomie de la boucle d'entraînement

Les 5 étapes, côte à côte :

| Étape | PyTorch | TensorFlow |
|-------|---------|------------|
| 1. Forward | `logits = model(xb)` | dans `with tf.GradientTape() as tape: logits = model(xb, training=True)` |
| 2. Loss | `loss = loss_fn(logits, yb)` | `loss = loss_fn(yb, logits)` |
| 3. Zero-grad | `optimizer.zero_grad()` | *(implicite : le tape repart de zéro)* |
| 4. Backward | `loss.backward()` | `grads = tape.gradient(loss, model.trainable_variables)` |
| 5. Step (Adam) | `optimizer.step()` | `optimizer.apply_gradients(zip(grads, vars))` |

> Différence clé : sous PyTorch les gradients **s'accumulent** dans `.grad` (d'où le `zero_grad()` obligatoire) ; sous TF chaque `GradientTape` calcule un gradient frais, il n'y a rien à remettre à zéro.

---

## Exercice 2 — Partage mémoire vs copie (interopérabilité NumPy)

- **PyTorch** : `torch.from_numpy(arr)` **partage la mémoire** avec le tableau NumPy. Modifier `arr` modifie le tenseur (et inversement). Pour une copie : `torch.tensor(arr)`.
- **TensorFlow** : `tf.convert_to_tensor(arr)` **copie** les données — les tenseurs TF sont **immuables**, donc jamais liés au tableau source.

---

## Exercice 6.3 — Question de réflexion : conversion GPU → NumPy

**Pourquoi PyTorch lève-t-il une erreur sans `.cpu()` ?**
Un tenseur sur GPU réside dans la **VRAM**. NumPy n'opère que sur la **RAM hôte**. PyTorch **refuse la conversion implicite** (`tensor.numpy()` sur un tenseur CUDA → `RuntimeError`) : c'est un choix de conception pour rendre **visible et explicite** le transfert VRAM→RAM, qui est coûteux. Il faut donc écrire `tensor.cpu().numpy()` (et `.detach()` d'abord si le tenseur suit un gradient).

**Comportement équivalent sous TensorFlow ?**
`.numpy()` effectue le rapatriement **automatiquement** (transfert device→hôte implicite). C'est plus pratique, mais cela **masque le coût** du transfert — un piège de performance quand on convertit en boucle sans s'en rendre compte.

---

## Exécution

```bash
uv run python part0_check_env.py     # versions + matériel
uv run python part1_tensors.py       # Ex1 + Ex2
uv run python part2_rosenbrock.py    # Ex3
uv run python part3_cnn.py           # Ex4 + Ex5
uv run python part4_devices.py       # Ex6
```

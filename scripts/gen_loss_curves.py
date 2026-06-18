"""Genera curvas de loss sintéticas para ilustrar underfit / good fit / overfit.

Ejecutar una sola vez:
    uv run python scripts/gen_loss_curves.py

Guarda data/loss_curves.npz con tres escenarios y 30 epochs cada uno.
"""

import numpy as np
from pathlib import Path

rng = np.random.default_rng(42)
epochs = np.arange(1, 31)


def noisy(x, scale=0.02):
    return x + rng.normal(0, scale, size=x.shape)


# Underfit: ambas se quedan altas y planas
under_train = noisy(1.3 - 0.05 * np.log(epochs), scale=0.03)
under_val = noisy(1.35 - 0.04 * np.log(epochs), scale=0.03)

# Good fit: ambas bajan y convergen
good_train = noisy(0.1 + 1.3 * np.exp(-epochs / 6), scale=0.02)
good_val = noisy(0.18 + 1.3 * np.exp(-epochs / 6), scale=0.03)

# Overfit: train baja, val baja y luego sube
over_train = noisy(0.05 + 1.4 * np.exp(-epochs / 5), scale=0.02)
# Val llega a un mínimo ~epoch 10 y luego sube
over_val = noisy(
    0.3 + 1.1 * np.exp(-epochs / 4) + 0.015 * np.maximum(0, epochs - 10) ** 1.3,
    scale=0.03,
)

out_path = Path(__file__).resolve().parent.parent / "data" / "loss_curves.npz"
out_path.parent.mkdir(parents=True, exist_ok=True)

np.savez(
    out_path,
    epochs=epochs,
    underfit_train=under_train,
    underfit_val=under_val,
    goodfit_train=good_train,
    goodfit_val=good_val,
    overfit_train=over_train,
    overfit_val=over_val,
)

print(f"Guardado: {out_path}")

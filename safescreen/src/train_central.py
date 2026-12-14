"""Baseline 1: all clinics pool their data in one place (upper bound, NOT privacy preserving).
Usage: python -m src.train_central"""
import numpy as np
from . import config as C
from .train_utils import load_npz, train_recipe, save_history


def main():
    parts = [load_npz(f"clinic{i}") for i in (1, 2, 3)]
    x = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    xv, yv, _ = load_npz("val")
    model, hist = train_recipe(x, y, xv, yv, "central")
    C.MODELS.mkdir(exist_ok=True)
    model.save(C.MODELS / "central.keras")
    save_history("central", hist)
    print("Saved models/central.keras")


if __name__ == "__main__":
    main()

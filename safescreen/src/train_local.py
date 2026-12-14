"""Baseline 2: the small Clinic 1 trains alone (what happens without collaboration).
Usage: python -m src.train_local"""
from . import config as C
from .train_utils import load_npz, train_recipe, save_history


def main():
    x, y, _ = load_npz("clinic1")
    xv, yv, _ = load_npz("val")
    model, hist = train_recipe(x, y, xv, yv, "clinic1_alone")
    model.save(C.MODELS / "local_clinic1.keras")
    save_history("local_clinic1", hist)
    print("Saved models/local_clinic1.keras")


if __name__ == "__main__":
    main()

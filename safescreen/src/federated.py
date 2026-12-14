"""Federated learning (FedAvg) across three simulated clinics.
Each clinic trains on its OWN images; only model weights are shared and averaged.
Usage: python -m src.federated"""
import json
import numpy as np
from . import config as C
from .model import build, compile_model
from .train_utils import (load_npz, make_ds, class_weights, predict_proba, safe_auc, set_seed, save_history)


def main():
    set_seed()
    clients = [load_npz(f"clinic{i}") for i in (1, 2, 3)]
    xv, yv, _ = load_npz("val")
    info = [{"clinic": f"Clinic {i + 1}", "images": int(len(c[1])), "tb_cases": int(c[1].sum()),
             "data_kept_on_site_mb": round(c[0].nbytes / 1e6, 1)}
            for i, c in enumerate(clients)]
    print("Clinics:", info)

    global_model = build(0)
    local = build(C.FED_UNFREEZE)
    best_auc, best_w, rounds = -1, None, []

    for r in range(1, C.FED_ROUNDS + 1):
        gw = global_model.get_weights()
        updates, sizes, client_auc = [], [], []
        for (x, y, _), meta in zip(clients, info):
            local.set_weights(gw)                       # clinic starts from the shared model
            compile_model(local, C.FED_LR)
            local.fit(make_ds(x, y, augment=True), epochs=C.FED_LOCAL_EPOCHS,
                      class_weight=class_weights(y), verbose=0, shuffle=False)
            updates.append(local.get_weights()); sizes.append(len(y))
            client_auc.append(safe_auc(yv, predict_proba(local, xv)))
        tot = float(sum(sizes))
        avg = [sum(u[i] * (s / tot) for u, s in zip(updates, sizes)) for i in range(len(gw))]
        global_model.set_weights(avg)                   # server averages the updates
        auc = safe_auc(yv, predict_proba(global_model, xv))
        rounds.append({"round": r, "val_auc_global": auc, "val_auc_clients_before_averaging": client_auc})
        print(f"Round {r:2d}/{C.FED_ROUNDS}  global val AUC = {auc:.3f}  (clinics alone: "
              f"{', '.join(f'{a:.3f}' for a in client_auc)})")
        if auc > best_auc:
            best_auc, best_w = auc, [w.copy() for w in avg]

    global_model.set_weights(best_w)
    global_model.save(C.MODELS / "federated.keras")
    save_history("federated", {"clinics": info, "weights_shared_mb_per_clinic_per_round": round(sum(w.nbytes for w in gw) / 1e6, 1), "images_shared": 0, "rounds": rounds, "best_val_auc": best_auc})
    print(f"Saved models/federated.keras (best round val AUC {best_auc:.3f})")


if __name__ == "__main__":
    main()

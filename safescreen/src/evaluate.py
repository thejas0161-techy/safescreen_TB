"""Evaluate all models on the untouched TEST set, make charts, tune the abstention band,
write results/metrics.json + results/summary.md + models/final.json, save Grad-CAM examples.
Usage: python -m src.evaluate"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, roc_curve

from . import config as C
from .gradcam import gradcam, make_grad_model, overlay
from .train_utils import load_npz, predict_proba, safe_auc
from .uncertainty import band_stats, conformal_band

MODELS = {"Clinic 1 alone": "local_clinic1.keras", "Federated (3 clinics)": "federated.keras",
          "Central (pooled data)": "central.keras"}
DEPLOYED = "Federated (3 clinics)"


def threshold_for_recall(y, p, target=C.TARGET_RECALL):
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target)[0]
    return float(thr[ok[0]]) if len(ok) else 0.0


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rec = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    return {"threshold": thr, "auc": safe_auc(y, p), "recall": float(rec), "specificity": float(spec),
            "precision": float(prec), "accuracy": float((pred == y).mean()),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def auc_ci(y, p, n=500, seed=0):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) > 1:
            vals.append(safe_auc(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def main():
    xv, yv, _ = load_npz("val")
    xc, yc, _ = load_npz("cal")
    xt, yt, st = load_npz("test")
    meta = json.loads((C.DATA_PROC / "meta.json").read_text())
    src_names = meta["source_names"]
    C.RESULTS.mkdir(exist_ok=True); C.GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

    results, probs_t, probs_v, loaded = {}, {}, {}, {}
    probs_c = {}
    for name, fn in MODELS.items():
        path = C.MODELS / fn
        if not path.exists():
            print("Skipping (not trained):", name); continue
        m = tf.keras.models.load_model(path); loaded[name] = m
        pv, pt = predict_proba(m, xv), predict_proba(m, xt)
        probs_v[name], probs_t[name], probs_c[name] = pv, pt, predict_proba(m, xc)
        thr = threshold_for_recall(yv, pv)                    # threshold chosen on VALIDATION only
        r = metrics(yt, pt, thr)
        r["auc_95ci"] = auc_ci(yt, pt)
        r["at_default_0.5"] = metrics(yt, pt, 0.5)
        r["per_source"] = {}
        for sid, sname in enumerate(src_names):
            msk = st == sid
            if msk.sum() and len(set(yt[msk].tolist())) > 1:
                r["per_source"][sname] = metrics(yt[msk], pt[msk], thr)
        results[name] = r
        print(f"{name:24s} test AUC={r['auc']:.3f}  recall={r['recall']:.3f}  spec={r['specificity']:.3f}  (thr {thr:.2f})")

    if DEPLOYED not in results:
        raise SystemExit("Federated model missing. Run: python -m src.federated")

    # Conformal "Not sure" band for the deployed model: calibrated on the CAL set, reported on TEST
    lo, hi, cinfo = conformal_band(yc, probs_c[DEPLOYED])
    status = "conformal"
    vstats = band_stats(yc, probs_c[DEPLOYED], lo, hi)
    tstats = band_stats(yt, probs_t[DEPLOYED], lo, hi)
    sweep = []
    for a in (0.05, 0.10, 0.20):
        l2, h2, _ = conformal_band(yc, probs_c[DEPLOYED], a)
        s2 = band_stats(yt, probs_t[DEPLOYED], l2, h2)
        sweep.append({"alpha": a, "lo": l2, "hi": h2, **s2})
    print(f"Conformal band (alpha={C.CONFORMAL_ALPHA}) lo={lo} hi={hi} | TEST coverage={tstats['coverage']:.2f} "
          f"acc when answering={tstats['accuracy_when_answering']:.3f} "
          f"TB not called normal={tstats['referral_safe_recall']:.3f}")

    final = {"model": "federated.keras", "lo": lo, "hi": hi, "band_status": status, "alpha": C.CONFORMAL_ALPHA,
             "threshold_for_recall": results[DEPLOYED]["threshold"],
             "data_source": "synthetic" if meta["synthetic"] else "real"}
    (C.MODELS / "final.json").write_text(json.dumps(final, indent=2))
    out = {"models": results, "abstention": {"calibration": vstats, "test": tstats, "lo": lo, "hi": hi,
           "status": status, "alpha": C.CONFORMAL_ALPHA, "alpha_sweep": sweep, "info": cinfo}, "test_size": int(len(yt)), "test_tb": int(yt.sum()),
           "data_source": final["data_source"]}
    (C.RESULTS / "metrics.json").write_text(json.dumps(out, indent=2))

    # ---- charts ----
    plt.figure(figsize=(5.5, 5))
    for name, p in probs_t.items():
        fpr, tpr, _ = roc_curve(yt, p); plt.plot(fpr, tpr, label=f"{name} (AUC {results[name]['auc']:.2f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8); plt.xlabel("False positive rate"); plt.ylabel("Recall (sensitivity)")
    plt.title("ROC curves on the untouched test set"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(C.RESULTS / "roc.png", dpi=150); plt.close()

    fed = json.loads((C.RESULTS / "history_federated.json").read_text())
    rr = [r["round"] for r in fed["rounds"]]
    plt.figure(figsize=(6, 4))
    plt.plot(rr, [r["val_auc_global"] for r in fed["rounds"]], "o-", label="Federated global model")
    for k, name in [("Clinic 1 alone", "--"), ("Central (pooled data)", ":")]:
        if k in probs_v:
            plt.axhline(safe_auc(yv, probs_v[k]), ls=name, c="gray", label=k)
    plt.xlabel("Federated round"); plt.ylabel("Validation AUC"); plt.title("Clinics learn together without sharing X-rays")
    plt.legend(); plt.tight_layout(); plt.savefig(C.RESULTS / "fed_curve.png", dpi=150); plt.close()

    cm = results[DEPLOYED]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    plt.figure(figsize=(4, 3.6)); plt.imshow(mat, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, mat[i, j], ha="center", va="center", fontsize=14)
    plt.xticks([0, 1], ["Pred normal", "Pred TB"]); plt.yticks([0, 1], ["True normal", "True TB"])
    plt.title("Federated model, test set"); plt.tight_layout(); plt.savefig(C.RESULTS / "confusion.png", dpi=150); plt.close()

    # ---- summary table ----
    lines = ["| Model | Test AUC (95% CI) | Recall | Specificity | Missed TB (FN) |", "|---|---|---|---|---|"]
    for n, r in results.items():
        lines.append(f"| {n} | {r['auc']:.3f} ({r['auc_95ci'][0]:.2f}-{r['auc_95ci'][1]:.2f}) | {r['recall']:.3f} | "
                     f"{r['specificity']:.3f} | {r['fn']} |")
    lines += ["", f"Conformal abstention (alpha={C.CONFORMAL_ALPHA}, federated): answers {tstats['coverage']*100:.0f}% of test cases itself at "
              f"{tstats['accuracy_when_answering']*100:.1f}% accuracy; refers the rest. "
              f"Referral-safe recall {tstats['referral_safe_recall']*100:.1f}%.",
              f"Test set: {len(yt)} images ({int(yt.sum())} TB). Data source: {final['data_source']}."]
    (C.RESULTS / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

    # ---- Grad-CAM examples ----
    m = loaded[DEPLOYED]; gm = make_grad_model(m); p = probs_t[DEPLOYED]
    picks = {}
    if (yt == 1).any(): picks["true_positive"] = int(np.where(yt == 1)[0][np.argmax(p[yt == 1])]); picks["missed_tb"] = int(np.where(yt == 1)[0][np.argmin(p[yt == 1])])
    if (yt == 0).any(): picks["true_negative"] = int(np.where(yt == 0)[0][np.argmin(p[yt == 0])]); picks["false_alarm"] = int(np.where(yt == 0)[0][np.argmax(p[yt == 0])])
    picks["most_uncertain"] = int(np.argmin(np.abs(p - 0.5)))
    for name, i in picks.items():
        cam = gradcam(m, xt[i], gm)
        fig, ax = plt.subplots(1, 2, figsize=(7, 3.6))
        ax[0].imshow(xt[i].astype("uint8")); ax[0].set_title("X-ray (processed)")
        ax[1].imshow(overlay(xt[i], cam)); ax[1].set_title(f"Grad-CAM | P(TB)={p[i]:.2f} | truth={C.CLASS_NAMES[yt[i]]}")
        for a in ax: a.axis("off")
        plt.tight_layout(); plt.savefig(C.GRADCAM_DIR / f"{name}.png", dpi=130); plt.close()
    print("Saved charts and Grad-CAM examples to", C.RESULTS)


if __name__ == "__main__":
    main()

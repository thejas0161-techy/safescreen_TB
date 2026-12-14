import json
import random
import cv2
import tensorflow as tf
from src import config as C
from src.train_utils import load_npz


def main():
    xt, yt, st_src = load_npz("test")
    final = json.loads((C.MODELS / "final.json").read_text())
    meta = json.loads((C.DATA_PROC / "meta.json").read_text())
    model = tf.keras.models.load_model(C.MODELS / final["model"])
    probs = model.predict(xt.astype("float32"), verbose=0)[:, 1]

    C.SAMPLES.mkdir(parents=True, exist_ok=True)
    for old in C.SAMPLES.glob("sample_*.png"):
        old.unlink()

    unc_pool = [i for i in range(len(yt)) if final["lo"] < probs[i] < final["hi"]]
    if len(unc_pool) < 12:
        unc_pool = sorted(range(len(yt)), key=lambda i: abs(probs[i] - 0.5))[:18]
    unc_set = set(unc_pool)

    tb_pool = [i for i in range(len(yt)) if i not in unc_set and yt[i] == 1 and probs[i] >= final["hi"]]
    norm_pool = [i for i in range(len(yt)) if i not in unc_set and yt[i] == 0 and probs[i] <= final["lo"]]

    n_tb = random.randint(12, min(20, len(tb_pool)))
    n_unc = random.randint(6, min(13, len(unc_pool)))
    n_norm = min(50 - n_tb - n_unc, len(norm_pool))

    selected = []
    for tag, pool, count in [("TB", tb_pool, n_tb), ("Normal", norm_pool, n_norm), ("Borderline", unc_pool, n_unc)]:
        for i in random.sample(pool, count):
            selected.append((tag, i))

    used = {i for _, i in selected}
    remaining = [i for i in range(len(yt)) if i not in used]
    while len(selected) < 50 and remaining:
        i = remaining.pop(random.randrange(len(remaining)))
        tag = "TB" if yt[i] == 1 else "Normal"
        selected.append((tag, i))

    random.shuffle(selected)

    labels = {}
    for k, (tag, i) in enumerate(selected, 1):
        fname = f"sample_{k:02d}_cxr.png"
        cv2.imwrite(str(C.SAMPLES / fname), cv2.cvtColor(xt[i], cv2.COLOR_RGB2BGR))
        src_name = meta["source_names"][int(st_src[i])]
        gt = "TB" if int(yt[i]) == 1 else "Normal"
        labels[fname] = {
            "ground_truth": gt,
            "why_chosen": f"{tag} case from {src_name} test split (P(TB)={probs[i]:.2f})",
        }

    (C.SAMPLES / "labels.json").write_text(json.dumps(labels, indent=2))
    print(f"SUCCESS: Exported {len(labels)} X-rays -> TB: {n_tb}, Normal: {n_norm}, Borderline: {n_unc}")


if __name__ == "__main__":
    main()

"""Shared helpers: data loading, augmentation, class weights, training recipe, prediction."""
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from . import config as C
from .model import build, set_trainable, compile_model


def set_seed():
    tf.keras.utils.set_random_seed(C.SEED)


def load_npz(name):
    d = np.load(C.DATA_PROC / f"{name}.npz")
    return d["x"], d["y"], d["s"]


def class_weights(y):
    n = len(y); c1 = max(int(y.sum()), 1); c0 = max(n - int(y.sum()), 1)
    return {0: n / (2 * c0), 1: n / (2 * c1)}


def make_ds(x, y, augment=False, batch=C.BATCH):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if augment:
        ds = ds.shuffle(len(y), seed=C.SEED)

        def aug(img, lab):
            img = tf.cast(img, tf.float32)
            img = tf.image.resize_with_crop_or_pad(img, C.IMG + 24, C.IMG + 24)   # small random shifts
            img = tf.image.random_crop(img, (C.IMG, C.IMG, 3))
            img = tf.image.random_brightness(img, 15.0)
            img = tf.image.random_contrast(img, 0.9, 1.1)
            return tf.clip_by_value(img, 0.0, 255.0), lab
        ds = ds.map(aug, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda i, l: (tf.cast(i, tf.float32), l))
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def predict_proba(model, x, batch=32):
    """Returns P(TB) for every image."""
    p = model.predict(x.astype("float32"), batch_size=batch, verbose=0)
    return p[:, 1]


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else float("nan")


class BestAUC(tf.keras.callbacks.Callback):
    """Keeps the weights from the epoch with the best validation AUC."""
    def __init__(self, xv, yv):
        super().__init__(); self.xv, self.yv = xv, yv; self.best = -1; self.weights = None; self.log = []

    def on_epoch_end(self, epoch, logs=None):
        auc = safe_auc(self.yv, predict_proba(self.model, self.xv))
        self.log.append(auc)
        if auc > self.best:
            self.best, self.weights = auc, self.model.get_weights()

    def restore(self):
        if self.weights is not None:
            self.model.set_weights(self.weights)


def train_recipe(x, y, xv, yv, tag):
    """Two-stage transfer learning used for the central and single-clinic baselines."""
    set_seed()
    model = build(0)
    cw = class_weights(y)
    history = {"tag": tag, "val_auc": []}
    for stage, (unfreeze, lr, epochs) in enumerate(
            [(0, C.HEAD_LR, C.HEAD_EPOCHS), (C.FT_LAST_LAYERS, C.FT_LR, C.FT_EPOCHS)], start=1):
        set_trainable(model, unfreeze)
        compile_model(model, lr)
        cb = BestAUC(xv, yv)
        print(f"[{tag}] stage {stage}: unfreeze_last={unfreeze} lr={lr} epochs={epochs}")
        model.fit(make_ds(x, y, augment=True), epochs=epochs, class_weight=cw, callbacks=[cb], verbose=2, shuffle=False)
        cb.restore()
        history["val_auc"] += cb.log
        print(f"[{tag}] stage {stage} best val AUC = {cb.best:.3f}")
    history["best_val_auc"] = safe_auc(yv, predict_proba(model, xv))
    return model, history


def save_history(name, h):
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / f"history_{name}.json").write_text(json.dumps(h, indent=2))

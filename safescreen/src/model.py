"""MobileNetV2 classifier. Input = raw pixel values 0..255 (scaling is built into the model,
so the Keras model and the TFLite model take exactly the same input)."""
import tensorflow as tf
from . import config as C

L = tf.keras.layers
HEAD_LAYERS = 3   # GlobalAveragePooling, Dropout, Dense


def build(unfreeze_last=0):
    inp = L.Input((C.IMG, C.IMG, 3), name="xray")
    x = L.Rescaling(1 / 127.5, offset=-1.0, name="scale")(inp)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(C.IMG, C.IMG, 3), include_top=False, weights=C.WEIGHTS, input_tensor=x)
    h = L.GlobalAveragePooling2D()(base.output)
    h = L.Dropout(0.3)(h)
    out = L.Dense(2, activation="softmax", name="tb_head")(h)
    model = tf.keras.Model(inp, out, name="safescreen")
    set_trainable(model, unfreeze_last)
    return model


def set_trainable(model, unfreeze_last):
    """Freeze the backbone, then unfreeze the last N backbone layers (never BatchNorm).
    Keeping BatchNorm frozen also keeps federated averaging stable. Recompile afterwards."""
    backbone = model.layers[:-HEAD_LAYERS]
    for l in backbone:
        l.trainable = False
    if unfreeze_last:
        for l in backbone[-unfreeze_last:]:
            if not isinstance(l, L.BatchNormalization):
                l.trainable = True
    for l in model.layers[-HEAD_LAYERS:]:
        l.trainable = True


def compile_model(model, lr):
    model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

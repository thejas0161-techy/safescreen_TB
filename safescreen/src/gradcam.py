"""Grad-CAM heatmaps: which regions pushed the model's TB score up.
This shows where the model looked, NOT proof that it is medically correct."""
import cv2
import numpy as np
import tensorflow as tf


def make_grad_model(model, layer="out_relu"):
    return tf.keras.Model(model.input, [model.get_layer(layer).output, model.output])


def gradcam(model, img, grad_model=None):
    gm = grad_model or make_grad_model(model)
    x = tf.convert_to_tensor(img[None].astype("float32"))
    with tf.GradientTape() as tape:
        conv, pred = gm(x)
        score = pred[:, 1]
    grads = tape.gradient(score, conv)
    w = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * w[:, None, None, :], axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam


def overlay(img_uint8, cam, alpha=0.40):
    h, w = img_uint8.shape[:2]
    heat = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, (w, h))), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * img_uint8 + alpha * heat)
